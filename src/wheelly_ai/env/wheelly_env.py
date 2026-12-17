import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .physics import RobotPhysics
from .sensors import SensorSuite
from .mapper import OccupancyMapper
from .controller import RobotActionController, ActionType


class WheellyEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(
        self,
        world_size: float = 14.0,
        num_obstacles: int = 8,
        num_aruco_markers: int = 4,
        goal_marker_id: int | None = None,
        front_lidar_stop_dist: float = 0.20,  # 20 cm safety threshold for front LiDAR motion inhibit
        dt: float = 0.1,                      # low-level physics & safety loop step [s] (100 ms -> 10 Hz)
        telemetry_period: float = 0.5,        # telemetry transmission interval [s] (500 ms -> 2 Hz)
        inference_period: float = 1.0,        # high-level policy / command watchdog timeout [s] (1000 ms -> 1 Hz)
        max_steps: int = 400,                 # maximum number of inference/decision cycles
        render_mode: str | None = None,
    ):
        super().__init__()
        self.world_size = world_size
        self.num_obstacles = num_obstacles
        self.num_aruco_markers = num_aruco_markers
        self.goal_marker_id = goal_marker_id
        self.front_lidar_stop_dist = front_lidar_stop_dist

        # Multi-rate timing configuration:
        # - Physics & safety blocks: 100 ms (10 Hz)
        # - Telemetry packet transmission: 500 ms (2 Hz)
        # - Policy inference & command watchdog timeout: 1000 ms (1 Hz -> 10 physics substeps)
        self.dt = dt
        self.telemetry_period = telemetry_period
        self.inference_period = inference_period
        self.telemetry_interval_substeps = max(1, int(round(telemetry_period / dt)))
        self.inference_substeps = max(1, int(round(inference_period / dt)))

        self.max_steps = max_steps
        self.render_mode = render_mode

        self.physics = RobotPhysics()
        self.sensors = SensorSuite(
            robot_radius=self.physics.robot_radius,
            head_offset=tuple(self.physics.head_offset),
            max_aruco_markers=max(1, num_aruco_markers),
            bumper_margin=self.physics.bumper_margin,
            bumper_deadzone=self.physics.bumper_deadzone,
        )
        self.mapper = OccupancyMapper(
            world_size=self.world_size,
            resolution=self.sensors.grid_resolution,
            max_lidar_range=self.sensors.max_lidar_range,
            lidar_fov=self.sensors.lidar_fov,
            num_cone_rays=self.sensors.num_lidar_subrays,
            robot_radius=self.physics.robot_radius,
            head_offset=tuple(self.physics.head_offset),
            lidar_radius=self.sensors.lidar_radius,
            ray_offsets=tuple(self.sensors.ray_offsets),
        )
        self.controller = RobotActionController(self.physics)

        # Telemetry has 17 elements, updated and transmitted every 500 ms (zero-order hold between packets):
        # [0..7]   8 kinematic/goal values
        # [8..9]   2 bumper states (front_bumper, rear_bumper)
        # [10..11] 2 safety motion inhibit flags (block_forward, block_backward)
        # [12..16] 5 controller action status values:
        #          [command_type_norm, body_motion_state_norm, body_action_done, head_control_state_norm, head_action_done]
        self.observation_space = spaces.Dict({
            "grid": spaces.Box(0.0, 1.0, shape=(2, self.sensors.grid_size, self.sensors.grid_size), dtype=np.float32),
            "lidar": spaces.Box(-1.0, 1.0, shape=(self.sensors.num_rays, 3), dtype=np.float32),
            "aruco": spaces.Box(-1.0, 1.0, shape=(self.sensors.max_aruco_markers, 3), dtype=np.float32),
            "telemetry": spaces.Box(-1.0, 1.0, shape=(17,), dtype=np.float32),
        })
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)

        self.physics_substep: int = 0
        self.last_telemetry: np.ndarray = np.zeros(17, dtype=np.float32)
        self.last_telemetry_time: float = 0.0
        self.telemetry_updated: bool = False

        # Watchdog state: if no command is refreshed within 1000 ms, robot halts and centres head to front (0 rad)
        self.command_received_this_cycle: bool = False
        self.watchdog_triggered: bool = False

        self.window = None
        self.clock = None

    def set_command(self, command: ActionType | str, **kwargs) -> None:
        """
        Configure a high-level robot command on the internal controller and refresh the 1000 ms watchdog:
        - 'halt' / ActionType.HALT
        - 'move_to_point' / ActionType.MOVE_TO_POINT (target_xy=(x, y), reverse=False)
        - 'rotate_to_angle' / ActionType.ROTATE_TO_ANGLE (target_theta=rad)
        - 'rotate_head_relative' / ActionType.ROTATE_HEAD_RELATIVE (rel_angle=rad)
        - 'point_head_at' / ActionType.POINT_HEAD_AT (target_xy=(x, y), use_rear=False, assist_body_rotation=True)
        """
        if isinstance(command, str):
            command = ActionType[command.upper()]

        if command == ActionType.HALT:
            self.controller.set_halt(centre_head=bool(kwargs.get("centre_head", False)))
        elif command == ActionType.MOVE_TO_POINT:
            self.controller.set_move_to_point(**kwargs)
        elif command == ActionType.ROTATE_TO_ANGLE:
            self.controller.set_rotate_to_angle(**kwargs)
        elif command == ActionType.ROTATE_HEAD_RELATIVE:
            self.controller.set_head_relative_angle(**kwargs)
        elif command == ActionType.POINT_HEAD_AT:
            self.controller.set_point_head_at(**kwargs)
        else:
            raise ValueError(f"Unsupported command: {command}")

        self.command_received_this_cycle = True
        self.watchdog_triggered = False

    def step_command(self):
        """
        Advance one 1000 ms inference cycle.
        If set_command() was called before step_command(), executes that command for 1000 ms;
        if no command was sent within the 1000 ms window, the watchdog halts the robot and
        centres the turret forward (0.0 rad).
        """
        return self.step(action=None, use_controller=True)

    def _compute_motion_blocks(
        self,
        front_bumper: bool,
        rear_bumper: bool,
        lidar_obs: np.ndarray,
    ) -> tuple[bool, bool]:
        """
        Compute firmware/safety motion inhibit signals:
        - block_forward: triggered by front bumper OR front LiDAR (ray 0) distance < 20 cm.
        - block_backward: triggered by rear bumper.
        """
        front_lidar_dist = float(lidar_obs[0, 0]) * self.sensors.max_lidar_range
        front_lidar_blocked = front_lidar_dist < self.front_lidar_stop_dist

        block_forward = bool(front_bumper or front_lidar_blocked)
        block_backward = bool(rear_bumper)
        return block_forward, block_backward

    def _apply_motion_blocks(
        self,
        action: np.ndarray,
        block_forward: bool,
        block_backward: bool,
    ) -> np.ndarray:
        """
        Enforce safety motion blocks on motor force commands [u_left, u_right, head_w]:
        - If block_forward is active, clamp net forward drive (u_left + u_right <= 0)
          whilst still allowing in-place rotation or reversing.
        - If block_backward is active, clamp net reverse drive (u_left + u_right >= 0).
        """
        filtered = np.asarray(action, dtype=np.float32).copy()
        u_left, u_right = float(filtered[0]), float(filtered[1])
        net_drive = 0.5 * (u_left + u_right)
        diff_drive = 0.5 * (u_right - u_left)

        if block_forward and net_drive > 0.0:
            net_drive = 0.0
        if block_backward and net_drive < 0.0:
            net_drive = 0.0

        filtered[0] = float(np.clip(net_drive - diff_drive, -1.0, 1.0))
        filtered[1] = float(np.clip(net_drive + diff_drive, -1.0, 1.0))
        return filtered

    def _spawn_aruco_markers(self, options: dict | None = None) -> np.ndarray:
        if options is not None and "aruco_markers" in options:
            return np.asarray(options["aruco_markers"], dtype=np.float32).reshape(-1, 3)

        if self.num_aruco_markers <= 0:
            return np.zeros((0, 3), dtype=np.float32)

        marker_list: list[list[float]] = []
        used_ids: set[int] = set()

        if self.goal_marker_id is not None:
            g_id = int(self.goal_marker_id)
            marker_list.append([float(g_id), float(self.goal[0]), float(self.goal[1])])
            used_ids.add(g_id)

        remaining = self.num_aruco_markers - len(marker_list)
        if remaining > 0:
            available_ids = [i for i in range(1, self.sensors.max_aruco_id + 1) if i not in used_ids]
            chosen_ids = self.np_random.choice(available_ids, size=remaining, replace=False)

            for m_id in chosen_ids:
                while True:
                    mx, my = self.np_random.uniform(0.8, self.world_size - 0.8, size=2)
                    if self.physics.check_collision(float(mx), float(my), self.obstacles, self.world_size):
                        continue
                    if np.hypot(mx - self.state[0], my - self.state[1]) < 1.0:
                        continue
                    if any(np.hypot(mx - prev[1], my - prev[2]) < 1.2 for prev in marker_list):
                        continue
                    marker_list.append([float(m_id), float(mx), float(my)])
                    break

        return np.array(marker_list, dtype=np.float32).reshape(-1, 3)

    def _compute_discovered_grid(self, x: float, y: float, theta: float) -> np.ndarray:
        occ_patch = self.mapper.get_egocentric_patch(x, y, theta, patch_size=self.sensors.grid_size)

        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        world_pts = self.sensors.local_grid_pts @ rot.T + np.array([x, y], dtype=np.float32)

        dist_to_goal = np.linalg.norm(world_pts - self.goal[None, :], axis=1)
        goal_channel = np.exp(-0.5 * (dist_to_goal / 0.5) ** 2).reshape(
            self.sensors.grid_size, self.sensors.grid_size
        )

        return np.stack([occ_patch, goal_channel.astype(np.float32)], axis=0)

    def _sample_fresh_telemetry(self) -> np.ndarray:
        """Sample a fresh 17-element telemetry packet at the current robot state."""
        base_telemetry = self.sensors.compute_telemetry(
            self.state, self.goal, self.obstacles,
            self.physics.max_v, self.physics.max_w, self.physics.max_head_angle, self.world_size
        )
        block_flags = np.array([float(self.block_forward), float(self.block_backward)], dtype=np.float32)
        action_status = self.controller.get_telemetry_vector()
        return np.concatenate([base_telemetry, block_flags, action_status], axis=0).astype(np.float32)

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.current_step = 0
        self.physics_substep = 0
        self.mapper.reset()
        self.controller.reset()
        self.command_received_this_cycle = False
        self.watchdog_triggered = False

        obs_list = []
        while len(obs_list) < self.num_obstacles:
            cx, cy = self.np_random.uniform(1.5, self.world_size - 1.5, size=2)
            w, h = self.np_random.uniform(0.4, 1.2, size=2)
            if np.hypot(cx - 1.5, cy - 1.5) > 1.5:
                obs_list.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        self.obstacles = np.array(obs_list, dtype=np.float32)

        self.state = np.array([1.5, 1.5, self.np_random.uniform(-np.pi, np.pi), 0.0, 0.0, 0.0], dtype=np.float32)
        while True:
            self.goal = self.np_random.uniform(1.0, self.world_size - 1.0, size=2).astype(np.float32)
            if not self.physics.check_collision(self.goal[0], self.goal[1], self.obstacles, self.world_size):
                if np.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1]) > 2.5:
                    break

        self.aruco_markers = self._spawn_aruco_markers(options)
        self.prev_dist = float(np.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1]))

        x, y, theta, _, _, head_angle = self.state
        init_lidar = self.sensors.compute_lidar(x, y, theta, head_angle, self.obstacles, self.world_size)
        front_bumper, rear_bumper = self.physics.get_bumpers(x, y, theta, self.obstacles, self.world_size)
        self.block_forward, self.block_backward = self._compute_motion_blocks(
            front_bumper, rear_bumper, init_lidar
        )

        self.mapper.update(
            x, y, theta, head_angle, init_lidar,
            block_forward=self.block_forward,
            block_backward=self.block_backward,
            front_bumper=front_bumper,
            rear_bumper=rear_bumper,
        )

        # Transmit initial telemetry packet at t = 0.0 s
        self.last_telemetry = self._sample_fresh_telemetry()
        self.last_telemetry_time = 0.0
        self.telemetry_updated = True

        return self._get_obs(lidar_obs=init_lidar), {}

    def _get_obs(self, lidar_obs: np.ndarray | None = None):
        x, y, theta, _, _, head_angle = self.state
        if lidar_obs is None:
            lidar_obs = self.sensors.compute_lidar(x, y, theta, head_angle, self.obstacles, self.world_size)

        return {
            "grid": self._compute_discovered_grid(x, y, theta),
            "lidar": lidar_obs,
            "aruco": self.sensors.compute_aruco_obs(x, y, theta, head_angle, self.aruco_markers, self.obstacles),
            "telemetry": self.last_telemetry.copy(),
        }

    def _step_physics_once(self, raw_action: np.ndarray) -> tuple[bool, bool, bool, np.ndarray]:
        """Execute a single 100 ms low-level physics, safety block, telemetry (500 ms), and SLAM substep."""
        self.physics_substep += 1

        safe_action = self._apply_motion_blocks(raw_action, self.block_forward, self.block_backward)

        prev_state = self.state.copy()
        next_state = self.physics.step(self.state, safe_action, dt=self.dt)

        # Prevent residual linear momentum from advancing into a blocked direction
        if (self.block_forward and next_state[3] > 0.0) or (self.block_backward and next_state[3] < 0.0):
            next_state = self.physics.step(
                np.array([prev_state[0], prev_state[1], prev_state[2], 0.0, prev_state[4], prev_state[5]], dtype=np.float32),
                safe_action,
                dt=self.dt,
            )

        x, y, theta, _, _, head_angle = next_state
        collision = self.physics.check_collision(x, y, self.obstacles, self.world_size)

        if collision:
            self.state = np.array(
                [prev_state[0], prev_state[1], next_state[2], 0.0, next_state[4] * 0.5, next_state[5]],
                dtype=np.float32,
            )
            x, y, theta, head_angle = (
                float(self.state[0]),
                float(self.state[1]),
                float(self.state[2]),
                float(self.state[5]),
            )
        else:
            self.state = next_state

        lidar_obs = self.sensors.compute_lidar(x, y, theta, head_angle, self.obstacles, self.world_size)
        front_bumper, rear_bumper = self.physics.get_bumpers(x, y, theta, self.obstacles, self.world_size)
        self.block_forward, self.block_backward = self._compute_motion_blocks(
            front_bumper, rear_bumper, lidar_obs
        )

        self.mapper.update(
            x, y, theta, head_angle, lidar_obs,
            block_forward=self.block_forward,
            block_backward=self.block_backward,
            front_bumper=front_bumper,
            rear_bumper=rear_bumper,
        )

        # Transmit a new telemetry packet every 500 ms (every 5 physics substeps)
        sim_time = round(self.physics_substep * self.dt, 6)
        if (self.physics_substep % self.telemetry_interval_substeps) == 0:
            self.last_telemetry = self._sample_fresh_telemetry()
            self.last_telemetry_time = sim_time
            self.telemetry_updated = True
        else:
            self.telemetry_updated = False

        if self.render_mode == "human":
            self.render()

        return collision, front_bumper, rear_bumper, lidar_obs

    def step(self, action: np.ndarray | None = None, use_controller: bool = False):
        """
        Advance one 1000 ms inference cycle (10 physics substeps of 100 ms each).
        Watchdog behaviour:
        - If neither a raw `action` nor a `set_command()` call was received for this 1000 ms cycle,
          the robot automatically triggers `HALT` and centres the turret to 0.0 rad (front).
        """
        self.current_step += 1

        has_new_raw_action = (not use_controller) and (action is not None)
        has_new_command = self.command_received_this_cycle

        # Consume the command flag for this 1000 ms window
        self.command_received_this_cycle = False

        if not has_new_raw_action and not has_new_command:
            # Watchdog timeout (1000 ms elapsed without a new command): stop chassis & centre turret forward
            self.controller.set_halt(centre_head=True)
            self.watchdog_triggered = True
            active_use_controller = True
        else:
            self.watchdog_triggered = False
            active_use_controller = bool(use_controller or action is None)

        # Infer motion/head state if external policy passes raw motor actions directly
        if not active_use_controller and action is not None:
            u_left, u_right, head_w = float(action[0]), float(action[1]), float(action[2])
            net_drive = 0.5 * (u_left + u_right)
            diff_drive = 0.5 * (u_right - u_left)
            if abs(net_drive) > 0.05:
                self.controller.body_motion_state = 1 if net_drive > 0.0 else -1
                self.controller.body_action_done = False
            elif abs(diff_drive) > 0.05:
                self.controller.body_motion_state = 2
                self.controller.body_action_done = False
            else:
                self.controller.body_motion_state = 0
                self.controller.body_action_done = True

            if abs(head_w) > 0.05:
                self.controller.head_control_state = 1
                self.controller.head_action_done = False
            else:
                self.controller.head_control_state = 0
                self.controller.head_action_done = True

        any_collision = False
        any_front_bumper = False
        any_rear_bumper = False
        goal_reached = False
        lidar_obs = None

        for _ in range(self.inference_substeps):
            if active_use_controller:
                sub_action, _ = self.controller.compute_action(self.state, dt=self.dt)
            else:
                sub_action = action

            collision, front_bumper, rear_bumper, lidar_obs = self._step_physics_once(sub_action)
            any_collision = any_collision or collision
            any_front_bumper = any_front_bumper or front_bumper
            any_rear_bumper = any_rear_bumper or rear_bumper

            dist_now = float(np.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1]))
            if dist_now < (self.physics.robot_radius + 0.25):
                goal_reached = True
                break

        x, y, theta, _, _, head_angle = self.state
        dist = float(np.hypot(self.goal[0] - x, self.goal[1] - y))

        reward = (self.prev_dist - dist) * 2.0 - 0.05
        self.prev_dist = dist

        if any_collision or any_front_bumper or any_rear_bumper:
            reward -= 2.0
        if goal_reached:
            reward += 25.0

        terminated = bool(goal_reached)
        truncated = bool(self.current_step >= self.max_steps)
        sim_time = round(self.physics_substep * self.dt, 6)

        aruco_detections = self.sensors.detect_aruco(x, y, theta, head_angle, self.aruco_markers, self.obstacles)

        info = {
            "sim_time": sim_time,
            "inference_step": self.current_step,
            "physics_substep": self.physics_substep,
            "watchdog_triggered": self.watchdog_triggered,
            "telemetry_updated": self.telemetry_updated,
            "telemetry_age_ms": round((sim_time - self.last_telemetry_time) * 1000.0, 1),
            "is_success": goal_reached,
            "front_bumper": any_front_bumper,
            "rear_bumper": any_rear_bumper,
            "block_forward": self.block_forward,
            "block_backward": self.block_backward,
            "command_type": self.controller.command_type.name,
            "body_motion_state": self.controller.body_motion_state,
            "body_action_done": self.controller.body_action_done,
            "head_control_state": self.controller.head_control_state,
            "head_action_done": self.controller.head_action_done,
            "aruco_detections": aruco_detections,
            "occupancy_map": self.mapper.get_probability_map(),
        }
        return self._get_obs(lidar_obs=lidar_obs), reward, terminated, truncated, info

    def render(self):
        import pygame
        px_size = 600
        scale = px_size / self.world_size

        if self.window is None:
            pygame.init()
            pygame.font.init()
            self.window = pygame.display.set_mode((px_size, px_size))
            pygame.display.set_caption("Wheelly Simulator (10Hz Physics | 2Hz Telemetry | 1Hz Watchdog)")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("monospace", 12, bold=True)

        # Render discovered occupancy grid as background shading
        prob_map = self.mapper.get_probability_map()
        cell_px = int(np.ceil(self.mapper.resolution * scale))
        for ix in range(self.mapper.grid_dim):
            for iy in range(self.mapper.grid_dim):
                p = float(prob_map[ix, iy])
                if abs(p - 0.5) < 0.05:
                    col = (225, 227, 232)
                elif p >= 0.5:
                    shade = int(225 - (p - 0.5) * 2.0 * 140)
                    col = (shade, shade, shade + 10)
                else:
                    shade = int(225 + (0.5 - p) * 2.0 * 30)
                    col = (shade, shade, min(255, shade + 5))
                pygame.draw.rect(
                    self.window,
                    col,
                    pygame.Rect(
                        int(ix * self.mapper.resolution * scale),
                        int(iy * self.mapper.resolution * scale),
                        cell_px,
                        cell_px,
                    ),
                )

        for xmin, ymin, xmax, ymax in self.obstacles:
            rect = pygame.Rect(
                int(xmin * scale), int(ymin * scale),
                int((xmax - xmin) * scale), int((ymax - ymin) * scale),
            )
            pygame.draw.rect(self.window, (60, 65, 75), rect, 2)

        pygame.draw.circle(self.window, (40, 180, 99), (int(self.goal[0] * scale), int(self.goal[1] * scale)), int(0.25 * scale))

        x, y, theta, _, _, head_angle = self.state
        hx, hy = self.physics.get_head_world_pos(x, y, theta)
        hrx, hry = int(hx * scale), int(hy * scale)

        # Render camera FOV cone (60 deg, 2.0 m)
        cx, cy, cam_angle = self.sensors.get_camera_world_pose(x, y, theta, head_angle)
        cam_px = (int(cx * scale), int(cy * scale))
        fov_left = cam_angle + self.sensors.camera_half_fov
        fov_right = cam_angle - self.sensors.camera_half_fov
        p_left = (
            int((cx + self.sensors.max_aruco_range * np.cos(fov_left)) * scale),
            int((cy + self.sensors.max_aruco_range * np.sin(fov_left)) * scale),
        )
        p_right = (
            int((cx + self.sensors.max_aruco_range * np.cos(fov_right)) * scale),
            int((cy + self.sensors.max_aruco_range * np.sin(fov_right)) * scale),
        )
        pygame.draw.line(self.window, (155, 89, 182), cam_px, p_left, 1)
        pygame.draw.line(self.window, (155, 89, 182), cam_px, p_right, 1)

        # Render ArUco markers and IDs
        detected_ids = {
            m_id for m_id, _ in self.sensors.detect_aruco(x, y, theta, head_angle, self.aruco_markers, self.obstacles)
        }
        for m_id, mx, my in self.aruco_markers:
            m_pos = (int(mx * scale), int(my * scale))
            is_seen = int(m_id) in detected_ids
            m_col = (142, 68, 173) if is_seen else (127, 140, 141)
            pygame.draw.rect(self.window, m_col, pygame.Rect(m_pos[0] - 6, m_pos[1] - 6, 12, 12))
            if is_seen:
                pygame.draw.line(self.window, (155, 89, 182), cam_px, m_pos, 2)
            label = self.font.render(f"#{int(m_id)}", True, m_col)
            self.window.blit(label, (m_pos[0] + 8, m_pos[1] - 6))

        # Draw 25-degree FOV cones for both LiDARs starting 1.5 cm from head centre
        ox, oy, _, ray_world_angles = self.sensors.get_lidar_origins(x, y, theta, head_angle)
        lidar = self.sensors.compute_lidar(x, y, theta, head_angle, self.obstacles, self.world_size)
        half_fov = self.sensors.lidar_half_fov
        for idx, (dist_norm, _, _) in enumerate(lidar):
            d = float(dist_norm) * self.sensors.max_lidar_range
            sx, sy = float(ox[idx]), float(oy[idx])
            base_angle = float(ray_world_angles[idx])
            ray_col = (243, 156, 18) if (idx == 0 and d < self.front_lidar_stop_dist) else (220, 60, 60)

            p_start = (int(sx * scale), int(sy * scale))
            p_edge_l = (
                int((sx + d * np.cos(base_angle + half_fov)) * scale),
                int((sy + d * np.sin(base_angle + half_fov)) * scale),
            )
            p_edge_r = (
                int((sx + d * np.cos(base_angle - half_fov)) * scale),
                int((sy + d * np.sin(base_angle - half_fov)) * scale),
            )
            p_centre = (
                int((sx + d * np.cos(base_angle)) * scale),
                int((sy + d * np.sin(base_angle)) * scale),
            )
            pygame.draw.line(self.window, ray_col, p_start, p_edge_l, 1)
            pygame.draw.line(self.window, ray_col, p_start, p_edge_r, 1)
            pygame.draw.line(self.window, ray_col, p_edge_l, p_edge_r, 1)
            pygame.draw.line(self.window, ray_col, p_start, p_centre, 2)

        rx, ry = int(x * scale), int(y * scale)
        rr = int(self.physics.robot_radius * scale)
        pygame.draw.circle(self.window, (41, 128, 185), (rx, ry), rr)

        # Render safety motion inhibit arcs
        front_bumper, rear_bumper = self.physics.get_bumpers(x, y, theta, self.obstacles, self.world_size)
        bumper_rect = pygame.Rect(rx - rr - 3, ry - rr - 3, (rr + 3) * 2, (rr + 3) * 2)
        if self.block_forward:
            arc_col = (231, 76, 60) if front_bumper else (243, 156, 18)
            pygame.draw.arc(self.window, arc_col, bumper_rect, -theta - np.pi / 2, -theta + np.pi / 2, 4)
        if self.block_backward:
            pygame.draw.arc(self.window, (231, 76, 60), bumper_rect, -theta + np.pi / 2, -theta + 3 * np.pi / 2, 4)

        # Body heading indicator
        pygame.draw.line(
            self.window, (255, 255, 255), (rx, ry),
            (int((x + 0.25 * np.cos(theta)) * scale), int((y + 0.25 * np.sin(theta)) * scale)), 3,
        )

        # Offset turret/head
        pygame.draw.circle(self.window, (241, 196, 15), (hrx, hry), 4)
        pygame.draw.line(
            self.window, (241, 196, 15), (hrx, hry),
            (int((hx + 0.16 * np.cos(theta + head_angle)) * scale), int((hy + 0.16 * np.sin(theta + head_angle)) * scale)), 3,
        )

        # HUD overlay showing multi-rate clocks and watchdog status
        sim_time = self.physics_substep * self.dt
        wdg_tag = " | WDG:TIMEOUT" if self.watchdog_triggered else ""
        hud_text = (
            f"T:{sim_time:5.1f}s (INF#{self.current_step}) | "
            f"CMD:{self.controller.command_type.name} | "
            f"BODY:{self.controller.body_motion_state}({int(self.controller.body_action_done)}) | "
            f"HEAD:{self.controller.head_control_state}({int(self.controller.head_action_done)}){wdg_tag}"
        )
        hud_surf = self.font.render(hud_text, True, (192, 57, 43) if self.watchdog_triggered else (30, 35, 45))
        self.window.blit(hud_surf, (8, 8))

        pygame.display.flip()
        pygame.event.pump()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.window is not None:
            import pygame
            pygame.quit()
            self.window = None
