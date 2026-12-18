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
        goal_marker_id: int | None = 10,
        goal_reached_radius: float = 0.25,
        relocate_goal_on_reach: bool = True,
        front_lidar_stop_dist: float = 0.20,  # 20 cm safety threshold for front LiDAR motion inhibit
        dt: float = 0.1,                      # low-level physics & safety loop step [s] (100 ms -> 10 Hz)
        telemetry_period: float = 0.5,        # telemetry transmission interval [s] (500 ms -> 2 Hz)
        inference_period: float = 1.0,        # high-level policy / command watchdog timeout [s] (1000 ms -> 1 Hz)
        aruco_miss_threshold: int = 5,        # consecutive missed camera frames when looking directly at a landmark before forgetting
        max_steps: int = 400,                 # maximum number of inference/decision cycles
        render_mode: str | None = None,
    ):
        super().__init__()
        self.world_size = world_size
        self.num_obstacles = num_obstacles
        self.num_aruco_markers = num_aruco_markers
        self.goal_marker_id = goal_marker_id
        self.goal_reached_radius = max(0.05, float(goal_reached_radius))
        self.relocate_goal_on_reach = bool(relocate_goal_on_reach)
        self.front_lidar_stop_dist = front_lidar_stop_dist
        self.aruco_miss_threshold = max(1, int(aruco_miss_threshold))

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

        # Observation dictionary delivered to the inference engine at each 1000 ms tick:
        # - grid: (2, 69, 69) egocentric SLAM occupancy map + goal Gaussian
        # - lidar: (2, 3) latest dual-LiDAR reading
        # - aruco: (max_aruco_markers, 3) currently visible unique-ID markers [detected, id_norm, rel_angle_norm]
        # - aruco_memory: (max_aruco_markers, 5) persistent 1-to-1 memory indexed by unique marker ID:
        #   [seen_ever (0/1), marker_id_norm, est_x_norm, est_y_norm, recency_norm]
        # - telemetry: (17,) latest 500 ms telemetry packet
        self.observation_space = spaces.Dict({
            "grid": spaces.Box(0.0, 1.0, shape=(2, self.sensors.grid_size, self.sensors.grid_size), dtype=np.float32),
            "lidar": spaces.Box(-1.0, 1.0, shape=(self.sensors.num_rays, 3), dtype=np.float32),
            "aruco": spaces.Box(-1.0, 1.0, shape=(self.sensors.max_aruco_markers, 3), dtype=np.float32),
            "aruco_memory": spaces.Box(0.0, 1.0, shape=(self.sensors.max_aruco_markers, 5), dtype=np.float32),
            "telemetry": spaces.Box(-1.0, 1.0, shape=(17,), dtype=np.float32),
        })
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)

        self.physics_substep: int = 0
        self.last_telemetry: np.ndarray = np.zeros(17, dtype=np.float32)
        self.last_telemetry_time: float = 0.0
        self.telemetry_updated: bool = False

        # Persistent 1-to-1 landmark memory (strictly one physical marker per unique ID):
        # marker_id -> {
        #   "id": int,
        #   "x": float,             # refined world X position [m]
        #   "y": float,             # refined world Y position [m]
        #   "var": float,           # positional uncertainty variance [m^2]
        #   "rel_angle": float,     # last observed angle relative to camera optical axis [rad]
        #   "last_seen_time": float,# simulation timestamp [s]
        #   "seen_count": int,      # number of positive 10 Hz frames
        #   "miss_count": int,      # consecutive negative observations when expected inside FOV
        #   "visible_now": bool,    # True if seen in the latest substep
        # }
        self.detected_aruco_memory: dict[int, dict] = {}
        self.cycle_aruco_detections: dict[int, float] = {}
        self.cycle_forgotten_markers: list[int] = []

        # Watchdog state: if no command is refreshed within 1000 ms, robot halts and centres head to front (0 rad)
        self.command_received_this_cycle: bool = False
        self.watchdog_triggered: bool = False

        # Window / simulation termination flag on pygame.QUIT
        self.quit_requested: bool = False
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

    def set_movement_command(self, command: ActionType | str, **kwargs) -> None:
        """Set only the body-movement command, preserving any active head command."""
        if isinstance(command, str):
            command = ActionType[command.upper()]

        if command == ActionType.HALT:
            self.controller.set_halt(centre_head=bool(kwargs.get("centre_head", False)))
        elif command == ActionType.MOVE_TO_POINT:
            self.controller.set_move_to_point(**kwargs)
        elif command == ActionType.ROTATE_TO_ANGLE:
            self.controller.set_rotate_to_angle(**kwargs)
        else:
            raise ValueError(f"Unsupported movement command: {command}")

        self.command_received_this_cycle = True
        self.watchdog_triggered = False

    def set_head_command(self, command: ActionType | str, **kwargs) -> None:
        """Set only the turret command, preserving any active body-movement command."""
        if isinstance(command, str):
            command = ActionType[command.upper()]

        if command == ActionType.HALT:
            self.controller.head_command_type = ActionType.HALT
            self.controller.centre_head_on_halt = False
            self.controller.head_control_state = 0
            self.controller.head_action_done = True
        elif command == ActionType.ROTATE_HEAD_RELATIVE:
            self.controller.set_head_relative_angle(**kwargs)
        elif command == ActionType.POINT_HEAD_AT:
            self.controller.set_point_head_at(**kwargs)
        else:
            raise ValueError(f"Unsupported head command: {command}")

        self.controller._sync_command_type()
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

    def _update_aruco_memory(
        self,
        x: float,
        y: float,
        theta: float,
        head_angle: float,
        sim_time: float,
    ) -> list[tuple[int, float]]:
        """
        Update persistent 1-to-1 ArUco landmark memory using both positive detections
        (inverse-variance Kalman weighting) and negative observations:
        if a memorised marker's estimated (x, y) lies cleanly inside the camera's
        active FOV cone (with a safety margin from FOV edges), within range, and has an
        unobstructed line of sight, yet is NOT detected, increment `miss_count`.
        Once `miss_count >= aruco_miss_threshold`, purge the marker from memory.
        """
        detections = self.sensors.detect_aruco(
            x, y, theta, head_angle, self.aruco_markers, self.obstacles
        )
        visible_ids = {m_id for m_id, _ in detections}

        cx, cy, cam_angle = self.sensors.get_camera_world_pose(x, y, theta, head_angle)
        marker_lookup = {int(row[0]): (float(row[1]), float(row[2])) for row in self.aruco_markers}

        # 1. Positive updates
        for m_id, rel_angle in detections:
            mx, my = marker_lookup[m_id]
            est_dist = float(np.hypot(mx - cx, my - cy))
            world_bearing = cam_angle + rel_angle
            est_x = cx + est_dist * float(np.cos(world_bearing))
            est_y = cy + est_dist * float(np.sin(world_bearing))

            obs_var = max(1e-4, 0.01 * (est_dist ** 2))

            if m_id in self.detected_aruco_memory:
                rec = self.detected_aruco_memory[m_id]
                prior_var = float(rec["var"])
                kalman_gain = prior_var / (prior_var + obs_var)
                rec["x"] = float(rec["x"]) + kalman_gain * (est_x - float(rec["x"]))
                rec["y"] = float(rec["y"]) + kalman_gain * (est_y - float(rec["y"]))
                rec["var"] = (1.0 - kalman_gain) * prior_var
                rec["rel_angle"] = rel_angle
                rec["last_seen_time"] = sim_time
                rec["seen_count"] += 1
                rec["miss_count"] = 0
                rec["visible_now"] = True
            else:
                self.detected_aruco_memory[m_id] = {
                    "id": m_id,
                    "x": est_x,
                    "y": est_y,
                    "var": obs_var,
                    "rel_angle": rel_angle,
                    "last_seen_time": sim_time,
                    "seen_count": 1,
                    "miss_count": 0,
                    "visible_now": True,
                }

            self.cycle_aruco_detections[m_id] = rel_angle

        # 2. Negative observation pruning for memorised markers not seen in this frame
        fov_inner_margin = float(np.deg2rad(3.0))  # avoid false misses right on the FOV boundary
        range_inner_margin = 0.10                  # 10 cm margin inside max_aruco_range
        to_forget: list[int] = []

        for m_id, entry in self.detected_aruco_memory.items():
            if m_id in visible_ids:
                entry["visible_now"] = True
                continue

            entry["visible_now"] = False
            est_x, est_y = float(entry["x"]), float(entry["y"])
            dx, dy = est_x - cx, est_y - cy
            expected_dist = float(np.hypot(dx, dy))

            # Check if the landmark's estimated position is squarely inside the camera's visibility cone
            if 0.05 <= expected_dist <= (self.sensors.max_aruco_range - range_inner_margin):
                expected_bearing = float(np.arctan2(dy, dx))
                expected_rel_angle = float((expected_bearing - cam_angle + np.pi) % (2 * np.pi) - np.pi)

                if abs(expected_rel_angle) <= max(0.0, self.sensors.camera_half_fov - fov_inner_margin):
                    # Only count as a negative observation if line of sight is NOT blocked by an obstacle
                    if not self.sensors._is_line_occluded(cx, cy, est_x, est_y, self.obstacles):
                        entry["miss_count"] += 1
                        if entry["miss_count"] >= self.aruco_miss_threshold:
                            to_forget.append(m_id)

        for m_id in to_forget:
            del self.detected_aruco_memory[m_id]
            if m_id not in self.cycle_forgotten_markers:
                self.cycle_forgotten_markers.append(m_id)

        return detections

    def get_aruco_memory_obs(self, sim_time: float) -> np.ndarray:
        """
        Encode the unique-ID ArUco landmark memory into a deterministic fixed-size float32 array
        of shape (max_aruco_markers, 5) sorted by ascending unique marker ID:
        [seen_ever (0/1), marker_id_norm, est_x_norm, est_y_norm, recency_norm]
        where recency_norm = exp(-age / 10.0) in (0, 1] (1.0 = just seen).
        """
        mem_obs = np.zeros((self.sensors.max_aruco_markers, 5), dtype=np.float32)
        sorted_entries = sorted(
            self.detected_aruco_memory.values(),
            key=lambda item: int(item["id"]),
        )

        for idx, entry in enumerate(sorted_entries[: self.sensors.max_aruco_markers]):
            age = max(0.0, sim_time - float(entry["last_seen_time"]))
            mem_obs[idx, 0] = 1.0
            mem_obs[idx, 1] = float(np.clip(entry["id"] / max(1, self.sensors.max_aruco_id), 0.0, 1.0))
            mem_obs[idx, 2] = float(np.clip(entry["x"] / self.world_size, 0.0, 1.0))
            mem_obs[idx, 3] = float(np.clip(entry["y"] / self.world_size, 0.0, 1.0))
            mem_obs[idx, 4] = float(np.exp(-age / 10.0))

        return mem_obs

    def get_memorised_aruco_dict(self) -> dict[int, dict]:
        """Return the 1-to-1 dictionary of unique memorised ArUco landmarks keyed by marker ID."""
        sim_time = round(self.physics_substep * self.dt, 6)
        result: dict[int, dict] = {}
        for m_id in sorted(self.detected_aruco_memory.keys()):
            entry = self.detected_aruco_memory[m_id]
            result[int(m_id)] = {
                "id": int(entry["id"]),
                "x": round(float(entry["x"]), 3),
                "y": round(float(entry["y"]), 3),
                "std_m": round(float(np.sqrt(entry["var"])), 4),
                "rel_angle": round(float(entry["rel_angle"]), 4),
                "last_seen_time": float(entry["last_seen_time"]),
                "age_s": round(max(0.0, sim_time - float(entry["last_seen_time"])), 2),
                "seen_count": int(entry["seen_count"]),
                "miss_count": int(entry["miss_count"]),
                "visible_now": bool(entry["visible_now"]),
            }
        return result

    def _compute_motion_blocks(
        self,
        front_bumper: bool,
        rear_bumper: bool,
        lidar_obs: np.ndarray,
    ) -> tuple[bool, bool]:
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
        """
        Generate or validate ArUco markers in the arena: array of shape (N, 3) with [marker_id, mx, my].
        Enforces strictly unique marker IDs across the entire map (at most one marker per ID).
        """
        if options is not None and "aruco_markers" in options:
            raw_markers = np.asarray(options["aruco_markers"], dtype=np.float32).reshape(-1, 3)
            ids = [int(row[0]) for row in raw_markers]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate ArUco marker IDs are not allowed in the map: {ids}")
            return raw_markers

        if self.num_aruco_markers <= 0:
            return np.zeros((0, 3), dtype=np.float32)

        if self.num_aruco_markers > self.sensors.max_aruco_id:
            raise ValueError(
                f"num_aruco_markers ({self.num_aruco_markers}) cannot exceed max_aruco_id "
                f"({self.sensors.max_aruco_id}) when each marker ID is unique."
            )

        marker_list: list[list[float]] = []
        used_ids: set[int] = set()

        if self.goal_marker_id is not None:
            g_id = int(self.goal_marker_id)
            if not (1 <= g_id <= self.sensors.max_aruco_id):
                raise ValueError(f"goal_marker_id ({g_id}) must be in [1, {self.sensors.max_aruco_id}].")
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

    def _relocate_goal_marker(self) -> np.ndarray:
        """Move the configured goal marker to a valid, free position away from the robot."""
        if self.goal_marker_id is None:
            raise RuntimeError("A goal marker ID is required for marker relocation.")

        goal_id = int(self.goal_marker_id)
        goal_row = next(
            (idx for idx, row in enumerate(self.aruco_markers) if int(row[0]) == goal_id),
            None,
        )
        if goal_row is None:
            raise RuntimeError(f"Goal marker #{goal_id} is not present in aruco_markers.")

        while True:
            candidate = self.np_random.uniform(
                0.8,
                self.world_size - 0.8,
                size=2,
            ).astype(np.float32)
            if self.physics.check_collision(
                float(candidate[0]),
                float(candidate[1]),
                self.obstacles,
                self.world_size,
            ):
                continue
            if np.hypot(candidate[0] - self.state[0], candidate[1] - self.state[1]) < 1.2:
                continue
            if any(
                int(row[0]) != goal_id
                and np.hypot(candidate[0] - row[1], candidate[1] - row[2]) < 1.2
                for row in self.aruco_markers
            ):
                continue
            break

        self.aruco_markers[goal_row, 1:] = candidate
        self.goal = candidate.copy()
        self.detected_aruco_memory.pop(goal_id, None)
        self.prev_dist = float(np.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1]))
        return candidate.copy()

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
        self.quit_requested = False
        self.mapper.reset()
        self.controller.reset()
        self.detected_aruco_memory.clear()
        self.cycle_aruco_detections.clear()
        self.cycle_forgotten_markers.clear()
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
        if self.goal_marker_id is not None:
            goal_id = int(self.goal_marker_id)
            goal_rows = self.aruco_markers[
                np.asarray([int(row[0]) == goal_id for row in self.aruco_markers], dtype=bool)
            ]
            if len(goal_rows) > 0:
                self.goal = goal_rows[0, 1:].astype(np.float32).copy()
            else:
                raise ValueError(f"Goal marker #{goal_id} is not present in aruco_markers.")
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
        self._update_aruco_memory(x, y, theta, head_angle, sim_time=0.0)

        # Transmit initial telemetry packet at t = 0.0 s
        self.last_telemetry = self._sample_fresh_telemetry()
        self.last_telemetry_time = 0.0
        self.telemetry_updated = True

        return self._get_obs(lidar_obs=init_lidar), {}

    def _get_obs(self, lidar_obs: np.ndarray | None = None):
        x, y, theta, _, _, head_angle = self.state
        sim_time = round(self.physics_substep * self.dt, 6)
        if lidar_obs is None:
            lidar_obs = self.sensors.compute_lidar(x, y, theta, head_angle, self.obstacles, self.world_size)

        return {
            "grid": self._compute_discovered_grid(x, y, theta),
            "lidar": lidar_obs,
            "aruco": self.sensors.compute_aruco_obs(x, y, theta, head_angle, self.aruco_markers, self.obstacles),
            "aruco_memory": self.get_aruco_memory_obs(sim_time),
            "telemetry": self.last_telemetry.copy(),
        }

    def _step_physics_once(self, raw_action: np.ndarray) -> tuple[bool, bool, bool, np.ndarray]:
        """Execute a single 100 ms low-level physics, safety block, telemetry (500 ms), ArUco memory, and SLAM substep."""
        self.physics_substep += 1
        sim_time = round(self.physics_substep * self.dt, 6)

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
        self._update_aruco_memory(x, y, theta, head_angle, sim_time=sim_time)

        # Transmit a new telemetry packet every 500 ms (every 5 physics substeps)
        if (self.physics_substep % self.telemetry_interval_substeps) == 0:
            self.last_telemetry = self._sample_fresh_telemetry()
            self.last_telemetry_time = sim_time
            self.telemetry_updated = True
        else:
            self.telemetry_updated = False

        if self.render_mode == "human" and not self.quit_requested:
            self.render()

        return collision, front_bumper, rear_bumper, lidar_obs

    def step(self, action: np.ndarray | None = None, use_controller: bool = False):
        """
        Advance one 1000 ms inference cycle (10 physics substeps of 100 ms each).
        Watchdog behaviour:
        - If neither a raw `action` nor a `set_command()` call was received for this 1000 ms cycle,
          the robot automatically triggers `HALT` and centres the turret to 0.0 rad (front).
        - If the user closes the Pygame window, `quit_requested` is set and the episode terminates cleanly.
        """
        self.current_step += 1
        self.cycle_aruco_detections.clear()
        self.cycle_forgotten_markers.clear()

        has_new_raw_action = (not use_controller) and (action is not None)
        has_new_command = self.command_received_this_cycle
        self.command_received_this_cycle = False

        if not has_new_raw_action and not has_new_command:
            self.controller.set_halt(centre_head=True)
            self.watchdog_triggered = True
            active_use_controller = True
        else:
            self.watchdog_triggered = False
            active_use_controller = bool(use_controller or action is None)

        if not active_use_controller and action is not None:
            raw_action = np.asarray(action, dtype=np.float32)
            if raw_action.shape != (3,) or not np.all(np.isfinite(raw_action)):
                raise ValueError(
                    f"Continuous action must be a finite float32 array with shape (3,), got {raw_action.shape}"
                )
            raw_action = np.clip(raw_action, -1.0, 1.0)
            u_left, u_right, head_w = (
                float(raw_action[0]),
                float(raw_action[1]),
                float(raw_action[2]),
            )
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
        goals_reached = 0
        relocated_marker_position: tuple[float, float] | None = None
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

            if self.quit_requested:
                break

            dist_now = float(np.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1]))
            if dist_now < (self.physics.robot_radius + self.goal_reached_radius):
                goal_reached = True
                goals_reached += 1
                if self.relocate_goal_on_reach:
                    candidate = self._relocate_goal_marker()
                    relocated_marker_position = (float(candidate[0]), float(candidate[1]))

        x, y, theta, _, _, head_angle = self.state
        dist = float(np.hypot(self.goal[0] - x, self.goal[1] - y))

        reward = (self.prev_dist - dist) * 2.0 - 0.05
        self.prev_dist = dist

        if any_collision or any_front_bumper or any_rear_bumper:
            reward -= 2.0
        if goal_reached:
            reward += 25.0
            reward += float(goals_reached - 1) * 25.0

        terminated = bool(self.quit_requested)
        truncated = bool(self.current_step >= self.max_steps)
        sim_time = round(self.physics_substep * self.dt, 6)

        info = {
            "sim_time": sim_time,
            "inference_step": self.current_step,
            "physics_substep": self.physics_substep,
            "quit_requested": self.quit_requested,
            "watchdog_triggered": self.watchdog_triggered,
            "telemetry_updated": self.telemetry_updated,
            "telemetry_age_ms": round((sim_time - self.last_telemetry_time) * 1000.0, 1),
            "is_success": goal_reached,
            "goal_reached": goal_reached,
            "goals_reached": goals_reached,
            "goal_reached_radius": self.goal_reached_radius,
            "relocated_marker_position": relocated_marker_position,
            "front_bumper": any_front_bumper,
            "rear_bumper": any_rear_bumper,
            "block_forward": self.block_forward,
            "block_backward": self.block_backward,
            "command_type": self.controller.command_type.name,
            "body_motion_state": self.controller.body_motion_state,
            "body_action_done": self.controller.body_action_done,
            "head_control_state": self.controller.head_control_state,
            "head_action_done": self.controller.head_action_done,
            "aruco_detections_cycle": list(self.cycle_aruco_detections.items()),
            "aruco_forgotten_cycle": list(self.cycle_forgotten_markers),
            "aruco_memory": self.get_memorised_aruco_dict(),
            "occupancy_map": self.mapper.get_probability_map(),
        }
        return self._get_obs(lidar_obs=lidar_obs), reward, terminated, truncated, info

    def render(self):
        import pygame
        px_size = 600
        panel_w = 240
        scale = px_size / self.world_size

        if self.window is None:
            pygame.init()
            pygame.font.init()
            self.window = pygame.display.set_mode((px_size + panel_w, px_size))
            pygame.display.set_caption("Wheelly Simulator (10Hz Physics | 2Hz Telemetry | 1Hz Inference + NegObs)")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("monospace", 12, bold=True)

        # Handle window close (X button) cleanly
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.quit_requested = True
                self.close()
                return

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

        # Render unique ArUco markers: purple = visible now, blue = memorised, grey = undiscovered/forgotten
        detected_ids = {
            m_id for m_id, _ in self.sensors.detect_aruco(x, y, theta, head_angle, self.aruco_markers, self.obstacles)
        }
        memorised_ids = set(self.detected_aruco_memory.keys())
        for m_id, mx, my in self.aruco_markers:
            m_id_int = int(m_id)
            m_pos = (int(mx * scale), int(my * scale))
            is_seen = m_id_int in detected_ids
            is_mem = m_id_int in memorised_ids
            if is_seen:
                m_col = (142, 68, 173)
            elif is_mem:
                m_col = (41, 128, 185)
            else:
                m_col = (127, 140, 141)

            pygame.draw.rect(self.window, m_col, pygame.Rect(m_pos[0] - 6, m_pos[1] - 6, 12, 12))
            if is_seen:
                pygame.draw.line(self.window, (155, 89, 182), cam_px, m_pos, 2)
            tag = f"#{m_id_int}" + ("*" if is_mem and not is_seen else "")
            label = self.font.render(tag, True, m_col)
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

        # HUD overlay showing multi-rate clocks, watchdog status, and memorised ArUco count
        sim_time = self.physics_substep * self.dt
        wdg_tag = " | WDG:TIMEOUT" if self.watchdog_triggered else ""
        hud_text = (
            f"T:{sim_time:5.1f}s (INF#{self.current_step}) | "
            f"CMD:{self.controller.command_type.name} | "
            f"ARUCO_MEM:{len(self.detected_aruco_memory)}/{len(self.aruco_markers)}{wdg_tag}"
        )
        hud_surf = self.font.render(hud_text, True, (192, 57, 43) if self.watchdog_triggered else (30, 35, 45))
        self.window.blit(hud_surf, (8, 8))

        # Right side panel: Egocentric occupancy patch view
        pygame.draw.rect(self.window, (35, 39, 46), pygame.Rect(px_size, 0, panel_w, px_size))

        ego_patch = self.mapper.get_egocentric_patch(x, y, theta)
        ego_size = 200
        ego_x = px_size + (panel_w - ego_size) // 2
        ego_y = 40

        rgb = np.empty((ego_patch.shape[0], ego_patch.shape[1], 3), dtype=np.uint8)
        unknown = np.abs(ego_patch - 0.5) < 0.05
        occ = (~unknown) & (ego_patch >= 0.5)
        free = (~unknown) & (ego_patch < 0.5)

        rgb[unknown] = (225, 227, 232)
        shade_occ = np.clip(225 - (ego_patch[occ] - 0.5) * 2.0 * 140, 0, 255).astype(np.uint8)
        rgb[occ] = np.stack([shade_occ, shade_occ, np.minimum(255, shade_occ + 10)], axis=-1)
        shade_free = np.clip(225 + (0.5 - ego_patch[free]) * 2.0 * 30, 0, 255).astype(np.uint8)
        rgb[free] = np.stack([shade_free, shade_free, np.minimum(255, shade_free + 5)], axis=-1)

        ego_surf = pygame.surfarray.make_surface(rgb)
        ego_surf = pygame.transform.rotate(ego_surf, 90)
        ego_surf = pygame.transform.scale(ego_surf, (ego_size, ego_size))

        cx_ego, cy_ego = ego_size // 2, ego_size // 2
        ego_scale = ego_size / (ego_patch.shape[0] * self.mapper.resolution)
        rr_ego = max(3, int(self.physics.robot_radius * ego_scale))
        pygame.draw.circle(ego_surf, (41, 128, 185), (cx_ego, cy_ego), rr_ego)
        pygame.draw.line(ego_surf, (255, 255, 255), (cx_ego, cy_ego), (cx_ego, cy_ego - rr_ego - 4), 2)
        pygame.draw.rect(ego_surf, (100, 110, 125), ego_surf.get_rect(), 2)

        ego_title = self.font.render("EGOCENTRIC PATCH (UP = FWD)", True, (230, 235, 240))
        self.window.blit(ego_title, (ego_x, 18))
        self.window.blit(ego_surf, (ego_x, ego_y))

        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def _render_egocentric_patch(self, patch: np.ndarray, display_size: int = 200) -> "pygame.Surface":
        """
        Converte la patch egocentrica [H, W] (0=libero, 0.5=sconosciuto, 1=occupato)
        in una Surface Pygame ridimensionata.
        """
        import pygame

        # Mappa in scala di grigi invertita:
        # 0.0 (libero) -> 255 (bianco)
        # 0.5 (sconosciuto) -> 127 (grigio)
        # 1.0 (occupato) -> 0 (nero)
        gray = ((1.0 - np.clip(patch, 0.0, 1.0)) * 255).astype(np.uint8)

        # Pygame usa convenzione (larghezza=X, altezza=Y, 3 canali RGB)
        rgb = np.stack([gray, gray, gray], axis=-1)
        surf = pygame.surfarray.make_surface(rgb)

        # Ridimensiona senza sfocatura (pixel netti)
        surf = pygame.transform.scale(surf, (display_size, display_size))

        # Disegna il robot al centro e una freccia verso "avanti" (+X locale)
        center = display_size // 2
        pygame.draw.circle(surf, (41, 128, 185), (center, center), 6)
        pygame.draw.line(surf, (231, 76, 60), (center, center), (center + 14, center), 2)
        pygame.draw.rect(surf, (50, 50, 50), surf.get_rect(), 2)  # bordo riquadro

        return surf
        
    def close(self):
        if self.window is not None:
            import pygame
            pygame.quit()
            self.window = None
