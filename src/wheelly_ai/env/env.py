# Copyright (c) 2026 Marco Marini, marco.marini@mmarini.org
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import time

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .physics import RobotPhysics
from .sensors import SensorSuite
from .mapper import OccupancyMapper
from .controller import (
    HeadActionType,
    MovementActionType,
    RobotActionController,
)
from .behavior import Behavior, HeadBehaviorType, MovementBehaviourType
from .path_planner import RRTPathPlanner

_MOVEMENT_TELEMETRY_ACTIONS = tuple(
    action
    for action in MovementBehaviourType
    if action != MovementBehaviourType.CONTINUE
)
_HEAD_TELEMETRY_ACTIONS = tuple(
    action
    for action in HeadBehaviorType
    if action != HeadBehaviorType.CONTINUE
)


class WheellyEnv(gym.Env):
    """Multi-rate Gymnasium simulation environment for the Wheelly mobile robot.

    Models a 2D indoor navigation and SLAM task with asynchronous, multi-rate
    subsystems:
    - Low-level physics, collision, and LiDAR safety inhibit loop with maximum
      integration step `dt`.
    - Telemetry packet broadcast according to `telemetry_period` on the robot clock.
    - High-level policy inference and command watchdog according to
      `inference_period` on the robot clock.

    Supports both episodic tasks (terminating upon reaching the target landmark)
    and continuous non-episodic tasks (relocating the goal in-place upon arrival).

    Attributes:
        metadata (dict): Gymnasium rendering configuration (`render_modes`, `render_fps`).
        world_size (float): Side length of the square 2D arena in metres.
        num_obstacles (int): Number of random rectangular obstacles spawned in the arena.
        num_aruco_markers (int): Total number of unique physical ArUco landmarks.
        aruco_obstacle_size (float): Side length of each additional square marker support.
        goal_marker_id (int | None): Specific ArUco ID designated as the navigation goal.
        goal_reached_radius (float): Capture radius around the goal centre in metres.
        relocate_goal_on_reach (bool): If True, relocates the goal in-place upon arrival
            to enable continuous, non-episodic operation.
        front_lidar_stop_dist (float): Minimum front LiDAR clearance in metres before
            triggering forward motion inhibit.
        aruco_miss_threshold (int): Consecutive missed frames when a landmark is expected
            within the camera field of view before pruning it from memory.
        dt (float): Low-level physics integration step size in seconds (default 0.1 s).
        telemetry_period (float): Telemetry transmission interval in seconds (default 0.5 s).
        inference_period (float): High-level policy step and watchdog timeout in seconds
            (default 1.0 s).
        scan_lidar_samples (int): Minimum LiDAR samples per scan angle and after other
            high-level head behaviors reach their target.
        max_steps (int): Maximum number of inference cycles before episode truncation.
        render_mode (str | None): Active rendering mode (`'human'` or `None`).
        physics (RobotPhysics): Rigid-body kinematics, dynamics, and bumper contact model.
        sensors (SensorSuite): Simulated dual-LiDAR, mechanical bumpers, and ArUco camera.
        mapper (OccupancyMapper): Egocentric 2D occupancy grid SLAM mapper.
        path_planner (RRTPathPlanner): RRT/A* planner used by navigation behaviors.
        controller (RobotActionController): Closed-loop motion and turret controller.
        behavior (Behavior): High-level movement and perception behavior coordinator.
        navigation_marker_id (int | None): Optional marker ID filter for marker navigation.
        navigation_goal_tolerance (float): Maximum distance from a navigation target
            for RRT goal candidates.
        minimum_unknown_cell_distance (float): Minimum robot distance for unknown
            cells to be eligible exploration targets.
        motion_block_memory_duration (float): Simulation seconds to retain block/contact
            cells on the robot perimeter in the occupancy map.
        head_behavior (HeadBehaviorType | None): Active semantic head action.
        head_behavior_done (bool): Completion status of the active semantic head action.
        movement_behavior (MovementBehaviourType | None): Active semantic movement behavior.
        movement_behavior_done (bool): Completion status of the active movement behavior.
        observation_space (spaces.Dict): Multi-modal observation space comprising `grid`,
            `lidar`, `aruco`, `aruco_memory`, and `telemetry`.
        action_space (spaces.Box): Continuous 3D action space
            `[left_speed_norm, right_speed_norm, head_w]` normalised to
            `[-1.0, 1.0]`.
        physics_substep (int): Cumulative count of physics integration substeps.
        robot_time (float): Monotonic simulated robot time in seconds.
        last_telemetry (np.ndarray): Latest telemetry vector.
        last_telemetry_time (float): Simulation timestamp [s] of the last telemetry update.
        last_command_time (float | None): Robot-clock timestamp of the last command.
        telemetry_updated (bool): Flag indicating whether telemetry refreshed during the
            current inference cycle.
        detected_aruco_memory (dict[int, dict]): Persistent 1-to-1 spatial memory mapping
            each unique marker ID to its filtered world coordinates, positional variance,
            visibility counters, and timestamps.
        cycle_aruco_detections (dict[int, float]): Markers observed during the current
            inference interval mapped to their latest relative bearing [rad].
        cycle_forgotten_markers (list[int]): Marker IDs pruned from `detected_aruco_memory`
            during the current inference cycle.
        watchdog_triggered (bool): True if the 1 Hz watchdog halted the robot and centred
            the turret due to command timeout.
        quit_requested (bool): Set to True when the user closes the Pygame window.
        window (pygame.Surface | None): Active Pygame display surface, if initialised.
        clock (pygame.time.Clock | None): Pygame frame-rate clock, if initialised.
    """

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
        dt: float = 0.1,                      # maximum physics integration step [s]
        telemetry_period: float = 0.5,        # telemetry transmission interval [s]
        inference_period: float = 1.0,        # policy interval and command timeout [s]
        aruco_miss_threshold: int = 5,        # consecutive missed camera frames when looking directly at a landmark before forgetting
        max_steps: int = 400,                 # maximum number of inference/decision cycles
        render_mode: str | None = None,
        scan_lidar_samples: int = 1,
        head_behavior_min_duration: float = 1.0,
        micro_rotation_angle: float = float(np.deg2rad(10.0)),
        movement_behavior_min_duration: float = 1.0,
        scan_rotation_angle: float = float(np.deg2rad(120.0)),
        micro_move_distance: float = 0.3,
        obstacle_clearance_distance: float = 0.3,
        minimum_marker_distance: float = 0.3,
        navigation_marker_id: int | None = None,
        navigation_goal_tolerance: float = 0.3,
        minimum_unknown_cell_distance: float = 0.8,
        path_minimum_obstacle_distance: float = 0.3,
        path_minimum_goal_count: int = 3,
        path_maximum_iterations: int = 2000,
        path_growth_distance: float = 0.5,
        path_planner_seed: int | None = 42,
        motion_block_memory_duration: float = 300.0,
        aruco_obstacle_size: float = 0.3,
    ):
        """Initialises the multi-rate Wheelly simulation environment and subsystems.

        Args:
            world_size: Side length of the square 2D arena in metres.
            num_obstacles: Number of random obstacles spawned inside the arena; marker
                supports are added separately.
            num_aruco_markers: Total number of unique ArUco markers placed in the world.
            aruco_obstacle_size: Side length in metres of each marker's square support
                obstacle (default 0.3 m).
            goal_marker_id: Unique ID of the marker acting as the target goal, or `None`
                for coordinate-only goals.
            goal_reached_radius: Radial tolerance around the target centre in metres
                (clamped to a minimum of 0.05 m).
            relocate_goal_on_reach: If True, relocates the target goal upon capture rather
                than terminating the episode (continuous RL mode).
            front_lidar_stop_dist: Front LiDAR safety threshold in metres below which
                forward velocity commands are inhibited.
            dt: Maximum physics and safety loop integration step in seconds.
            telemetry_period: Interval between telemetry packet updates in robot-clock seconds.
            inference_period: Decision interval and watchdog timeout in robot-clock seconds.
            aruco_miss_threshold: Number of consecutive negative frames inside the camera
                FOV required to forget a previously memorised marker.
            max_steps: Maximum inference cycles before truncating the episode.
            render_mode: Optional Gymnasium render mode (`'human'` or `None`).
            scan_lidar_samples: Minimum LiDAR samples to collect at each scan angle and
                after other high-level head behaviors reach their target.
            head_behavior_min_duration: Minimum duration in robot-clock seconds for each
                accepted high-level head behavior, during which new requests are ignored.
            micro_rotation_angle: Relative angle in radians used by the left and right
                micro-rotation commands (default 10 degrees).
            movement_behavior_min_duration: Minimum duration in robot-clock seconds for
                each accepted high-level movement behavior, matching the head behavior
                commitment logic.
            scan_rotation_angle: Relative chassis angle in radians used by scan rotation
                behaviors (default 120 degrees).
            micro_move_distance: Forward or backward movement distance in metres
                (default 0.3 m).
            obstacle_clearance_distance: Distance in metres to move away from a
                blocked side during obstacle disengagement (default 0.3 m).
            minimum_marker_distance: Minimum distance in metres for known-marker
                rotations and head targets (markers or obstacles) to be considered
                (default 0.3 m).
            navigation_marker_id: Restricts marker navigation to this known marker ID;
                `None` considers markers with any ID.
            navigation_goal_tolerance: Maximum distance in metres from a navigation target
                for valid RRT goal candidates (default 0.3 m).
            minimum_unknown_cell_distance: Unknown cells closer than this distance in
                metres are excluded from exploration targets (default 0.8 m).
            motion_block_memory_duration: Simulation seconds to retain block/contact
                cells on the robot perimeter in the occupancy map (default 300 s).
            path_minimum_obstacle_distance: Minimum clearance in metres from the
                robot's perimeter to obstacles during navigation.
            path_minimum_goal_count: Number of distinct safe goal cells RRT must find.
            path_maximum_iterations: Maximum RRT iterations per navigation request.
            path_growth_distance: Maximum RRT node growth and graph-edge length in metres.
            path_planner_seed: Random seed for reproducible RRT searches.
        """
        super().__init__()
        self.world_size = world_size
        self.num_obstacles = num_obstacles
        self.num_aruco_markers = num_aruco_markers
        if (
            not np.isfinite(aruco_obstacle_size)
            or not 0.0 < aruco_obstacle_size < world_size
        ):
            raise ValueError(
                "aruco_obstacle_size must be finite, positive, and smaller than world_size"
            )
        self.aruco_obstacle_size = float(aruco_obstacle_size)
        self.goal_marker_id = goal_marker_id
        self.goal_reached_radius = max(0.05, float(goal_reached_radius))
        self.relocate_goal_on_reach = bool(relocate_goal_on_reach)
        self.front_lidar_stop_dist = front_lidar_stop_dist
        self.aruco_miss_threshold = max(1, int(aruco_miss_threshold))
        for name, value in (
            ("dt", dt),
            ("telemetry_period", telemetry_period),
            ("inference_period", inference_period),
            ("head_behavior_min_duration", head_behavior_min_duration),
            ("micro_rotation_angle", micro_rotation_angle),
            ("movement_behavior_min_duration", movement_behavior_min_duration),
            ("scan_rotation_angle", scan_rotation_angle),
            ("micro_move_distance", micro_move_distance),
            ("obstacle_clearance_distance", obstacle_clearance_distance),
            ("minimum_marker_distance", minimum_marker_distance),
            ("minimum_unknown_cell_distance", minimum_unknown_cell_distance),
            ("motion_block_memory_duration", motion_block_memory_duration),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a finite positive value")
        if (
            isinstance(scan_lidar_samples, bool)
            or not isinstance(scan_lidar_samples, (int, np.integer))
            or scan_lidar_samples < 1
        ):
            raise ValueError("scan_lidar_samples must be a positive integer")
        if navigation_marker_id is not None and (
            isinstance(navigation_marker_id, bool)
            or not isinstance(navigation_marker_id, (int, np.integer))
            or navigation_marker_id < 0
        ):
            raise ValueError("navigation_marker_id must be a non-negative integer or None")
        if not np.isfinite(navigation_goal_tolerance) or navigation_goal_tolerance < 0.0:
            raise ValueError("navigation_goal_tolerance must be a finite non-negative value")

        # Multi-rate timing configuration:
        # All subsystem deadlines are measured against the simulated robot clock.
        self.dt = dt
        self.telemetry_period = telemetry_period
        self.inference_period = inference_period

        self.max_steps = max_steps
        self.render_mode = render_mode
        self.scan_lidar_samples = int(scan_lidar_samples)
        self.head_behavior_min_duration = float(head_behavior_min_duration)
        self.micro_rotation_angle = float(micro_rotation_angle)
        self.movement_behavior_min_duration = float(movement_behavior_min_duration)
        self.scan_rotation_angle = float(scan_rotation_angle)
        self.micro_move_distance = float(micro_move_distance)
        self.obstacle_clearance_distance = float(obstacle_clearance_distance)
        self.minimum_marker_distance = float(minimum_marker_distance)
        self.navigation_marker_id = (
            None if navigation_marker_id is None else int(navigation_marker_id)
        )
        self.navigation_goal_tolerance = float(navigation_goal_tolerance)
        self.minimum_unknown_cell_distance = float(minimum_unknown_cell_distance)
        self.motion_block_memory_duration = float(motion_block_memory_duration)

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
            motion_block_memory_duration=self.motion_block_memory_duration,
        )
        self.path_planner = RRTPathPlanner(
            self.mapper,
            minimum_obstacle_distance=path_minimum_obstacle_distance,
            minimum_goal_count=path_minimum_goal_count,
            maximum_iterations=path_maximum_iterations,
            growth_distance=path_growth_distance,
            seed=path_planner_seed,
        )
        self.controller = RobotActionController(self.physics)
        self.behavior = Behavior(self)
        self.aruco_obstacle_indices: dict[int, int] = {}
        self.aruco_obstacle_normals: dict[int, np.ndarray] = {}

        # Observation dictionary delivered to the inference engine at each inference deadline:
        # - grid: (1, 69, 69) egocentric SLAM occupancy map
        # - lidar: (2, 3) latest dual-LiDAR reading
        # - aruco: (max_aruco_markers, 3) currently visible unique-ID markers [detected, id_norm, rel_angle_norm]
        # - aruco_memory: (max_aruco_markers, 6) persistent 1-to-1 memory indexed by unique marker ID:
        #   [seen_ever, marker_id_norm, sin_rel_angle, cos_rel_angle, distance_norm, recency_norm]
        # - telemetry: low-level signals, macro-action one-hots, and macro status flags
        aruco_memory_low = np.tile(
            np.array([0.0, 0.0, -1.0, -1.0, 0.0, 0.0], dtype=np.float32),
            (self.sensors.max_aruco_markers, 1),
        )
        controller_telemetry_size = (
            len(MovementActionType)
            + len(HeadActionType)
            + 4
            + 4
            + 2
            + 2
            + 3
            + 2
            + 3
        )
        self.telemetry_size = (
            8
            + controller_telemetry_size
            + len(_MOVEMENT_TELEMETRY_ACTIONS)
            + len(_HEAD_TELEMETRY_ACTIONS)
            + 4
        )
        self.observation_space = spaces.Dict({
            "grid": spaces.Box(
                0.0,
                1.0,
                shape=(1, self.sensors.grid_size, self.sensors.grid_size),
                dtype=np.float32,
            ),
            "lidar": spaces.Box(-1.0, 1.0, shape=(self.sensors.num_rays, 3), dtype=np.float32),
            "aruco": spaces.Box(-1.0, 1.0, shape=(self.sensors.max_aruco_markers, 3), dtype=np.float32),
            "aruco_memory": spaces.Box(
                low=aruco_memory_low,
                high=np.ones_like(aruco_memory_low),
                dtype=np.float32,
            ),
            "telemetry": spaces.Box(-1.0, 1.0, shape=(self.telemetry_size,), dtype=np.float32),
        })
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)

        self.        physics_substep: int = 0
        self.robot_time: float = 0.0
        self.last_telemetry: np.ndarray = np.zeros(self.telemetry_size, dtype=np.float32)
        self.last_telemetry_time: float = 0.0
        self.next_telemetry_time: float = telemetry_period
        self.telemetry_updated: bool = False

        # Persistent 1-to-1 landmark memory (strictly one physical marker per unique ID):
        # marker_id -> {
        #   "id": int,
        #   "x": float,             # refined world X position [m]
        #   "y": float,             # refined world Y position [m]
        #   "var": float,           # positional uncertainty variance [m^2]
        #   "rel_angle": float,     # last observed angle relative to camera optical axis [rad]
        #   "last_seen_time": float,# simulation timestamp [s]
        #   "seen_count": int,      # number of positive physics frames
        #   "miss_count": int,      # consecutive negative observations when expected inside FOV
        #   "visible_now": bool,    # True if seen in the latest substep
        # }
        self.detected_aruco_memory: dict[int, dict] = {}
        self.cycle_aruco_detections: dict[int, float] = {}
        self.cycle_forgotten_markers: list[int] = []

        # Watchdog state: commands expire according to robot-clock elapsed time.
        self.last_command_time: float | None = None
        self.watchdog_triggered: bool = False

        # Window / simulation termination flag on pygame.QUIT
        self.quit_requested: bool = False
        self.window = None
        self.clock = None
        self.real_start_time = time.perf_counter()

    @property
    def movement_behavior(self) -> MovementBehaviourType | None:
        return self.behavior.movement_behavior

    @property
    def movement_behavior_done(self) -> bool:
        return self.behavior.movement_behavior_done

    @property
    def head_behavior(self) -> HeadBehaviorType | None:
        return self.behavior.head_behavior

    @property
    def head_behavior_done(self) -> bool:
        return self.behavior.head_behavior_done

    def set_movement_command(self, command: MovementActionType | str, **kwargs) -> None:
        """Sets only the chassis movement command, preserving any active turret command.

        Refreshes the watchdog timestamp on the robot clock.

        Args:
            command: Chassis motion identifier (`HALT`, `MOVE_TO_POINT`,
                or `ROTATE_TO_ANGLE`) as a `MovementActionType` enum or string.
            **kwargs: Movement-specific parameters forwarded to `RobotActionController`.

        Raises:
            KeyError: If `command` is an unrecognised string identifier.
            ValueError: If `command` is a turret-only or unsupported action type.
        """
        if isinstance(command, str):
            try:
                command = MovementActionType[command.upper()]
            except KeyError as error:
                raise ValueError(f"Unsupported movement command: {command}") from error
        if not isinstance(command, MovementActionType):
            raise ValueError(f"Unsupported movement command: {command}")

        self.behavior.clear_movement_behavior()
        if command == MovementActionType.HALT:
            self.controller.set_halt()
        elif command == MovementActionType.MOVE_TO_POINT:
            self.controller.set_move_to_point(**kwargs)
        elif command == MovementActionType.ROTATE_TO_ANGLE:
            self.controller.set_rotate_to_angle(**kwargs)
        else:
            raise ValueError(f"Unsupported movement command: {command}")

        self.last_command_time = self.robot_time
        self.watchdog_triggered = False

    def set_movement_behavior(self, behavior: MovementBehaviourType | str) -> None:
        """Starts a high-level chassis behavior through the behavior coordinator."""
        self.behavior.set_movement_behavior(behavior)

    def set_head_command(self, command: HeadActionType | str, **kwargs) -> None:
        """Sets only the sensor turret command, preserving any active chassis movement command.

        Synchronises the composite controller command type and refreshes the watchdog
        timestamp on the robot clock.

        Args:
            command: Low-level turret command (`ROTATE_HEAD_RELATIVE` or
                `POINT_HEAD_AT`) as a `HeadActionType` enum or string. Replaces
                any active high-level head behavior.
            **kwargs: Turret-specific parameters forwarded to `RobotActionController`.

        Raises:
            KeyError: If `command` is an unrecognised string identifier.
            ValueError: If `command` is a chassis-only or unsupported action type.
        """
        if isinstance(command, str):
            if command.upper() == "HALT":
                raise ValueError("HALT is not a head action; use ROTATE_HEAD_RELATIVE with rel_angle=0")
            try:
                command = HeadActionType[command.upper()]
            except KeyError as error:
                raise ValueError(f"Unsupported head command: {command}") from error
        if not isinstance(command, HeadActionType):
            raise ValueError(f"Unsupported head command: {command}")

        if command == HeadActionType.ROTATE_HEAD_RELATIVE:
            self.controller.set_head_relative_angle(**kwargs)
        elif command == HeadActionType.POINT_HEAD_AT:
            self.controller.set_point_head_at(**kwargs)
        else:
            raise ValueError(f"Unsupported head command: {command}")

        self.controller._sync_command_type()
        self.behavior.clear_head_behavior()
        self.last_command_time = self.robot_time
        self.watchdog_triggered = False

    def set_head_action(self, action: HeadBehaviorType | str) -> None:
        """Starts a high-level head behavior through the behavior coordinator."""
        self.behavior.set_head_action(action)

    def _check_command_watchdog(self) -> bool:
        """Halts the robot when the last command expires on the robot clock."""
        expired = (
            self.last_command_time is None
            or self.robot_time - self.last_command_time + 1e-12 >= self.inference_period
        )
        if expired:
            if not self.watchdog_triggered:
                self.behavior.reset()
                self.controller.set_halt(centre_head=True)
            self.watchdog_triggered = True
        else:
            self.watchdog_triggered = False
        return expired

    def step_command(self, *, until_behavior_event: bool = False):
        """Advances the environment through an inference interval.

        If a command or behavior was dispatched before calling this method, the
        controller executes it during the interval. When `until_behavior_event` is True,
        the interval ends early when a movement or head behavior completes, is cancelled,
        or its commitment expires. Otherwise the normal `inference_period` is used.

        Returns:
            tuple[dict, float, bool, bool, dict]: Standard Gymnasium step tuple
            `(observation, reward, terminated, truncated, info)`.
        """
        return self.step(
            action=None,
            use_controller=True,
            stop_on_behavior_event=until_behavior_event,
        )

    def _update_aruco_memory(
        self,
        x: float,
        y: float,
        theta: float,
        head_angle: float,
        sim_time: float,
    ) -> list[tuple[int, float]]:
        """Updates persistent 1-to-1 ArUco landmark memory using positive and negative observations.

        For positive detections, fuses new bearing and range measurements into the
        memorised landmark coordinates using inverse-variance Kalman weighting.
        For negative observations, checks whether any unseen memorised marker lies
        squarely within the active camera field of view (with angular and range
        inner margins) and has an unobstructed line of sight; if so, increments
        `miss_count` and prunes the landmark once `aruco_miss_threshold` is reached.

        Args:
            x: Robot centre X-coordinate in metres.
            y: Robot centre Y-coordinate in metres.
            theta: Robot chassis heading angle in radians.
            head_angle: Turret pan angle relative to the chassis in radians.
            sim_time: Current simulation timestamp in seconds.

        Returns:
            List of `(marker_id, rel_angle)` tuples detected in the current frame.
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
        """Encodes persistent ArUco landmark memory into a fixed-size observation tensor.

        Produces a deterministic `np.float32` array of shape `(max_aruco_markers, 6)`
        sorted by ascending unique marker ID. Unused slots remain zero-padded.
        Each populated row encodes:
            `[seen_ever, marker_id_norm, sin_rel_angle, cos_rel_angle,
              distance_norm, recency_norm]`
        where the bearing is relative to the robot heading, distance is normalised
        by the arena diagonal, and `recency_norm = exp(-age / 10.0)` lies in `(0, 1]`.

        Args:
            sim_time: Current simulation timestamp in seconds used to compute landmark age.

        Returns:
            Normalised `np.float32` array of shape `(max_aruco_markers, 6)`.
        """
        mem_obs = np.zeros((self.sensors.max_aruco_markers, 6), dtype=np.float32)
        sorted_entries = sorted(
            self.detected_aruco_memory.values(),
            key=lambda item: int(item["id"]),
        )

        robot_x, robot_y, robot_heading = self.state[:3]
        max_distance = self.world_size * np.sqrt(2.0)
        for idx, entry in enumerate(sorted_entries[: self.sensors.max_aruco_markers]):
            age = max(0.0, sim_time - float(entry["last_seen_time"]))
            dx = float(entry["x"]) - float(robot_x)
            dy = float(entry["y"]) - float(robot_y)
            distance = float(np.hypot(dx, dy))
            rel_angle = float(
                (np.arctan2(dy, dx) - float(robot_heading) + np.pi)
                % (2.0 * np.pi)
                - np.pi
            )
            mem_obs[idx, 0] = 1.0
            mem_obs[idx, 1] = float(np.clip(entry["id"] / max(1, self.sensors.max_aruco_id), 0.0, 1.0))
            mem_obs[idx, 2] = float(np.sin(rel_angle))
            mem_obs[idx, 3] = float(np.cos(rel_angle))
            mem_obs[idx, 4] = float(np.clip(distance / max_distance, 0.0, 1.0))
            mem_obs[idx, 5] = float(np.exp(-age / 10.0))

        return mem_obs

    def get_memorised_aruco_dict(self) -> dict[int, dict]:
        """Returns a formatted snapshot of all currently memorised ArUco landmarks.

        Provides human-readable diagnostic metrics (including positional standard
        deviation in metres and observation age in seconds) keyed by ascending
        unique marker ID.

        Returns:
            Dictionary mapping each memorised marker ID (`int`) to its rounded
            state metadata (`dict`).
        """
        sim_time = self.robot_time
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
        """Evaluates low-level safety motion-inhibit flags from bumper and LiDAR readings.

        Forward motion is inhibited if either a front mechanical bumper is depressed
        or the front LiDAR range falls below `front_lidar_stop_dist`. Backward motion
        is inhibited if any rear mechanical bumper is depressed.

        Args:
            front_bumper: True if any front perimeter bumper switch is triggered.
            rear_bumper: True if any rear perimeter bumper switch is triggered.
            lidar_obs: Normalised LiDAR observation array where `lidar_obs[0, 0]`
                represents the normalised front range reading in `[0.0, 1.0]`.

        Returns:
            A tuple `(block_forward, block_backward)` of boolean inhibit flags.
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
        """Filters normalised wheel commands to enforce safety motion inhibits.

        Decomposes differential-drive wheel-speed setpoints into net linear speed and
        differential steering components, zeroes out prohibited linear translation
        while preserving in-place turning capability, and reconstructs clamped wheel
        commands.

        Args:
            action: Raw 3-element control vector
                `[left_speed_norm, right_speed_norm, head_w]`.
            block_forward: If True, clamps positive net linear drive to zero.
            block_backward: If True, clamps negative net linear drive to zero.

        Returns:
            Safety-filtered `np.float32` action vector
                `[left_speed_norm, right_speed_norm, head_w]`.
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

    def _marker_support_obstacle(
        self,
        marker_xy: np.ndarray,
        existing_obstacles: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Finds a collision-free square support behind a marker's visible face."""
        marker_xy = np.asarray(marker_xy, dtype=np.float64)
        obstacles = np.asarray(existing_obstacles, dtype=np.float64).reshape(-1, 4)
        if len(obstacles) and np.any(
            (marker_xy[0] >= obstacles[:, 0])
            & (marker_xy[0] <= obstacles[:, 2])
            & (marker_xy[1] >= obstacles[:, 1])
            & (marker_xy[1] <= obstacles[:, 3])
        ):
            return None

        half_size = self.aruco_obstacle_size / 2.0
        face_offset = half_size + 1e-3
        robot_delta = np.asarray(self.state[:2], dtype=np.float64) - marker_xy
        normals = np.asarray(
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
            dtype=np.float64,
        )
        normals = normals[np.argsort(normals @ robot_delta)[::-1]]

        for normal in normals:
            center = marker_xy - normal * face_offset
            box = np.asarray(
                [
                    center[0] - half_size,
                    center[1] - half_size,
                    center[0] + half_size,
                    center[1] + half_size,
                ],
                dtype=np.float64,
            )
            if (
                box[0] < 0.0
                or box[1] < 0.0
                or box[2] > self.world_size
                or box[3] > self.world_size
            ):
                continue
            if len(obstacles) and np.any(
                (box[0] < obstacles[:, 2])
                & (box[2] > obstacles[:, 0])
                & (box[1] < obstacles[:, 3])
                & (box[3] > obstacles[:, 1])
            ):
                continue
            if self.physics.check_collision(
                float(self.state[0]),
                float(self.state[1]),
                box.reshape(1, 4),
                self.world_size,
            ):
                continue
            return box.astype(np.float32), normal.astype(np.float32)
        return None

    def _append_marker_obstacle(
        self,
        marker_id: int,
        support: tuple[np.ndarray, np.ndarray],
    ) -> None:
        box, normal = support
        self.obstacles = np.vstack((self.obstacles.reshape(-1, 4), box))
        self.aruco_obstacle_indices[marker_id] = len(self.obstacles) - 1
        self.aruco_obstacle_normals[marker_id] = normal.copy()

    def _spawn_aruco_markers(self, options: dict | None = None) -> np.ndarray:
        """Generates or validates unique-ID ArUco landmarks in the arena.

        Enforces a strict 1-to-1 correspondence between physical markers and
        unique marker IDs across the entire map. Each marker is placed on the
        outward-facing side of its own square obstacle support.

        Args:
            options: Optional reset dictionary that may contain a pre-defined
                `'aruco_markers'` array of shape `(N, 3)` formatted as
                `[marker_id, mx, my]`.

        Returns:
            Array of shape `(N, 3)` and dtype `np.float32` containing
            `[marker_id, mx, my]` for each spawned landmark.

        Raises:
            ValueError: If duplicate marker IDs are supplied, a custom marker cannot
                be mounted without collision, if `num_aruco_markers` exceeds
                `sensors.max_aruco_id`, or if `goal_marker_id` lies outside
                `[1, sensors.max_aruco_id]`.
        """
        self.aruco_obstacle_indices.clear()
        self.aruco_obstacle_normals.clear()
        if options is not None and "aruco_markers" in options:
            raw_markers = np.asarray(options["aruco_markers"], dtype=np.float32).reshape(-1, 3)
            ids = [int(row[0]) for row in raw_markers]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate ArUco marker IDs are not allowed in the map: {ids}")
            for row in raw_markers:
                marker_id = int(row[0])
                support = self._marker_support_obstacle(row[1:], self.obstacles)
                if support is None:
                    raise ValueError(
                        f"Cannot place a collision-free support for ArUco marker #{marker_id}."
                    )
                self._append_marker_obstacle(marker_id, support)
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
            marker_xy = self.goal.copy()
            support = None
            for _ in range(10_000):
                if np.hypot(marker_xy[0] - self.state[0], marker_xy[1] - self.state[1]) > 2.5:
                    support = self._marker_support_obstacle(marker_xy, self.obstacles)
                    if support is not None:
                        break
                marker_xy = self.np_random.uniform(
                    1.0, self.world_size - 1.0, size=2
                ).astype(np.float32)
            if support is None:
                raise RuntimeError("Unable to place a collision-free obstacle for the goal marker.")
            marker_list.append([float(g_id), float(marker_xy[0]), float(marker_xy[1])])
            self._append_marker_obstacle(g_id, support)
            used_ids.add(g_id)

        remaining = self.num_aruco_markers - len(marker_list)
        if remaining > 0:
            available_ids = [i for i in range(1, self.sensors.max_aruco_id + 1) if i not in used_ids]
            chosen_ids = self.np_random.choice(available_ids, size=remaining, replace=False)

            for m_id in chosen_ids:
                support = None
                for _ in range(10_000):
                    mx, my = self.np_random.uniform(0.8, self.world_size - 0.8, size=2)
                    if np.hypot(mx - self.state[0], my - self.state[1]) < 1.0:
                        continue
                    if any(np.hypot(mx - prev[1], my - prev[2]) < 1.2 for prev in marker_list):
                        continue
                    support = self._marker_support_obstacle(
                        np.asarray([mx, my]), self.obstacles
                    )
                    if support is None:
                        continue
                    marker_list.append([float(m_id), float(mx), float(my)])
                    self._append_marker_obstacle(int(m_id), support)
                    break
                if support is None:
                    raise RuntimeError(
                        f"Unable to place a collision-free obstacle for marker #{int(m_id)}."
                    )

        return np.array(marker_list, dtype=np.float32).reshape(-1, 3)

    def _relocate_goal_marker(self) -> np.ndarray:
        """Relocates the configured goal ArUco marker to a valid, unobstructed position.

        Samples candidate coordinates across the arena until a point is found that
        avoids obstacle collisions, maintains at least 1.2 m clearance from the robot's
        current position, and stays at least 1.2 m away from all other ArUco landmarks.
        Updates `aruco_markers`, `goal`, `prev_dist`, and purges the stale landmark
        entry from `detected_aruco_memory`.

        Returns:
            Copy of the newly sampled 2D goal coordinates `[x, y]` (`np.float32`).

        Raises:
            RuntimeError: If `goal_marker_id` is None or cannot be located in
                `self.aruco_markers`.
        """
        if self.goal_marker_id is None:
            raise RuntimeError("A goal marker ID is required for marker relocation.")

        goal_id = int(self.goal_marker_id)
        goal_row = next(
            (idx for idx, row in enumerate(self.aruco_markers) if int(row[0]) == goal_id),
            None,
        )
        if goal_row is None:
            raise RuntimeError(f"Goal marker #{goal_id} is not present in aruco_markers.")

        obstacle_index = self.aruco_obstacle_indices.get(goal_id)
        if obstacle_index is None:
            raise RuntimeError(f"Goal marker #{goal_id} has no associated obstacle.")
        other_obstacles = np.delete(self.obstacles, obstacle_index, axis=0)

        support = None
        for _ in range(10_000):
            candidate = self.np_random.uniform(
                0.8,
                self.world_size - 0.8,
                size=2,
            ).astype(np.float32)
            if np.hypot(candidate[0] - self.state[0], candidate[1] - self.state[1]) < 1.2:
                continue
            if any(
                int(row[0]) != goal_id
                and np.hypot(candidate[0] - row[1], candidate[1] - row[2]) < 1.2
                for row in self.aruco_markers
            ):
                continue
            support = self._marker_support_obstacle(candidate, other_obstacles)
            if support is not None:
                break
        if support is None:
            raise RuntimeError(f"Unable to relocate the obstacle for goal marker #{goal_id}.")

        self.aruco_markers[goal_row, 1:] = candidate
        box, normal = support
        self.obstacles[obstacle_index] = box
        self.aruco_obstacle_normals[goal_id] = normal.copy()
        self.goal = candidate.copy()
        self.detected_aruco_memory.pop(goal_id, None)
        self.prev_dist = float(np.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1]))
        return candidate.copy()

    def _compute_discovered_grid(self, x: float, y: float, theta: float) -> np.ndarray:
        """Constructs a 1-channel egocentric SLAM occupancy tensor.

        Args:
            x: Robot centre X-coordinate in metres.
            y: Robot centre Y-coordinate in metres.
            theta: Robot chassis heading angle in radians.

        Returns:
            Array of shape `(1, grid_size, grid_size)` and dtype `np.float32`.
        """
        occ_patch = self.mapper.get_egocentric_patch(x, y, theta, patch_size=self.sensors.grid_size)
        return np.asarray(occ_patch, dtype=np.float32)[None, ...]

    def _sample_fresh_telemetry(self) -> np.ndarray:
        """Samples telemetry, including one-hot semantic actions and their status.

        The vector concatenates six kinematic/safety signals, two motion-inhibit
        flags, 25 controller signals, one-hot movement and head behaviors
        (excluding `CONTINUE`), then `[movement_done, movement_committed,
        head_done, head_committed]`.

        Returns:
            Normalised 1D `np.float32` telemetry array of shape `(self.telemetry_size,)`.
        """
        base_telemetry = self.sensors.compute_telemetry(
            self.state,
            self.obstacles,
            self.physics.max_v,
            self.physics.max_w,
            self.world_size,
        )
        block_flags = np.array([float(self.block_forward), float(self.block_backward)], dtype=np.float32)
        action_status = self.controller.get_telemetry_vector(
            self.state,
            self.world_size,
        )
        movement_behavior = self.behavior.movement_behavior
        head_behavior = self.behavior.head_behavior
        movement_one_hot = np.array(
            [float(movement_behavior == action) for action in _MOVEMENT_TELEMETRY_ACTIONS],
            dtype=np.float32,
        )
        head_one_hot = np.array(
            [float(head_behavior == action) for action in _HEAD_TELEMETRY_ACTIONS],
            dtype=np.float32,
        )
        macro_status = np.array(
            [
                float(movement_behavior is not None and self.behavior.movement_behavior_done),
                float(
                    movement_behavior is not None
                    and not self.behavior.movement_behavior_done
                    and not self.behavior.movement_behavior_commitment_elapsed()
                ),
                float(head_behavior is not None and self.behavior.head_behavior_done),
                float(
                    head_behavior is not None
                    and not self.behavior.head_behavior_done
                    and not self.behavior.head_behavior_commitment_elapsed()
                ),
            ],
            dtype=np.float32,
        )
        return np.concatenate(
            [
                base_telemetry,
                block_flags,
                action_status,
                movement_one_hot,
                head_one_hot,
                macro_status,
            ],
            axis=0,
        ).astype(np.float32)

    def reset(self, seed: int | None = None, options: dict | None = None):
        """Resets the environment state, arena layout, and multi-rate subsystems.

        Spawns rectangular obstacles, initialises the robot pose at `(1.5, 1.5)` with
        a random heading, places unique-ID ArUco landmarks, synchronises the target goal
        with `goal_marker_id` (if configured), executes an initial sensor/SLAM sweep,
        and broadcasts the `t = 0.0 s` telemetry packet.

        Args:
            seed: Optional random seed passed to `gym.Env.reset`.
            options: Optional configuration dictionary (e.g., `'aruco_markers'` override).

        Returns:
            A tuple `(observation, info)` containing the initial multi-modal observation
            dictionary and an empty diagnostic dictionary.

        Raises:
            ValueError: If `goal_marker_id` is specified but missing from spawned markers.
        """
        super().reset(seed=seed)
        self.current_step = 0
        self.physics_substep = 0
        self.robot_time = 0.0
        self.quit_requested = False
        self.mapper.reset()
        self.controller.reset()
        self.behavior.reset()
        self.detected_aruco_memory.clear()
        self.cycle_aruco_detections.clear()
        self.cycle_forgotten_markers.clear()
        self.last_command_time = None
        self.watchdog_triggered = False

        obs_list = []
        while len(obs_list) < self.num_obstacles:
            cx, cy = self.np_random.uniform(1.5, self.world_size - 1.5, size=2)
            w, h = self.np_random.uniform(0.4, 1.2, size=2)
            if np.hypot(cx - 1.5, cy - 1.5) > 1.5:
                obs_list.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        self.obstacles = np.array(obs_list, dtype=np.float32).reshape(-1, 4)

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
            sim_time=0.0,
        )
        self._update_aruco_memory(x, y, theta, head_angle, sim_time=0.0)

        # Initialise the telemetry schedule and packet at robot time t = 0.0 s.
        self.last_telemetry = self._sample_fresh_telemetry()
        self.last_telemetry_time = 0.0
        self.next_telemetry_time = self.telemetry_period
        self.telemetry_updated = True

        self.real_start_time = time.perf_counter()
        return self._get_obs(lidar_obs=init_lidar), {}

    def _get_obs(self, lidar_obs: np.ndarray | None = None):
        """Assembles the multi-modal observation dictionary for the policy network.

        Combines the latest SLAM grid, LiDAR scan, and ArUco detections with
        the persistent ArUco memory tensor and the latest telemetry packet.

        Args:
            lidar_obs: Optional pre-computed LiDAR reading from the latest substep.
                If None, queries `SensorSuite.compute_lidar` directly.

        Returns:
            Dictionary matching `self.observation_space` keys (`grid`, `lidar`,
            `aruco`, `aruco_memory`, `telemetry`).
        """
        x, y, theta, _, _, head_angle = self.state
        sim_time = self.robot_time
        if lidar_obs is None:
            lidar_obs = self.sensors.compute_lidar(x, y, theta, head_angle, self.obstacles, self.world_size)

        return {
            "grid": self._compute_discovered_grid(x, y, theta),
            "lidar": lidar_obs,
            "aruco": self.sensors.compute_aruco_obs(x, y, theta, head_angle, self.aruco_markers, self.obstacles),
            "aruco_memory": self.get_aruco_memory_obs(sim_time),
            "telemetry": self.last_telemetry.copy(),
        }

    def _step_physics_once(
        self, raw_action: np.ndarray
    ) -> tuple[bool, bool, bool, np.ndarray]:
        """Executes one timed low-level physics, safety, SLAM, and sensor substep.

        Applies motion-inhibit filtering, integrates rigid-body dynamics while preventing
        residual linear momentum from penetrating blocked directions, resolves chassis
        collisions, updates LiDAR and mechanical bumper safety flags, refreshes the
        occupancy grid and ArUco landmark memory, and broadcasts a telemetry packet
        whenever its robot-clock deadline is reached.

        Args:
            raw_action: Unfiltered 3-element control vector
                `[left_speed_norm, right_speed_norm, head_w]`.

        Returns:
            A 4-tuple `(collision, front_bumper, rear_bumper, lidar_obs)` reflecting
            post-step contact states and the latest LiDAR scan.
        """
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

        self.robot_time += self.dt
        sim_time = self.robot_time
        lidar_obs = self.sensors.compute_lidar(x, y, theta, head_angle, self.obstacles, self.world_size)
        front_bumper, rear_bumper = self.physics.get_bumpers(x, y, theta, self.obstacles, self.world_size)
        self.block_forward, self.block_backward = self._compute_motion_blocks(
            front_bumper, rear_bumper, lidar_obs
        )
        self.behavior.interrupt_movement_if_blocked()

        self.mapper.update(
            x, y, theta, head_angle, lidar_obs,
            block_forward=self.block_forward,
            block_backward=self.block_backward,
            front_bumper=front_bumper,
            rear_bumper=rear_bumper,
            sim_time=sim_time,
        )
        self._update_aruco_memory(x, y, theta, head_angle, sim_time=sim_time)

        # Telemetry deadlines use the robot clock, independent of substep count.
        if self.robot_time + 1e-12 >= self.next_telemetry_time:
            self.last_telemetry = self._sample_fresh_telemetry()
            self.last_telemetry_time = sim_time
            while self.next_telemetry_time <= self.robot_time + 1e-12:
                self.next_telemetry_time += self.telemetry_period
            self.telemetry_updated = True

        if self.render_mode == "human" and not self.quit_requested:
            self.render()

        return collision, front_bumper, rear_bumper, lidar_obs

    def step(
        self,
        action: np.ndarray | None = None,
        use_controller: bool = False,
        *,
        stop_on_behavior_event: bool = False,
    ):
        """Advances the simulation to the next inference deadline on the robot clock.

        Timing behaviour:
            Physics advances to the next inference deadline on the robot clock.
            It uses full physics steps, so inference may occur up to one physics
            step after the configured interval. Commands expire according to their
            age on the robot clock.

        Continuous task behaviour:
            Whenever the robot enters `robot_radius + goal_reached_radius` of the target,
            a +25.0 reward bonus is awarded. If `relocate_goal_on_reach` is enabled, the
            goal marker is relocated in-place without terminating the episode, allowing
            multiple goal captures within a single inference cycle.

        Args:
            action: Optional continuous action array
                `[left_speed_norm, right_speed_norm, head_w]` of
                shape `(3,)` with finite values clipped to `[-1.0, 1.0]`.
            use_controller: If True, delegates low-level control to
                `RobotActionController` instead of applying `action` directly.
            stop_on_behavior_event: If True, returns after a movement or head behavior
                completes, is cancelled, or reaches its commitment deadline.

        Returns:
            A standard Gymnasium 5-tuple `(observation, reward, terminated, truncated, info)`.

        Raises:
            ValueError: If a continuous `action` is provided without shape `(3,)` or
                contains non-finite values (`NaN` or `inf`).
        """
        self.current_step += 1
        self.telemetry_updated = False
        self.cycle_aruco_detections.clear()
        self.cycle_forgotten_markers.clear()
        initial_movement_behavior = self.behavior.movement_behavior
        initial_movement_done = self.behavior.movement_behavior_done
        initial_movement_commitment_elapsed = (
            initial_movement_behavior is not None
            and self.behavior.movement_behavior_commitment_elapsed()
        )
        initial_head_behavior = self.behavior.head_behavior
        initial_head_done = self.behavior.head_behavior_done
        initial_head_commitment_elapsed = (
            initial_head_behavior is not None
            and self.behavior.head_behavior_commitment_elapsed()
        )
        movement_behavior_event = False
        head_behavior_event = False

        has_new_raw_action = (not use_controller) and (action is not None)
        raw_action = None
        if has_new_raw_action:
            raw_action = np.asarray(action, dtype=np.float32)
            if raw_action.shape != (3,) or not np.all(np.isfinite(raw_action)):
                raise ValueError(
                    f"Continuous action must be a finite float32 array with shape (3,), got {raw_action.shape}"
                )
            raw_action = np.clip(raw_action, -1.0, 1.0)
            self.last_command_time = self.robot_time

        command_expired = self._check_command_watchdog()
        if command_expired:
            active_use_controller = True
        else:
            active_use_controller = bool(use_controller or action is None)

        if not active_use_controller and raw_action is not None:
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

        inference_deadline = self.robot_time + self.inference_period
        while self.robot_time + 1e-12 < inference_deadline:
            if self._check_command_watchdog():
                active_use_controller = True

            if active_use_controller:
                sub_action, _ = self.controller.compute_action(self.state, dt=self.dt)
                self.behavior.update_movement_completion(self.controller.body_action_done)
                scan_sample_ready = self.behavior.head_scan_sample_ready()
                head_sample_ready = self.behavior.head_behavior_sample_ready()
            else:
                sub_action = raw_action
                scan_sample_ready = False
                head_sample_ready = False

            collision, front_bumper, rear_bumper, lidar_obs = self._step_physics_once(sub_action)
            any_collision = any_collision or collision
            any_front_bumper = any_front_bumper or front_bumper
            any_rear_bumper = any_rear_bumper or rear_bumper
            if scan_sample_ready:
                self.behavior.record_head_scan_lidar_sample()
            elif head_sample_ready:
                self.behavior.record_head_behavior_lidar_sample()
            self.behavior.refresh_watchdog()
            if self._check_command_watchdog():
                active_use_controller = True

            if initial_movement_behavior is not None:
                movement_behavior_event |= (
                    self.behavior.movement_behavior is None
                    or (
                        not initial_movement_done
                        and self.behavior.movement_behavior_done
                    )
                    or (
                        not initial_movement_commitment_elapsed
                        and self.behavior.movement_behavior_commitment_elapsed()
                    )
                )
            if initial_head_behavior is not None:
                head_behavior_event |= (
                    self.behavior.head_behavior is None
                    or (
                        not initial_head_done
                        and self.behavior.head_behavior_done
                    )
                    or (
                        not initial_head_commitment_elapsed
                        and self.behavior.head_behavior_commitment_elapsed()
                    )
                )

            if self.quit_requested:
                break

            dist_now = float(np.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1]))
            if dist_now < (self.physics.robot_radius + self.goal_reached_radius):
                goal_reached = True
                goals_reached += 1
                if self.relocate_goal_on_reach:
                    candidate = self._relocate_goal_marker()
                    relocated_marker_position = (float(candidate[0]), float(candidate[1]))
            if stop_on_behavior_event and (
                movement_behavior_event or head_behavior_event
            ):
                break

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
        sim_time = round(self.robot_time, 6)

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
            "movement_behavior": (
                self.behavior.movement_behavior.name
                if self.behavior.movement_behavior is not None
                else None
            ),
            "movement_behavior_done": self.behavior.movement_behavior_done,
            "movement_behavior_event": movement_behavior_event,
            "head_control_state": self.controller.head_control_state,
            "head_action_done": self.controller.head_action_done,
            "head_behavior": (
                self.behavior.head_behavior.name if self.behavior.head_behavior is not None else None
            ),
            "head_behavior_done": self.behavior.head_behavior_done,
            "head_behavior_event": head_behavior_event,
            "aruco_detections_cycle": list(self.cycle_aruco_detections.items()),
            "aruco_forgotten_cycle": list(self.cycle_forgotten_markers),
            "aruco_memory": self.get_memorised_aruco_dict(),
            "occupancy_map": self.mapper.get_probability_map(),
        }
        return self._get_obs(lidar_obs=lidar_obs), reward, terminated, truncated, info

    def render(self):
        """Renders the live 2D simulation view, sensor cones, SLAM map, and HUD via Pygame.

        Draws an 840x600 px window split into:
        - Left 600x600 px global arena: occupancy grid shading, rectangular obstacles,
          target goal circle, 60-degree ArUco camera field-of-view cone, unique ArUco
          markers (colour-coded by visibility/memory state), dual 25-degree LiDAR cones,
          robot chassis with safety motion-inhibit arcs, actuated turret, and top HUD.
        - Right 240x600 px diagnostic panel: rotated egocentric occupancy grid patch
          aligned with the robot's forward heading.

        Handles `pygame.QUIT` events cleanly by setting `self.quit_requested = True`
        and tearing down the display window.
        """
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

        # HUD overlay showing high-level actions, clocks, and memorised ArUco count
        sim_time = self.robot_time
        real_elapsed = max(time.perf_counter() - self.real_start_time, 1e-9)
        simulation_real_ratio = sim_time / real_elapsed
        wdg_tag = " | WDG:TIMEOUT" if self.watchdog_triggered else ""
        movement_behavior = self.behavior.last_movement_behavior
        movement_text = (
            f"MOVE:{movement_behavior.name} [{self.behavior.last_movement_behavior_status}]"
            if movement_behavior is not None
            else "MOVE:-"
        )
        head_behavior = self.behavior.last_head_behavior
        head_text = (
            f"HEAD:{head_behavior.name} [{self.behavior.last_head_behavior_status}]"
            if head_behavior is not None
            else "HEAD:-"
        )
        action_text = (
            f"{movement_text} | {head_text}"
        )
        info_text = (
            f"T:{sim_time:5.1f}s (INF#{self.current_step}) | "
            f"SIM/REAL:{simulation_real_ratio:.2f} | "
            f"ARUCO_MEM:{len(self.detected_aruco_memory)}/{len(self.aruco_markers)}{wdg_tag}"
        )
        hud_color = (192, 57, 43) if self.watchdog_triggered else (30, 35, 45)
        self.window.blit(self.font.render(action_text, True, hud_color), (8, 8))
        self.window.blit(self.font.render(info_text, True, hud_color), (8, 28))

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
        """Converts an egocentric occupancy patch into a scaled Pygame surface.

        Maps occupancy probabilities (`0.0` = free, `0.5` = unknown, `1.0` = occupied)
        onto an inverted greyscale RGB surface, scales it using nearest-neighbour
        interpolation to preserve crisp cell edges, and overlays a centred robot
        marker with a forward (`+X`) heading indicator.

        Args:
            patch: 2D occupancy grid array of shape `(H, W)` with values in `[0.0, 1.0]`.
            display_size: Target square pixel dimension of the returned surface
                (default 200 px).

        Returns:
            Scaled `pygame.Surface` depicting the local egocentric occupancy patch.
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
       """Closes the active Pygame display window and releases rendering resources."""
       if self.window is not None:
            import pygame
            pygame.quit()
            self.window = None
