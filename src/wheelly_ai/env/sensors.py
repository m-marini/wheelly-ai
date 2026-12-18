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

import numpy as np


class SensorSuite:
    """Simulated multi-sensor suite mounted on the Wheelly robot and its actuated turret.

    Models:
    - Dual diametrically opposed conical LiDAR rangefinders mounted on the turret
      (each spanning a 25-degree beam cone discretised into sub-rays).
    - A forward-facing monocular ArUco vision camera with line-of-sight occlusion
      checks against rectangular obstacles.
    - Six perimeter mechanical bumper segments aggregated into front and rear
      binary contact channels.
    - Kinematic/sensor telemetry normalisation utilities for reinforcement learning.

    Attributes:
        ray_offsets (np.ndarray): Angular mounting offsets of the LiDAR sensors
            relative to the turret optical axis in radians.
        num_rays (int): Total number of LiDAR sensors (default 2).
        lidar_fov (float): Full angular beam width of each LiDAR cone in radians.
        lidar_half_fov (float): Half angular beam width (`0.5 * lidar_fov`) in radians.
        num_lidar_subrays (int): Number of discrete sub-rays sampled across `lidar_fov`.
        lidar_subray_offsets (np.ndarray): Relative angular offsets in radians for
            the sub-rays spanning `[-lidar_half_fov, lidar_half_fov]`.
        max_lidar_range (float): Maximum LiDAR sensing range in metres (default 2.0 m).
        grid_size (int): Edge dimension of the square egocentric local grid in cells.
        grid_resolution (float): Spatial resolution of each local grid cell in metres.
        robot_radius (float): Outer chassis radius in metres.
        head_offset (np.ndarray): Turret pivot offset `(x_fwd, y_left)` in the
            robot's local reference frame in metres.
        lidar_radius (float): Radial distance of each LiDAR emitter from the turret
            pivot in metres.
        camera_offset (float): Forward mounting offset of the camera lens from the
            turret pivot in metres.
        camera_half_fov (float): Half horizontal field-of-view angle of the camera
            in radians (default 30.0 deg).
        max_aruco_range (float): Maximum ArUco marker detection distance in metres.
        max_aruco_markers (int): Fixed buffer capacity for visible/memorised markers
            in the RL observation space.
        max_aruco_id (int): Upper bound used to normalise unique ArUco marker IDs.
        bumper_margin (float): Radial contact protrusion tolerance of the mechanical
            bumpers beyond `robot_radius` in metres.
        front_bumper_centers (np.ndarray): Local angular centres in radians of the
            three front bumper segments.
        rear_bumper_centers (np.ndarray): Local angular centres in radians of the
            three rear bumper segments.
        bumper_half_arc (float): Effective half-angle span of each bumper segment
            in radians.
        local_grid_pts (np.ndarray): Pre-computed `(grid_size**2, 2)` array of
            egocentric `(x, y)` cell offsets in metres.
    """
    def __init__(
        self,
        ray_offsets: tuple[float, float] = (0.0, float(np.pi)),  # 2 diametrically opposed LiDAR sensors
        lidar_fov: float = float(np.deg2rad(25.0)),             # 25 deg beam cone FOV per LiDAR (+/- 12.5 deg)
        num_lidar_subrays: int = 5,                             # sub-rays sampled across the 25 deg cone
        max_lidar_range: float = 2.0,
        grid_size: int = 69,
        grid_resolution: float = 0.20,  # 20 cm per cell (13.8 m x 13.8 m window)
        robot_radius: float = 0.18,
        head_offset: tuple[float, float] = (0.08, 0.0),
        lidar_radius: float = 0.015,    # 1.5 cm from head centre along each sensor direction
        camera_offset: float = 0.015,   # 1.5 cm forward from head centre along head heading
        camera_fov: float = float(np.deg2rad(60.0)),  # 60 deg total horizontal FOV (+/- 30 deg)
        max_aruco_range: float = 2.0,   # 2.0 m detection sensitivity
        max_aruco_markers: int = 8,     # fixed buffer size for RL observation space
        max_aruco_id: int = 50,         # ID normalisation bound
        bumper_margin: float = 0.005,
        bumper_deadzone: float = float(np.deg2rad(3)),
    ):
        """Initialises sensor geometries, fields of view, and local grid coordinates.

        Args:
            ray_offsets: Angular mounting offsets of the LiDAR emitters relative
                to the turret heading in radians.
            lidar_fov: Full conical beam width of each LiDAR in radians.
            num_lidar_subrays: Number of sub-rays sampled across `lidar_fov` to
                determine minimum cone distance.
            max_lidar_range: Maximum range of the LiDAR sensors in metres.
            grid_size: Width and height in cells of the egocentric local grid.
            grid_resolution: Spatial edge length per grid cell in metres.
            robot_radius: Outer chassis radius in metres.
            head_offset: Local `(x, y)` mounting offset of the turret pivot in metres.
            lidar_radius: Radial distance of each LiDAR emitter from the turret
                pivot in metres.
            camera_offset: Forward offset of the camera optical centre from the
                turret pivot in metres.
            camera_fov: Total horizontal field of view of the ArUco camera in radians.
            max_aruco_range: Maximum range in metres at which ArUco markers can be
                detected.
            max_aruco_markers: Maximum number of markers encoded in fixed-size
                observation tensors.
            max_aruco_id: Maximum valid marker ID used for `[0, 1]` normalisation.
            bumper_margin: Radial protrusion tolerance of the mechanical bumpers in
                metres.
            bumper_deadzone: Angular dead zone separating adjacent bumper segments
                in radians.
        """
        self.ray_offsets = np.array(ray_offsets, dtype=np.float32)
        self.num_rays = len(self.ray_offsets)
        self.lidar_fov = lidar_fov
        self.lidar_half_fov = 0.5 * lidar_fov
        self.num_lidar_subrays = max(1, int(num_lidar_subrays))
        if self.num_lidar_subrays == 1 or self.lidar_fov <= 0.0:
            self.lidar_subray_offsets = np.array([0.0], dtype=np.float32)
        else:
            self.lidar_subray_offsets = np.linspace(
                -self.lidar_half_fov, self.lidar_half_fov, self.num_lidar_subrays, dtype=np.float32
            )

        self.max_lidar_range = max_lidar_range
        self.grid_size = grid_size
        self.grid_resolution = grid_resolution

        # Head, LiDAR, and camera geometry
        self.robot_radius = robot_radius
        self.head_offset = np.array(head_offset, dtype=np.float32)
        self.lidar_radius = lidar_radius
        self.camera_offset = camera_offset
        self.camera_half_fov = 0.5 * camera_fov
        self.max_aruco_range = max_aruco_range
        self.max_aruco_markers = max_aruco_markers
        self.max_aruco_id = max_aruco_id

        # 6-bumper layout -> 2 aggregated channels (front, rear)
        self.bumper_margin = bumper_margin
        self.front_bumper_centers = np.deg2rad([0.0, 60.0, -60.0]).astype(np.float32)
        self.rear_bumper_centers = np.deg2rad([180.0, 120.0, -120.0]).astype(np.float32)
        self.bumper_half_arc = float((np.pi / 6.0) - bumper_deadzone)

        half = (grid_size - 1) / 2.0
        coords = (np.arange(grid_size, dtype=np.float32) - half) * grid_resolution
        gx, gy = np.meshgrid(coords, coords, indexing="ij")
        self.local_grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=1)

    def get_head_world_pos(self, x: float, y: float, theta: float) -> tuple[float, float]:
        """Computes the turret pivot coordinates `(hx, hy)` in the global reference frame.

        Args:
            x: Robot centre X-coordinate in metres.
            y: Robot centre Y-coordinate in metres.
            theta: Robot chassis heading angle in radians.

        Returns:
            A tuple `(hx, hy)` containing the global coordinates of the turret
            centre in metres.
        """
        c, s = np.cos(theta), np.sin(theta)
        hx = x + self.head_offset[0] * c - self.head_offset[1] * s
        hy = y + self.head_offset[0] * s + self.head_offset[1] * c
        return float(hx), float(hy)

    def get_camera_world_pose(
        self, x: float, y: float, theta: float, head_angle: float
    ) -> tuple[float, float, float]:
        """Computes the camera optical centre `(cx, cy)` and global heading angle.

        Positions the camera `camera_offset` (1.5 cm) forward from the turret pivot
        along the combined chassis-plus-turret optical axis.

        Args:
            x: Robot centre X-coordinate in metres.
            y: Robot centre Y-coordinate in metres.
            theta: Robot chassis heading angle in radians.
            head_angle: Turret pan angle relative to the chassis in radians.

        Returns:
            A 3-tuple `(cx, cy, cam_angle)` giving the camera's world coordinates
            in metres and wrapped global optical axis bearing in `[-pi, pi)`.
        """
        hx, hy = self.get_head_world_pos(x, y, theta)
        cam_angle = float((theta + head_angle + np.pi) % (2 * np.pi) - np.pi)
        cx = hx + self.camera_offset * float(np.cos(cam_angle))
        cy = hy + self.camera_offset * float(np.sin(cam_angle))
        return cx, cy, cam_angle

    def get_lidar_origins(
        self, x: float, y: float, theta: float, head_angle: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Computes emitter positions and beam bearings for all mounted LiDAR sensors.

        Each LiDAR emitter is displaced radially by `lidar_radius` (1.5 cm) from the
        turret pivot along its respective mounting angle.

        Args:
            x: Robot centre X-coordinate in metres.
            y: Robot centre Y-coordinate in metres.
            theta: Robot chassis heading angle in radians.
            head_angle: Turret pan angle relative to the chassis in radians.

        Returns:
            A 4-tuple `(ox, oy, rel_angles, world_angles)` of `np.ndarray` vectors
            containing emitter world X/Y coordinates in metres, angles relative to
            the chassis in radians, and global beam angles in radians.
        """
        hx, hy = self.get_head_world_pos(x, y, theta)
        rel_angles = head_angle + self.ray_offsets
        world_angles = theta + rel_angles

        ox = hx + self.lidar_radius * np.cos(world_angles)
        oy = hy + self.lidar_radius * np.sin(world_angles)
        return ox, oy, rel_angles, world_angles

    def _is_line_occluded(
        self, x0: float, y0: float, x1: float, y1: float, obstacles: np.ndarray
    ) -> bool:
        """Checks whether the line of sight between `(x0, y0)` and `(x1, y1)` is blocked.

        Uses vectorised slab-based ray-AABB intersection testing against all
        rectangular obstacles in the arena.

        Args:
            x0: Segment start X-coordinate in metres.
            y0: Segment start Y-coordinate in metres.
            x1: Segment end X-coordinate in metres.
            y1: Segment end Y-coordinate in metres.
            obstacles: Array of shape `(N, 4)` containing obstacle bounding
                boxes formatted as `[x_min, y_min, x_max, y_max]`.

        Returns:
            True if any obstacle intersects the segment strictly before `(x1, y1)`,
            False otherwise.
        """
        if len(obstacles) == 0:
            return False

        dx = x1 - x0
        dy = y1 - y0
        dist = float(np.hypot(dx, dy))
        if dist < 1e-8:
            return False

        dir_x, dir_y = dx / dist, dy / dist
        inv_dx = 1.0 / dir_x if abs(dir_x) > 1e-8 else 1e8
        inv_dy = 1.0 / dir_y if abs(dir_y) > 1e-8 else 1e8

        t1 = (obstacles[:, 0] - x0) * inv_dx
        t2 = (obstacles[:, 2] - x0) * inv_dx
        t3 = (obstacles[:, 1] - y0) * inv_dy
        t4 = (obstacles[:, 3] - y0) * inv_dy

        tmin = np.maximum(np.minimum(t1, t2), np.minimum(t3, t4))
        tmax = np.minimum(np.maximum(t1, t2), np.maximum(t3, t4))

        hit = (tmax >= 0.0) & (tmin <= tmax) & (tmin >= 0.0) & (tmin < dist)
        return bool(np.any(hit))

    def detect_aruco(
        self,
        x: float,
        y: float,
        theta: float,
        head_angle: float,
        aruco_markers: np.ndarray,
        obstacles: np.ndarray,
    ) -> list[tuple[int, float]]:
        """Detects visible ArUco markers within the camera field of view and range.

        Filters arena landmarks against maximum sensing range (`max_aruco_range`,
        2.0 m), horizontal camera field of view (`+/- camera_half_fov`, 30.0 deg),
        and unobstructed line of sight against rectangular obstacles.

        Args:
            x: Robot centre X-coordinate in metres.
            y: Robot centre Y-coordinate in metres.
            theta: Robot chassis heading angle in radians.
            head_angle: Turret pan angle relative to the chassis in radians.
            aruco_markers: Array of shape `(N, 3)` containing `[marker_id, mx, my]`
                for each physical landmark in the arena.
            obstacles: Array of shape `(M, 4)` containing obstacle bounding boxes
                formatted as `[x_min, y_min, x_max, y_max]`.

        Returns:
            List of `(marker_id, rel_angle_rad)` tuples sorted by ascending Euclidean
            distance from the camera optical centre.
        """
        if len(aruco_markers) == 0:
            return []

        cx, cy, cam_angle = self.get_camera_world_pose(x, y, theta, head_angle)
        detections: list[tuple[float, int, float]] = []

        for row in aruco_markers:
            marker_id = int(row[0])
            mx, my = float(row[1]), float(row[2])
            dx, dy = mx - cx, my - cy
            dist = float(np.hypot(dx, dy))

            if dist > self.max_aruco_range or dist < 1e-6:
                continue

            world_bearing = float(np.arctan2(dy, dx))
            rel_angle = float((world_bearing - cam_angle + np.pi) % (2 * np.pi) - np.pi)

            if abs(rel_angle) <= self.camera_half_fov:
                if not self._is_line_occluded(cx, cy, mx, my, obstacles):
                    detections.append((dist, marker_id, rel_angle))

        detections.sort(key=lambda item: item[0])
        return [(m_id, angle) for _, m_id, angle in detections]

    def compute_aruco_obs(
        self,
        x: float,
        y: float,
        theta: float,
        head_angle: float,
        aruco_markers: np.ndarray,
        obstacles: np.ndarray,
    ) -> np.ndarray:
        """Encodes visible ArUco detections into a fixed-size normalised observation tensor.

        Produces a deterministic `np.float32` array of shape `(max_aruco_markers, 3)`
        ordered by ascending marker distance from the camera. Unused slots are
        zero-padded. Each populated row encodes:
            `[is_detected (0/1), marker_id_norm, rel_angle_norm]`
        where `rel_angle_norm = rel_angle / camera_half_fov` lies in `[-1.0, 1.0]`.

        Args:
            x: Robot centre X-coordinate in metres.
            y: Robot centre Y-coordinate in metres.
            theta: Robot chassis heading angle in radians.
            head_angle: Turret pan angle relative to the chassis in radians.
            aruco_markers: Array of shape `(N, 3)` containing `[marker_id, mx, my]`
                for all physical landmarks in the arena.
            obstacles: Array of shape `(M, 4)` containing obstacle bounding boxes
                formatted as `[x_min, y_min, x_max, y_max]`.

        Returns:
            Normalised `np.float32` observation array of shape `(max_aruco_markers, 3)`.
        """
        obs = np.zeros((self.max_aruco_markers, 3), dtype=np.float32)
        detections = self.detect_aruco(x, y, theta, head_angle, aruco_markers, obstacles)

        for idx, (marker_id, rel_angle) in enumerate(detections[: self.max_aruco_markers]):
            obs[idx, 0] = 1.0
            obs[idx, 1] = float(np.clip(marker_id / max(1, self.max_aruco_id), 0.0, 1.0))
            obs[idx, 2] = float(np.clip(rel_angle / self.camera_half_fov, -1.0, 1.0))

        return obs

    def compute_bumpers(
        self, x: float, y: float, theta: float, obstacles: np.ndarray, world_size: float
    ) -> np.ndarray:
        """Simulates six perimeter mechanical bumpers aggregated into two binary channels.

        Evaluates contact against arena boundaries and rectangular obstacles within
        `robot_radius + bumper_margin`, projects contact bearings into the robot's
        local reference frame, and checks logical-OR activation across the three
        front and three rear bumper segments while respecting inter-bumper dead zones.

        Args:
            x: Robot centre X-coordinate in metres.
            y: Robot centre Y-coordinate in metres.
            theta: Robot chassis heading angle in radians.
            obstacles: Array of shape `(N, 4)` containing obstacle bounding boxes
                formatted as `[x_min, y_min, x_max, y_max]`.
            world_size: Side length of the square 2D arena in metres.

        Returns:
            2-element `np.float32` vector `[front_bumper, rear_bumper]` with values
            `0.0` (released) or `1.0` (depressed).
        """
        r_eff = self.robot_radius + self.bumper_margin
        contact_angles = []

        if x - r_eff <= 0.0:
            contact_angles.append(np.pi)
        if x + r_eff >= world_size:
            contact_angles.append(0.0)
        if y - r_eff <= 0.0:
            contact_angles.append(-np.pi / 2)
        if y + r_eff >= world_size:
            contact_angles.append(np.pi / 2)

        if len(obstacles) > 0:
            closest_x = np.clip(x, obstacles[:, 0], obstacles[:, 2])
            closest_y = np.clip(y, obstacles[:, 1], obstacles[:, 3])
            dx = closest_x - x
            dy = closest_y - y
            dist_sq = dx ** 2 + dy ** 2

            hit_mask = dist_sq <= r_eff ** 2
            if np.any(hit_mask):
                contact_angles.extend(np.arctan2(dy[hit_mask], dx[hit_mask]).tolist())

        if not contact_angles:
            return np.array([0.0, 0.0], dtype=np.float32)

        rel_angles = (np.array(contact_angles, dtype=np.float32) - theta + np.pi) % (2 * np.pi) - np.pi

        front_diffs = (rel_angles[:, None] - self.front_bumper_centers[None, :] + np.pi) % (2 * np.pi) - np.pi
        front_hit = float(np.any(np.abs(front_diffs) <= self.bumper_half_arc))

        rear_diffs = (rel_angles[:, None] - self.rear_bumper_centers[None, :] + np.pi) % (2 * np.pi) - np.pi
        rear_hit = float(np.any(np.abs(rear_diffs) <= self.bumper_half_arc))

        return np.array([front_hit, rear_hit], dtype=np.float32)

    def compute_lidar(
        self, x: float, y: float, theta: float, head_angle: float, obstacles: np.ndarray, world_size: float
    ) -> np.ndarray:
        """Simulates conical time-of-flight (ToF) LiDAR range readings via vectorised raycasting.

        Casts a fan of `num_lidar_subrays` across each sensor's 25-degree conical
        field of view (`+/- 12.5 deg`) from its offset emitter position (`lidar_radius`
        from the turret centre) against arena walls and AABB obstacles, returning
        the minimum range detected within each cone.

        Args:
            x: Robot centre X-coordinate in metres.
            y: Robot centre Y-coordinate in metres.
            theta: Robot chassis heading angle in radians.
            head_angle: Turret pan angle relative to the chassis in radians.
            obstacles: Array of shape `(N, 4)` containing obstacle bounding boxes
                formatted as `[x_min, y_min, x_max, y_max]`.
            world_size: Side length of the square 2D arena in metres.

        Returns:
            `np.float32` array of shape `(num_rays, 3)` where each row encodes
            `[dist_norm, sin(rel_angle), cos(rel_angle)]` with `dist_norm` in `[0.0, 1.0]`.
        """
        ox, oy, rel_angles, world_angles = self.get_lidar_origins(x, y, theta, head_angle)

        walls = np.array([
            [-1.0, -1.0, world_size + 1.0, 0.0],
            [-1.0, world_size, world_size + 1.0, world_size + 1.0],
            [-1.0, 0.0, 0.0, world_size],
            [world_size, 0.0, world_size + 1.0, world_size],
        ], dtype=np.float32)
        all_boxes = np.vstack([obstacles, walls]) if len(obstacles) > 0 else walls

        # Expand each sensor's optical axis into a cone of sub-rays across +/- 12.5 deg
        cone_angles = world_angles[:, None] + self.lidar_subray_offsets[None, :]  # (num_rays, num_subrays)
        dx = np.cos(cone_angles)
        dy = np.sin(cone_angles)

        inv_dx = np.where(np.abs(dx) > 1e-8, 1.0 / dx, 1e8)[:, :, None]
        inv_dy = np.where(np.abs(dy) > 1e-8, 1.0 / dy, 1e8)[:, :, None]

        # Broadcast sensor origins (num_rays, 1, 1) against AABB boxes (1, 1, num_boxes)
        t1 = (all_boxes[None, None, :, 0] - ox[:, None, None]) * inv_dx
        t2 = (all_boxes[None, None, :, 2] - ox[:, None, None]) * inv_dx
        t3 = (all_boxes[None, None, :, 1] - oy[:, None, None]) * inv_dy
        t4 = (all_boxes[None, None, :, 3] - oy[:, None, None]) * inv_dy

        tmin = np.maximum(np.minimum(t1, t2), np.minimum(t3, t4))
        tmax = np.minimum(np.maximum(t1, t2), np.maximum(t3, t4))

        hit = (tmax >= 0.0) & (tmin <= tmax) & (tmin >= 0.0)
        distances = np.where(hit, tmin, self.max_lidar_range)

        # Single-zone ToF LiDAR returns the closest obstacle detected inside its 25 deg FOV cone
        min_dist = np.clip(np.min(distances, axis=(1, 2)), 0.0, self.max_lidar_range)
        dist_norm = (min_dist / self.max_lidar_range).astype(np.float32)

        return np.stack([dist_norm, np.sin(rel_angles), np.cos(rel_angles)], axis=1).astype(np.float32)

    def compute_local_grid(
        self, x: float, y: float, theta: float, obstacles: np.ndarray, goal: np.ndarray, world_size: float
    ) -> np.ndarray:
        """Constructs an oracle (ground-truth) 2-channel egocentric local grid tensor.

        Channel 0 encodes binary ground-truth occupancy (`1.0` for walls/obstacles,
        `0.0` for free space) rotated into the robot's local frame. Channel 1
        encodes an isotropic 2D Gaussian heatmap (sigma = 0.5 m) centred on `goal`.

        Args:
            x: Robot centre X-coordinate in metres.
            y: Robot centre Y-coordinate in metres.
            theta: Robot chassis heading angle in radians.
            obstacles: Array of shape `(N, 4)` containing obstacle bounding boxes
                formatted as `[x_min, y_min, x_max, y_max]`.
            goal: 2-element world coordinate array `[gx, gy]` in metres.
            world_size: Side length of the square 2D arena in metres.

        Returns:
            `np.float32` tensor of shape `(2, grid_size, grid_size)`.
        """
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        world_pts = self.local_grid_pts @ rot.T + np.array([x, y], dtype=np.float32)

        occ = (
            (world_pts[:, 0] < 0.0) | (world_pts[:, 0] > world_size) |
            (world_pts[:, 1] < 0.0) | (world_pts[:, 1] > world_size)
        )
        if len(obstacles) > 0:
            in_x = (world_pts[:, 0:1] >= obstacles[:, 0]) & (world_pts[:, 0:1] <= obstacles[:, 2])
            in_y = (world_pts[:, 1:2] >= obstacles[:, 1]) & (world_pts[:, 1:2] <= obstacles[:, 3])
            occ |= np.any(in_x & in_y, axis=1)

        dist_to_goal = np.linalg.norm(world_pts - goal[None, :], axis=1)
        goal_channel = np.exp(-0.5 * (dist_to_goal / 0.5) ** 2)

        grid = np.stack([occ.astype(np.float32), goal_channel.astype(np.float32)], axis=0)
        return grid.reshape(2, self.grid_size, self.grid_size)

    def compute_telemetry(
        self,
        state: np.ndarray,
        goal: np.ndarray,
        obstacles: np.ndarray,
        max_v: float,
        max_w: float,
        max_head_angle: float,
        world_size: float,
    ) -> np.ndarray:
        """Computes a 10-element normalised kinematic, goal-relative, and bumper telemetry vector.

        Vector layout:
            `[v_norm, w_norm, head_norm, sin(head), cos(head), dist_norm, sin(rel_goal), cos(rel_goal), front_bumper, rear_bumper]`

        Args:
            state: Current 6-element robot state vector
                `[x, y, theta, v, w, head_angle]`.
            goal: 2-element world coordinate array `[gx, gy]` in metres.
            obstacles: Array of shape `(N, 4)` containing obstacle bounding boxes
                formatted as `[x_min, y_min, x_max, y_max]`.
            max_v: Maximum linear speed used for velocity normalisation in m/s.
            max_w: Maximum angular speed used for yaw-rate normalisation in rad/s.
            max_head_angle: Maximum turret pan angle used for normalisation in radians.
            world_size: Side length of the square 2D arena in metres.

        Returns:
            1D `np.float32` telemetry array of shape `(10,)`.
        """
        x, y, theta, v, w, head_angle = state
        dx, dy = goal[0] - x, goal[1] - y
        dist = np.hypot(dx, dy)
        rel_goal = (np.arctan2(dy, dx) - theta + np.pi) % (2 * np.pi) - np.pi
        bumpers = self.compute_bumpers(x, y, theta, obstacles, world_size)

        return np.array([
            v / max_v,
            w / max_w,
            head_angle / max_head_angle,
            np.sin(head_angle),
            np.cos(head_angle),
            np.clip(dist / world_size, 0.0, 1.0),
            np.sin(rel_goal),
            np.cos(rel_goal),
            bumpers[0],
            bumpers[1],
        ], dtype=np.float32)
