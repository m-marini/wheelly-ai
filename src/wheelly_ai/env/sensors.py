import numpy as np


class SensorSuite:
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
        """Compute the head centre coordinates (hx, hy) in the global frame."""
        c, s = np.cos(theta), np.sin(theta)
        hx = x + self.head_offset[0] * c - self.head_offset[1] * s
        hy = y + self.head_offset[0] * s + self.head_offset[1] * c
        return float(hx), float(hy)

    def get_camera_world_pose(
        self, x: float, y: float, theta: float, head_angle: float
    ) -> tuple[float, float, float]:
        """
        Compute camera position (cx, cy) 1.5 cm forward from the head centre
        and its global optical axis angle.
        """
        hx, hy = self.get_head_world_pos(x, y, theta)
        cam_angle = float((theta + head_angle + np.pi) % (2 * np.pi) - np.pi)
        cx = hx + self.camera_offset * float(np.cos(cam_angle))
        cy = hy + self.camera_offset * float(np.sin(cam_angle))
        return cx, cy, cam_angle

    def get_lidar_origins(
        self, x: float, y: float, theta: float, head_angle: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Return (ox, oy, rel_angles, world_angles) for each of the 2 LiDARs
        mounted at lidar_radius (1.5 cm) from the head centre.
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
        """Check whether the line of sight between (x0, y0) and (x1, y1) intersects any AABB obstacle."""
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
        """
        Raw ArUco detector.
        aruco_markers: array of shape (N, 3) with columns [marker_id, mx, my].
        Return a list of (marker_id, rel_angle_rad) sorted by distance for markers within
        2.0 m range, +/- 30 deg camera FOV, and unobstructed line of sight.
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
        """
        Fixed-size observation array of shape (max_aruco_markers, 3) in float32:
        each row is [is_detected (0/1), marker_id_norm, rel_angle_norm] where
        rel_angle_norm = rel_angle / half_fov in [-1, 1].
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
        """
        Simulate 6 mechanical bumpers (3 front, 3 rear) around the perimeter.
        Return a 2-element float32 vector: [front_bumper, rear_bumper] with values 0.0 or 1.0.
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
        """
        Cast a 25-degree FOV cone (sampled with num_lidar_subrays) from each of the 2 LiDARs
        offset by 1.5 cm from the head centre, returning the minimum distance within each cone.
        Return: for each of the 2 LiDARs -> [dist_norm, sin(rel_angle), cos(rel_angle)]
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
        """
        Return a 10-element float32 vector:
        [v_norm, w_norm, head_norm, sin(head), cos(head), dist_norm, sin(rel_goal), cos(rel_goal), front_bumper, rear_bumper]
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
