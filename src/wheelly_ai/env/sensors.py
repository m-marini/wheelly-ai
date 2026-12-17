import numpy as np

class SensorSuite:
    def __init__(
        self,
        ray_offsets: tuple[float, float] = (0.0, float(np.pi)),
        max_lidar_range: float = 2.0,
        grid_size: int = 69,
        grid_resolution: float = 0.20,
        robot_radius: float = 0.18,
        head_offset: tuple[float, float] = (0.08, 0.0),
        lidar_radius: float = 0.015,  # 1.5 cm dal centro della testa lungo la direzione di ciascun raggio
        bumper_margin: float = 0.005,
        bumper_deadzone: float = float(np.deg2rad(3)),
    ):
        self.ray_offsets = np.array(ray_offsets, dtype=np.float32)
        self.num_rays = len(self.ray_offsets)
        self.max_lidar_range = max_lidar_range
        self.grid_size = grid_size
        self.grid_resolution = grid_resolution

        self.robot_radius = robot_radius
        self.head_offset = np.array(head_offset, dtype=np.float32)
        self.lidar_radius = lidar_radius
        self.bumper_margin = bumper_margin
        self.front_bumper_centers = np.deg2rad([0.0, 60.0, -60.0]).astype(np.float32)
        self.rear_bumper_centers = np.deg2rad([180.0, 120.0, -120.0]).astype(np.float32)
        self.bumper_half_arc = float((np.pi / 6.0) - bumper_deadzone)

        half = (grid_size - 1) / 2.0
        coords = (np.arange(grid_size, dtype=np.float32) - half) * grid_resolution
        gx, gy = np.meshgrid(coords, coords, indexing="ij")
        self.local_grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=1)

    def get_head_world_pos(self, x: float, y: float, theta: float) -> tuple[float, float]:
        c, s = np.cos(theta), np.sin(theta)
        hx = x + self.head_offset[0] * c - self.head_offset[1] * s
        hy = y + self.head_offset[0] * s + self.head_offset[1] * c
        return float(hx), float(hy)

    def get_lidar_origins(
        self, x: float, y: float, theta: float, head_angle: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Restituisce (ox, oy, rel_angles, world_angles) per ciascuno dei 2 LiDAR
        montati a distanza lidar_radius (1.5 cm) dal centro della testa.
        """
        hx, hy = self.get_head_world_pos(x, y, theta)
        rel_angles = head_angle + self.ray_offsets
        world_angles = theta + rel_angles

        ox = hx + self.lidar_radius * np.cos(world_angles)
        oy = hy + self.lidar_radius * np.sin(world_angles)
        return ox, oy, rel_angles, world_angles

    def compute_bumpers(
        self, x: float, y: float, theta: float, obstacles: np.ndarray, world_size: float
    ) -> np.ndarray:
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
        Calcola i raggi a partire dai singoli emettitori (ox, oy) a 1.5 cm dal centro testa.
        """
        ox, oy, rel_angles, world_angles = self.get_lidar_origins(x, y, theta, head_angle)

        dx = np.cos(world_angles)
        dy = np.sin(world_angles)

        walls = np.array([
            [-1.0, -1.0, world_size + 1.0, 0.0],
            [-1.0, world_size, world_size + 1.0, world_size + 1.0],
            [-1.0, 0.0, 0.0, world_size],
            [world_size, 0.0, world_size + 1.0, world_size],
        ], dtype=np.float32)
        all_boxes = np.vstack([obstacles, walls]) if len(obstacles) > 0 else walls

        inv_dx = np.where(np.abs(dx) > 1e-8, 1.0 / dx, 1e8)[:, None]
        inv_dy = np.where(np.abs(dy) > 1e-8, 1.0 / dy, 1e8)[:, None]

        # Ogni raggio parte dal proprio sensore (ox[i], oy[i])
        t1 = (all_boxes[None, :, 0] - ox[:, None]) * inv_dx
        t2 = (all_boxes[None, :, 2] - ox[:, None]) * inv_dx
        t3 = (all_boxes[None, :, 1] - oy[:, None]) * inv_dy
        t4 = (all_boxes[None, :, 3] - oy[:, None]) * inv_dy

        tmin = np.maximum(np.minimum(t1, t2), np.minimum(t3, t4))
        tmax = np.minimum(np.maximum(t1, t2), np.maximum(t3, t4))

        hit = (tmax >= 0.0) & (tmin <= tmax) & (tmin >= 0.0)
        distances = np.where(hit, tmin, self.max_lidar_range)
        min_dist = np.clip(np.min(distances, axis=1), 0.0, self.max_lidar_range)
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
