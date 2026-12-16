import numpy as np

class SensorSuite:
    def __init__(
        self,
        ray_offsets: tuple[float, float] = (0.0, float(np.pi)),  # 2 raggi diametralmente opposti
        max_lidar_range: float = 2.0,
        grid_size: int = 69,
        grid_resolution: float = 0.20,  # 20 cm per cella (finestra 13.8m x 13.8m)
    ):
        self.ray_offsets = np.array(ray_offsets, dtype=np.float32)
        self.num_rays = len(self.ray_offsets)
        self.max_lidar_range = max_lidar_range
        self.grid_size = grid_size
        self.grid_resolution = grid_resolution

        half = (grid_size - 1) / 2.0
        coords = (np.arange(grid_size, dtype=np.float32) - half) * grid_resolution
        gx, gy = np.meshgrid(coords, coords, indexing="ij")
        self.local_grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=1)

    def compute_lidar(
        self, x: float, y: float, theta: float, head_angle: float, obstacles: np.ndarray, world_size: float
    ) -> np.ndarray:
        """
        Restituisce: per ciascuno dei 2 raggi -> [dist_norm, sin(rel_angle), cos(rel_angle)]
        """
        rel_angles = head_angle + self.ray_offsets
        world_angles = theta + rel_angles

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

        t1 = (all_boxes[None, :, 0] - x) * inv_dx
        t2 = (all_boxes[None, :, 2] - x) * inv_dx
        t3 = (all_boxes[None, :, 1] - y) * inv_dy
        t4 = (all_boxes[None, :, 3] - y) * inv_dy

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
        max_v: float,
        max_w: float,
        max_head_angle: float,
        world_size: float,
    ) -> np.ndarray:
        """
        Restituisce vettore di 8 float32:
        [v_norm, w_norm, head_norm, sin(head), cos(head), dist_norm, sin(rel_goal), cos(rel_goal)]
        """
        x, y, theta, v, w, head_angle = state
        dx, dy = goal[0] - x, goal[1] - y
        dist = np.hypot(dx, dy)
        rel_goal = (np.arctan2(dy, dx) - theta + np.pi) % (2 * np.pi) - np.pi

        return np.array([
            v / max_v,
            w / max_w,
            head_angle / max_head_angle,
            np.sin(head_angle),
            np.cos(head_angle),
            np.clip(dist / world_size, 0.0, 1.0),
            np.sin(rel_goal),
            np.cos(rel_goal),
        ], dtype=np.float32)
