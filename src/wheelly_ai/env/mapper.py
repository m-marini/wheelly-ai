import numpy as np


class OccupancyMapper:
    """
    2D Log-Odds Occupancy Grid Mapper driven by the 2-ray offset turret LiDARs
    (with 25-degree FOV cone clearance) and safety motion inhibit / bumper signals.
    """

    def __init__(
        self,
        world_size: float = 14.0,
        resolution: float = 0.20,          # 20 cm per cell (70x70 cells for 14m arena)
        max_lidar_range: float = 2.0,
        lidar_fov: float = float(np.deg2rad(25.0)),  # 25 deg beam cone FOV per LiDAR
        num_cone_rays: int = 5,            # sub-rays used to carve free space across the 25 deg cone
        robot_radius: float = 0.18,
        head_offset: tuple[float, float] = (0.08, 0.0),
        lidar_radius: float = 0.015,       # 1.5 cm from head centre
        ray_offsets: tuple[float, float] = (0.0, float(np.pi)),
        p_occ: float = 0.75,               # probability update when a LiDAR ray hits an obstacle
        p_free: float = 0.35,              # probability update for cells traversed by a LiDAR cone
        p_contact: float = 0.85,           # high-confidence probability update from bumper / motion block
        l_min: float = -4.0,               # log-odds clamping lower bound (confident free)
        l_max: float = 4.0,                # log-odds clamping upper bound (confident occupied)
    ):
        self.world_size = world_size
        self.resolution = resolution
        self.grid_dim = int(np.ceil(world_size / resolution))
        self.max_lidar_range = max_lidar_range
        self.lidar_fov = lidar_fov
        self.lidar_half_fov = 0.5 * lidar_fov
        self.num_cone_rays = max(1, int(num_cone_rays))
        if self.num_cone_rays == 1 or self.lidar_fov <= 0.0:
            self.cone_offsets = np.array([0.0], dtype=np.float32)
        else:
            self.cone_offsets = np.linspace(
                -self.lidar_half_fov, self.lidar_half_fov, self.num_cone_rays, dtype=np.float32
            )

        self.robot_radius = robot_radius
        self.head_offset = np.array(head_offset, dtype=np.float32)
        self.lidar_radius = lidar_radius
        self.ray_offsets = np.array(ray_offsets, dtype=np.float32)

        # Log-odds parameters: l = log(p / (1 - p))
        self.l_occ = float(np.log(p_occ / (1.0 - p_occ)))
        self.l_free = float(np.log(p_free / (1.0 - p_free)))
        self.l_contact = float(np.log(p_contact / (1.0 - p_contact)))
        self.l_min = l_min
        self.l_max = l_max

        # Log-odds map initialised to 0.0 (corresponding to p = 0.5 unknown)
        self.log_odds = np.zeros((self.grid_dim, self.grid_dim), dtype=np.float32)

    def reset(self) -> None:
        """Reset the map to unknown state (p = 0.5 everywhere)."""
        self.log_odds.fill(0.0)

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """Convert world coordinates (metres) to grid indices (ix, iy)."""
        ix = int(np.floor(x / self.resolution))
        iy = int(np.floor(y / self.resolution))
        return ix, iy

    @staticmethod
    def _bresenham(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
        """Bresenham's line algorithm returning grid cells from (x0, y0) to (x1, y1)."""
        cells = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy

        x, y = x0, y0
        while True:
            cells.append((x, y))
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
        return cells

    def update_from_lidar(
        self,
        x: float,
        y: float,
        theta: float,
        head_angle: float,
        lidar_obs: np.ndarray,
    ) -> None:
        """
        Update the occupancy grid from a single LiDAR observation step.
        Because each LiDAR returns the minimum distance across its 25-degree FOV cone,
        all cells inside the cone up to that distance are guaranteed free, whilst the
        centre endpoint cell is marked occupied when a hit occurs (< max_range).
        lidar_obs: shape (num_rays, 3) -> [dist_norm, sin(rel_angle), cos(rel_angle)]
        """
        c, s = np.cos(theta), np.sin(theta)
        hx = x + float(self.head_offset[0]) * c - float(self.head_offset[1]) * s
        hy = y + float(self.head_offset[0]) * s + float(self.head_offset[1]) * c

        for idx in range(len(lidar_obs)):
            dist_norm = float(lidar_obs[idx, 0])
            rel_angle = float(np.arctan2(lidar_obs[idx, 1], lidar_obs[idx, 2]))
            world_angle = theta + rel_angle

            # Emitter origin 1.5 cm from head centre
            ox = hx + self.lidar_radius * float(np.cos(world_angle))
            oy = hy + self.lidar_radius * float(np.sin(world_angle))
            ix0, iy0 = self.world_to_grid(ox, oy)

            dist = dist_norm * self.max_lidar_range
            hit_obstacle = dist_norm < 0.995

            # 1. Carve free space across the entire 25-degree cone up to min_dist
            free_cells_set: set[tuple[int, int]] = set()
            for sub_offset in self.cone_offsets:
                sub_angle = world_angle + float(sub_offset)
                ex_sub = ox + dist * float(np.cos(sub_angle))
                ey_sub = oy + dist * float(np.sin(sub_angle))
                ix1, iy1 = self.world_to_grid(ex_sub, ey_sub)
                cells = self._bresenham(ix0, iy0, ix1, iy1)
                if not cells:
                    continue
                ray_free = cells[:-1] if hit_obstacle else cells
                free_cells_set.update(ray_free)

            for cx, cy in free_cells_set:
                if 0 <= cx < self.grid_dim and 0 <= cy < self.grid_dim:
                    self.log_odds[cx, cy] = np.clip(
                        self.log_odds[cx, cy] + self.l_free, self.l_min, self.l_max
                    )

            # 2. Mark the central hit cell as occupied if an obstacle was struck
            if hit_obstacle:
                ex_c = ox + dist * float(np.cos(world_angle))
                ey_c = oy + dist * float(np.sin(world_angle))
                ex_idx, ey_idx = self.world_to_grid(ex_c, ey_c)
                if 0 <= ex_idx < self.grid_dim and 0 <= ey_idx < self.grid_dim:
                    self.log_odds[ex_idx, ey_idx] = np.clip(
                        self.log_odds[ex_idx, ey_idx] + self.l_occ, self.l_min, self.l_max
                    )

    def update_from_motion_blocks(
        self,
        x: float,
        y: float,
        theta: float,
        block_forward: bool,
        block_backward: bool,
        front_bumper: bool = False,
        rear_bumper: bool = False,
        arc_half_angle: float = float(np.deg2rad(45.0)),
    ) -> None:
        """
        Update the occupancy grid using safety motion inhibit and bumper contact signals:
        - When front_bumper or block_forward is active, marks perimeter cells along the front arc
          just outside robot_radius as occupied.
        - When rear_bumper or block_backward is active, marks perimeter cells along the rear arc.
        """
        contact_dist = self.robot_radius + 0.5 * self.resolution
        arc_angles = np.linspace(-arc_half_angle, arc_half_angle, 5, dtype=np.float32)

        if front_bumper or block_forward:
            for rel_a in arc_angles:
                world_a = theta + float(rel_a)
                cx = x + contact_dist * float(np.cos(world_a))
                cy = y + contact_dist * float(np.sin(world_a))
                ix, iy = self.world_to_grid(cx, cy)
                if 0 <= ix < self.grid_dim and 0 <= iy < self.grid_dim:
                    self.log_odds[ix, iy] = np.clip(
                        self.log_odds[ix, iy] + self.l_contact, self.l_min, self.l_max
                    )

        if rear_bumper or block_backward:
            for rel_a in arc_angles:
                world_a = theta + np.pi + float(rel_a)
                cx = x + contact_dist * float(np.cos(world_a))
                cy = y + contact_dist * float(np.sin(world_a))
                ix, iy = self.world_to_grid(cx, cy)
                if 0 <= ix < self.grid_dim and 0 <= iy < self.grid_dim:
                    self.log_odds[ix, iy] = np.clip(
                        self.log_odds[ix, iy] + self.l_contact, self.l_min, self.l_max
                    )

    def update(
        self,
        x: float,
        y: float,
        theta: float,
        head_angle: float,
        lidar_obs: np.ndarray,
        block_forward: bool = False,
        block_backward: bool = False,
        front_bumper: bool = False,
        rear_bumper: bool = False,
    ) -> None:
        """Unified update fusing both the 25-degree LiDAR cones and motion inhibit / bumper signals."""
        self.update_from_lidar(x, y, theta, head_angle, lidar_obs)
        if block_forward or block_backward or front_bumper or rear_bumper:
            self.update_from_motion_blocks(
                x, y, theta,
                block_forward=block_forward,
                block_backward=block_backward,
                front_bumper=front_bumper,
                rear_bumper=rear_bumper,
            )

    def get_probability_map(self) -> np.ndarray:
        """Return occupancy probability map in [0, 1] (0 = free, 0.5 = unknown, 1 = occupied)."""
        return (1.0 / (1.0 + np.exp(-self.log_odds))).astype(np.float32)

    def get_egocentric_patch(
        self, x: float, y: float, theta: float, patch_size: int = 69
    ) -> np.ndarray:
        """
        Extract a robot-aligned local occupancy patch of shape (patch_size, patch_size)
        matching SensorSuite.compute_local_grid, using the discovered map instead of ground truth.
        """
        prob_map = self.get_probability_map()
        half = (patch_size - 1) / 2.0
        coords = (np.arange(patch_size, dtype=np.float32) - half) * self.resolution
        gx, gy = np.meshgrid(coords, coords, indexing="ij")
        local_pts = np.stack([gx.ravel(), gy.ravel()], axis=1)

        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        world_pts = local_pts @ rot.T + np.array([x, y], dtype=np.float32)

        ix = np.floor(world_pts[:, 0] / self.resolution).astype(np.int32)
        iy = np.floor(world_pts[:, 1] / self.resolution).astype(np.int32)

        valid = (ix >= 0) & (ix < self.grid_dim) & (iy >= 0) & (iy < self.grid_dim)
        patch = np.ones(len(world_pts), dtype=np.float32)  # out-of-bounds treated as occupied (1.0)
        patch[valid] = prob_map[ix[valid], iy[valid]]

        return patch.reshape(patch_size, patch_size)
