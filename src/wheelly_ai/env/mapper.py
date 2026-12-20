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


class OccupancyMapper:
    """2D log-odds occupancy grid SLAM mapper for the Wheelly robot.

    Integrates range measurements from dual offset turret LiDARs (each modelling
    a 25-degree conical field of view via sub-ray carving) together with
    high-confidence perimeter contact updates from mechanical bumpers and
    low-level motion-inhibit signals. Provides both a global probability map
    and rotated egocentric local patches for policy inference.

    Attributes:
        world_size (float): Side length of the square 2D arena in metres.
        resolution (float): Spatial width and height of each grid cell in metres
            (default 0.20 m).
        grid_dim (int): Number of cells along each axis of the square grid.
        max_lidar_range (float): Maximum LiDAR sensing range in metres.
        lidar_fov (float): Full angular beam width of each LiDAR cone in radians.
        lidar_half_fov (float): Half angular beam width (`0.5 * lidar_fov`) in radians.
        num_cone_rays (int): Number of discrete sub-rays fanned across `lidar_fov`
            to carve free space.
        cone_offsets (np.ndarray): Relative angular offsets in radians for the
            sub-rays spanning `[-lidar_half_fov, lidar_half_fov]`.
        robot_radius (float): Outer chassis radius in metres.
        head_offset (np.ndarray): Turret pivot offset `(x_fwd, y_left)` in the
            robot's local reference frame in metres.
        lidar_radius (float): Radial mounting offset of each LiDAR emitter from
            the turret pivot in metres.
        ray_offsets (np.ndarray): Angular mounting offsets of the LiDAR emitters
            relative to the turret axis in radians.
        l_occ (float): Log-odds increment applied to cells struck by a LiDAR hit.
        l_free (float): Log-odds decrement applied to cells traversed by a LiDAR cone.
        p_contact (float): Occupancy probability overlaid while block/contact evidence
            remains active.
        motion_block_memory_duration (float): Simulation seconds to retain block/contact
            evidence.
        motion_block_expiry (np.ndarray): Per-cell simulation-time expiry for block evidence.
        l_min (float): Lower clamping bound on cell log-odds (confident free space).
        l_max (float): Upper clamping bound on cell log-odds (confident occupied space).
        log_odds (np.ndarray): 2D `np.float32` grid of shape `(grid_dim, grid_dim)`
            storing accumulated log-odds values (`0.0` corresponds to `p = 0.5`).
    """

    def __init__(
        self,
        world_size: float = 13.8,
        resolution: float = 0.20,          # 20 cm per cell (69x69 cells for 14m arena)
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
        motion_block_memory_duration: float = 300.0,
    ):
        """Initialises the 2D occupancy grid dimensions and log-odds inverse sensor model.

        Args:
            world_size: Side length of the square 2D arena in metres.
            resolution: Grid cell edge length in metres.
            max_lidar_range: Maximum range of the LiDAR sensors in metres.
            lidar_fov: Angular beam width of each LiDAR cone in radians.
            num_cone_rays: Number of sub-rays used to discretise each LiDAR cone.
            robot_radius: Outer chassis radius in metres.
            head_offset: Local `(x, y)` mounting offset of the turret pivot in metres.
            lidar_radius: Radial distance of each LiDAR emitter from the turret pivot
                in metres.
            ray_offsets: Angular mounting offsets of the LiDAR sensors relative to
                the turret optical axis in radians.
            p_occ: Inverse sensor model probability assigned to a LiDAR hit cell.
            p_free: Inverse sensor model probability assigned to free cells along a beam.
            p_contact: Occupancy probability assigned to active tactile bumper or
                safety-inhibit cells.
            l_min: Minimum allowed log-odds value per cell.
            l_max: Maximum allowed log-odds value per cell.
            motion_block_memory_duration: Simulation seconds to retain block/contact
                cells in the map (default 300 seconds).
        """
        if (
            not np.isfinite(motion_block_memory_duration)
            or motion_block_memory_duration <= 0.0
        ):
            raise ValueError("motion_block_memory_duration must be finite and positive")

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
        self.p_contact = float(p_contact)
        self.l_min = l_min
        self.l_max = l_max
        self.motion_block_memory_duration = float(motion_block_memory_duration)

        # Log-odds map initialised to 0.0 (corresponding to p = 0.5 unknown)
        self.log_odds = np.zeros((self.grid_dim, self.grid_dim), dtype=np.float32)
        self.motion_block_expiry = np.zeros(
            (self.grid_dim, self.grid_dim), dtype=np.float64
        )
        self.current_time = 0.0

    def reset(self) -> None:
        """Resets occupancy and timed motion-block evidence."""
        self.log_odds.fill(0.0)
        self.motion_block_expiry.fill(0.0)
        self.current_time = 0.0

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """Converts global Cartesian coordinates in metres to discrete grid indices.

        Args:
            x: World X-coordinate in metres.
            y: World Y-coordinate in metres.

        Returns:
            A tuple `(ix, iy)` of integer grid cell indices.
        """
        ix = int(np.floor(x / self.resolution))
        iy = int(np.floor(y / self.resolution))
        return ix, iy

    @staticmethod
    def _bresenham(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
        """Traces discrete grid cells along a straight line using Bresenham's algorithm.

        Args:
            x0: Starting cell X-index.
            y0: Starting cell Y-index.
            x1: Ending cell X-index.
            y1: Ending cell Y-index.

        Returns:
            Ordered list of `(ix, iy)` cell coordinates from `(x0, y0)` to `(x1, y1)`
            inclusive.
        """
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
        """Updates the log-odds occupancy grid from a single LiDAR scan.

        Because each conical LiDAR returns the minimum obstacle distance across its
        25-degree field of view, all unique cells traversed by the sub-ray fan up
        to that distance are carved as free space (`l_free`), whilst the central
        endpoint cell is marked occupied (`l_occ`) if a hit occurred (`dist_norm < 0.995`).

        Args:
            x: Robot centre X-coordinate in metres.
            y: Robot centre Y-coordinate in metres.
            theta: Robot chassis heading angle in radians.
            head_angle: Turret pan angle relative to the chassis in radians.
            lidar_obs: Array of shape `(num_rays, 3)` containing
                `[dist_norm, sin(rel_angle), cos(rel_angle)]` for each sensor.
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
        sim_time: float | None = None,
    ) -> None:
        """Records temporary block/contact evidence on the robot's perimeter cells.

        Marks perimeter grid cells immediately outside `robot_radius` along the
        front arc (`theta +/- arc_half_angle`) when `front_bumper` or `block_forward`
        is active, and along the rear arc (`theta + pi +/- arc_half_angle`) when
        `rear_bumper` or `block_backward` is active. Each marked cell remains
        occupied for `motion_block_memory_duration` simulation seconds after its
        most recent block/contact signal.

        Args:
            x: Robot centre X-coordinate in metres.
            y: Robot centre Y-coordinate in metres.
            theta: Robot chassis heading angle in radians.
            block_forward: True if forward motion is inhibited by safety checks.
            block_backward: True if backward motion is inhibited by safety checks.
            front_bumper: True if any front perimeter bumper switch is triggered.
            rear_bumper: True if any rear perimeter bumper switch is triggered.
            arc_half_angle: Half-angle span in radians of the perimeter arc marked
                occupied upon contact (default 45.0 deg).
            sim_time: Current simulation time in seconds; defaults to the mapper's
                current time.
        """
        if sim_time is not None:
            self.current_time = float(sim_time)
        expires_at = self.current_time + self.motion_block_memory_duration
        contact_dist = self.robot_radius + 0.5 * self.resolution
        arc_angles = np.linspace(-arc_half_angle, arc_half_angle, 5, dtype=np.float32)

        if front_bumper or block_forward:
            for rel_a in arc_angles:
                world_a = theta + float(rel_a)
                cx = x + contact_dist * float(np.cos(world_a))
                cy = y + contact_dist * float(np.sin(world_a))
                ix, iy = self.world_to_grid(cx, cy)
                if 0 <= ix < self.grid_dim and 0 <= iy < self.grid_dim:
                    self.motion_block_expiry[ix, iy] = expires_at

        if rear_bumper or block_backward:
            for rel_a in arc_angles:
                world_a = theta + np.pi + float(rel_a)
                cx = x + contact_dist * float(np.cos(world_a))
                cy = y + contact_dist * float(np.sin(world_a))
                ix, iy = self.world_to_grid(cx, cy)
                if 0 <= ix < self.grid_dim and 0 <= iy < self.grid_dim:
                    self.motion_block_expiry[ix, iy] = expires_at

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
        sim_time: float | None = None,
    ) -> None:
        """Performs a unified occupancy update fusing LiDAR cones and contact signals.

        Args:
            x: Robot centre X-coordinate in metres.
            y: Robot centre Y-coordinate in metres.
            theta: Robot chassis heading angle in radians.
            head_angle: Turret pan angle relative to the chassis in radians.
            lidar_obs: Array of shape `(num_rays, 3)` containing normalised LiDAR
                distances and bearing sines/cosines.
            block_forward: True if forward motion is currently inhibited.
            block_backward: True if backward motion is currently inhibited.
            front_bumper: True if any front mechanical bumper is depressed.
            rear_bumper: True if any rear mechanical bumper is depressed.
            sim_time: Current simulation time in seconds.
        """
        if sim_time is not None:
            self.current_time = float(sim_time)
        self.update_from_lidar(x, y, theta, head_angle, lidar_obs)
        if block_forward or block_backward or front_bumper or rear_bumper:
            self.update_from_motion_blocks(
                x, y, theta,
                block_forward=block_forward,
                block_backward=block_backward,
                front_bumper=front_bumper,
                rear_bumper=rear_bumper,
                sim_time=self.current_time,
            )

    def get_probability_map(self, sim_time: float | None = None) -> np.ndarray:
        """Converts internal log-odds values into occupancy probabilities in `[0.0, 1.0]`.

        Motion-block cells are overlaid at `p_contact` until their retention
        deadline expires.

        Args:
            sim_time: Optional simulation time used to evaluate block expiration.

        Returns:
            2D `np.float32` array of shape `(grid_dim, grid_dim)` where `0.0`
            indicates free space, `0.5` indicates unknown space, and `1.0`
            indicates occupied space.
        """
        if sim_time is not None:
            self.current_time = float(sim_time)
        probability_map = (1.0 / (1.0 + np.exp(-self.log_odds))).astype(np.float32)
        active_blocks = self.motion_block_expiry > self.current_time
        probability_map[active_blocks] = np.maximum(
            probability_map[active_blocks],
            self.p_contact,
        )
        return probability_map

    def get_egocentric_patch(
        self, x: float, y: float, theta: float, patch_size: int = 69
    ) -> np.ndarray:
        """Extracts a robot-aligned local occupancy patch from the discovered map.

        Samples a square grid of shape `(patch_size, patch_size)` centred on `(x, y)`
        and rotated by `theta` so that the robot's forward axis (`+X`) aligns with
        the patch frame. Cells falling outside the arena bounds default to `1.0`
        (occupied).

        Args:
            x: Robot centre X-coordinate in metres.
            y: Robot centre Y-coordinate in metres.
            theta: Robot chassis heading angle in radians.
            patch_size: Edge length of the square output patch in cells (default 69).

        Returns:
            2D `np.float32` occupancy probability patch of shape `(patch_size, patch_size)`.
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
