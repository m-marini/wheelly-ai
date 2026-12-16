import numpy as np

class RobotPhysics:
    def __init__(
        self,
        robot_radius: float = 0.18,  # 36 cm di diametro
        max_v: float = 40 * 0.067 * np.pi / 40, # 40 pps, 40 pulses/root, 67 mm diameter
        max_w: float = 20 * 0.067 * np.pi / 40 / 0.136 / 2, # 20 pps, track 136 mm
        max_head_w: float = 3.0,
        max_head_angle: float = float(np.deg2rad(65)),  # escursione meccanica limitata (+/- 605 DEG)
    ):
        self.robot_radius = robot_radius
        self.max_v = max_v
        self.max_w = max_w
        self.max_head_w = max_head_w
        self.max_head_angle = max_head_angle

    def step(self, state: np.ndarray, action: np.ndarray, dt: float = 0.1) -> np.ndarray:
        """
        state: [x, y, theta, v, w, head_angle]
        action: [v_norm, w_norm, head_w_norm] in [-1, 1]
        """
        x, y, theta, _, _, head_angle = state
        v = float(np.clip(action[0], -1.0, 1.0)) * self.max_v
        w = float(np.clip(action[1], -1.0, 1.0)) * self.max_w
        head_w = float(np.clip(action[2], -1.0, 1.0)) * self.max_head_w

        theta_mid = theta + 0.5 * w * dt
        new_x = x + v * np.cos(theta_mid) * dt
        new_y = y + v * np.sin(theta_mid) * dt
        new_theta = (theta + w * dt + np.pi) % (2 * np.pi) - np.pi
        new_head_angle = float(np.clip(head_angle + head_w * dt, -self.max_head_angle, self.max_head_angle))

        return np.array([new_x, new_y, new_theta, v, w, new_head_angle], dtype=np.float32)

    def check_collision(self, x: float, y: float, obstacles: np.ndarray, world_size: float) -> bool:
        r = self.robot_radius
        if x - r < 0.0 or x + r > world_size or y - r < 0.0 or y + r > world_size:
            return True
        if len(obstacles) == 0:
            return False

        closest_x = np.clip(x, obstacles[:, 0], obstacles[:, 2])
        closest_y = np.clip(y, obstacles[:, 1], obstacles[:, 3])
        return bool(np.any((x - closest_x) ** 2 + (y - closest_y) ** 2 < r ** 2))
