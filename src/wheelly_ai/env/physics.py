import numpy as np

class RobotPhysics:
    def __init__(
        self,
        robot_radius: float = 0.18,  # 36 cm di diametro
        max_v: float = 40 * 0.067 * np.pi / 40, # 40 pps, 40 pulses/root, 67 mm diameter
        max_w: float = 20 * 0.067 * np.pi / 40 / 0.136 / 2, # 20 pps, track 136 mm
        max_head_w: float = 3.0,
        max_head_angle: float = float(np.deg2rad(65)),  # escursione meccanica limitata (+/- 65 DEG)
        head_offset: tuple[float, float] = (0.03, 0.0), # posizione testa nel frame robot (x avanti, y sx) in metri
        bumper_margin: float = 0.005,                   # 5 mm di sporgenza/tolleranza contatto
        bumper_deadzone: float = float(np.deg2rad(3)),  # 3 deg di spazio morto tra un bumper e l'altro
    ):
        self.robot_radius = robot_radius
        self.max_v = max_v
        self.max_w = max_w
        self.max_head_w = max_head_w
        self.max_head_angle = max_head_angle
        self.head_offset = np.array(head_offset, dtype=np.float32)
        self.bumper_margin = bumper_margin
        self.bumper_deadzone = bumper_deadzone

        # Centri dei 6 bumper attorno al robot (in radianti)
        self.front_bumper_centers = np.deg2rad([0.0, 60.0, -60.0])
        self.rear_bumper_centers = np.deg2rad([180.0, 120.0, -120.0])
        self.bumper_half_arc = (np.pi / 6.0) - self.bumper_deadzone

    def get_head_world_pos(self, x: float, y: float, theta: float) -> tuple[float, float]:
        """Calcola le coordinate (hx, hy) della testa nel sistema di riferimento globale."""
        c, s = np.cos(theta), np.sin(theta)
        hx = x + self.head_offset[0] * c - self.head_offset[1] * s
        hy = y + self.head_offset[0] * s + self.head_offset[1] * c
        return float(hx), float(hy)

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

    def get_bumpers(
        self, x: float, y: float, theta: float, obstacles: np.ndarray, world_size: float
    ) -> tuple[bool, bool]:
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
            return False, False

        rel_angles = (np.array(contact_angles) - theta + np.pi) % (2 * np.pi) - np.pi

        front_diffs = (rel_angles[:, None] - self.front_bumper_centers[None, :] + np.pi) % (2 * np.pi) - np.pi
        front_hit = bool(np.any(np.abs(front_diffs) <= self.bumper_half_arc))

        rear_diffs = (rel_angles[:, None] - self.rear_bumper_centers[None, :] + np.pi) % (2 * np.pi) - np.pi
        rear_hit = bool(np.any(np.abs(rear_diffs) <= self.bumper_half_arc))

        return front_hit, rear_hit
