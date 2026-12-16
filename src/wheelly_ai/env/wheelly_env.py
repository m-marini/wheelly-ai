import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .physics import RobotPhysics
from .sensors import SensorSuite

class WheellyEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, world_size: float = 14.0, num_obstacles: int = 8, max_steps: int = 400, render_mode: str | None = None):
        super().__init__()
        self.world_size = world_size
        self.num_obstacles = num_obstacles
        self.max_steps = max_steps
        self.render_mode = render_mode

        self.physics = RobotPhysics()
        self.sensors = SensorSuite()

        self.observation_space = spaces.Dict({
            "grid": spaces.Box(0.0, 1.0, shape=(2, self.sensors.grid_size, self.sensors.grid_size), dtype=np.float32),
            "lidar": spaces.Box(-1.0, 1.0, shape=(self.sensors.num_rays, 3), dtype=np.float32),
            "telemetry": spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32),
        })
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)

        self.window = None
        self.clock = None

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.current_step = 0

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

        self.prev_dist = float(np.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1]))
        return self._get_obs(), {}

    def _get_obs(self):
        x, y, theta, _, _, head_angle = self.state
        return {
            "grid": self.sensors.compute_local_grid(x, y, theta, self.obstacles, self.goal, self.world_size),
            "lidar": self.sensors.compute_lidar(x, y, theta, head_angle, self.obstacles, self.world_size),
            "telemetry": self.sensors.compute_telemetry(
                self.state, self.goal, self.physics.max_v, self.physics.max_w, self.physics.max_head_angle, self.world_size
            ),
        }

    def step(self, action):
        self.current_step += 1
        self.state = self.physics.step(self.state, action)
        x, y, _, _, _, _ = self.state

        dist = float(np.hypot(self.goal[0] - x, self.goal[1] - y))
        collision = self.physics.check_collision(x, y, self.obstacles, self.world_size)
        goal_reached = dist < (self.physics.robot_radius + 0.25)

        reward = (self.prev_dist - dist) * 2.0 - 0.01
        self.prev_dist = dist

        if collision:
            reward -= 15.0
        elif goal_reached:
            reward += 25.0

        terminated = bool(collision or goal_reached)
        truncated = bool(self.current_step >= self.max_steps)

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), reward, terminated, truncated, {"is_success": goal_reached}

    def render(self):
        import pygame
        px_size = 600
        scale = px_size / self.world_size

        if self.window is None:
            pygame.init()
            self.window = pygame.display.set_mode((px_size, px_size))
            pygame.display.set_caption("Wheelly Simulator (2-Ray Turret Lidar)")
            self.clock = pygame.time.Clock()

        self.window.fill((240, 240, 245))

        for xmin, ymin, xmax, ymax in self.obstacles:
            rect = pygame.Rect(
                int(xmin * scale), int(ymin * scale),
                int((xmax - xmin) * scale), int((ymax - ymin) * scale),
            )
            pygame.draw.rect(self.window, (60, 65, 75), rect)

        pygame.draw.circle(self.window, (40, 180, 99), (int(self.goal[0] * scale), int(self.goal[1] * scale)), int(0.25 * scale))

        x, y, theta, _, _, head_angle = self.state
        lidar = self.sensors.compute_lidar(x, y, theta, head_angle, self.obstacles, self.world_size)
        for idx, (dist_norm, _, _) in enumerate(lidar):
            d = float(dist_norm) * self.sensors.max_lidar_range
            ray_world_angle = float(theta + head_angle + self.sensors.ray_offsets[idx])
            ex = float(x) + d * float(np.cos(ray_world_angle))
            ey = float(y) + d * float(np.sin(ray_world_angle))
            pygame.draw.line(
                self.window, (220, 60, 60),
                (int(x * scale), int(y * scale)),
                (int(ex * scale), int(ey * scale)), 2,
            )

        rx, ry = int(x * scale), int(y * scale)
        rr = int(self.physics.robot_radius * scale)
        pygame.draw.circle(self.window, (41, 128, 185), (rx, ry), rr)
        pygame.draw.line(
            self.window, (255, 255, 255), (rx, ry),
            (int((x + 0.25 * np.cos(theta)) * scale), int((y + 0.25 * np.sin(theta)) * scale)), 3,
        )
        pygame.draw.line(
            self.window, (241, 196, 15), (rx, ry),
            (int((x + 0.20 * np.cos(theta + head_angle)) * scale), int((y + 0.20 * np.sin(theta + head_angle)) * scale)), 3,
        )

        pygame.display.flip()
        pygame.event.pump()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.window is not None:
            import pygame
            pygame.quit()
            self.window = None
