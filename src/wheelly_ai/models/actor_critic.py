from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn


class WheellyActorCritic(nn.Module):
    """Multimodal actor-critic policy for the Wheelly Gymnasium environment."""

    def __init__(
        self,
        observation_space,
        action_dim: int | list[int] | tuple[int, ...],
        grid_channels: int = 32,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        grid_shape = tuple(observation_space["grid"].shape)
        lidar_dim = int(torch.tensor(observation_space["lidar"].shape).prod())
        aruco_dim = int(torch.tensor(observation_space["aruco"].shape).prod())
        memory_dim = int(torch.tensor(observation_space["aruco_memory"].shape).prod())
        telemetry_dim = int(observation_space["telemetry"].shape[0])

        if len(grid_shape) != 3:
            raise ValueError(f"grid observation must have 3 dimensions, got {grid_shape}")

        self.grid_encoder = nn.Sequential(
            nn.Conv2d(grid_shape[0], 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, grid_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(grid_channels, grid_channels, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        grid_size = grid_shape[1]
        with torch.no_grad():
            grid_probe = torch.zeros(1, *grid_shape)
            grid_features = int(self.grid_encoder(grid_probe).shape[-1])

        fused_dim = grid_features + lidar_dim + aruco_dim + memory_dim + telemetry_dim
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.critic = nn.Linear(hidden_dim, 1)
        self.action_dim = action_dim
        self.grid_size = grid_size
        self.is_discrete = not isinstance(action_dim, int)

        if self.is_discrete:
            self.action_dims = tuple(int(size) for size in action_dim)
            self.actor = nn.ModuleList([
                nn.Linear(hidden_dim, size)
                for size in self.action_dims
            ])
            self.log_std = None
        else:
            self.action_dims = None
            self.actor = nn.Linear(hidden_dim, int(action_dim))
            initial_std = 0.6
            self.log_std = nn.Parameter(
                torch.full((int(action_dim),), float(torch.log(torch.tensor(initial_std))))
            )

    def encode(self, observations: Mapping[str, Tensor]) -> Tensor:
        grid = observations["grid"].float()
        lidar = observations["lidar"].float().reshape(grid.shape[0], -1)
        aruco = observations["aruco"].float().reshape(grid.shape[0], -1)
        aruco_memory = observations["aruco_memory"].float().reshape(grid.shape[0], -1)
        telemetry = observations["telemetry"].float().reshape(grid.shape[0], -1)
        grid_features = self.grid_encoder(grid)
        features = torch.cat(
            (grid_features, lidar, aruco, aruco_memory, telemetry),
            dim=-1,
        )
        return self.fusion(features)

    def forward(self, observations: Mapping[str, Tensor]) -> tuple[Tensor, Tensor | None, Tensor]:
        features = self.encode(observations)
        value = self.critic(features).squeeze(-1)
        if self.is_discrete:
            logits = torch.cat([head(features) for head in self.actor], dim=-1)
            return logits, None, value

        mean = torch.tanh(self.actor(features))
        std = torch.exp(self.log_std).expand_as(mean)
        return mean, std, value

    def get_action(
        self,
        observations: Mapping[str, Tensor],
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        output, std, value = self.forward(observations)
        if self.is_discrete:
            offsets = 0
            actions = []
            log_probs = torch.zeros(output.shape[0], device=output.device)
            for size in self.action_dims:
                logits = output[:, offsets:offsets + size]
                distribution = torch.distributions.Categorical(logits=logits)
                action = distribution.probs.argmax(dim=-1) if deterministic else distribution.sample()
                if deterministic:
                    log_prob = torch.zeros(output.shape[0], device=output.device)
                else:
                    log_prob = distribution.log_prob(action)
                log_probs = log_probs + log_prob
                actions.append(action)
                offsets += size
            return torch.stack(actions, dim=-1), log_probs, value

        mean = output
        if deterministic:
            action = mean
            log_prob = torch.zeros(mean.shape[0], device=mean.device)
        else:
            distribution = torch.distributions.Normal(mean, std)
            action = torch.tanh(distribution.rsample())
            log_prob = (
                distribution.log_prob(torch.atanh(action.clamp(-0.999999, 0.999999)))
                - torch.log(
                    torch.clamp(1.0 - action * action, min=1e-6)
                )
            ).sum(dim=-1)
        return action, log_prob, value
