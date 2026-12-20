from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 256


class RolloutBuffer:
    """Stores flattened PPO rollout tensors for multiple environments."""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        observation_space,
        action_dim: int,
        device: torch.device,
    ) -> None:
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.device = device
        self.observations = {
            name: torch.zeros(
                (num_steps, num_envs, *space.shape),
                dtype=torch.float32,
                device=device,
            )
            for name, space in observation_space.spaces.items()
        }
        self.actions = torch.zeros((num_steps, num_envs, action_dim), device=device)
        self.log_probs = torch.zeros((num_steps, num_envs), device=device)
        self.rewards = torch.zeros((num_steps, num_envs), device=device)
        self.dones = torch.zeros((num_steps, num_envs), device=device)
        self.values = torch.zeros((num_steps, num_envs), device=device)
        self.position = 0

    def add(
        self,
        observations: Mapping[str, Tensor],
        actions: Tensor,
        log_probs: Tensor,
        rewards: Tensor,
        dones: Tensor,
        values: Tensor,
    ) -> None:
        if self.position >= self.num_steps:
            raise RuntimeError("Rollout buffer is full")
        for name, observation in observations.items():
            self.observations[name][self.position].copy_(observation)
        self.actions[self.position].copy_(actions)
        self.log_probs[self.position].copy_(log_probs)
        self.rewards[self.position].copy_(rewards)
        self.dones[self.position].copy_(dones)
        self.values[self.position].copy_(values)
        self.position += 1

    def compute_returns_and_advantages(
        self,
        last_values: Tensor,
        last_dones: Tensor,
        gamma: float,
        gae_lambda: float,
    ) -> tuple[Tensor, Tensor]:
        returns = torch.zeros_like(self.rewards)
        advantages = torch.zeros_like(self.rewards)
        next_value = last_values
        next_done = last_dones

        for step in reversed(range(self.num_steps)):
            next_non_terminal = 1.0 - next_done
            delta = (
                self.rewards[step]
                + gamma * next_value * next_non_terminal
                - self.values[step]
            )
            next_advantage = (
                advantages[step + 1]
                if step + 1 < self.num_steps
                else torch.zeros_like(delta)
            )
            advantages[step] = (
                delta
                + gamma * gae_lambda * next_non_terminal * next_advantage
            )
            next_done = self.dones[step]
            next_value = self.values[step]
            returns[step] = advantages[step] + self.values[step]

        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return returns, advantages


class PPOAgent:
    """PPO-Clip trainer for a WheellyActorCritic model."""

    def __init__(
        self,
        model,
        config: PPOConfig,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            eps=1e-5,
        )

    def update(
        self,
        buffer: RolloutBuffer,
        last_values: Tensor | None = None,
        last_dones: Tensor | None = None,
    ) -> dict[str, float]:
        if last_values is None:
            last_values = torch.zeros(buffer.num_envs, device=self.device)
        if last_dones is None:
            last_dones = torch.zeros(buffer.num_envs, device=self.device)
        returns, advantages = buffer.compute_returns_and_advantages(
            last_values,
            last_dones,
            self.config.gamma,
            self.config.gae_lambda,
        )
        batch_size = buffer.num_steps * buffer.num_envs
        observations = {
            name: tensor.reshape(batch_size, *tensor.shape[2:])
            for name, tensor in buffer.observations.items()
        }
        actions = buffer.actions.reshape(batch_size, -1)
        old_log_probs = buffer.log_probs.reshape(-1)
        returns = returns.reshape(-1)
        advantages = advantages.reshape(-1)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        update_count = 0
        indices = torch.arange(batch_size, device=self.device)

        for _ in range(self.config.update_epochs):
            permutation = indices[torch.randperm(batch_size)]
            for start in range(0, batch_size, self.config.minibatch_size):
                minibatch = permutation[start : start + self.config.minibatch_size]
                batch_observations = {
                    name: tensor[minibatch]
                    for name, tensor in observations.items()
                }
                output, std, value = self.model(batch_observations)
                if getattr(self.model, "is_discrete", False):
                    offsets = 0
                    log_prob = torch.zeros(minibatch.shape[0], device=self.device)
                    entropy = torch.zeros((), device=self.device)
                    for head_index, size in enumerate(self.model.action_dims):
                        logits = output[:, offsets:offsets + size]
                        distribution = torch.distributions.Categorical(logits=logits)
                        selected = actions[minibatch, head_index].long()
                        log_prob = log_prob + distribution.log_prob(selected)
                        entropy = entropy + distribution.entropy().mean()
                        offsets += size
                else:
                    mean = output
                    distribution = torch.distributions.Normal(mean, std)
                    unbounded_actions = torch.atanh(
                        actions[minibatch].clamp(-0.999999, 0.999999)
                    )
                    log_prob = (
                        distribution.log_prob(unbounded_actions)
                        - torch.log(
                            torch.clamp(
                                1.0 - actions[minibatch] * actions[minibatch],
                                min=1e-6,
                            )
                        )
                    ).sum(dim=-1)
                    entropy = distribution.entropy().sum(dim=-1).mean()
                ratio = torch.exp(log_prob - old_log_probs[minibatch])
                unclipped = ratio * advantages[minibatch]
                clipped = torch.clamp(
                    ratio,
                    1.0 - self.config.clip_ratio,
                    1.0 + self.config.clip_ratio,
                ) * advantages[minibatch]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = F.mse_loss(value, returns[minibatch])
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm,
                )
                self.optimizer.step()

                total_policy_loss += float(policy_loss.detach())
                total_value_loss += float(value_loss.detach())
                total_entropy += float(entropy.detach())
                update_count += 1

        return {
            "policy_loss": total_policy_loss / max(1, update_count),
            "value_loss": total_value_loss / max(1, update_count),
            "entropy": total_entropy / max(1, update_count),
        }
