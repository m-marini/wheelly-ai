#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gymnasium as gym
import numpy as np
import torch
import yaml

from wheelly_ai.agents import PPOAgent, PPOConfig, RolloutBuffer
from wheelly_ai.env import WheellyEnv
from wheelly_ai.models import WheellyActorCritic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Wheelly with PPO")
    parser.add_argument("--config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def tensors_to_device(
    observations: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {
        name: torch.as_tensor(value, dtype=torch.float32, device=device)
        for name, value in observations.items()
    }


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    env_config = copy.deepcopy(config.get("environment", {}))
    train_config = copy.deepcopy(config.get("training", {}))
    seed = args.seed if args.seed is not None else int(train_config.get("seed", 42))
    num_envs = args.num_envs if args.num_envs is not None else int(train_config.get("num_envs", 8))
    total_timesteps = (
        args.total_timesteps
        if args.total_timesteps is not None
        else int(train_config.get("total_timesteps", 100_000))
    )
    num_steps = int(train_config.get("num_steps", 128))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device(args.device)
    envs = gym.vector.SyncVectorEnv(
        [
            lambda index=index: WheellyEnv(**env_config)
            for index in range(num_envs)
        ]
    )
    envs.reset(seed=seed)
    observations, _ = envs.reset(seed=seed)
    macro_nvec = tuple(int(size) for size in envs.single_action_space.nvec)
    model = WheellyActorCritic(envs.single_observation_space, action_dim=macro_nvec)
    ppo_config = PPOConfig(
        learning_rate=float(train_config.get("learning_rate", 3e-4)),
        gamma=float(train_config.get("gamma", 0.99)),
        gae_lambda=float(train_config.get("gae_lambda", 0.95)),
        clip_ratio=float(train_config.get("clip_ratio", 0.2)),
        value_coef=float(train_config.get("value_coef", 0.5)),
        entropy_coef=float(train_config.get("entropy_coef", 0.01)),
        max_grad_norm=float(train_config.get("max_grad_norm", 0.5)),
        update_epochs=int(train_config.get("update_epochs", 4)),
        minibatch_size=int(train_config.get("minibatch_size", 256)),
    )
    agent = PPOAgent(model, ppo_config, device)

    global_step = 0
    start_time = time.perf_counter()
    run_name = args.run_name or time.strftime("ppo-%Y%m%d-%H%M%S")
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        global_step = int(checkpoint.get("global_step", 0))

    episode_returns: list[float] = []
    episode_lengths: list[int] = []
    pending_returns = np.zeros(num_envs, dtype=np.float32)
    pending_lengths = np.zeros(num_envs, dtype=np.int64)

    while global_step < total_timesteps:
        rollout_steps = min(
            num_steps,
            int(np.ceil((total_timesteps - global_step) / num_envs)),
        )
        buffer = RolloutBuffer(
            num_steps=rollout_steps,
            num_envs=num_envs,
            observation_space=envs.single_observation_space,
            action_dim=len(macro_nvec),
            device=device,
        )
        last_rollout_dones = np.zeros(num_envs, dtype=np.float32)

        for _ in range(rollout_steps):
            torch_observations = tensors_to_device(observations, device)
            with torch.no_grad():
                actions, log_probs, values = model.get_action(torch_observations)
            numpy_actions = actions.detach().cpu().numpy()
            next_observations, rewards, terminated, truncated, infos = envs.step(numpy_actions)
            dones = np.logical_or(terminated, truncated)
            last_rollout_dones = dones.astype(np.float32)

            buffer.add(
                torch_observations,
                actions.detach(),
                log_probs.detach(),
                torch.as_tensor(rewards, dtype=torch.float32, device=device),
                torch.as_tensor(dones, dtype=torch.float32, device=device),
                values.detach(),
            )

            pending_returns += rewards
            pending_lengths += 1
            for env_index, done in enumerate(dones):
                if done:
                    episode_returns.append(float(pending_returns[env_index]))
                    episode_lengths.append(int(pending_lengths[env_index]))
                    pending_returns[env_index] = 0.0
                    pending_lengths[env_index] = 0

            observations = next_observations
            global_step += num_envs
            if global_step >= total_timesteps:
                break

        next_observations = tensors_to_device(observations, device)
        with torch.no_grad():
            _, _, last_values = model(next_observations)
        last_dones = torch.as_tensor(
            last_rollout_dones,
            dtype=torch.float32,
            device=device,
        )
        metrics = agent.update(buffer, last_values=last_values, last_dones=last_dones)

        mean_return = (
            float(np.mean(episode_returns[-100:]))
            if episode_returns
            else 0.0
        )
        mean_length = (
            float(np.mean(episode_lengths[-100:]))
            if episode_lengths
            else 0.0
        )
        elapsed = time.perf_counter() - start_time
        print(
            f"[{run_name}] step={global_step} "
            f"return={mean_return:.3f} length={mean_length:.1f} "
            f"policy_loss={metrics['policy_loss']:.4f} "
            f"value_loss={metrics['value_loss']:.4f} "
            f"elapsed={elapsed:.1f}s"
        )

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": agent.optimizer.state_dict(),
            "global_step": global_step,
            "environment": env_config,
            "training": train_config,
            "observation_space": envs.single_observation_space,
            "action_dim": macro_nvec,
        }
        torch.save(checkpoint, args.checkpoint_dir / "latest.pt")

    envs.close()
    print(f"Training complete. Checkpoint: {args.checkpoint_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
