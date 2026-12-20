import numpy as np
import torch

from wheelly_ai.agents import PPOAgent, PPOConfig, RolloutBuffer
from wheelly_ai.env import WheellyEnv
from wheelly_ai.models import WheellyActorCritic


def test_actor_critic_processes_wheelly_observation():
    env = WheellyEnv(world_size=14.0, num_obstacles=2, num_aruco_markers=2)
    observation, _ = env.reset(seed=7)
    model = WheellyActorCritic(env.observation_space, action_dim=(16, 9))
    batch = {
        name: torch.as_tensor(value, dtype=torch.float32).unsqueeze(0)
        for name, value in observation.items()
    }

    action, log_prob, value = model.get_action(batch)

    assert action.shape == (1, 2)
    assert log_prob.shape == (1,)
    assert value.shape == (1,)
    assert torch.isfinite(action).all()
    assert torch.isfinite(log_prob).all()
    assert torch.isfinite(value).all()


def test_rollout_buffer_and_ppo_update():
    env = WheellyEnv(world_size=10.0, num_obstacles=1, num_aruco_markers=1)
    observation, _ = env.reset(seed=11)
    model = WheellyActorCritic(env.observation_space, action_dim=(16, 9))
    agent = PPOAgent(model, PPOConfig(minibatch_size=8, update_epochs=1), torch.device("cpu"))
    buffer = RolloutBuffer(
        num_steps=4,
        num_envs=1,
        observation_space=env.observation_space,
        action_dim=2,
        device=torch.device("cpu"),
    )

    for step in range(4):
        batch = {
            name: torch.as_tensor(value, dtype=torch.float32).unsqueeze(0)
            for name, value in observation.items()
        }
        action, log_prob, value = model.get_action(batch)
        macro_action = action.squeeze(0).detach().cpu().numpy().astype(np.int64)
        observation, reward, terminated, truncated, _ = env.step(macro_action)
        buffer.add(
            batch,
            action.detach(),
            log_prob.detach(),
            torch.tensor([reward], dtype=torch.float32),
            torch.tensor([float(terminated or truncated)], dtype=torch.float32),
            value.detach(),
        )

    metrics = agent.update(
        buffer,
        last_values=torch.zeros(1),
        last_dones=torch.tensor([float(False)]),
    )

    assert set(metrics) == {"policy_loss", "value_loss", "entropy"}
    assert all(np.isfinite(value) for value in metrics.values())
