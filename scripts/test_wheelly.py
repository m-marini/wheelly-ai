from wheelly_ai.env.wheelly_env import WheellyEnv

env = WheellyEnv(render_mode='human')
obs, _ = env.reset()
for _ in range(300):
    obs, r, term, trunc, _ = env.step(env.action_space.sample())
    if term or trunc:
        obs, _ = env.reset()
env.close()
