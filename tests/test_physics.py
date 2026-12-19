import numpy as np

from wheelly_ai.env.physics import RobotPhysics


def test_step_blocks_wheels_below_friction_threshold():
    physics = RobotPhysics(friction_threshold=0.2)
    state = np.zeros(6, dtype=np.float32)

    next_state = physics.step(
        state,
        np.array([0.1, 0.1, 0.0], dtype=np.float32),
        dt=0.1,
    )

    assert next_state[3] == 0.0
    assert next_state[4] == 0.0
    assert np.array_equal(next_state[:3], state[:3])


def test_step_moves_wheels_at_or_above_friction_threshold():
    physics = RobotPhysics(friction_threshold=0.2)
    state = np.zeros(6, dtype=np.float32)

    next_state = physics.step(
        state,
        np.array([0.2, 0.2, 0.0], dtype=np.float32),
        dt=0.1,
    )

    assert next_state[3] > 0.0
