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


def test_step_moves_wheels_when_required_force_exceeds_friction_threshold():
    physics = RobotPhysics(friction_threshold=0.2)
    state = np.zeros(6, dtype=np.float32)

    next_state = physics.step(
        state,
        np.array([0.3, 0.3, 0.0], dtype=np.float32),
        dt=0.1,
    )

    assert next_state[3] > 0.0


def test_step_tracks_wheel_speed_setpoints_when_torque_is_sufficient():
    physics = RobotPhysics(friction_threshold=0.0)
    state = np.zeros(6, dtype=np.float32)
    action = np.array([0.2, 0.2, 0.0], dtype=np.float32)

    next_state = physics.step(state, action, dt=0.1)

    assert np.isclose(next_state[3], 0.2 * physics.max_v, atol=1e-6)
    assert np.isclose(next_state[4], 0.0, atol=1e-6)


def test_step_limits_motor_torque_to_physical_maximum():
    physics = RobotPhysics(max_wheel_force=0.1, friction_threshold=0.0)
    state = np.zeros(6, dtype=np.float32)

    next_state = physics.step(
        state,
        np.array([1.0, 1.0, 0.0], dtype=np.float32),
        dt=0.1,
    )

    expected_speed = (2.0 * physics.max_wheel_force / physics.mass) * 0.1
    assert np.isclose(physics.max_wheel_torque, 0.1 * physics.wheel_radius)
    assert np.isclose(next_state[3], expected_speed, atol=1e-6)
