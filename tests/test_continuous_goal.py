# Copyright (c) 2026 Marco Marini, marco.marini@mmarini.org
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import numpy as np

from wheelly_ai.env.env import WheellyEnv
from wheelly_ai.env.controller import (
    HeadActionType,
    MovementActionController,
    MovementActionType,
    RobotActionController,
)
from wheelly_ai.env.physics import RobotPhysics


def test_continuous_action_step_does_not_require_discrete_controller():
    env = WheellyEnv(num_obstacles=0, num_aruco_markers=1, max_steps=20)
    env.reset(seed=7)

    observation, reward, terminated, truncated, info = env.step(
        np.array([0.0, 0.0, 0.0], dtype=np.float32)
    )

    assert observation["lidar"].shape == (2, 3)
    assert isinstance(reward, float)
    assert terminated is False
    assert truncated is False
    assert info["inference_step"] == 1
    env.close()


def test_reaching_marker_relocates_it_without_ending_episode():
    env = WheellyEnv(
        num_obstacles=0,
        num_aruco_markers=1,
        goal_marker_id=10,
        goal_reached_radius=0.25,
        max_steps=20,
    )
    env.reset(
        seed=11,
        options={"aruco_markers": np.array([[10, 1.55, 1.55]], dtype=np.float32)},
    )

    _, reward, terminated, truncated, info = env.step(
        np.array([0.0, 0.0, 0.0], dtype=np.float32)
    )

    goal_marker = next(row for row in env.aruco_markers if int(row[0]) == 10)
    old_goal = np.array([1.55, 1.55], dtype=np.float32)

    assert np.linalg.norm(goal_marker[1:] - old_goal) > 0.25
    assert np.array_equal(env.goal, goal_marker[1:])
    assert reward > 0.0
    assert info["goals_reached"] == 1
    assert info["goal_reached"] is True
    assert info["relocated_marker_position"] is not None
    assert terminated is False
    assert truncated is False
    env.close()


def test_continuous_action_shape_is_validated():
    env = WheellyEnv(num_obstacles=0)
    env.reset(seed=3)

    try:
        env.step(np.array([0.0, 0.0], dtype=np.float32))
    except ValueError as error:
        assert "shape (3,)" in str(error)
    else:
        raise AssertionError("Invalid continuous action was accepted")
    finally:
        env.close()


def test_movement_and_head_commands_remain_independent():
    env = WheellyEnv(num_obstacles=0)
    env.reset(seed=5)

    env.set_movement_command(
        "move_to_point",
        target_xy=np.array([8.0, 8.0], dtype=np.float32),
    )
    env.set_head_command(
        "rotate_head_relative",
        rel_angle=np.deg2rad(30.0),
    )

    assert env.controller.body_command_type.name == "MOVE_TO_POINT"
    assert env.controller.head_command_type.name == "ROTATE_HEAD_RELATIVE"

    env.controller.compute_action(env.state, dt=env.dt)
    assert env.controller.body_action_done is False
    assert env.controller.head_action_done is False
    env.close()


def test_controller_exposes_distinct_movement_and_head_controllers():
    env = WheellyEnv(num_obstacles=0)
    env.reset(seed=5)

    env.set_movement_command(
        "move_to_point",
        target_xy=np.array([8.0, 8.0], dtype=np.float32),
    )
    env.set_head_command(
        "rotate_head_relative",
        rel_angle=np.deg2rad(30.0),
    )

    assert env.controller.movement.command_type.name == "MOVE_TO_POINT"
    assert env.controller.head.command_type.name == "ROTATE_HEAD_RELATIVE"

    env.set_movement_command("halt")
    assert env.controller.movement.command_type.name == "HALT"
    assert env.controller.head.command_type.name == "ROTATE_HEAD_RELATIVE"
    env.close()


def test_halt_is_not_a_head_action():
    env = WheellyEnv(num_obstacles=0)
    env.reset(seed=5)

    try:
        env.set_head_command("halt")
    except ValueError as error:
        assert "not a head action" in str(error)
    else:
        raise AssertionError("HALT was accepted as a head action")
    finally:
        env.close()


def test_movement_and_head_action_types_are_separate():
    assert MovementActionType.HALT.name == "HALT"
    assert HeadActionType.ROTATE_HEAD_RELATIVE.name == "ROTATE_HEAD_RELATIVE"
    assert not hasattr(HeadActionType, "HALT")


def test_halt_controller_requests_zero_wheel_speeds():
    controller = RobotActionController(RobotPhysics())
    state = np.array([0.0, 0.0, 0.0, 0.1, 0.2, 0.0], dtype=np.float32)

    action, all_done = controller.compute_action(state)

    assert np.array_equal(action[:2], np.zeros(2, dtype=np.float32))
    assert all_done is False


def test_move_to_point_completes_inside_distance_tolerance():
    movement = MovementActionController(RobotPhysics())
    movement.set_move_to_point((1.0, 0.0))

    net_speed, yaw_speed, done = movement.compute(
        np.array([0.95, 0.0, 0.0, 0.2, 0.3, 0.0], dtype=np.float32)
    )

    assert net_speed == 0.0
    assert yaw_speed == 0.0
    assert done is True
    assert movement.action_done is True

    _, _, outside_done = movement.compute(
        np.array([0.89, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    assert outside_done is False


def test_move_to_point_speed_reaches_maximum_at_deceleration_distance():
    movement = MovementActionController(RobotPhysics())
    movement.set_move_to_point((0.0, 0.4))

    linear_speed, yaw_speed, done = movement.compute(np.zeros(6, dtype=np.float32))

    assert linear_speed == 1.0
    assert yaw_speed == 1.0
    assert done is False


def test_move_to_point_combines_distance_and_yaw_speed_setpoints():
    physics = RobotPhysics()
    controller = RobotActionController(physics)
    distance = 0.2
    heading_error = np.deg2rad(15.0)
    target = (
        distance * np.cos(heading_error),
        distance * np.sin(heading_error),
    )
    controller.set_move_to_point(target)

    action, done = controller.compute_action(np.zeros(6, dtype=np.float32))
    linear_speed = 0.5 * (action[0] + action[1])
    yaw_speed = (action[1] - action[0]) * physics.max_v / physics.wheel_track

    assert done is False
    assert np.isclose(linear_speed, 0.5, atol=1e-6)
    assert np.isclose(yaw_speed, 0.5 * physics.max_w, atol=1e-6)


def test_head_point_tracking_skips_rotation_inside_minimum_distance():
    physics = RobotPhysics()
    controller = RobotActionController(physics)
    controller.set_point_head_at((0.08, 0.2))

    action, done = controller.compute_action(np.zeros(6, dtype=np.float32))

    assert action[2] == 0.0
    assert controller.head_action_done is True
    assert done is True


def test_head_point_tracking_rotates_outside_minimum_distance():
    physics = RobotPhysics()
    controller = RobotActionController(physics)
    controller.set_point_head_at((0.08, 0.31))

    action, done = controller.compute_action(np.zeros(6, dtype=np.float32))

    assert action[2] > 0.0
    assert controller.head_action_done is False
    assert done is False


def test_head_point_tracking_does_not_rotate_the_body():
    physics = RobotPhysics()
    controller = RobotActionController(physics)
    controller.set_point_head_at((0.08, 1.0))

    action, done = controller.compute_action(np.zeros(6, dtype=np.float32))

    assert np.array_equal(action[:2], np.zeros(2, dtype=np.float32))
    assert action[2] > 0.0
    assert controller.body_command_type is MovementActionType.HALT
    assert done is False


def test_head_point_tracking_completes_at_mechanical_limit_for_unreachable_target():
    physics = RobotPhysics()
    controller = RobotActionController(physics)
    controller.set_point_head_at((-1.0, 0.0))
    turning_action, turning_done = controller.compute_action(np.zeros(6, dtype=np.float32))
    state = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, -physics.max_head_angle],
        dtype=np.float32,
    )

    action, done = controller.compute_action(state)

    assert turning_action[2] == -1.0
    assert turning_done is False
    assert action[2] == 0.0
    assert controller.head_action_done is True
    assert done is True


def test_rotation_completes_inside_angle_tolerance_even_while_turning():
    movement = MovementActionController(RobotPhysics(), angle_tolerance=0.1)
    movement.set_rotate_to_angle(0.0)
    state = np.array([0.0, 0.0, -0.05, 0.0, 0.3, 0.0], dtype=np.float32)

    net_speed, yaw_speed, done = movement.compute(state)

    assert net_speed == 0.0
    assert yaw_speed == 0.0
    assert done is True


def test_default_rotation_completion_tolerance_is_five_degrees():
    movement = MovementActionController(RobotPhysics())
    movement.set_rotate_to_angle(0.0)

    _, speed_within_tolerance, done_within_tolerance = movement.compute(
        np.array([0.0, 0.0, -np.deg2rad(4.0), 0.0, 0.0, 0.0], dtype=np.float32)
    )
    _, speed_outside_tolerance, done_outside_tolerance = movement.compute(
        np.array([0.0, 0.0, -np.deg2rad(6.0), 0.0, 0.0, 0.0], dtype=np.float32)
    )

    assert done_within_tolerance is True
    assert speed_within_tolerance == 0.0
    assert done_outside_tolerance is False
    assert speed_outside_tolerance > 0.0


def test_rotation_speed_is_proportional_and_capped():
    max_speed_error = np.deg2rad(30.0)
    movement = MovementActionController(
        RobotPhysics(),
        angle_tolerance=0.01,
        max_yaw_speed_error=max_speed_error,
    )
    movement.set_rotate_to_angle(0.0)

    _, proportional_speed, done = movement.compute(
        np.array([0.0, 0.0, -max_speed_error / 2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    _, speed_at_threshold, _ = movement.compute(
        np.array([0.0, 0.0, -max_speed_error, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    _, capped_speed, _ = movement.compute(
        np.array([0.0, 0.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    )

    assert done is False
    assert np.isclose(proportional_speed, 0.5, atol=1e-6)
    assert np.isclose(speed_at_threshold, 1.0, atol=1e-6)
    assert capped_speed == 1.0