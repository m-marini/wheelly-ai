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
import pytest

from wheelly_ai.env.controller import HeadActionType
from wheelly_ai.env.behavior import Behavior, HeadBehaviorType
from wheelly_ai.env.env import WheellyEnv


def create_env(**kwargs) -> WheellyEnv:
    env = WheellyEnv(
        num_obstacles=0,
        num_aruco_markers=1,
        goal_marker_id=None,
        **kwargs,
    )
    env.reset(seed=7)
    env.state = np.array([4.0, 4.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return env


def test_look_straight_maps_to_low_level_head_command():
    env = create_env()

    assert HeadBehaviorType.CONTINUE.value == 0
    assert HeadBehaviorType.LOOK_STRAIGHT.value != 0
    env.set_head_action(HeadBehaviorType.LOOK_STRAIGHT)

    assert env.head_behavior == HeadBehaviorType.LOOK_STRAIGHT
    assert env.controller.head_command_type == HeadActionType.ROTATE_HEAD_RELATIVE
    assert env.controller.head_target_angle == 0.0
    env.close()


def test_continue_head_refreshes_watchdog_without_restarting_behavior():
    env = create_env(head_behavior_min_duration=1.0)
    env.set_head_action(HeadBehaviorType.LOOK_STRAIGHT)
    target_angle = env.controller.head_target_angle
    started_at = env.behavior._head_behavior_started_at
    env.robot_time = 0.25
    env.watchdog_triggered = True

    env.set_head_action("continue")

    assert env.head_behavior is HeadBehaviorType.LOOK_STRAIGHT
    assert env.head_behavior_done is False
    assert env.behavior._head_behavior_started_at == started_at
    assert env.behavior.last_head_behavior is HeadBehaviorType.LOOK_STRAIGHT
    assert env.behavior.last_head_behavior_status == "RUNNING"
    assert env.controller.head_target_angle == target_angle
    assert env.last_command_time == env.robot_time
    assert env.watchdog_triggered is False
    env.close()


def test_step_command_stops_when_head_behavior_completes():
    env = create_env(
        inference_period=2.0,
        head_behavior_min_duration=3.0,
    )
    env.set_head_action(HeadBehaviorType.LOOK_STRAIGHT)

    _, _, _, _, info = env.step_command(until_behavior_event=True)

    assert info["head_behavior_event"] is True
    assert info["head_behavior_done"] is True
    assert info["sim_time"] < env.inference_period
    env.close()


def test_last_head_behavior_and_status_remain_after_low_level_command():
    env = create_env()

    env.set_head_action(HeadBehaviorType.LOOK_STRAIGHT)
    assert env.behavior.last_head_behavior_status == "RUNNING"

    env.set_head_command(HeadActionType.ROTATE_HEAD_RELATIVE, rel_angle=0.1)

    assert env.head_behavior is None
    assert env.behavior.last_head_behavior is HeadBehaviorType.LOOK_STRAIGHT
    assert env.behavior.last_head_behavior_status == "CANCELLED"
    env.close()


def test_nearest_marker_actions_filter_front_and_rear_hemispheres():
    env = create_env()
    env.detected_aruco_memory = {
        1: {"x": 5.0, "y": 4.0},
        2: {"x": 6.0, "y": 4.0},
        3: {"x": 3.0, "y": 4.0},
        4: {"x": 3.5, "y": 4.0},
        5: {"x": 4.1, "y": 4.0},
        6: {"x": 3.9, "y": 4.0},
    }

    env.set_head_action(HeadBehaviorType.LOOK_FRONT_NEAREST_MARKER)
    assert np.allclose(env.controller.target_head_point, [5.0, 4.0])
    assert env.controller.use_rear_head is False

    env.robot_time += env.head_behavior_min_duration
    env.set_head_action(HeadBehaviorType.LOOK_REAR_NEAREST_MARKER)
    assert np.allclose(env.controller.target_head_point, [3.5, 4.0])
    assert env.controller.use_rear_head is True
    env.close()


def test_nearest_obstacle_uses_known_occupancy_beyond_min_distance():
    env = create_env(minimum_marker_distance=0.3)
    env.mapper.log_odds.fill(0.0)
    resolution = env.mapper.resolution
    robot_ix = int(np.floor(env.state[0] / resolution))
    robot_iy = int(np.floor(env.state[1] / resolution))
    front_cell = (robot_ix + 3, robot_iy)
    rear_cell = (robot_ix - 2, robot_iy)
    env.mapper.log_odds[robot_ix, robot_iy] = 2.0
    env.mapper.log_odds[robot_ix - 1, robot_iy] = 2.0
    env.mapper.log_odds[front_cell] = 2.0
    env.mapper.log_odds[rear_cell] = 2.0

    env.set_head_action(HeadBehaviorType.LOOK_FRONT_NEAREST_OBSTACLE)
    assert np.allclose(
        env.controller.target_head_point,
        [(front_cell[0] + 0.5) * resolution, (front_cell[1] + 0.5) * resolution],
    )

    env.robot_time += env.head_behavior_min_duration
    env.set_head_action(HeadBehaviorType.LOOK_REAR_NEAREST_OBSTACLE)
    assert np.allclose(
        env.controller.target_head_point,
        [(rear_cell[0] + 0.5) * resolution, (rear_cell[1] + 0.5) * resolution],
    )
    env.close()


def test_nearest_unknown_action_uses_frontiers_from_slam_map():
    env = create_env()
    env.mapper.log_odds.fill(0.0)
    resolution = env.mapper.resolution
    robot_ix = int(np.floor(env.state[0] / resolution))
    robot_iy = int(np.floor(env.state[1] / resolution))
    env.mapper.log_odds[robot_ix + 2, robot_iy] = -2.0
    env.mapper.log_odds[robot_ix - 2, robot_iy] = -2.0

    env.set_head_action(HeadBehaviorType.LOOK_FRONT_NEAREST_UNKNOWN)
    front_target = env.controller.target_head_point
    assert np.isclose(front_target[0], (robot_ix + 1.5) * resolution)
    assert front_target[0] > env.state[0]

    env.robot_time += env.head_behavior_min_duration
    env.set_head_action(HeadBehaviorType.LOOK_REAR_NEAREST_UNKNOWN)
    rear_target = env.controller.target_head_point
    assert np.isclose(rear_target[0], (robot_ix - 0.5) * resolution)
    assert rear_target[0] < env.state[0]
    env.close()


def test_full_scan_steps_five_degrees_and_waits_for_configured_lidar_samples():
    env = create_env(scan_lidar_samples=2)

    assert isinstance(env.behavior, Behavior)
    env.set_head_action(HeadBehaviorType.SCAN_FULL)
    scan_angles = env.behavior._head_scan_angles.copy()
    assert np.isclose(scan_angles[0], -env.physics.max_head_angle)
    assert np.isclose(scan_angles[-1], -env.physics.max_head_angle)
    turn_index = int(np.argmax(scan_angles))
    assert np.allclose(np.diff(scan_angles[: turn_index + 1]), np.deg2rad(5.0))
    assert np.allclose(np.diff(scan_angles[turn_index:]), np.deg2rad(-5.0))

    env.behavior.record_head_scan_lidar_sample()
    assert env.behavior._head_scan_index == 0
    env.set_head_action(HeadBehaviorType.SCAN_FULL)
    assert env.behavior._head_scan_index == 0

    for next_index in range(1, len(scan_angles)):
        env.behavior.record_head_scan_lidar_sample()
        env.behavior.record_head_scan_lidar_sample()
        assert env.behavior._head_scan_index == next_index
        assert np.isclose(env.controller.head_target_angle, scan_angles[next_index])

    env.behavior.record_head_scan_lidar_sample()
    env.behavior.record_head_scan_lidar_sample()
    assert env.head_behavior_done is True
    assert env.behavior._head_scan_index == len(scan_angles)
    env.close()


def test_non_scan_head_action_completes_after_required_lidar_samples():
    env = create_env(
        scan_lidar_samples=2,
        inference_period=0.2,
        head_behavior_min_duration=1.5,
    )
    env.set_head_action(HeadBehaviorType.LOOK_STRAIGHT)

    env.step_command()

    assert env.behavior._head_behavior_lidar_samples == 2
    assert env.head_behavior_done is True
    assert env.robot_time < env.head_behavior_min_duration

    env.set_head_action(HeadBehaviorType.SCAN_FULL)
    assert env.head_behavior == HeadBehaviorType.SCAN_FULL
    env.close()


def test_head_behavior_ignores_requests_only_while_running_and_committed():
    env = create_env(
        inference_period=0.5,
        scan_lidar_samples=2,
        head_behavior_min_duration=1.5,
    )
    env.set_head_action(HeadBehaviorType.SCAN_FULL)
    env.set_head_action(HeadBehaviorType.LOOK_STRAIGHT)
    assert env.head_behavior == HeadBehaviorType.SCAN_FULL

    env.step_command()
    env.set_head_action(HeadBehaviorType.LOOK_STRAIGHT)
    assert env.head_behavior == HeadBehaviorType.SCAN_FULL
    assert env.head_behavior_done is False

    env.step_command()
    env.set_head_action(HeadBehaviorType.LOOK_STRAIGHT)
    assert env.head_behavior == HeadBehaviorType.SCAN_FULL

    env.step_command()
    env.set_head_action(HeadBehaviorType.LOOK_STRAIGHT)
    assert env.head_behavior == HeadBehaviorType.LOOK_STRAIGHT
    assert env.behavior._head_behavior_started_at == pytest.approx(1.5)
    env.close()


def test_full_scan_advances_only_after_lidar_samples_at_reached_angle():
    env = create_env(scan_lidar_samples=2, inference_period=0.2)
    env.state[5] = -env.physics.max_head_angle
    env.set_head_action(HeadBehaviorType.SCAN_FULL)

    _, _, _, _, info = env.step_command()

    assert env.behavior._head_scan_index == 1
    assert np.isclose(env.controller.head_target_angle, np.deg2rad(-60.0))
    assert info["head_behavior"] == HeadBehaviorType.SCAN_FULL.name
    assert info["head_behavior_done"] is False
    env.close()


def test_full_scan_continues_while_the_chassis_moves():
    env = create_env()
    env.set_movement_command("move_to_point", target_xy=(8.0, 4.0))
    env.set_head_action(HeadBehaviorType.SCAN_FULL)

    _, _, _, _, info = env.step_command()

    assert env.head_behavior == HeadBehaviorType.SCAN_FULL
    assert env.behavior._head_scan_index > 0
    assert info["watchdog_triggered"] is False
    env.close()


def test_missing_known_target_raises_value_error():
    env = create_env()

    with pytest.raises(ValueError, match="No perceived known marker"):
        env.set_head_action(HeadBehaviorType.LOOK_FRONT_NEAREST_MARKER)

    env.close()
