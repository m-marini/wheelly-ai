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

from wheelly_ai.env.env import WheellyEnv
from wheelly_ai.env.controller import (
    HeadActionType,
    MovementActionController,
    MovementActionType,
    RobotActionController,
)
from wheelly_ai.env.behavior import HeadBehaviorType, MovementBehaviourType
from wheelly_ai.env.physics import RobotPhysics


def test_aruco_markers_have_visible_configurable_obstacle_supports():
    for obstacle_size, size_config in (
        (0.3, {}),
        (0.45, {"aruco_obstacle_size": 0.45}),
    ):
        env = WheellyEnv(
            world_size=10.0,
            num_obstacles=0,
            num_aruco_markers=2,
            goal_marker_id=None,
            **size_config,
        )
        env.reset(seed=19)
        initial_position = env.state[:2].copy()

        assert env.aruco_obstacle_size == obstacle_size
        assert env.obstacles.shape == (2, 4)
        assert len(env.aruco_obstacle_indices) == len(env.aruco_markers) == 2
        assert not env.physics.check_collision(
            float(initial_position[0]),
            float(initial_position[1]),
            env.obstacles,
            env.world_size,
        )

        for marker in env.aruco_markers:
            marker_id = int(marker[0])
            obstacle = env.obstacles[env.aruco_obstacle_indices[marker_id]]
            normal = env.aruco_obstacle_normals[marker_id]
            np.testing.assert_allclose(
                obstacle[2:] - obstacle[:2],
                [obstacle_size, obstacle_size],
                atol=1e-6,
            )
            np.testing.assert_allclose(
                marker[1:] - (obstacle[:2] + obstacle[2:]) / 2.0,
                normal * (obstacle_size / 2.0 + 1e-3),
                atol=1e-6,
            )

            robot_position = marker[1:] + normal
            heading = float(np.arctan2(-normal[1], -normal[0]))
            detections = env.sensors.detect_aruco(
                float(robot_position[0]),
                float(robot_position[1]),
                heading,
                0.0,
                marker.reshape(1, 3),
                obstacle.reshape(1, 4),
            )
            assert [item[0] for item in detections] == [marker_id]
        env.close()


def test_grid_observation_contains_only_occupancy():
    env = WheellyEnv(num_obstacles=0)
    observation, _ = env.reset(seed=7)
    grid = observation["grid"]
    expected_occupancy = env.mapper.get_egocentric_patch(
        *env.state[:3],
        patch_size=env.sensors.grid_size,
    )

    assert grid.shape == (1, env.sensors.grid_size, env.sensors.grid_size)
    assert env.observation_space["grid"].contains(grid)
    np.testing.assert_array_equal(grid[0], expected_occupancy)

    env.goal = env.goal + np.array([1.0, -1.0], dtype=np.float32)
    np.testing.assert_array_equal(
        env._compute_discovered_grid(
            float(env.state[0]),
            float(env.state[1]),
            float(env.state[2]),
        ),
        grid,
    )
    oracle_grid = env.sensors.compute_local_grid(
        float(env.state[0]),
        float(env.state[1]),
        float(env.state[2]),
        env.obstacles,
        env.world_size,
    )
    assert oracle_grid.shape == grid.shape
    env.close()


def test_macro_action_step_dispatches_movement_and_head_behaviors():
    env = WheellyEnv(num_obstacles=0, num_aruco_markers=1, max_steps=20)
    env.reset(seed=7)

    observation, reward, terminated, truncated, info = env.step(
        np.array([0, 0], dtype=np.int64)
    )

    assert observation["lidar"].shape == (2, 3)
    assert isinstance(reward, float)
    assert terminated is False
    assert truncated is False
    assert info["inference_step"] == 1
    env.close()


def test_motion_block_memory_duration_defaults_to_five_minutes_and_is_configurable():
    default_env = WheellyEnv(num_obstacles=0)
    assert default_env.motion_block_memory_duration == 300.0
    assert default_env.mapper.motion_block_memory_duration == 300.0
    default_env.close()

    custom_env = WheellyEnv(num_obstacles=0, motion_block_memory_duration=12.0)
    assert custom_env.motion_block_memory_duration == 12.0
    assert custom_env.mapper.motion_block_memory_duration == 12.0
    custom_env.close()


def test_aruco_memory_encodes_robot_relative_bearing_and_distance():
    env = WheellyEnv(
        world_size=10.0,
        num_obstacles=0,
        num_aruco_markers=2,
        goal_marker_id=None,
    )
    env.reset(seed=5)
    env.state[:3] = [2.0, 3.0, np.pi / 2.0]
    env.detected_aruco_memory = {
        7: {"id": 7, "x": 4.0, "y": 3.0, "last_seen_time": 4.0}
    }

    memory = env.get_aruco_memory_obs(sim_time=4.0)

    assert memory.shape == (2, 6)
    np.testing.assert_allclose(
        memory[0],
        [1.0, 7.0 / 50.0, -1.0, 0.0, 2.0 / (10.0 * np.sqrt(2.0)), 1.0],
        atol=1e-6,
    )
    np.testing.assert_array_equal(memory[1], np.zeros(6, dtype=np.float32))
    assert env.observation_space["aruco_memory"].contains(memory)
    env.close()


def test_telemetry_contains_one_hot_macro_actions_and_commitment_status():
    env = WheellyEnv(num_obstacles=0, goal_marker_id=None)
    env.reset(seed=5)
    env.state[5] = np.pi / 6.0
    env.set_movement_behavior(MovementBehaviourType.MICRO_ROTATE_LEFT)
    env.set_head_action(HeadBehaviorType.LOOK_STRAIGHT)

    telemetry = env._sample_fresh_telemetry()
    movement_actions = [
        action
        for action in MovementBehaviourType
        if action != MovementBehaviourType.CONTINUE
    ]
    head_actions = [
        action for action in HeadBehaviorType if action != HeadBehaviorType.CONTINUE
    ]
    movement_one_hot_start = 33
    head_one_hot_start = movement_one_hot_start + len(movement_actions)
    status_start = head_one_hot_start + len(head_actions)

    assert telemetry.shape == (60,)
    np.testing.assert_allclose(
        telemetry[2:4],
        [np.sin(np.pi / 6.0), np.cos(np.pi / 6.0)],
    )
    assert telemetry[movement_one_hot_start + movement_actions.index(
        MovementBehaviourType.MICRO_ROTATE_LEFT
    )] == 1.0
    assert telemetry[head_one_hot_start + head_actions.index(
        HeadBehaviorType.LOOK_STRAIGHT
    )] == 1.0
    np.testing.assert_array_equal(telemetry[status_start:], [0.0, 1.0, 0.0, 1.0])
    assert env.observation_space["telemetry"].contains(telemetry)

    env.robot_time = env.movement_behavior_min_duration
    env.behavior.movement_behavior_done = True
    env.behavior.head_behavior_done = True
    telemetry = env._sample_fresh_telemetry()
    np.testing.assert_array_equal(telemetry[status_start:], [1.0, 0.0, 1.0, 0.0])
    env.close()


def test_controller_telemetry_one_hots_and_target_geometry():
    env = WheellyEnv(
        world_size=10.0,
        num_obstacles=0,
        goal_marker_id=None,
    )
    env.reset(seed=5)
    env.state[:3] = [2.0, 3.0, np.pi / 2.0]
    env.controller.set_head_relative_angle(np.pi / 6.0)
    env.controller.set_rotate_to_angle(np.pi)

    telemetry = env.controller.get_telemetry_vector(env.state, env.world_size)
    np.testing.assert_array_equal(telemetry[:3], [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(telemetry[3:5], [1.0, 0.0])
    np.testing.assert_array_equal(telemetry[5:9], [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(telemetry[9:13], [0.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(
        telemetry[15:17],
        [np.sin(np.pi / 6.0), np.cos(np.pi / 6.0)],
    )
    np.testing.assert_allclose(telemetry[17:20], np.zeros(3))
    np.testing.assert_allclose(telemetry[20:22], [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(telemetry[22:25], np.zeros(3))

    env.controller.set_move_to_point((2.0, 5.0))
    env.controller.set_point_head_at((4.0, 3.0))
    telemetry = env.controller.get_telemetry_vector(env.state, env.world_size)
    distance_norm = 2.0 / (10.0 * np.sqrt(2.0))
    np.testing.assert_array_equal(telemetry[:3], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(telemetry[3:5], [0.0, 1.0])
    np.testing.assert_allclose(
        telemetry[17:20],
        [-1.0, 0.0, distance_norm],
        atol=1e-6,
    )
    np.testing.assert_allclose(telemetry[20:22], np.zeros(2))
    np.testing.assert_allclose(
        telemetry[22:25],
        [0.0, 1.0, distance_norm],
        atol=1e-6,
    )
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
        options={"aruco_markers": np.array([[10, 4.0, 4.0]], dtype=np.float32)},
    )
    goal_marker = next(row for row in env.aruco_markers if int(row[0]) == 10)
    support_index = env.aruco_obstacle_indices[10]
    original_support = env.obstacles[support_index].copy()
    support_normal = env.aruco_obstacle_normals[10]
    env.state[:2] = goal_marker[1:] + support_normal * 0.2

    _, reward, terminated, truncated, info = env.step(
        np.array([0, 0], dtype=np.int64)
    )

    goal_marker = next(row for row in env.aruco_markers if int(row[0]) == 10)
    old_goal = np.array([4.0, 4.0], dtype=np.float32)

    assert np.linalg.norm(goal_marker[1:] - old_goal) > 0.25
    assert np.array_equal(env.goal, goal_marker[1:])
    assert not np.array_equal(env.obstacles[support_index], original_support)
    np.testing.assert_allclose(
        env.obstacles[support_index, 2:] - env.obstacles[support_index, :2],
        [0.3, 0.3],
        atol=1e-6,
    )
    assert reward > 0.0
    assert info["goals_reached"] == 1
    assert info["goal_reached"] is True
    assert info["relocated_marker_position"] is not None
    assert terminated is False
    assert truncated is False
    env.close()


def test_macro_action_shape_is_validated():
    env = WheellyEnv(num_obstacles=0)
    env.reset(seed=3)

    assert env.action_space.nvec.tolist() == [16, 9]
    try:
        env.step(np.array([0.0, 0.0, 0.0], dtype=np.float32))
    except ValueError as error:
        assert "shape (2,)" in str(error)
    else:
        raise AssertionError("Invalid macro action was accepted")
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


def test_micro_rotation_behaviors_use_default_relative_angle():
    env = WheellyEnv(num_obstacles=0)
    env.reset(seed=5)
    env.state[2] = np.deg2rad(35.0)

    env.set_movement_behavior("micro_rotate_left")
    assert np.isclose(env.controller.body_target_angle, np.deg2rad(45.0))
    assert env.controller.body_command_type is MovementActionType.ROTATE_TO_ANGLE
    assert env.movement_behavior is MovementBehaviourType.MICRO_ROTATE_LEFT

    env.state[2] = np.deg2rad(35.0)
    env.robot_time = env.movement_behavior_min_duration
    env.set_movement_behavior(MovementBehaviourType.MICRO_ROTATE_RIGHT)
    assert np.isclose(env.controller.body_target_angle, np.deg2rad(25.0))
    env.close()


def test_micro_rotation_angle_is_configurable_and_wraps_heading():
    env = WheellyEnv(num_obstacles=0, micro_rotation_angle=np.deg2rad(20.0))
    env.reset(seed=5)
    env.state[2] = np.deg2rad(170.0)

    env.set_movement_behavior("micro_rotate_left")

    assert np.isclose(env.controller.body_target_angle, np.deg2rad(-170.0))
    env.close()


def test_scan_rotation_behaviors_use_default_relative_angle():
    env = WheellyEnv(num_obstacles=0)
    env.reset(seed=5)
    env.state[2] = np.deg2rad(30.0)

    env.set_movement_behavior(MovementBehaviourType.SCAN_ROTATE_LEFT)
    assert np.isclose(env.controller.body_target_angle, np.deg2rad(150.0))

    env.robot_time = env.movement_behavior_min_duration
    env.state[2] = np.deg2rad(30.0)
    env.set_movement_behavior(MovementBehaviourType.SCAN_ROTATE_RIGHT)
    assert np.isclose(env.controller.body_target_angle, np.deg2rad(-90.0))
    env.close()


def test_scan_rotation_angle_is_configurable():
    env = WheellyEnv(num_obstacles=0, scan_rotation_angle=np.deg2rad(90.0))
    env.reset(seed=5)
    env.state[2] = np.deg2rad(30.0)

    env.set_movement_behavior(MovementBehaviourType.SCAN_ROTATE_LEFT)

    assert np.isclose(env.controller.body_target_angle, np.deg2rad(120.0))
    env.close()


def test_micro_translation_behaviors_use_default_distance():
    env = WheellyEnv(num_obstacles=0)
    env.reset(seed=5)
    env.state[:3] = [2.0, 3.0, np.pi / 2.0]

    env.set_movement_behavior(MovementBehaviourType.MICRO_FORWARD)
    assert env.controller.body_command_type is MovementActionType.MOVE_TO_POINT
    assert np.allclose(env.controller.target_point, [2.0, 3.3], atol=1e-6)
    assert env.controller.reverse is False

    env.robot_time = env.movement_behavior_min_duration
    env.set_movement_behavior(MovementBehaviourType.MICRO_BACKWARD)
    assert np.allclose(env.controller.target_point, [2.0, 2.7], atol=1e-6)
    assert env.controller.reverse is True
    env.close()


def test_micro_translation_distance_is_configurable():
    env = WheellyEnv(num_obstacles=0, micro_move_distance=0.5)
    env.reset(seed=5)
    env.state[:3] = [2.0, 3.0, 0.0]

    env.set_movement_behavior(MovementBehaviourType.MICRO_FORWARD)

    assert np.allclose(env.controller.target_point, [2.5, 3.0], atol=1e-6)
    env.close()


def test_rotate_to_nearest_known_marker_ignores_markers_below_minimum_distance():
    env = WheellyEnv(num_obstacles=0, minimum_marker_distance=0.5)
    env.reset(seed=5)
    env.state[:3] = [2.0, 3.0, 0.0]
    env.detected_aruco_memory = {
        1: {"x": 2.2, "y": 3.0},
        2: {"x": 2.0, "y": 3.4},
        3: {"x": 2.5, "y": 3.0},
        4: {"x": 2.0, "y": 4.0},
    }

    env.set_movement_behavior(MovementBehaviourType.ROTATE_TO_NEAREST_MARKER)

    assert env.controller.body_command_type is MovementActionType.ROTATE_TO_ANGLE
    assert np.isclose(env.controller.body_target_angle, 0.0)
    env.close()


def test_rotate_to_nearest_known_marker_requires_one_beyond_minimum_distance():
    env = WheellyEnv(num_obstacles=0, minimum_marker_distance=0.5)
    env.reset(seed=5)
    env.state[:3] = [2.0, 3.0, 0.0]
    env.detected_aruco_memory = {
        1: {"x": 2.2, "y": 3.0},
    }

    with pytest.raises(ValueError, match="at least 0.500 m away"):
        env.set_movement_behavior(MovementBehaviourType.ROTATE_TO_NEAREST_MARKER)
    env.close()


def test_rotate_rear_to_nearest_known_marker_points_robot_backwards_at_marker():
    env = WheellyEnv(num_obstacles=0, minimum_marker_distance=0.5)
    env.reset(seed=5)
    env.state[:3] = [2.0, 3.0, 0.0]
    env.detected_aruco_memory = {
        1: {"x": 2.2, "y": 3.0},
        2: {"x": 3.0, "y": 4.0},
        3: {"x": 4.0, "y": 3.0},
    }

    env.set_movement_behavior(MovementBehaviourType.ROTATE_REAR_TO_NEAREST_MARKER)

    assert env.controller.body_command_type is MovementActionType.ROTATE_TO_ANGLE
    assert np.isclose(env.controller.body_target_angle, -3.0 * np.pi / 4.0)
    env.close()


def test_rotate_front_and_rear_to_nearest_obstacle_ignores_close_cells():
    env = WheellyEnv(num_obstacles=0, minimum_marker_distance=0.3)
    env.reset(seed=5)
    env.state[:3] = [4.0, 4.0, 0.0]
    env.mapper.log_odds.fill(0.0)
    resolution = env.mapper.resolution
    robot_ix = int(np.floor(env.state[0] / resolution))
    robot_iy = int(np.floor(env.state[1] / resolution))
    env.mapper.log_odds[robot_ix, robot_iy] = 2.0
    env.mapper.log_odds[robot_ix + 2, robot_iy] = 2.0
    env.mapper.log_odds[robot_ix + 4, robot_iy] = 2.0

    env.set_movement_behavior(MovementBehaviourType.ROTATE_TO_NEAREST_OBSTACLE)

    obstacle = np.array(
        [(robot_ix + 2.5) * resolution, (robot_iy + 0.5) * resolution]
    )
    bearing = np.arctan2(obstacle[1] - env.state[1], obstacle[0] - env.state[0])
    assert env.controller.body_command_type is MovementActionType.ROTATE_TO_ANGLE
    assert np.isclose(env.controller.body_target_angle, bearing)

    env.behavior.update_movement_completion(action_done=True)
    env.set_movement_behavior(MovementBehaviourType.ROTATE_REAR_TO_NEAREST_OBSTACLE)
    assert np.isclose(env.controller.body_target_angle, bearing - np.pi)
    env.close()


def test_obstacle_rotation_requires_a_target_beyond_minimum_distance():
    env = WheellyEnv(num_obstacles=0, minimum_marker_distance=0.3)
    env.reset(seed=5)
    env.state[:3] = [4.0, 4.0, 0.0]
    env.mapper.log_odds.fill(0.0)
    resolution = env.mapper.resolution
    robot_ix = int(np.floor(env.state[0] / resolution))
    robot_iy = int(np.floor(env.state[1] / resolution))
    env.mapper.log_odds[robot_ix, robot_iy] = 2.0

    with pytest.raises(ValueError, match="mapped obstacle at least 0.300 m away"):
        env.set_movement_behavior(MovementBehaviourType.ROTATE_TO_NEAREST_OBSTACLE)
    env.close()


@pytest.mark.parametrize(
    ("navigation_marker_id", "expected_marker_id", "heading", "expected_reverse"),
    ((None, 2, np.pi, True), (7, 7, np.pi, True), (None, 2, 0.0, False)),
)
def test_move_to_nearest_marker_filters_by_optional_id_and_chooses_waypoint_half_plane(
    navigation_marker_id,
    expected_marker_id,
    heading,
    expected_reverse,
):
    env = WheellyEnv(
        num_obstacles=0,
        num_aruco_markers=0,
        goal_marker_id=None,
        navigation_marker_id=navigation_marker_id,
        path_minimum_goal_count=3,
        path_planner_seed=17,
    )
    env.reset(seed=5)
    env.state[:3] = [2.0, 2.0, heading]
    env.mapper.log_odds.fill(-2.0)
    env.detected_aruco_memory = {
        2: {"x": 2.8, "y": 2.0},
        7: {"x": 4.0, "y": 2.0},
    }

    env.set_movement_behavior(MovementBehaviourType.MOVE_TO_NEAREST_MARKER)

    path = env.behavior._movement_path
    expected_marker = env.detected_aruco_memory[expected_marker_id]
    assert env.movement_behavior is MovementBehaviourType.MOVE_TO_NEAREST_MARKER
    assert path is not None
    assert np.linalg.norm(path[-1] - [expected_marker["x"], expected_marker["y"]]) <= (
        env.navigation_goal_tolerance
    )
    assert env.controller.body_command_type is MovementActionType.MOVE_TO_POINT
    assert env.controller.reverse is expected_reverse
    env.close()


def test_move_to_nearest_marker_uses_configured_goal_tolerance():
    env = WheellyEnv(
        num_obstacles=0,
        num_aruco_markers=0,
        goal_marker_id=None,
        goal_reached_radius=0.05,
        navigation_goal_tolerance=0.3,
        path_minimum_goal_count=3,
        path_planner_seed=17,
    )
    env.reset(seed=5)
    env.state[:3] = [2.0, 2.0, 0.0]
    env.mapper.log_odds.fill(-2.0)
    env.detected_aruco_memory = {7: {"x": 4.0, "y": 2.0}}

    env.set_movement_behavior(MovementBehaviourType.MOVE_TO_NEAREST_MARKER)

    path = env.behavior._movement_path
    assert path is not None
    distance_to_marker = np.linalg.norm(path[-1] - [4.0, 2.0])
    assert 0.05 < distance_to_marker <= 0.3
    env.close()


def test_move_to_nearest_marker_targets_safe_side_of_its_support():
    env = WheellyEnv(
        world_size=10.0,
        num_obstacles=0,
        num_aruco_markers=1,
        goal_marker_id=None,
        path_minimum_goal_count=3,
        path_planner_seed=17,
    )
    env.reset(seed=5)
    env.state[:3] = [2.0, 2.0, 0.0]
    env.mapper.log_odds.fill(-2.0)
    marker = env.aruco_markers[0]
    marker_id = int(marker[0])
    target = np.asarray(marker[1:], dtype=np.float64)
    env.detected_aruco_memory = {
        marker_id: {"x": float(target[0]), "y": float(target[1])}
    }
    expected_approach = target + (
        env.aruco_obstacle_normals[marker_id]
        * env.behavior._navigation_safe_approach_distance()
    )

    env.set_movement_behavior(MovementBehaviourType.MOVE_TO_NEAREST_MARKER)

    path = env.behavior._movement_path
    assert path is not None
    assert np.linalg.norm(path[-1] - expected_approach) <= env.navigation_goal_tolerance
    assert np.linalg.norm(path[-1] - target) > env.navigation_goal_tolerance
    env.close()


def test_move_to_nearest_marker_advances_through_all_rrt_waypoints():
    env = WheellyEnv(
        num_obstacles=0,
        num_aruco_markers=0,
        goal_marker_id=None,
        path_minimum_goal_count=2,
        path_maximum_iterations=1000,
        path_planner_seed=23,
    )
    env.reset(seed=5)
    env.state[:3] = [2.1, 4.1, 0.0]
    env.mapper.log_odds.fill(-2.0)
    env.mapper.log_odds[20, 20] = 2.0
    env.detected_aruco_memory = {7: {"x": 6.1, "y": 4.1}}

    env.set_movement_behavior(MovementBehaviourType.MOVE_TO_NEAREST_MARKER)

    path = env.behavior._movement_path
    assert path is not None
    assert len(path) > 2
    for waypoint in path[1:]:
        env.state[:2] = waypoint
        env.behavior.update_movement_completion(action_done=True)

    assert env.movement_behavior_done is True
    assert env.behavior.last_movement_behavior_status == "DONE"
    env.close()


def test_move_to_nearest_obstacle_plans_to_a_safe_approach_and_completes():
    env = WheellyEnv(
        num_obstacles=0,
        path_minimum_goal_count=3,
        path_maximum_iterations=1000,
        path_planner_seed=23,
    )
    env.reset(seed=5)
    env.state[:3] = [2.0, 2.0, 0.0]
    env.mapper.log_odds.fill(-2.0)
    nearest_ix, nearest_iy = env.mapper.world_to_grid(4.0, 2.0)
    farther_ix, farther_iy = env.mapper.world_to_grid(6.0, 4.0)
    env.mapper.log_odds[nearest_ix, nearest_iy] = 2.0
    env.mapper.log_odds[farther_ix, farther_iy] = 2.0

    obstacles = env.behavior._known_obstacle_points()
    nearest = obstacles[np.argmin(np.linalg.norm(obstacles - env.state[:2], axis=1))]
    direction = env.state[:2] - nearest
    safe_approach_distance = (
        env.physics.robot_radius
        + env.path_planner.minimum_obstacle_distance
        + env.mapper.resolution * np.sqrt(2.0) / 2.0
    )
    approach_target = nearest + direction / np.linalg.norm(direction) * safe_approach_distance

    env.set_movement_behavior(MovementBehaviourType.MOVE_TO_NEAREST_OBSTACLE)

    path = env.behavior._movement_path
    assert env.movement_behavior is MovementBehaviourType.MOVE_TO_NEAREST_OBSTACLE
    assert path is not None
    assert np.linalg.norm(path[-1] - approach_target) <= env.navigation_goal_tolerance
    assert env.path_planner._point_is_safe(path[-1], env.path_planner._safe_grid())
    assert env.controller.body_command_type is MovementActionType.MOVE_TO_POINT

    for waypoint in path[1:]:
        env.state[:2] = waypoint
        env.behavior.update_movement_completion(action_done=True)

    assert env.movement_behavior_done is True
    assert env.behavior.last_movement_behavior_status == "DONE"
    env.close()


def test_move_to_nearest_unknown_cell_filters_by_configured_minimum_distance():
    env = WheellyEnv(
        num_obstacles=0,
        minimum_unknown_cell_distance=1.5,
        path_minimum_goal_count=3,
        path_maximum_iterations=1000,
        path_planner_seed=23,
    )
    env.reset(seed=5)
    env.state[:3] = [2.0, 2.0, 0.0]
    env.mapper.log_odds.fill(-2.0)
    near_ix, near_iy = env.mapper.world_to_grid(2.0, 3.0)
    target_ix, target_iy = env.mapper.world_to_grid(4.0, 2.0)
    env.mapper.log_odds[near_ix, near_iy] = 0.0
    env.mapper.log_odds[target_ix, target_iy] = 0.0

    target = np.array(
        [
            (target_ix + 0.5) * env.mapper.resolution,
            (target_iy + 0.5) * env.mapper.resolution,
        ]
    )
    direction = env.state[:2] - target
    approach_target = (
        target
        + direction
        / np.linalg.norm(direction)
        * env.behavior._navigation_safe_approach_distance()
    )

    env.set_movement_behavior(MovementBehaviourType.MOVE_TO_NEAREST_UNKNOWN_CELL)

    path = env.behavior._movement_path
    assert env.movement_behavior is MovementBehaviourType.MOVE_TO_NEAREST_UNKNOWN_CELL
    assert path is not None
    assert np.linalg.norm(path[-1] - approach_target) <= env.navigation_goal_tolerance
    assert env.path_planner._point_is_safe(path[-1], env.path_planner._safe_grid())

    for waypoint in path[1:]:
        env.state[:2] = waypoint
        env.behavior.update_movement_completion(action_done=True)

    assert env.movement_behavior_done is True
    assert env.behavior.last_movement_behavior_status == "DONE"
    env.close()


def test_obstacle_disengage_chooses_an_unblocked_escape_direction():
    cases = (
        (True, False, MovementActionType.MOVE_TO_POINT, [1.7, 3.0], True),
        (False, True, MovementActionType.MOVE_TO_POINT, [2.3, 3.0], False),
        (True, True, MovementActionType.HALT, None, None),
        (False, False, MovementActionType.MOVE_TO_POINT, [1.7, 3.0], True),
    )
    for front_blocked, rear_blocked, command, target, reverse in cases:
        env = WheellyEnv(num_obstacles=0)
        env.reset(seed=5)
        env.state[:3] = [2.0, 3.0, 0.0]
        env.block_forward = front_blocked
        env.block_backward = rear_blocked

        env.set_movement_behavior(MovementBehaviourType.OBSTACLE_DISENGAGE)

        assert env.controller.body_command_type is command
        if target is not None:
            assert np.allclose(env.controller.target_point, target, atol=1e-6)
            assert env.controller.reverse is reverse
        else:
            assert env.movement_behavior is MovementBehaviourType.OBSTACLE_DISENGAGE
        env.close()


def test_obstacle_disengage_clearance_distance_is_configurable():
    env = WheellyEnv(num_obstacles=0, obstacle_clearance_distance=0.6)
    env.reset(seed=5)
    env.state[:3] = [2.0, 3.0, 0.0]
    env.block_forward = True
    env.block_backward = False

    env.set_movement_behavior(MovementBehaviourType.OBSTACLE_DISENGAGE)

    assert np.allclose(env.controller.target_point, [1.4, 3.0], atol=1e-6)
    assert env.controller.reverse is True
    env.close()


def test_obstacle_disengage_moves_forward_to_safe_position_when_rear_is_blocked():
    env = WheellyEnv(
        num_obstacles=0,
        micro_move_distance=0.1,
        obstacle_clearance_distance=0.6,
    )
    env.reset(seed=5)
    env.state[:3] = [2.0, 3.0, 0.0]
    env.block_forward = False
    env.block_backward = True

    env.set_movement_behavior(MovementBehaviourType.OBSTACLE_DISENGAGE)

    safe_position = np.array([2.6, 3.0], dtype=np.float32)
    assert env.controller.body_command_type is MovementActionType.MOVE_TO_POINT
    assert np.allclose(env.controller.target_point, safe_position, atol=1e-6)
    assert env.controller.reverse is False

    env.block_backward = False
    env.behavior.update_movement_completion(action_done=True)
    assert env.movement_behavior_done is False

    env.state[:2] = safe_position
    env.behavior.update_movement_completion(action_done=True)
    assert env.movement_behavior_done is True
    env.close()


def test_obstacle_disengage_completes_only_at_safe_position_without_blocks():
    env = WheellyEnv(num_obstacles=0)
    env.reset(seed=5)
    env.state[:3] = [2.0, 3.0, 0.0]
    env.block_forward = True
    env.block_backward = False
    env.set_movement_behavior(MovementBehaviourType.OBSTACLE_DISENGAGE)

    env.block_forward = False
    env.behavior.update_movement_completion(action_done=True)
    assert env.movement_behavior_done is False

    env.state[0] = 2.0 - env.obstacle_clearance_distance
    env.block_forward = True
    env.behavior.update_movement_completion(action_done=True)
    assert env.movement_behavior_done is False

    env.block_forward = False
    env.behavior.update_movement_completion(action_done=True)
    assert env.movement_behavior_done is True
    env.close()


def test_movement_actions_and_behaviors_are_separate():
    env = WheellyEnv(num_obstacles=0)
    env.reset(seed=5)

    assert MovementBehaviourType.CONTINUE.value == 0
    assert MovementBehaviourType.HALT.value != 0
    env.set_movement_behavior("halt")
    assert env.controller.body_command_type is MovementActionType.HALT
    assert env.movement_behavior is MovementBehaviourType.HALT

    assert not hasattr(MovementActionType, "MICRO_ROTATE_LEFT")
    assert MovementBehaviourType.MICRO_ROTATE_LEFT.name == "MICRO_ROTATE_LEFT"
    try:
        env.set_movement_command("micro_rotate_left")
    except ValueError as error:
        assert "Unsupported movement command" in str(error)
    else:
        raise AssertionError("High-level behavior was accepted as a low-level command")
    env.close()


def test_continue_movement_refreshes_watchdog_without_restarting_behavior():
    env = WheellyEnv(num_obstacles=0, movement_behavior_min_duration=1.0)
    env.reset(seed=5)
    env.set_movement_behavior(MovementBehaviourType.MICRO_ROTATE_LEFT)
    target_angle = env.controller.body_target_angle
    started_at = env.behavior._movement_behavior_started_at
    env.robot_time = 0.25
    env.watchdog_triggered = True

    env.set_movement_behavior("continue")

    assert env.movement_behavior is MovementBehaviourType.MICRO_ROTATE_LEFT
    assert env.behavior.movement_behavior_done is False
    assert env.behavior._movement_behavior_started_at == started_at
    assert env.behavior.last_movement_behavior is MovementBehaviourType.MICRO_ROTATE_LEFT
    assert env.behavior.last_movement_behavior_status == "RUNNING"
    assert env.controller.body_target_angle == target_angle
    assert env.last_command_time == env.robot_time
    assert env.watchdog_triggered is False
    env.close()


@pytest.mark.parametrize(
    "behavior",
    (
        MovementBehaviourType.MICRO_ROTATE_LEFT,
        MovementBehaviourType.MICRO_ROTATE_RIGHT,
        MovementBehaviourType.SCAN_ROTATE_LEFT,
        MovementBehaviourType.SCAN_ROTATE_RIGHT,
        MovementBehaviourType.MICRO_FORWARD,
        MovementBehaviourType.MICRO_BACKWARD,
        MovementBehaviourType.ROTATE_TO_NEAREST_MARKER,
        MovementBehaviourType.ROTATE_REAR_TO_NEAREST_MARKER,
        MovementBehaviourType.ROTATE_TO_NEAREST_OBSTACLE,
        MovementBehaviourType.ROTATE_REAR_TO_NEAREST_OBSTACLE,
        MovementBehaviourType.MOVE_TO_NEAREST_MARKER,
        MovementBehaviourType.MOVE_TO_NEAREST_OBSTACLE,
        MovementBehaviourType.MOVE_TO_NEAREST_UNKNOWN_CELL,
    ),
)
@pytest.mark.parametrize(
    ("block_forward", "block_backward"),
    ((True, False), (False, True)),
)
def test_movement_behaviors_are_cancelled_when_either_side_is_blocked(
    behavior,
    block_forward,
    block_backward,
):
    env = WheellyEnv(
        num_obstacles=0,
        path_minimum_goal_count=1,
        path_maximum_iterations=1000,
        path_planner_seed=23,
    )
    env.reset(seed=5)
    env.state[:3] = [2.0, 2.0, 0.0]
    env.mapper.log_odds.fill(-2.0)
    obstacle_ix, obstacle_iy = env.mapper.world_to_grid(5.0, 4.0)
    env.mapper.log_odds[obstacle_ix, obstacle_iy] = 2.0
    unknown_ix, unknown_iy = env.mapper.world_to_grid(4.0, 5.0)
    env.mapper.log_odds[unknown_ix, unknown_iy] = 0.0
    env.detected_aruco_memory = {7: {"x": 4.0, "y": 2.0}}

    env.set_movement_behavior(behavior)
    assert env.movement_behavior is behavior

    env.block_forward = block_forward
    env.block_backward = block_backward
    env.behavior.update_movement_completion(action_done=False)

    assert env.movement_behavior is None
    assert env.behavior.last_movement_behavior is behavior
    assert env.behavior.last_movement_behavior_status == "CANCELLED"
    assert env.controller.body_command_type is MovementActionType.HALT
    env.close()


@pytest.mark.parametrize(
    "behavior",
    (MovementBehaviourType.HALT, MovementBehaviourType.OBSTACLE_DISENGAGE),
)
def test_halt_and_obstacle_disengage_are_not_cancelled_by_motion_blocks(behavior):
    env = WheellyEnv(num_obstacles=0)
    env.reset(seed=5)
    env.state[:3] = [2.0, 3.0, 0.0]
    env.block_forward = True

    env.set_movement_behavior(behavior)
    env.behavior.update_movement_completion(action_done=False)

    assert env.movement_behavior is behavior
    assert env.movement_behavior_done is False
    assert env.behavior.last_movement_behavior_status == "RUNNING"
    env.close()


def test_blocked_movement_behavior_is_halted_before_it_starts():
    env = WheellyEnv(num_obstacles=0)
    env.reset(seed=5)
    env.block_backward = True

    env.set_movement_behavior(MovementBehaviourType.MICRO_ROTATE_LEFT)

    assert env.movement_behavior is None
    assert env.behavior.last_movement_behavior is MovementBehaviourType.MICRO_ROTATE_LEFT
    assert env.behavior.last_movement_behavior_status == "CANCELLED"
    assert env.controller.body_command_type is MovementActionType.HALT
    env.close()


def test_reissuing_active_movement_behavior_does_not_restart_rotation():
    env = WheellyEnv(num_obstacles=0)
    env.reset(seed=5)
    env.state[2] = np.deg2rad(35.0)
    env.set_movement_behavior(MovementBehaviourType.MICRO_ROTATE_LEFT)
    target_angle = env.controller.body_target_angle

    env.state[2] = np.deg2rad(38.0)
    env.set_movement_behavior(MovementBehaviourType.MICRO_ROTATE_LEFT)

    assert env.controller.body_target_angle == target_angle
    assert env.movement_behavior_done is False
    env.close()


def test_last_movement_behavior_and_status_remain_after_low_level_command():
    env = WheellyEnv(num_obstacles=0)
    env.reset(seed=5)

    env.set_movement_behavior(MovementBehaviourType.MICRO_ROTATE_LEFT)
    assert env.behavior.last_movement_behavior_status == "RUNNING"

    env.set_movement_command(MovementActionType.HALT)

    assert env.movement_behavior is None
    assert env.behavior.last_movement_behavior is MovementBehaviourType.MICRO_ROTATE_LEFT
    assert env.behavior.last_movement_behavior_status == "CANCELLED"
    env.close()


def test_movement_behavior_ignores_replacement_until_commitment_elapsed():
    env = WheellyEnv(
        num_obstacles=0,
        movement_behavior_min_duration=1.5,
    )
    env.reset(seed=5)
    env.block_forward = True
    env.block_backward = False
    env.set_movement_behavior(MovementBehaviourType.OBSTACLE_DISENGAGE)
    retreat_target = env.controller.target_point.copy()

    env.robot_time = 0.5
    env.set_movement_behavior(MovementBehaviourType.MICRO_ROTATE_RIGHT)
    assert env.movement_behavior is MovementBehaviourType.OBSTACLE_DISENGAGE
    assert np.array_equal(env.controller.target_point, retreat_target)

    env.robot_time = 1.5
    env.block_forward = False
    env.set_movement_behavior(MovementBehaviourType.MICRO_ROTATE_RIGHT)
    assert env.movement_behavior is MovementBehaviourType.MICRO_ROTATE_RIGHT
    env.close()


def test_halt_movement_behavior_bypasses_commitment():
    env = WheellyEnv(
        num_obstacles=0,
        movement_behavior_min_duration=1.5,
    )
    env.reset(seed=5)
    env.set_movement_behavior(MovementBehaviourType.MICRO_ROTATE_LEFT)

    env.robot_time = 0.5
    env.set_movement_behavior(MovementBehaviourType.HALT)

    assert env.movement_behavior is MovementBehaviourType.HALT
    assert env.controller.body_command_type is MovementActionType.HALT
    assert env.movement_behavior_done is False
    env.close()


def test_completed_movement_behavior_can_be_replaced_before_commitment_expires():
    env = WheellyEnv(
        num_obstacles=0,
        inference_period=0.2,
        movement_behavior_min_duration=1.0,
    )
    env.reset(seed=5)
    env.block_forward = True
    env.block_backward = True
    env.set_movement_behavior(MovementBehaviourType.OBSTACLE_DISENGAGE)
    assert env.controller.body_command_type is MovementActionType.HALT

    _, _, _, _, info = env.step_command()
    assert env.movement_behavior_done is True
    assert info["movement_behavior_done"] is True
    assert env.robot_time < env.movement_behavior_min_duration

    env.set_movement_behavior(MovementBehaviourType.MICRO_ROTATE_LEFT)
    assert env.movement_behavior is MovementBehaviourType.MICRO_ROTATE_LEFT
    env.close()


def test_step_command_stops_when_movement_behavior_completes():
    env = WheellyEnv(num_obstacles=0, inference_period=2.0)
    env.reset(seed=5)
    env.set_movement_behavior(MovementBehaviourType.HALT)

    _, _, _, _, info = env.step_command(until_behavior_event=True)

    assert info["movement_behavior_event"] is True
    assert info["movement_behavior_done"] is True
    assert info["sim_time"] < env.inference_period
    env.close()


def test_step_command_stops_when_movement_commitment_expires():
    env = WheellyEnv(
        num_obstacles=0,
        inference_period=2.0,
        movement_behavior_min_duration=0.2,
        scan_rotation_angle=2.0,
    )
    env.reset(seed=5)
    env.set_movement_behavior(MovementBehaviourType.SCAN_ROTATE_LEFT)

    _, _, _, _, info = env.step_command(until_behavior_event=True)

    assert info["movement_behavior_event"] is True
    assert info["movement_behavior_done"] is False
    assert info["sim_time"] == pytest.approx(0.2)
    env.close()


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