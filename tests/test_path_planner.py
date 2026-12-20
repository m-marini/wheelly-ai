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

from wheelly_ai.env.mapper import OccupancyMapper
from wheelly_ai.env.path_planner import PathNotFoundError, RRTPathPlanner


def create_mapper() -> OccupancyMapper:
    mapper = OccupancyMapper(world_size=8.0, resolution=0.2, robot_radius=0.1)
    mapper.log_odds.fill(-2.0)
    return mapper


@pytest.mark.parametrize(
    ("block_forward", "block_backward", "direction"),
    ((True, False, 0.0), (False, True, np.pi)),
)
def test_motion_block_marks_perimeter_cell_until_configured_timeout(
    block_forward,
    block_backward,
    direction,
):
    mapper = OccupancyMapper(
        world_size=8.0,
        resolution=0.2,
        robot_radius=0.1,
        motion_block_memory_duration=5.0,
    )
    x, y, theta = 4.0, 4.0, 0.0
    contact_dist = mapper.robot_radius + 0.5 * mapper.resolution
    cell = mapper.world_to_grid(
        x + contact_dist * np.cos(theta + direction),
        y + contact_dist * np.sin(theta + direction),
    )

    mapper.update_from_motion_blocks(
        x,
        y,
        theta,
        block_forward=block_forward,
        block_backward=block_backward,
        sim_time=10.0,
    )

    assert mapper.get_probability_map(sim_time=14.9)[cell] == pytest.approx(
        mapper.p_contact
    )
    assert mapper.get_probability_map(sim_time=15.0)[cell] == pytest.approx(0.5)


def test_rrt_and_astar_find_and_simplify_path_to_selected_goal_cells():
    planner = RRTPathPlanner(
        create_mapper(),
        minimum_obstacle_distance=0.1,
        minimum_goal_count=3,
        maximum_iterations=500,
        growth_distance=0.5,
        target_selection_condition=lambda point: point[1] >= 2.0,
        seed=7,
    )
    start = np.array([2.1, 2.1])
    goal = np.array([5.0, 2.0])

    path = planner.find_path(start, goal, goal_tolerance=0.5)

    assert np.allclose(path[0], start)
    assert np.linalg.norm(path[-1] - goal) <= 0.5
    assert path[-1, 1] >= 2.0
    assert planner.last_goal_count >= 3
    assert planner.last_iterations <= 500
    assert len(path) == 2


def test_rrt_path_routes_around_obstacle_with_clearance():
    mapper = create_mapper()
    mapper.log_odds[20, 20] = 2.0
    planner = RRTPathPlanner(
        mapper,
        minimum_obstacle_distance=0.1,
        minimum_goal_count=2,
        maximum_iterations=1000,
        growth_distance=0.5,
        seed=11,
    )
    start = np.array([2.1, 4.1])
    goal = np.array([6.1, 4.1])

    path = planner.find_path(start, goal, goal_tolerance=0.5)
    safe_grid = planner._safe_grid()

    assert len(path) > 2
    assert all(
        planner._segment_is_clear(first, second, safe_grid)
        for first, second in zip(path[:-1], path[1:])
    )


def test_rrt_aborts_after_iteration_limit_when_wall_blocks_goal():
    mapper = create_mapper()
    mapper.log_odds[20, :] = 2.0
    planner = RRTPathPlanner(
        mapper,
        minimum_obstacle_distance=0.1,
        minimum_goal_count=1,
        maximum_iterations=50,
        growth_distance=0.5,
        seed=13,
    )

    with pytest.raises(PathNotFoundError, match="in 50 iterations"):
        planner.find_path((2.1, 4.1), (6.1, 4.1), goal_tolerance=0.3)

    assert planner.last_iterations == 50
    assert planner.last_goal_count == 0
