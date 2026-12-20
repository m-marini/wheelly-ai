# Copyright (c) 2026 Marco Marini, marco.marini@mmarini.org
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, including but not limited to the rights to use, copy,
# modify, merge, publish, distribute, sublicense, and/or sell copies of the
# Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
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

"""RRT exploration and A* optimization over the mapped free-space graph."""

from __future__ import annotations

from heapq import heappop, heappush
from typing import Callable

import numpy as np

from .mapper import OccupancyMapper


class PathNotFoundError(RuntimeError):
    """Raised when RRT cannot find the configured number of safe goal paths."""


class RRTPathPlanner:
    """Plans safe paths in known-free occupancy cells using RRT followed by A*.

    Unknown cells are treated as blocked. Obstacle clearance includes the robot
    radius, the configured clearance, and a half-cell diagonal safety margin.
    A* searches the collision-free RRT graph, whose nearby nodes are connected
    with validated shortcuts; the returned path is then greedily simplified.
    """

    def __init__(
        self,
        mapper: OccupancyMapper,
        *,
        minimum_obstacle_distance: float = 0.3,
        minimum_goal_count: int = 3,
        maximum_iterations: int = 2000,
        growth_distance: float = 0.5,
        target_selection_condition: Callable[[tuple[float, float]], bool] | None = None,
        seed: int | None = None,
    ):
        for name, value in (
            ("minimum_obstacle_distance", minimum_obstacle_distance),
            ("growth_distance", growth_distance),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be a finite non-negative value")
        if growth_distance <= 0.0:
            raise ValueError("growth_distance must be a finite positive value")
        for name, value in (
            ("minimum_goal_count", minimum_goal_count),
            ("maximum_iterations", maximum_iterations),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if target_selection_condition is not None and not callable(target_selection_condition):
            raise ValueError("target_selection_condition must be callable")

        self.mapper = mapper
        self.minimum_obstacle_distance = float(minimum_obstacle_distance)
        self.minimum_goal_count = int(minimum_goal_count)
        self.maximum_iterations = int(maximum_iterations)
        self.growth_distance = float(growth_distance)
        self.target_selection_condition = target_selection_condition
        self._rng = np.random.default_rng(seed)
        self.last_goal_count = 0
        self.last_iterations = 0

    def _safe_grid(self) -> np.ndarray:
        """Returns known-free cells with sufficient obstacle and boundary clearance."""
        resolution = self.mapper.resolution
        dim = self.mapper.grid_dim
        free = self.mapper.log_odds < 0.0
        blocked = ~free
        safe = free.copy()
        cell_half_diagonal = resolution * np.sqrt(2.0) / 2.0
        clearance = (
            self.mapper.robot_radius
            + self.minimum_obstacle_distance
            + cell_half_diagonal
        )
        max_offset = int(np.ceil(clearance / resolution))

        for dx in range(-max_offset, max_offset + 1):
            for dy in range(-max_offset, max_offset + 1):
                if np.hypot(dx * resolution, dy * resolution) > clearance:
                    continue
                source_x0 = max(0, -dx)
                source_x1 = min(dim, dim - dx)
                source_y0 = max(0, -dy)
                source_y1 = min(dim, dim - dy)
                target = safe[
                    source_x0 + dx : source_x1 + dx,
                    source_y0 + dy : source_y1 + dy,
                ]
                source_blocked = blocked[
                    source_x0:source_x1,
                    source_y0:source_y1,
                ]
                target &= ~source_blocked

        centers = (np.arange(dim, dtype=np.float32) + 0.5) * resolution
        x_clearance = np.minimum(centers, self.mapper.world_size - centers)
        safe &= x_clearance[:, None] >= clearance
        safe &= x_clearance[None, :] >= clearance
        return safe

    def _point_is_safe(self, point: np.ndarray, safe_grid: np.ndarray) -> bool:
        x, y = float(point[0]), float(point[1])
        if (
            not np.isfinite(x)
            or not np.isfinite(y)
            or x < 0.0
            or y < 0.0
            or x >= self.mapper.world_size
            or y >= self.mapper.world_size
        ):
            return False
        ix, iy = self.mapper.world_to_grid(x, y)
        return bool(safe_grid[ix, iy])

    def _segment_is_clear(
        self,
        start: np.ndarray,
        end: np.ndarray,
        safe_grid: np.ndarray,
    ) -> bool:
        distance = float(np.linalg.norm(end - start))
        sample_count = max(1, int(np.ceil(distance / (self.mapper.resolution * 0.5))))
        for fraction in np.linspace(0.0, 1.0, sample_count + 1):
            if not self._point_is_safe(start + fraction * (end - start), safe_grid):
                return False
        return True

    def _goal_candidates(
        self,
        goal_xy: np.ndarray,
        goal_tolerance: float,
        safe_grid: np.ndarray,
    ) -> np.ndarray:
        ix, iy = np.nonzero(safe_grid)
        candidates = np.column_stack(
            (
                (ix + 0.5) * self.mapper.resolution,
                (iy + 0.5) * self.mapper.resolution,
            )
        )
        within_goal = np.linalg.norm(candidates - goal_xy, axis=1) <= goal_tolerance
        candidates = candidates[within_goal]
        if self.target_selection_condition is not None:
            candidates = np.asarray(
                [
                    point
                    for point in candidates
                    if self.target_selection_condition((float(point[0]), float(point[1])))
                ],
                dtype=np.float64,
            ).reshape(-1, 2)
        return candidates

    def _add_edge(
        self,
        first: int,
        second: int,
        nodes: list[np.ndarray],
        graph: list[dict[int, float]],
        safe_grid: np.ndarray,
    ) -> bool:
        distance = float(np.linalg.norm(nodes[first] - nodes[second]))
        if distance > self.growth_distance + 1e-12:
            return False
        if not self._segment_is_clear(nodes[first], nodes[second], safe_grid):
            return False
        graph[first][second] = distance
        graph[second][first] = distance
        return True

    def _astar(
        self,
        nodes: list[np.ndarray],
        graph: list[dict[int, float]],
        goal_nodes: set[int],
    ) -> list[int]:
        goal_points = [nodes[index] for index in goal_nodes]

        def heuristic(node: int) -> float:
            return min(float(np.linalg.norm(nodes[node] - point)) for point in goal_points)

        start = 0
        frontier: list[tuple[float, float, int]] = [(heuristic(start), 0.0, start)]
        costs = [float("inf")] * len(nodes)
        costs[start] = 0.0
        previous: dict[int, int] = {}

        while frontier:
            _, cost, current = heappop(frontier)
            if cost > costs[current] + 1e-12:
                continue
            if current in goal_nodes:
                path = [current]
                while path[-1] != start:
                    path.append(previous[path[-1]])
                return list(reversed(path))

            for neighbor, edge_cost in graph[current].items():
                candidate_cost = cost + edge_cost
                if candidate_cost + 1e-12 >= costs[neighbor]:
                    continue
                costs[neighbor] = candidate_cost
                previous[neighbor] = current
                heappush(
                    frontier,
                    (candidate_cost + heuristic(neighbor), candidate_cost, neighbor),
                )

        raise PathNotFoundError("A* could not connect the RRT start and goal nodes")

    def _simplify_path(
        self,
        path: list[np.ndarray],
        safe_grid: np.ndarray,
    ) -> np.ndarray:
        if len(path) <= 2:
            return np.asarray(path, dtype=np.float32)

        simplified = [path[0]]
        current = 0
        while current < len(path) - 1:
            next_index = len(path) - 1
            while next_index > current + 1 and not self._segment_is_clear(
                path[current],
                path[next_index],
                safe_grid,
            ):
                next_index -= 1
            simplified.append(path[next_index])
            current = next_index
        return np.asarray(simplified, dtype=np.float32)

    def find_path(
        self,
        start_xy: tuple[float, float] | np.ndarray,
        goal_xy: tuple[float, float] | np.ndarray,
        *,
        goal_tolerance: float = 0.25,
    ) -> np.ndarray:
        """Finds and simplifies a collision-free path to a valid goal-region cell.

        RRT samples known-free cells and goal candidates within `goal_tolerance`.
        It stops after finding `minimum_goal_count` distinct candidates or reaching
        `maximum_iterations`; A* then chooses the lowest-cost route on the connected
        collision-free RRT graph.

        Raises:
            ValueError: If inputs are invalid, the start is unsafe, or too few valid
                goal candidates exist in the requested tolerance region.
            PathNotFoundError: If RRT fails to find enough connected goal candidates
                within the iteration limit.
        """
        start = np.asarray(start_xy, dtype=np.float64).reshape(-1)
        goal = np.asarray(goal_xy, dtype=np.float64).reshape(-1)
        if start.shape != (2,) or goal.shape != (2,):
            raise ValueError("start_xy and goal_xy must each contain two coordinates")
        if not np.all(np.isfinite(start)) or not np.all(np.isfinite(goal)):
            raise ValueError("start_xy and goal_xy must contain finite coordinates")
        if not np.isfinite(goal_tolerance) or goal_tolerance < 0.0:
            raise ValueError("goal_tolerance must be a finite non-negative value")

        self.last_goal_count = 0
        self.last_iterations = 0
        safe_grid = self._safe_grid()
        if not self._point_is_safe(start, safe_grid):
            raise ValueError("start_xy is not in known free space with sufficient clearance")

        goals = self._goal_candidates(goal, float(goal_tolerance), safe_grid)
        if len(goals) < self.minimum_goal_count:
            raise ValueError(
                f"Only {len(goals)} valid goal candidates are available; "
                f"{self.minimum_goal_count} are required"
            )

        safe_ix, safe_iy = np.nonzero(safe_grid)
        sample_points = np.column_stack(
            (
                (safe_ix + 0.5) * self.mapper.resolution,
                (safe_iy + 0.5) * self.mapper.resolution,
            )
        )
        nodes = [start]
        graph: list[dict[int, float]] = [{}]
        found_goals: dict[int, int] = {}

        def attach_goal(goal_index: int) -> None:
            if goal_index in found_goals:
                return
            goal_node = len(nodes)
            nodes.append(goals[goal_index].copy())
            graph.append({})
            for neighbor in range(goal_node):
                self._add_edge(neighbor, goal_node, nodes, graph, safe_grid)
            if graph[goal_node]:
                found_goals[goal_index] = goal_node
            else:
                nodes.pop()
                graph.pop()

        for goal_index, candidate in enumerate(goals):
            if (
                np.linalg.norm(candidate - start) <= self.growth_distance + 1e-12
                and self._segment_is_clear(start, candidate, safe_grid)
            ):
                attach_goal(goal_index)

        for iteration in range(self.maximum_iterations):
            if len(found_goals) >= self.minimum_goal_count:
                break

            remaining_goals = [
                index for index in range(len(goals)) if index not in found_goals
            ]
            if remaining_goals and self._rng.random() < 0.25:
                sample = goals[int(self._rng.choice(remaining_goals))]
            else:
                sample = sample_points[int(self._rng.integers(len(sample_points)))]

            points = np.asarray(nodes)
            distances = np.linalg.norm(points - sample, axis=1)
            nearest = int(np.argmin(distances))
            distance = float(distances[nearest])
            if distance <= 1e-9:
                self.last_iterations = iteration + 1
                continue

            new_point = nodes[nearest] + (
                min(self.growth_distance, distance) / distance
            ) * (sample - nodes[nearest])
            if not self._segment_is_clear(nodes[nearest], new_point, safe_grid):
                self.last_iterations = iteration + 1
                continue
            if np.min(np.linalg.norm(points - new_point, axis=1)) <= 1e-9:
                self.last_iterations = iteration + 1
                continue

            new_node = len(nodes)
            nodes.append(new_point)
            graph.append({})
            for neighbor in range(new_node):
                self._add_edge(new_node, neighbor, nodes, graph, safe_grid)

            for goal_index in remaining_goals:
                candidate = goals[goal_index]
                if (
                    np.linalg.norm(candidate - new_point)
                    <= self.growth_distance + 1e-12
                    and self._segment_is_clear(new_point, candidate, safe_grid)
                ):
                    attach_goal(goal_index)

            self.last_goal_count = len(found_goals)
            self.last_iterations = iteration + 1

        self.last_goal_count = len(found_goals)
        if self.last_goal_count < self.minimum_goal_count:
            raise PathNotFoundError(
                f"RRT found {self.last_goal_count} of "
                f"{self.minimum_goal_count} required goal candidates in "
                f"{self.last_iterations} iterations"
            )

        node_path = self._astar(nodes, graph, set(found_goals.values()))
        return self._simplify_path([nodes[index] for index in node_path], safe_grid)
