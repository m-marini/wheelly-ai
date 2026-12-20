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

"""High-level movement and perception behaviors for `WheellyEnv`."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

from .controller import (
    HeadActionType,
    MovementActionType,
)

if TYPE_CHECKING:
    from .env import WheellyEnv


class MovementBehaviourType(Enum):
    """High-level semantic chassis movement behaviors."""

    CONTINUE = 0
    HALT = 1
    MICRO_ROTATE_LEFT = 2
    MICRO_ROTATE_RIGHT = 3
    SCAN_ROTATE_LEFT = 4
    SCAN_ROTATE_RIGHT = 5
    MICRO_FORWARD = 6
    MICRO_BACKWARD = 7
    OBSTACLE_DISENGAGE = 8
    ROTATE_TO_NEAREST_MARKER = 9
    ROTATE_REAR_TO_NEAREST_MARKER = 10
    ROTATE_TO_NEAREST_OBSTACLE = 11
    ROTATE_REAR_TO_NEAREST_OBSTACLE = 12
    MOVE_TO_NEAREST_MARKER = 13
    MOVE_TO_NEAREST_OBSTACLE = 14
    MOVE_TO_NEAREST_UNKNOWN_CELL = 15


class HeadBehaviorType(Enum):
    """Perception-driven high-level sensor-turret behaviors."""

    CONTINUE = 0
    LOOK_STRAIGHT = 1
    SCAN_FULL = 2
    LOOK_FRONT_NEAREST_MARKER = 3
    LOOK_REAR_NEAREST_MARKER = 4
    LOOK_FRONT_NEAREST_OBSTACLE = 5
    LOOK_REAR_NEAREST_OBSTACLE = 6
    LOOK_FRONT_NEAREST_UNKNOWN = 7
    LOOK_REAR_NEAREST_UNKNOWN = 8


class Behavior:
    """Coordinates semantic behaviors and translates them to low-level commands."""

    def __init__(self, env: WheellyEnv):
        self.env = env
        self.movement_behavior: MovementBehaviourType | None = None
        self.movement_behavior_done = True
        self.last_movement_behavior: MovementBehaviourType | None = None
        self.last_movement_behavior_status: str | None = None
        self._movement_behavior_started_at: float | None = None
        self._obstacle_disengage_safe_position: np.ndarray | None = None
        self._movement_path: np.ndarray | None = None
        self._movement_path_index = 0
        self.head_behavior: HeadBehaviorType | None = None
        self.head_behavior_done = True
        self.last_head_behavior: HeadBehaviorType | None = None
        self.last_head_behavior_status: str | None = None
        self._head_behavior_started_at: float | None = None
        self._head_scan_angles = np.empty(0, dtype=np.float32)
        self._head_scan_index = 0
        self._head_scan_samples = 0
        self._head_scan_complete = False
        self._head_behavior_lidar_samples = 0

    def reset(self) -> None:
        """Clears active behaviors and their progress."""
        self.clear_movement_behavior()
        self.clear_head_behavior()
        self.last_movement_behavior = None
        self.last_movement_behavior_status = None
        self.last_head_behavior = None
        self.last_head_behavior_status = None

    def clear_movement_behavior(self) -> None:
        if self.movement_behavior is not None:
            self.last_movement_behavior = self.movement_behavior
            self.last_movement_behavior_status = (
                "DONE" if self.movement_behavior_done else "CANCELLED"
            )
        self.movement_behavior = None
        self.movement_behavior_done = True
        self._movement_behavior_started_at = None
        self._obstacle_disengage_safe_position = None
        self._movement_path = None
        self._movement_path_index = 0

    def movement_behavior_commitment_elapsed(self) -> bool:
        return (
            self._movement_behavior_started_at is not None
            and self.env.robot_time - self._movement_behavior_started_at + 1e-12
            >= self.env.movement_behavior_min_duration
        )

    def interrupt_movement_if_blocked(self) -> bool:
        if (
            self.movement_behavior is None
            or self.movement_behavior_done
            or self.movement_behavior
            in (
                MovementBehaviourType.HALT,
                MovementBehaviourType.OBSTACLE_DISENGAGE,
            )
            or not (self.env.block_forward or self.env.block_backward)
        ):
            return False
        self.env.set_movement_command(MovementActionType.HALT)
        return True

    def _set_relative_move(
        self,
        forward: bool,
        distance: float | None = None,
    ) -> np.ndarray:
        direction = 1.0 if forward else -1.0
        x, y, theta = (float(value) for value in self.env.state[:3])
        if distance is None:
            distance = self.env.micro_move_distance
        target_xy = (
            x + direction * distance * np.cos(theta),
            y + direction * distance * np.sin(theta),
        )
        self.env.set_movement_command(
            MovementActionType.MOVE_TO_POINT,
            target_xy=target_xy,
            reverse=not forward,
        )
        return np.asarray(target_xy, dtype=np.float32)

    def _set_relative_rotation(self, left: bool, angle: float) -> None:
        direction = 1.0 if left else -1.0
        target_theta = float(self.env.state[2]) + direction * angle
        self.env.set_movement_command(
            MovementActionType.ROTATE_TO_ANGLE,
            target_theta=target_theta,
        )

    def _nearest_target_heading(
        self,
        points: np.ndarray,
        target_name: str,
        rear_facing: bool = False,
    ) -> float:
        candidates = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        if len(candidates) == 0:
            raise ValueError(f"No perceived {target_name} is available")
        x, y = (float(value) for value in self.env.state[:2])
        delta = candidates - np.array([x, y], dtype=np.float32)
        distances = np.linalg.norm(delta, axis=1)
        eligible = np.flatnonzero(distances >= self.env.minimum_marker_distance)
        if len(eligible) == 0:
            raise ValueError(
                f"No {target_name} at least "
                f"{self.env.minimum_marker_distance:.3f} m away is available"
            )

        nearest = delta[eligible[int(np.argmin(distances[eligible]))]]
        heading = float(np.arctan2(nearest[1], nearest[0]))
        return heading + np.pi if rear_facing else heading

    def _nearest_known_marker_heading(self, rear_facing: bool = False) -> float:
        points = [
            (float(entry["x"]), float(entry["y"]))
            for entry in self.env.detected_aruco_memory.values()
        ]
        return self._nearest_target_heading(points, "known marker", rear_facing)

    def _known_obstacle_points(self) -> np.ndarray:
        occupied = self.env.mapper.log_odds > 0.0
        ix, iy = np.nonzero(occupied)
        resolution = self.env.mapper.resolution
        return np.column_stack(((ix + 0.5) * resolution, (iy + 0.5) * resolution))

    def _nearest_known_obstacle_heading(self, rear_facing: bool = False) -> float:
        return self._nearest_target_heading(
            self._known_obstacle_points(),
            "mapped obstacle",
            rear_facing,
        )

    def _path_to_nearest_marker(self) -> np.ndarray:
        marker_id = self.env.navigation_marker_id
        markers = [
            (int(m_id), np.array([entry["x"], entry["y"]], dtype=np.float64))
            for m_id, entry in self.env.detected_aruco_memory.items()
            if marker_id is None or int(m_id) == marker_id
        ]
        if not markers:
            if marker_id is None:
                raise ValueError("No known marker is available for navigation")
            raise ValueError(f"Known marker {marker_id} is not available for navigation")

        robot_position = np.asarray(self.env.state[:2], dtype=np.float64)
        selected_marker_id, target = min(
            markers,
            key=lambda item: float(np.linalg.norm(item[1] - robot_position)),
        )
        support_normal = self.env.aruco_obstacle_normals.get(selected_marker_id)
        if support_normal is not None:
            target = target + support_normal * self._navigation_safe_approach_distance()
        return self.env.path_planner.find_path(
            robot_position,
            target,
            goal_tolerance=self.env.navigation_goal_tolerance,
        )

    def _path_to_nearest_obstacle(self) -> np.ndarray:
        obstacles = self._known_obstacle_points()
        if len(obstacles) == 0:
            raise ValueError("No mapped obstacle is available for navigation")

        robot_position = np.asarray(self.env.state[:2], dtype=np.float64)
        distances = np.linalg.norm(obstacles - robot_position, axis=1)
        obstacle = obstacles[int(np.argmin(distances))]
        direction = robot_position - obstacle
        distance = float(np.linalg.norm(direction))
        if distance == 0.0:
            raise ValueError("Robot position coincides with the nearest mapped obstacle")

        safe_approach_distance = self._navigation_safe_approach_distance()
        approach_target = obstacle + direction / distance * safe_approach_distance
        return self.env.path_planner.find_path(
            robot_position,
            approach_target,
            goal_tolerance=self.env.navigation_goal_tolerance,
        )

    def _path_to_nearest_unknown_cell(self) -> np.ndarray:
        log_odds = self.env.mapper.log_odds
        unknown = np.isclose(log_odds, 0.0, atol=1e-6)
        ix, iy = np.nonzero(unknown)
        resolution = self.env.mapper.resolution
        cells = np.column_stack(((ix + 0.5) * resolution, (iy + 0.5) * resolution))
        robot_position = np.asarray(self.env.state[:2], dtype=np.float64)
        distances = np.linalg.norm(cells - robot_position, axis=1)
        eligible = np.flatnonzero(distances > self.env.minimum_unknown_cell_distance)
        if len(eligible) == 0:
            raise ValueError(
                "No unknown cell farther than "
                f"{self.env.minimum_unknown_cell_distance:.3f} m is available for exploration"
            )

        nearest_index = eligible[int(np.argmin(distances[eligible]))]
        target = cells[nearest_index]
        direction = robot_position - target
        distance = float(distances[nearest_index])
        approach_target = (
            target + direction / distance * self._navigation_safe_approach_distance()
        )
        return self.env.path_planner.find_path(
            robot_position,
            approach_target,
            goal_tolerance=self.env.navigation_goal_tolerance,
        )

    def _navigation_safe_approach_distance(self) -> float:
        return float(
            self.env.physics.robot_radius
            + self.env.path_planner.minimum_obstacle_distance
            + self.env.mapper.resolution * np.sqrt(2.0) / 2.0
        )

    def _should_reverse_to_waypoint(self, waypoint: np.ndarray) -> bool:
        x, y, theta = (float(value) for value in self.env.state[:3])
        delta_x = float(waypoint[0]) - x
        delta_y = float(waypoint[1]) - y
        forward_projection = delta_x * np.cos(theta) + delta_y * np.sin(theta)
        return forward_projection < 0.0

    def _issue_movement_waypoint(self) -> None:
        if self._movement_path is None:
            raise RuntimeError("No movement path is active")
        waypoint = self._movement_path[self._movement_path_index]
        self.env.controller.set_move_to_point(
            target_xy=waypoint,
            reverse=self._should_reverse_to_waypoint(waypoint),
        )
        self.env.last_command_time = self.env.robot_time
        self.env.watchdog_triggered = False

    def set_movement_behavior(self, behavior: MovementBehaviourType | str) -> None:
        """Starts a semantic chassis behavior and tracks its commitment and completion.

        `OBSTACLE_DISENGAGE` moves away from a blocked side using the configured
        clearance distance, defaults to a short reverse move when neither side is
        blocked, and halts when both sides are blocked. It completes only after
        reaching its safety position with both motion-block flags clear.
        `CONTINUE` refreshes the watchdog without replacing or restarting the current
        movement behavior.
        """
        if isinstance(behavior, str):
            try:
                behavior = MovementBehaviourType[behavior.upper()]
            except KeyError as error:
                raise ValueError(f"Unsupported high-level movement behavior: {behavior}") from error
        if not isinstance(behavior, MovementBehaviourType):
            raise ValueError(f"Unsupported high-level movement behavior: {behavior}")

        if behavior == MovementBehaviourType.CONTINUE:
            self.interrupt_movement_if_blocked()
            self.env.last_command_time = self.env.robot_time
            self.env.watchdog_triggered = False
            return

        if (
            behavior
            not in (
                MovementBehaviourType.HALT,
                MovementBehaviourType.OBSTACLE_DISENGAGE,
            )
            and (self.env.block_forward or self.env.block_backward)
        ):
            if self.movement_behavior is not None and not self.movement_behavior_done:
                if not self.interrupt_movement_if_blocked():
                    return
            else:
                self.env.set_movement_command(MovementActionType.HALT)
                self.last_movement_behavior = behavior
                self.last_movement_behavior_status = "CANCELLED"
            return

        if (
            behavior != MovementBehaviourType.HALT
            and self._movement_behavior_started_at is not None
            and not self.movement_behavior_done
            and not self.movement_behavior_commitment_elapsed()
        ):
            return

        if behavior == self.movement_behavior and not self.movement_behavior_done:
            self.env.last_command_time = self.env.robot_time
            self.env.watchdog_triggered = False
            return

        safe_position: np.ndarray | None = None
        movement_path: np.ndarray | None = None
        if behavior == MovementBehaviourType.HALT:
            self.env.set_movement_command(MovementActionType.HALT)
        elif behavior in (
            MovementBehaviourType.MICRO_FORWARD,
            MovementBehaviourType.MICRO_BACKWARD,
        ):
            self._set_relative_move(
                forward=behavior == MovementBehaviourType.MICRO_FORWARD
            )
        elif behavior in (
            MovementBehaviourType.ROTATE_TO_NEAREST_MARKER,
            MovementBehaviourType.ROTATE_REAR_TO_NEAREST_MARKER,
            MovementBehaviourType.ROTATE_TO_NEAREST_OBSTACLE,
            MovementBehaviourType.ROTATE_REAR_TO_NEAREST_OBSTACLE,
        ):
            rear_facing = behavior in (
                MovementBehaviourType.ROTATE_REAR_TO_NEAREST_MARKER,
                MovementBehaviourType.ROTATE_REAR_TO_NEAREST_OBSTACLE,
            )
            target_heading = (
                self._nearest_known_obstacle_heading(rear_facing)
                if behavior
                in (
                    MovementBehaviourType.ROTATE_TO_NEAREST_OBSTACLE,
                    MovementBehaviourType.ROTATE_REAR_TO_NEAREST_OBSTACLE,
                )
                else self._nearest_known_marker_heading(rear_facing)
            )
            self.env.set_movement_command(
                MovementActionType.ROTATE_TO_ANGLE,
                target_theta=target_heading,
            )
        elif behavior == MovementBehaviourType.MOVE_TO_NEAREST_MARKER:
            movement_path = self._path_to_nearest_marker()
        elif behavior == MovementBehaviourType.MOVE_TO_NEAREST_OBSTACLE:
            movement_path = self._path_to_nearest_obstacle()
        elif behavior == MovementBehaviourType.MOVE_TO_NEAREST_UNKNOWN_CELL:
            movement_path = self._path_to_nearest_unknown_cell()
        elif behavior == MovementBehaviourType.OBSTACLE_DISENGAGE:
            if self.env.block_forward and self.env.block_backward:
                safe_position = np.asarray(self.env.state[:2], dtype=np.float32).copy()
                self.env.set_movement_command(MovementActionType.HALT)
            elif self.env.block_forward:
                safe_position = self._set_relative_move(
                    forward=False,
                    distance=self.env.obstacle_clearance_distance,
                )
            elif self.env.block_backward:
                safe_position = self._set_relative_move(
                    forward=True,
                    distance=self.env.obstacle_clearance_distance,
                )
            else:
                safe_position = self._set_relative_move(forward=False)
        elif behavior in (
            MovementBehaviourType.MICRO_ROTATE_LEFT,
            MovementBehaviourType.MICRO_ROTATE_RIGHT,
            MovementBehaviourType.SCAN_ROTATE_LEFT,
            MovementBehaviourType.SCAN_ROTATE_RIGHT,
        ):
            is_left = behavior in (
                MovementBehaviourType.MICRO_ROTATE_LEFT,
                MovementBehaviourType.SCAN_ROTATE_LEFT,
            )
            angle = (
                self.env.micro_rotation_angle
                if behavior in (
                    MovementBehaviourType.MICRO_ROTATE_LEFT,
                    MovementBehaviourType.MICRO_ROTATE_RIGHT,
                )
                else self.env.scan_rotation_angle
            )
            self._set_relative_rotation(left=is_left, angle=angle)
        else:
            raise ValueError(f"Unsupported high-level movement behavior: {behavior}")

        self.movement_behavior = behavior
        self.movement_behavior_done = False
        self.last_movement_behavior = behavior
        self.last_movement_behavior_status = "RUNNING"
        self._movement_behavior_started_at = self.env.robot_time
        self._obstacle_disengage_safe_position = safe_position
        self._movement_path = movement_path
        self._movement_path_index = 1 if movement_path is not None else 0
        if movement_path is not None:
            self._issue_movement_waypoint()

    def update_movement_completion(self, action_done: bool) -> None:
        if self.movement_behavior is None:
            return
        if self.interrupt_movement_if_blocked():
            return
        if self.movement_behavior in (
            MovementBehaviourType.MOVE_TO_NEAREST_MARKER,
            MovementBehaviourType.MOVE_TO_NEAREST_OBSTACLE,
            MovementBehaviourType.MOVE_TO_NEAREST_UNKNOWN_CELL,
        ):
            if action_done and self._movement_path is not None:
                if self._movement_path_index < len(self._movement_path) - 1:
                    self._movement_path_index += 1
                    self._issue_movement_waypoint()
                else:
                    self.movement_behavior_done = True
                    self.last_movement_behavior_status = "DONE"
            return
        if self.movement_behavior != MovementBehaviourType.OBSTACLE_DISENGAGE:
            self.movement_behavior_done = bool(action_done)
            if self.movement_behavior_done:
                self.last_movement_behavior_status = "DONE"
            return

        safe_position = self._obstacle_disengage_safe_position
        position_reached = (
            safe_position is not None
            and float(np.linalg.norm(self.env.state[:2] - safe_position))
            <= self.env.controller.pos_tolerance
        )
        no_motion_blocks = not self.env.block_forward and not self.env.block_backward
        self.movement_behavior_done = bool(action_done and position_reached and no_motion_blocks)
        if self.movement_behavior_done:
            self.last_movement_behavior_status = "DONE"

    def clear_head_behavior(self) -> None:
        if self.head_behavior is not None:
            self.last_head_behavior = self.head_behavior
            self.last_head_behavior_status = "DONE" if self.head_behavior_done else "CANCELLED"
        self.head_behavior = None
        self.head_behavior_done = True
        self._head_behavior_started_at = None
        self._head_scan_angles = np.empty(0, dtype=np.float32)
        self._head_scan_index = 0
        self._head_scan_samples = 0
        self._head_scan_complete = False
        self._head_behavior_lidar_samples = 0

    def head_behavior_commitment_elapsed(self) -> bool:
        return (
            self._head_behavior_started_at is not None
            and self.env.robot_time - self._head_behavior_started_at + 1e-12
            >= self.env.head_behavior_min_duration
        )

    def _nearest_perceived_target(
        self,
        points: np.ndarray,
        use_rear: bool,
        target_name: str,
        minimum_distance: float | None = None,
    ) -> tuple[float, float]:
        candidates = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        hemisphere = "rear" if use_rear else "front"
        if len(candidates) == 0:
            raise ValueError(f"No perceived {target_name} is available")

        x, y, theta = (float(value) for value in self.env.state[:3])
        delta = candidates - np.array([x, y], dtype=np.float32)
        forward_projection = delta[:, 0] * np.cos(theta) + delta[:, 1] * np.sin(theta)
        in_hemisphere = forward_projection < 0.0 if use_rear else forward_projection >= 0.0
        distances = np.hypot(delta[:, 0], delta[:, 1])
        distance_filter = (
            distances > 1e-6
            if minimum_distance is None
            else distances >= minimum_distance
        )
        valid = in_hemisphere & distance_filter
        if not np.any(valid):
            if minimum_distance is None:
                raise ValueError(
                    f"No perceived {target_name} in the robot's {hemisphere} hemisphere"
                )
            raise ValueError(
                f"No perceived {target_name} at least "
                f"{minimum_distance:.3f} m away in the robot's {hemisphere} hemisphere"
            )

        valid_indices = np.flatnonzero(valid)
        nearest_index = valid_indices[int(np.argmin(distances[valid]))]
        nearest = candidates[nearest_index]
        return float(nearest[0]), float(nearest[1])

    def _nearest_known_marker(self, use_rear: bool) -> tuple[float, float]:
        points = [
            (float(entry["x"]), float(entry["y"]))
            for entry in self.env.detected_aruco_memory.values()
        ]
        return self._nearest_perceived_target(
            points,
            use_rear,
            "known marker",
            minimum_distance=self.env.minimum_marker_distance,
        )

    def _nearest_known_obstacle(self, use_rear: bool) -> tuple[float, float]:
        points = self._known_obstacle_points()
        return self._nearest_perceived_target(
            points,
            use_rear,
            "mapped obstacle",
            minimum_distance=self.env.minimum_marker_distance,
        )

    def _nearest_unknown_frontier(self, use_rear: bool) -> tuple[float, float]:
        log_odds = self.env.mapper.log_odds
        unknown = np.isclose(log_odds, 0.0, atol=1e-6)
        known_free = log_odds < 0.0
        height, width = log_odds.shape
        padded_free = np.pad(known_free, 1, constant_values=False)
        adjacent_to_free = np.zeros_like(unknown)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                adjacent_to_free |= padded_free[
                    1 + di : 1 + di + height,
                    1 + dj : 1 + dj + width,
                ]

        ix, iy = np.nonzero(unknown & adjacent_to_free)
        resolution = self.env.mapper.resolution
        points = np.column_stack(((ix + 0.5) * resolution, (iy + 0.5) * resolution))
        return self._nearest_perceived_target(points, use_rear, "unknown frontier")

    def set_head_scan_target(self) -> None:
        angle = float(self._head_scan_angles[self._head_scan_index])
        self.env.controller.set_head_relative_angle(angle)
        self.env.controller._sync_command_type()

    def record_head_scan_lidar_sample(self) -> None:
        if self.head_behavior != HeadBehaviorType.SCAN_FULL or self._head_scan_complete:
            return

        self._head_scan_samples += 1
        if self._head_scan_samples < self.env.scan_lidar_samples:
            return

        self._head_scan_samples = 0
        self._head_scan_index += 1
        if self._head_scan_index >= len(self._head_scan_angles):
            self._head_scan_complete = True
            self.head_behavior_done = True
            self.last_head_behavior_status = "DONE"
            return
        self.set_head_scan_target()

    def record_head_behavior_lidar_sample(self) -> None:
        if self.head_behavior is None or self.head_behavior == HeadBehaviorType.SCAN_FULL:
            return
        if self.head_behavior_done:
            return

        self._head_behavior_lidar_samples += 1
        if self._head_behavior_lidar_samples >= self.env.scan_lidar_samples:
            self.head_behavior_done = True
            self.last_head_behavior_status = "DONE"

    def set_head_action(self, action: HeadBehaviorType | str) -> None:
        """Translates a perception behavior into low-level turret commands.

        `CONTINUE` refreshes the watchdog without replacing or restarting the current
        head behavior.
        """
        if isinstance(action, str):
            try:
                action = HeadBehaviorType[action.upper()]
            except KeyError as error:
                raise ValueError(f"Unsupported high-level head action: {action}") from error
        if not isinstance(action, HeadBehaviorType):
            raise ValueError(f"Unsupported high-level head action: {action}")

        if action == HeadBehaviorType.CONTINUE:
            self.env.last_command_time = self.env.robot_time
            self.env.watchdog_triggered = False
            return

        if (
            self._head_behavior_started_at is not None
            and not self.head_behavior_done
            and not self.head_behavior_commitment_elapsed()
        ):
            return

        if action == self.head_behavior and not self.head_behavior_done:
            self.env.last_command_time = self.env.robot_time
            self.env.watchdog_triggered = False
            return

        if action == HeadBehaviorType.LOOK_STRAIGHT:
            self.env.set_head_command(HeadActionType.ROTATE_HEAD_RELATIVE, rel_angle=0.0)
        elif action == HeadBehaviorType.SCAN_FULL:
            max_angle = self.env.physics.max_head_angle
            angle_step = float(np.deg2rad(5.0))
            left_to_right = np.arange(
                -max_angle,
                max_angle + angle_step * 0.5,
                angle_step,
                dtype=np.float32,
            )
            if not np.isclose(left_to_right[-1], max_angle):
                left_to_right = np.append(left_to_right, np.float32(max_angle))
            else:
                left_to_right[-1] = max_angle
            scan_angles = np.concatenate((left_to_right, left_to_right[-2::-1]))
            self.env.set_head_command(
                HeadActionType.ROTATE_HEAD_RELATIVE,
                rel_angle=float(scan_angles[0]),
            )
            self._head_scan_angles = scan_angles
            self._head_scan_index = 0
            self._head_scan_samples = 0
            self._head_scan_complete = False
        else:
            target_specs = {
                HeadBehaviorType.LOOK_FRONT_NEAREST_MARKER: (self._nearest_known_marker, False),
                HeadBehaviorType.LOOK_REAR_NEAREST_MARKER: (self._nearest_known_marker, True),
                HeadBehaviorType.LOOK_FRONT_NEAREST_OBSTACLE: (self._nearest_known_obstacle, False),
                HeadBehaviorType.LOOK_REAR_NEAREST_OBSTACLE: (self._nearest_known_obstacle, True),
                HeadBehaviorType.LOOK_FRONT_NEAREST_UNKNOWN: (self._nearest_unknown_frontier, False),
                HeadBehaviorType.LOOK_REAR_NEAREST_UNKNOWN: (self._nearest_unknown_frontier, True),
            }
            target_selector, use_rear = target_specs[action]
            target_xy = target_selector(use_rear)
            self.env.set_head_command(
                HeadActionType.POINT_HEAD_AT,
                target_xy=target_xy,
                use_rear=use_rear,
            )

        self.head_behavior = action
        self.head_behavior_done = False
        self.last_head_behavior = action
        self.last_head_behavior_status = "RUNNING"
        self._head_behavior_started_at = self.env.robot_time
        self._head_behavior_lidar_samples = 0

    def head_scan_sample_ready(self) -> bool:
        return (
            self.head_behavior == HeadBehaviorType.SCAN_FULL
            and not self._head_scan_complete
            and self.env.controller.head_action_done
        )

    def head_behavior_sample_ready(self) -> bool:
        return (
            self.head_behavior is not None
            and self.head_behavior != HeadBehaviorType.SCAN_FULL
            and not self.head_behavior_done
            and self.env.controller.head_action_done
        )

    def refresh_watchdog(self) -> None:
        movement_active = self.movement_behavior is not None and (
            not self.movement_behavior_done
            or not self.movement_behavior_commitment_elapsed()
        )
        head_active = self.head_behavior is not None and (
            not self.head_behavior_done
            or not self.head_behavior_commitment_elapsed()
        )
        if movement_active or head_active:
            self.env.last_command_time = self.env.robot_time
            self.env.watchdog_triggered = False
