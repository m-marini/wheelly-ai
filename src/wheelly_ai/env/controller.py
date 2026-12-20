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

from enum import Enum
import numpy as np
from .physics import RobotPhysics

class MovementActionType(Enum):
    """Low-level chassis movement commands."""

    HALT = 0
    MOVE_TO_POINT = 1
    ROTATE_TO_ANGLE = 2


class HeadActionType(Enum):
    """Low-level sensor-turret commands."""

    ROTATE_HEAD_RELATIVE = 0
    POINT_HEAD_AT = 1


def _wrap_angle(angle: float) -> float:
    """Wraps an angle in radians to the half-open interval `[-pi, pi)`.

    Args:
        angle: Input angle in radians.

    Returns:
        Normalised angle in `[-pi, pi)` as a Python float.
    """
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


class MovementActionController:
    """Closed-loop controller for chassis movement actions only."""

    def __init__(
        self,
        physics: RobotPhysics,
        pos_tolerance: float = 0.1,
        angle_tolerance: float = float(np.deg2rad(5.0)),
        vel_tolerance: float = 0.015,
        w_tolerance: float = float(np.deg2rad(2.0)),
        max_yaw_speed_error: float = float(np.deg2rad(30.0)),
    ):
        if not np.isfinite(max_yaw_speed_error) or max_yaw_speed_error <= 0.0:
            raise ValueError("max_yaw_speed_error must be a finite positive angle")
        self.physics = physics
        self.pos_tolerance = pos_tolerance
        self.angle_tolerance = angle_tolerance
        self.vel_tolerance = vel_tolerance
        self.w_tolerance = w_tolerance
        self.max_yaw_speed_error = max_yaw_speed_error
        self.command_type = MovementActionType.HALT
        self.target_point: np.ndarray | None = None
        self.target_angle = 0.0
        self.reverse = False
        self.motion_state = 0
        self.action_done = True

    def reset(self) -> None:
        self.set_halt()

    def set_halt(self) -> None:
        self.command_type = MovementActionType.HALT
        self.motion_state = 0
        self.action_done = False

    def set_move_to_point(
        self,
        target_xy: tuple[float, float] | np.ndarray,
        reverse: bool = False,
    ) -> None:
        self.command_type = MovementActionType.MOVE_TO_POINT
        self.target_point = np.asarray(target_xy, dtype=np.float32)
        self.reverse = bool(reverse)
        self.motion_state = -1 if self.reverse else 1
        self.action_done = False

    def set_rotate_to_angle(self, target_theta: float) -> None:
        self.command_type = MovementActionType.ROTATE_TO_ANGLE
        self.target_angle = _wrap_angle(float(target_theta))
        self.motion_state = 2
        self.action_done = False

    def _compute_yaw_speed(self, angle_err: float) -> float:
        """Maps angle error to yaw speed, reaching max_w at the configured error."""
        return float(np.clip(angle_err / self.max_yaw_speed_error, -1.0, 1.0))

    def compute(
        self,
        state: np.ndarray,
    ) -> tuple[float, float, bool]:
        x, y, theta, curr_v, curr_w, _ = [float(val) for val in state]

        if self.command_type == MovementActionType.HALT:
            net_drive = 0.0
            diff_drive = 0.0
            is_stopped = abs(curr_v) <= self.vel_tolerance and abs(curr_w) <= self.w_tolerance
            self.motion_state = 0
            self.action_done = bool(is_stopped)
            return net_drive, diff_drive, bool(is_stopped)

        if self.command_type == MovementActionType.MOVE_TO_POINT and self.target_point is not None:
            dx = float(self.target_point[0]) - x
            dy = float(self.target_point[1]) - y
            dist = float(np.hypot(dx, dy))
            if dist <= self.pos_tolerance:
                net_drive = 0.0
                diff_drive = 0.0
                self.motion_state = 0
                self.action_done = True
                return net_drive, diff_drive, True

            bearing = float(np.arctan2(dy, dx))
            desired_heading = _wrap_angle(bearing + np.pi) if self.reverse else bearing
            heading_err = _wrap_angle(desired_heading - theta)
            diff_drive = self._compute_yaw_speed(heading_err)
            speed_gain = float(np.clip(dist / 0.4, 0.0, 1.0))
            direction = -1.0 if self.reverse else 1.0
            net_drive = float(np.clip(direction * speed_gain, -1.0, 1.0))
            self.motion_state = -1 if self.reverse else 1
            self.action_done = False
            return net_drive, diff_drive, False

        if self.command_type == MovementActionType.ROTATE_TO_ANGLE:
            angle_err = _wrap_angle(self.target_angle - theta)
            net_drive = 0.0
            if abs(angle_err) < self.angle_tolerance:
                diff_drive = 0.0
                self.motion_state = 0
                self.action_done = True
                return net_drive, diff_drive, True

            self.motion_state = 2
            self.action_done = False
            return net_drive, self._compute_yaw_speed(angle_err), False

        net_drive = 0.0
        diff_drive = 0.0
        done = abs(curr_v) <= self.vel_tolerance and abs(curr_w) <= self.w_tolerance
        self.action_done = bool(done)
        return net_drive, diff_drive, bool(done)


class HeadActionController:
    """Closed-loop controller for sensor-turret actions only."""

    def __init__(
        self,
        physics: RobotPhysics,
        head_tolerance: float = float(np.deg2rad(1.5)),
        min_target_distance: float = 0.3,
    ):
        if not np.isfinite(min_target_distance) or min_target_distance < 0.0:
            raise ValueError("min_target_distance must be a finite non-negative distance")
        self.physics = physics
        self.head_tolerance = head_tolerance
        self.min_target_distance = min_target_distance
        self.command_type = HeadActionType.ROTATE_HEAD_RELATIVE
        self.target_angle = 0.0
        self.target_point: np.ndarray | None = None
        self.use_rear = False
        self.control_state = 0
        self.action_done = True

    def reset(self) -> None:
        self.set_relative_angle(0.0)

    def set_relative_angle(self, rel_angle: float) -> None:
        self.command_type = HeadActionType.ROTATE_HEAD_RELATIVE
        self.target_angle = float(
            np.clip(_wrap_angle(float(rel_angle)), -self.physics.max_head_angle, self.physics.max_head_angle)
        )
        self.control_state = 1
        self.action_done = False

    def set_point_at(
        self,
        target_xy: tuple[float, float] | np.ndarray,
        use_rear: bool = False,
    ) -> None:
        self.command_type = HeadActionType.POINT_HEAD_AT
        self.target_point = np.asarray(target_xy, dtype=np.float32)
        self.use_rear = bool(use_rear)
        self.control_state = 3 if self.use_rear else 2
        self.action_done = False

    def _compute_servo(self, head_angle: float, desired_angle: float, dt: float) -> tuple[float, bool]:
        desired_angle = float(np.clip(desired_angle, -self.physics.max_head_angle, self.physics.max_head_angle))
        err = desired_angle - head_angle
        if abs(err) <= self.head_tolerance:
            return 0.0, True
        desired_w = np.clip(err / max(dt, 1e-3), -self.physics.max_head_w, self.physics.max_head_w)
        return float(np.clip(desired_w / self.physics.max_head_w, -1.0, 1.0)), False

    def compute(
        self,
        state: np.ndarray,
        dt: float = 0.1,
    ) -> tuple[float, bool]:
        x, y, theta, _, _, head_angle = [float(val) for val in state]

        if self.command_type == HeadActionType.ROTATE_HEAD_RELATIVE:
            head_w, done = self._compute_servo(head_angle, self.target_angle, dt)
            self.control_state = 0 if done else 1
            self.action_done = bool(done)
            return head_w, bool(done)

        if self.command_type == HeadActionType.POINT_HEAD_AT and self.target_point is not None:
            hx, hy = self.physics.get_head_world_pos(x, y, theta)
            dx = float(self.target_point[0]) - hx
            dy = float(self.target_point[1]) - hy
            if np.hypot(dx, dy) < self.min_target_distance:
                self.control_state = 0
                self.action_done = True
                return 0.0, True
            world_bearing = float(np.arctan2(dy, dx))
            desired_world = _wrap_angle(world_bearing + np.pi) if self.use_rear else world_bearing
            desired_relative = _wrap_angle(desired_world - theta)
            target = float(np.clip(desired_relative, -self.physics.max_head_angle, self.physics.max_head_angle))
            head_w, servo_done = self._compute_servo(head_angle, target, dt)
            done = bool(servo_done)
            self.control_state = 0 if done else (3 if self.use_rear else 2)
            self.action_done = bool(done)
            return head_w, bool(done)

        self.control_state = 0
        self.action_done = True
        return 0.0, True


class RobotActionController:
    """Closed-loop motion controller for the Wheelly differential-drive robot.

    Translates symbolic high-level chassis and sensor-turret commands into
    normalised wheel-speed setpoints and turret angular-velocity commands
    `[u_left, u_right, head_w_norm]` in `[-1.0, 1.0]`. Accounts for chassis
    inertia, wheel track geometry, offset turret kinematics, and mechanical
    travel limits whilst maintaining independent telemetry status flags.

    Attributes:
        physics (RobotPhysics): Reference physical model defining velocity,
            wheel track, and turret mechanical limits.
        pos_tolerance (float): Euclidean distance threshold in metres for
            waypoint arrival (default 0.1 m).
        angle_tolerance (float): Heading error threshold in radians for chassis
            rotation completion (default 5.0 deg).
        head_tolerance (float): Turret angle error threshold in radians for
            servo alignment completion (default 1.5 deg).
        vel_tolerance (float): Linear speed threshold in m/s below which the
            chassis is considered stationary (default 0.015 m/s).
        w_tolerance (float): Angular speed threshold in rad/s below which
            chassis yaw rate is considered stationary (default 2.0 deg/s).
        max_yaw_speed_error (float): Absolute heading error in radians at which
            the commanded yaw speed reaches the physical `max_w` (default 30 deg).
        command_type (MovementActionType | HeadActionType): Primary active command exposed for HUD and
            telemetry reporting.
        body_command_type (MovementActionType): Active chassis movement command.
        head_command_type (HeadActionType): Active sensor turret command.
        target_point (np.ndarray | None): World `(x, y)` waypoint in metres for
            `MOVE_TO_POINT`.
        target_head_point (np.ndarray | None): World `(x, y)` target in metres
            for `POINT_HEAD_AT`.
        target_angle (float): Target heading or relative turret angle in radians.
        reverse (bool): If True, executes `MOVE_TO_POINT` in reverse gear.
        use_rear_head (bool): If True, aligns the rear sensor of the turret with
            `target_head_point` instead of the front optical axis.
        body_motion_state (int): Chassis motion telemetry code (`0` = HALT/IDLE,
            `1` = MOVING_FORWARD, `-1` = MOVING_BACKWARD, `2` = ROTATING).
        body_action_done (bool): True when the active chassis target is reached
            or stopped.
        head_control_state (int): Turret control telemetry code (`0` = IDLE/HOLD,
            `1` = ROTATING_RELATIVE, `2` = POINTING_FRONT, `3` = POINTING_REAR).
        head_action_done (bool): True when the active turret target is reached.
    """

    def __init__(
        self,
        physics: RobotPhysics,
        pos_tolerance: float = 0.1,                         # 10 cm position arrival threshold
        angle_tolerance: float = float(np.deg2rad(5.0)),    # 5 deg body heading threshold
        head_tolerance: float = float(np.deg2rad(1.5)),     # 1.5 deg turret angle threshold
        vel_tolerance: float = 0.015,                       # 1.5 cm/s stop threshold
        w_tolerance: float = float(np.deg2rad(2.0)),        # 2 deg/s angular stop threshold
        max_yaw_speed_error: float = float(np.deg2rad(30.0)),
        head_target_min_distance: float = 0.3,
    ):
        """Initialises the closed-loop controller and resets telemetry flags.

        Args:
            physics: `RobotPhysics` instance providing kinematic and dynamic bounds.
            pos_tolerance: Arrival radius in metres around `target_point`.
            angle_tolerance: Angular tolerance in radians for chassis heading targets.
            head_tolerance: Angular tolerance in radians for turret angle targets.
            vel_tolerance: Residual linear velocity threshold in m/s for full stop.
            w_tolerance: Residual angular velocity threshold in rad/s for full stop.
            max_yaw_speed_error: Absolute heading error in radians at which the
                commanded yaw speed reaches the physical `max_w`.
            head_target_min_distance: Minimum head-to-target distance in metres
                for point-tracking rotation corrections.
        """
        self.physics = physics
        self.pos_tolerance = pos_tolerance
        self.angle_tolerance = angle_tolerance
        self.head_tolerance = head_tolerance
        self.vel_tolerance = vel_tolerance
        self.w_tolerance = w_tolerance
        self.max_yaw_speed_error = max_yaw_speed_error
        self.head_target_min_distance = head_target_min_distance
        self.movement = MovementActionController(
            physics,
            pos_tolerance=pos_tolerance,
            angle_tolerance=angle_tolerance,
            vel_tolerance=vel_tolerance,
            w_tolerance=w_tolerance,
            max_yaw_speed_error=max_yaw_speed_error,
        )
        self.head = HeadActionController(
            physics,
            head_tolerance=head_tolerance,
            min_target_distance=head_target_min_distance,
        )

        # Current active command state
        self.command_type: MovementActionType | HeadActionType = MovementActionType.HALT
        self.body_command_type: MovementActionType = MovementActionType.HALT
        self.head_command_type: HeadActionType = HeadActionType.ROTATE_HEAD_RELATIVE
        self.target_point: np.ndarray | None = None
        self.target_head_point: np.ndarray | None = None
        self.target_angle: float = 0.0
        self.body_target_angle: float = 0.0
        self.head_target_angle: float = 0.0
        self.reverse: bool = False
        self.use_rear_head: bool = False

        # Telemetry status flags:
        # body_motion_state: 0 = HALT/IDLE, 1 = MOVING_FORWARD, -1 = MOVING_BACKWARD, 2 = ROTATING
        # body_action_done: True when body motion target is reached / stopped
        # head_control_state: 0 = IDLE/HOLD, 1 = ROTATING_RELATIVE, 2 = POINTING_FRONT, 3 = POINTING_REAR
        # head_action_done: True when head angle target is reached
        self.body_motion_state: int = 0
        self.body_action_done: bool = True
        self.head_control_state: int = 0
        self.head_action_done: bool = True

    def reset(self) -> None:
        """Resets the controller to the default `HALT` state without centring the turret."""
        self.set_halt(centre_head=False)

    def set_halt(self, centre_head: bool = False) -> None:
        """Commands the robot chassis to brake and come to a complete standstill.

        Args:
            centre_head: If True (such as during a watchdog timeout), also
                commands the turret servo to return to `0.0 rad` (forward).
        """
        self.body_command_type = MovementActionType.HALT
        self.movement.set_halt()
        self.command_type = MovementActionType.HALT
        self.body_motion_state = 0
        self.body_action_done = False
        if centre_head:
            self.set_head_relative_angle(0.0)
            self.head_control_state = 1
            self.head_action_done = False
        else:
            self._sync_command_type()

    def set_move_to_point(self, target_xy: tuple[float, float] | np.ndarray, reverse: bool = False) -> None:
        """Commands the chassis to drive to a global 2D waypoint.

        Args:
            target_xy: Target world coordinates `(x, y)` in metres.
            reverse: If True, drives backwards towards `target_xy` instead of
                forwards.
        """
        self.body_command_type = MovementActionType.MOVE_TO_POINT
        self.movement.set_move_to_point(target_xy, reverse=reverse)
        self.command_type = MovementActionType.MOVE_TO_POINT
        self.target_point = np.asarray(target_xy, dtype=np.float32)
        self.reverse = bool(reverse)
        self.body_motion_state = -1 if self.reverse else 1
        self.body_action_done = False
        self._sync_command_type()

    def set_rotate_to_angle(self, target_theta: float) -> None:
        """Commands the robot chassis to rotate in place to a global heading.

        Args:
            target_theta: Desired global yaw angle in radians (wrapped to `[-pi, pi)`).
        """
        self.body_command_type = MovementActionType.ROTATE_TO_ANGLE
        self.movement.set_rotate_to_angle(target_theta)
        self.command_type = MovementActionType.ROTATE_TO_ANGLE
        self.target_angle = _wrap_angle(float(target_theta))
        self.body_target_angle = self.target_angle
        self.body_motion_state = 2
        self.body_action_done = False
        self._sync_command_type()

    def set_head_relative_angle(self, rel_angle: float) -> None:
        """Commands the sensor turret to rotate to an angle relative to the chassis.

        Args:
            rel_angle: Desired turret angle in radians relative to the chassis
                forward axis, clamped to `[-max_head_angle, max_head_angle]`.
        """
        self.head_command_type = HeadActionType.ROTATE_HEAD_RELATIVE
        self.head.set_relative_angle(rel_angle)
        self._sync_command_type()
        self.target_angle = float(
            np.clip(_wrap_angle(float(rel_angle)), -self.physics.max_head_angle, self.physics.max_head_angle)
        )
        self.head_target_angle = self.target_angle
        self.head_control_state = 1
        self.head_action_done = False

    def set_point_head_at(
        self,
        target_xy: tuple[float, float] | np.ndarray,
        use_rear: bool = False,
    ) -> None:
        """Points either the front or rear of the offset turret towards a world coordinate.

        Args:
            target_xy: Target world coordinates `(x, y)` in metres.
            use_rear: If True, aims the rear turret axis (`+pi` offset) at `target_xy`.
        """
        self.head_command_type = HeadActionType.POINT_HEAD_AT
        self.head.set_point_at(target_xy, use_rear=use_rear)
        self._sync_command_type()
        self.target_head_point = np.asarray(target_xy, dtype=np.float32)
        self.use_rear_head = bool(use_rear)
        self.head_control_state = 3 if self.use_rear_head else 2
        self.head_action_done = False

    def _sync_command_type(self) -> None:
        """Synchronises `self.command_type` to expose a single active command identifier.

        Prioritises active chassis movement commands over turret-only commands for
        consistent telemetry and HUD status reporting.
        when both subsystems are idle.
        """
        if self.body_command_type != MovementActionType.HALT:
            self.command_type = self.body_command_type
        else:
            self.command_type = self.head_command_type

    @staticmethod
    def _relative_target_features(
        target_xy: np.ndarray | None,
        state: np.ndarray,
        world_size: float,
    ) -> np.ndarray:
        if target_xy is None:
            return np.zeros(3, dtype=np.float32)

        dx = float(target_xy[0]) - float(state[0])
        dy = float(target_xy[1]) - float(state[1])
        distance = float(np.hypot(dx, dy))
        if distance <= 1e-12:
            return np.zeros(3, dtype=np.float32)

        rel_angle = _wrap_angle(float(np.arctan2(dy, dx)) - float(state[2]))
        max_distance = world_size * np.sqrt(2.0)
        return np.array(
            [
                np.sin(rel_angle),
                np.cos(rel_angle),
                np.clip(distance / max_distance, 0.0, 1.0),
            ],
            dtype=np.float32,
        )

    def get_telemetry_vector(
        self,
        state: np.ndarray,
        world_size: float,
    ) -> np.ndarray:
        """Encodes low-level movement and head control state and targets.

        Layout:
            - Movement command one-hot in `MovementActionType` order (3).
            - Head command one-hot in `HeadActionType` order (2).
            - Body motion one-hot for `[idle, forward, reverse, rotating]` (4).
            - Head state one-hot for `[idle, relative, front, rear]` (4).
            - Body and head low-level completion flags (2).
            - Head rotation target `[sin(angle), cos(angle)]` (2).
            - Head point target `[sin(bearing), cos(bearing), distance_norm]` (3).
            - Body rotation target relative to robot heading `[sin, cos]` (2).
            - Movement point target `[sin(bearing), cos(bearing), distance_norm]` (3).

        Point-target bearings are relative to the robot heading and distances are
        normalised by the arena diagonal. Inapplicable point/rotation targets are
        zero-filled.

        The vector contains movement command type (3), head command type (2), body
        motion state (4), head control state (4), completion flags (2), head target
        angle (2), head target point (3), body target rotation (2), and body target
        point (3), for 25 values total.
        """
        movement_command = np.array(
            [float(self.body_command_type == action) for action in MovementActionType],
            dtype=np.float32,
        )
        head_command = np.array(
            [float(self.head_command_type == action) for action in HeadActionType],
            dtype=np.float32,
        )
        body_motion_state = np.array(
            [
                float(self.body_motion_state == state_code)
                for state_code in (0, 1, -1, 2)
            ],
            dtype=np.float32,
        )
        head_control_state = np.array(
            [
                float(self.head_control_state == state_code)
                for state_code in (0, 1, 2, 3)
            ],
            dtype=np.float32,
        )

        head_target_angle = (
            np.array(
                [np.sin(self.head_target_angle), np.cos(self.head_target_angle)],
                dtype=np.float32,
            )
            if self.head_command_type == HeadActionType.ROTATE_HEAD_RELATIVE
            else np.zeros(2, dtype=np.float32)
        )
        head_target_point = self._relative_target_features(
            self.target_head_point
            if self.head_command_type == HeadActionType.POINT_HEAD_AT
            else None,
            state,
            world_size,
        )
        body_target_rotation = (
            np.array(
                [
                    np.sin(_wrap_angle(self.body_target_angle - float(state[2]))),
                    np.cos(_wrap_angle(self.body_target_angle - float(state[2]))),
                ],
                dtype=np.float32,
            )
            if self.body_command_type == MovementActionType.ROTATE_TO_ANGLE
            else np.zeros(2, dtype=np.float32)
        )
        body_target_point = self._relative_target_features(
            self.target_point
            if self.body_command_type == MovementActionType.MOVE_TO_POINT
            else None,
            state,
            world_size,
        )
        return np.concatenate(
            [
                movement_command,
                head_command,
                body_motion_state,
                head_control_state,
                np.array(
                    [float(self.body_action_done), float(self.head_action_done)],
                    dtype=np.float32,
                ),
                head_target_angle,
                head_target_point,
                body_target_rotation,
                body_target_point,
            ],
            axis=0,
        ).astype(np.float32)

    def _compute_head_servo(self, head_angle: float, desired_head_angle: float, dt: float) -> tuple[float, bool]:
        """Computes the normalised turret angular velocity command and completion status.

        Clamps `desired_head_angle` to the turret's symmetric mechanical travel limits
        (`[-max_head_angle, max_head_angle]`) and computes a proportional velocity
        command scaled by `max_head_w`.

        Args:
            head_angle: Current turret angle relative to the chassis in radians.
            desired_head_angle: Target relative turret angle in radians.
            dt: Control integration step size in seconds.

        Returns:
            A tuple `(head_w_norm, is_done)` where `head_w_norm` is clamped to
            `[-1.0, 1.0]` and `is_done` is True once the angular error falls within
            `head_tolerance`.
        """
        clamped_target = float(
            np.clip(desired_head_angle, -self.physics.max_head_angle, self.physics.max_head_angle)
        )
        err = clamped_target - head_angle
        if abs(err) <= self.head_tolerance:
            return 0.0, True

        desired_w = np.clip(err / max(dt, 1e-3), -self.physics.max_head_w, self.physics.max_head_w)
        head_w_norm = float(np.clip(desired_w / self.physics.max_head_w, -1.0, 1.0))
        return head_w_norm, False

    def compute_action(self, state: np.ndarray, dt: float = 0.1) -> tuple[np.ndarray, bool]:
        """Computes closed-loop motor and turret commands for the current robot state.

        Evaluates independent control laws for the active chassis command (`HALT`,
        `MOVE_TO_POINT`, `ROTATE_TO_ANGLE`) and turret command (`ROTATE_HEAD_RELATIVE`,
        `POINT_HEAD_AT`).
        Updates telemetry status flags and converts desired linear and angular
        velocities into clamped left/right wheel-speed setpoints.

        Args:
            state: Current 6-element robot state vector
                `[x, y, theta, v, w, head_angle]`.
            dt: Control integration step size in seconds (default 0.1 s).

        Returns:
            A tuple `(action, all_done)` where `action` is a `np.float32` array
            `[left_speed_norm, right_speed_norm, head_w_norm]` in `[-1.0, 1.0]`
            and `all_done` is
            True when both chassis and turret objectives are satisfied.
        """
        # Keep the two specialised controllers synchronised with facade state,
        # including direct assignments used by the environment's watchdog paths.
        self.movement.command_type = self.body_command_type
        self.movement.target_point = self.target_point
        self.movement.target_angle = self.body_target_angle
        self.movement.reverse = self.reverse
        self.head.command_type = self.head_command_type
        self.head.target_angle = self.head_target_angle
        self.head.target_point = self.target_head_point
        self.head.use_rear = self.use_rear_head

        head_w_norm, head_done = self.head.compute(
            state,
            dt=dt,
        )
        net_drive, diff_drive, body_done = self.movement.compute(state)

        self.body_motion_state = self.movement.motion_state
        self.body_action_done = self.movement.action_done
        self.head_control_state = self.head.control_state
        self.head_action_done = self.head.action_done

        wheel_speed_delta = diff_drive * self.physics.max_w * self.physics.wheel_track / (
            2.0 * self.physics.max_v
        )
        u_left = float(np.clip(net_drive - wheel_speed_delta, -1.0, 1.0))
        u_right = float(np.clip(net_drive + wheel_speed_delta, -1.0, 1.0))
        self._sync_command_type()
        return np.array([u_left, u_right, head_w_norm], dtype=np.float32), bool(body_done and head_done)
