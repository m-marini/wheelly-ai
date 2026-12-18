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

class ActionType(Enum):
    """Enumeration of high-level symbolic motion and turret commands."""

    HALT = 0
    MOVE_TO_POINT = 1
    ROTATE_TO_ANGLE = 2
    ROTATE_HEAD_RELATIVE = 3
    POINT_HEAD_AT = 4


def _wrap_angle(angle: float) -> float:
    """Wraps an angle in radians to the half-open interval `[-pi, pi)`.

    Args:
        angle: Input angle in radians.

    Returns:
        Normalised angle in `[-pi, pi)` as a Python float.
    """
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


class RobotActionController:
    """Closed-loop motion controller for the Wheelly differential-drive robot.

    Translates symbolic high-level chassis and sensor-turret commands into
    normalised low-level motor thrust and turret angular-velocity commands
    `[u_left, u_right, head_w_norm]` in `[-1.0, 1.0]`. Accounts for chassis
    inertia, wheel track geometry, offset turret kinematics, and mechanical
    travel limits whilst maintaining independent telemetry status flags.

    Attributes:
        physics (RobotPhysics): Reference physical model defining velocity,
            wheel track, and turret mechanical limits.
        pos_tolerance (float): Euclidean distance threshold in metres for
            waypoint arrival (default 0.05 m).
        angle_tolerance (float): Heading error threshold in radians for chassis
            rotation completion (default 2.0 deg).
        head_tolerance (float): Turret angle error threshold in radians for
            servo alignment completion (default 1.5 deg).
        vel_tolerance (float): Linear speed threshold in m/s below which the
            chassis is considered stationary (default 0.015 m/s).
        w_tolerance (float): Angular speed threshold in rad/s below which
            chassis yaw rate is considered stationary (default 2.0 deg/s).
        command_type (ActionType): Primary active command exposed for HUD and
            telemetry reporting.
        body_command_type (ActionType): Active chassis movement command.
        head_command_type (ActionType): Active sensor turret command.
        target_point (np.ndarray | None): World `(x, y)` waypoint in metres for
            `MOVE_TO_POINT`.
        target_head_point (np.ndarray | None): World `(x, y)` target in metres
            for `POINT_HEAD_AT`.
        target_angle (float): Target heading or relative turret angle in radians.
        reverse (bool): If True, executes `MOVE_TO_POINT` in reverse gear.
        use_rear_head (bool): If True, aligns the rear sensor of the turret with
            `target_head_point` instead of the front optical axis.
        assist_body_rotation (bool): If True, rotates the chassis to bring
            targets exceeding the turret's +/- 65 deg limits within reach.
        centre_head_on_halt (bool): If True, returns the turret to 0.0 rad
            during a `HALT` command (e.g. on watchdog timeout).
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
        pos_tolerance: float = 0.05,                        # 5 cm position arrival threshold
        angle_tolerance: float = float(np.deg2rad(2.0)),    # 2 deg body heading threshold
        head_tolerance: float = float(np.deg2rad(1.5)),     # 1.5 deg turret angle threshold
        vel_tolerance: float = 0.015,                       # 1.5 cm/s stop threshold
        w_tolerance: float = float(np.deg2rad(2.0)),        # 2 deg/s angular stop threshold
    ):
        """Initialises the closed-loop controller and resets telemetry flags.

        Args:
            physics: `RobotPhysics` instance providing kinematic and dynamic bounds.
            pos_tolerance: Arrival radius in metres around `target_point`.
            angle_tolerance: Angular tolerance in radians for chassis heading targets.
            head_tolerance: Angular tolerance in radians for turret angle targets.
            vel_tolerance: Residual linear velocity threshold in m/s for full stop.
            w_tolerance: Residual angular velocity threshold in rad/s for full stop.
        """
        self.physics = physics
        self.pos_tolerance = pos_tolerance
        self.angle_tolerance = angle_tolerance
        self.head_tolerance = head_tolerance
        self.vel_tolerance = vel_tolerance
        self.w_tolerance = w_tolerance

        # Current active command state
        self.command_type: ActionType = ActionType.HALT
        self.body_command_type: ActionType = ActionType.HALT
        self.head_command_type: ActionType = ActionType.HALT
        self.target_point: np.ndarray | None = None
        self.target_head_point: np.ndarray | None = None
        self.target_angle: float = 0.0
        self.reverse: bool = False
        self.use_rear_head: bool = False
        self.assist_body_rotation: bool = True
        self.centre_head_on_halt: bool = False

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
        self.body_command_type = ActionType.HALT
        self.head_command_type = ActionType.ROTATE_HEAD_RELATIVE if centre_head else ActionType.HALT
        self.command_type = ActionType.HALT
        self.centre_head_on_halt = bool(centre_head)
        self.body_motion_state = 0
        self.body_action_done = False
        if self.centre_head_on_halt:
            self.head_control_state = 1
            self.head_action_done = False
        else:
            self.head_control_state = 0
            self.head_action_done = True

    def set_move_to_point(self, target_xy: tuple[float, float] | np.ndarray, reverse: bool = False) -> None:
        """Commands the chassis to drive to a global 2D waypoint.

        Args:
            target_xy: Target world coordinates `(x, y)` in metres.
            reverse: If True, drives backwards towards `target_xy` instead of
                forwards.
        """
        self.body_command_type = ActionType.MOVE_TO_POINT
        self.command_type = ActionType.MOVE_TO_POINT
        self.centre_head_on_halt = False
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
        self.body_command_type = ActionType.ROTATE_TO_ANGLE
        self.command_type = ActionType.ROTATE_TO_ANGLE
        self.centre_head_on_halt = False
        self.target_angle = _wrap_angle(float(target_theta))
        self.body_motion_state = 2
        self.body_action_done = False
        self._sync_command_type()

    def set_head_relative_angle(self, rel_angle: float) -> None:
        """Commands the sensor turret to rotate to an angle relative to the chassis.

        Args:
            rel_angle: Desired turret angle in radians relative to the chassis
                forward axis, clamped to `[-max_head_angle, max_head_angle]`.
        """
        self.head_command_type = ActionType.ROTATE_HEAD_RELATIVE
        self._sync_command_type()
        self.centre_head_on_halt = False
        self.target_angle = float(
            np.clip(_wrap_angle(float(rel_angle)), -self.physics.max_head_angle, self.physics.max_head_angle)
        )
        self.head_control_state = 1
        self.head_action_done = False

    def set_point_head_at(
        self,
        target_xy: tuple[float, float] | np.ndarray,
        use_rear: bool = False,
        assist_body_rotation: bool = False,
    ) -> None:
        """Points either the front or rear of the offset turret towards a world coordinate.

        If `assist_body_rotation` is enabled and the required bearing exceeds the
        turret's mechanical stops (`+/- 65 deg`), the chassis automatically rotates
        to bring the target within the turret's reachable arc (provided the chassis
        is currently in `HALT` mode).

        Args:
            target_xy: Target world coordinates `(x, y)` in metres.
            use_rear: If True, aims the rear turret axis (`+pi` offset) at `target_xy`.
            assist_body_rotation: If True, allows chassis yaw assistance when the
                target falls outside the turret's mechanical travel range.
        """
        self.head_command_type = ActionType.POINT_HEAD_AT
        self._sync_command_type()
        self.centre_head_on_halt = False
        self.target_head_point = np.asarray(target_xy, dtype=np.float32)
        self.use_rear_head = bool(use_rear)
        self.assist_body_rotation = bool(assist_body_rotation)
        self.head_control_state = 3 if self.use_rear_head else 2
        self.head_action_done = False

    def _sync_command_type(self) -> None:
        """Synchronises `self.command_type` to expose a single active command identifier.

        Prioritises active chassis movement commands over turret-only commands for
        consistent telemetry and HUD status reporting, defaulting to `ActionType.HALT`
        when both subsystems are idle.
        """
        if self.body_command_type != ActionType.HALT:
            self.command_type = self.body_command_type
        elif self.head_command_type != ActionType.HALT:
            self.command_type = self.head_command_type
        else:
            self.command_type = ActionType.HALT

    def get_telemetry_vector(self) -> np.ndarray:
        """Encodes the active controller state into a 5-element normalised telemetry vector.

        Vector layout:
            0. `command_type_norm`: `ActionType.value / 4.0` in `[0.0, 1.0]`.
            1. `body_motion_state_norm`: `body_motion_state / 2.0` in `[-0.5, 1.0]`
               (`0.0` = halt, `0.5` = forward, `-0.5` = reverse, `1.0` = rotating).
            2. `body_action_done`: `1.0` if the chassis motion target is reached or
               stopped, else `0.0`.
            3. `head_control_state_norm`: `head_control_state / 3.0` in `[0.0, 1.0]`
               (`0.0` = idle, `0.33` = relative, `0.67` = pointing front, `1.0` = pointing rear).
            4. `head_action_done`: `1.0` if the turret angle target is reached or idle,
               else `0.0`.

        Returns:
            1D `np.float32` array of shape `(5,)`.
        """
        return np.array([
            float(self.command_type.value) / 4.0,
            float(self.body_motion_state) / 2.0,
            float(self.body_action_done),
            float(self.head_control_state) / 3.0,
            float(self.head_action_done),
        ], dtype=np.float32)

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

    def _compute_body_angle_pd(self, angle_err: float, curr_w: float) -> float:
        """Evaluates a proportional-derivative (PD) controller for chassis yaw alignment.

        Args:
            angle_err: Signed angular error `desired_theta - current_theta` in radians.
            curr_w: Current chassis yaw rate in rad/s.

        Returns:
            Normalised differential drive torque in `[-1.0, 1.0]`.
        """
        kp = 2.8
        kd = 0.85
        diff_drive = kp * angle_err - kd * (curr_w / self.physics.max_w)
        return float(np.clip(diff_drive, -1.0, 1.0))

    def compute_action(self, state: np.ndarray, dt: float = 0.1) -> tuple[np.ndarray, bool]:
        """Computes closed-loop motor and turret commands for the current robot state.

        Evaluates independent control laws for the active chassis command (`HALT`,
        `MOVE_TO_POINT`, `ROTATE_TO_ANGLE`) and turret command (`ROTATE_HEAD_RELATIVE`,
        `POINT_HEAD_AT`, or `centre_head_on_halt`). When `POINT_HEAD_AT` exceeds the
        turret's mechanical stops and `assist_body_rotation` is enabled whilst the
        chassis is halted, applies differential yaw torque to assist alignment.
        Updates telemetry status flags and mixes linear and differential efforts into
        clamped left/right wheel commands.

        Args:
            state: Current 6-element robot state vector
                `[x, y, theta, v, w, head_angle]`.
            dt: Control integration step size in seconds (default 0.1 s).

        Returns:
            A tuple `(action, all_done)` where `action` is a `np.float32` array
            `[u_left, u_right, head_w_norm]` in `[-1.0, 1.0]` and `all_done` is
            True when both chassis and turret objectives are satisfied.
        """
        x, y, theta, curr_v, curr_w, head_angle = [float(val) for val in state]
        body_done = True
        head_done = True

        if self.body_command_type == ActionType.HALT:
            net_drive = float(np.clip(-3.0 * (curr_v / self.physics.max_v), -1.0, 1.0))
            diff_drive = float(np.clip(-2.5 * (curr_w / self.physics.max_w), -1.0, 1.0))
            is_stopped = abs(curr_v) <= self.vel_tolerance and abs(curr_w) <= self.w_tolerance
            self.body_motion_state = 0
            self.body_action_done = bool(is_stopped)
            body_done = bool(is_stopped)
        elif self.body_command_type == ActionType.MOVE_TO_POINT and self.target_point is not None:
            dx = float(self.target_point[0]) - x
            dy = float(self.target_point[1]) - y
            dist = float(np.hypot(dx, dy))
            if dist <= self.pos_tolerance:
                net_drive = float(np.clip(-3.0 * (curr_v / self.physics.max_v), -1.0, 1.0))
                diff_drive = float(np.clip(-2.5 * (curr_w / self.physics.max_w), -1.0, 1.0))
                done = abs(curr_v) <= self.vel_tolerance
                self.body_motion_state = 0 if done else (-1 if self.reverse else 1)
                self.body_action_done = bool(done)
                body_done = bool(done)
            else:
                bearing = float(np.arctan2(dy, dx))
                desired_heading = _wrap_angle(bearing + np.pi) if self.reverse else bearing
                heading_err = _wrap_angle(desired_heading - theta)
                diff_drive = self._compute_body_angle_pd(heading_err, curr_w)
                alignment = max(0.0, float(np.cos(heading_err)))
                speed_gain = float(np.clip(dist * 3.5, 0.25, 1.0)) * (alignment ** 2)
                braking_term = 0.6 * (curr_v / self.physics.max_v)
                direction = -1.0 if self.reverse else 1.0
                net_drive = float(np.clip(direction * speed_gain - braking_term, -1.0, 1.0))
                if abs(heading_err) > np.deg2rad(60.0):
                    net_drive = float(np.clip(-2.0 * (curr_v / self.physics.max_v), -0.5, 0.5))
                    self.body_motion_state = 2
                else:
                    self.body_motion_state = -1 if self.reverse else 1
                self.body_action_done = False
                body_done = False
        elif self.body_command_type == ActionType.ROTATE_TO_ANGLE:
            angle_err = _wrap_angle(self.target_angle - theta)
            net_drive = float(np.clip(-3.0 * (curr_v / self.physics.max_v), -1.0, 1.0))
            if abs(angle_err) <= self.angle_tolerance and abs(curr_w) <= self.w_tolerance:
                diff_drive = float(np.clip(-2.5 * (curr_w / self.physics.max_w), -1.0, 1.0))
                self.body_motion_state = 0
                self.body_action_done = True
                body_done = True
            else:
                self.body_motion_state = 2
                self.body_action_done = False
                diff_drive = self._compute_body_angle_pd(angle_err, curr_w)
                body_done = False
        else:
            net_drive = float(np.clip(-3.0 * (curr_v / self.physics.max_v), -1.0, 1.0))
            diff_drive = float(np.clip(-2.5 * (curr_w / self.physics.max_w), -1.0, 1.0))
            body_done = abs(curr_v) <= self.vel_tolerance and abs(curr_w) <= self.w_tolerance

        head_w_norm = 0.0
        if self.head_command_type == ActionType.ROTATE_HEAD_RELATIVE:
            head_w_norm, head_done = self._compute_head_servo(head_angle, self.target_angle, dt)
            self.head_control_state = 0 if head_done else 1
            self.head_action_done = bool(head_done)
        elif self.head_command_type == ActionType.POINT_HEAD_AT and self.target_head_point is not None:
            hx, hy = self.physics.get_head_world_pos(x, y, theta)
            dx = float(self.target_head_point[0]) - hx
            dy = float(self.target_head_point[1]) - hy
            world_bearing = float(np.arctan2(dy, dx))
            desired_head_world = _wrap_angle(world_bearing + np.pi) if self.use_rear_head else world_bearing
            desired_rel_head = _wrap_angle(desired_head_world - theta)
            body_aligned = True
            if self.assist_body_rotation and abs(desired_rel_head) > self.physics.max_head_angle:
                excess = (
                    desired_rel_head - self.physics.max_head_angle
                    if desired_rel_head > 0.0
                    else desired_rel_head + self.physics.max_head_angle
                )
                if self.body_command_type == ActionType.HALT:
                    diff_drive = self._compute_body_angle_pd(excess, curr_w)
                    body_aligned = abs(excess) <= self.angle_tolerance
                    net_drive = float(np.clip(-3.0 * (curr_v / self.physics.max_v), -1.0, 1.0))
            head_w_target = float(np.clip(desired_rel_head, -self.physics.max_head_angle, self.physics.max_head_angle))
            head_w_norm, head_done = self._compute_head_servo(head_angle, head_w_target, dt)
            within_mech_limit = abs(desired_rel_head) <= (self.physics.max_head_angle + self.head_tolerance)
            done = bool(head_done and within_mech_limit and body_aligned)
            active_mode = 3 if self.use_rear_head else 2
            self.head_control_state = 0 if done else active_mode
            self.head_action_done = bool(done)
            head_done = bool(done)
        elif self.centre_head_on_halt:
            head_w_norm, head_done = self._compute_head_servo(head_angle, 0.0, dt)
            self.head_control_state = 0 if head_done else 1
            self.head_action_done = bool(head_done)
        else:
            self.head_control_state = 0
            self.head_action_done = True
            head_done = True

        u_left = float(np.clip(net_drive - diff_drive, -1.0, 1.0))
        u_right = float(np.clip(net_drive + diff_drive, -1.0, 1.0))
        self._sync_command_type()
        return np.array([u_left, u_right, head_w_norm], dtype=np.float32), bool(body_done and head_done)
