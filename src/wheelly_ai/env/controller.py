from enum import Enum
import numpy as np
from .physics import RobotPhysics


class ActionType(Enum):
    HALT = 0
    MOVE_TO_POINT = 1
    ROTATE_TO_ANGLE = 2
    ROTATE_HEAD_RELATIVE = 3
    POINT_HEAD_AT = 4


def _wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi)."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


class RobotActionController:
    """
    High-level motion controller translating symbolic robot commands into
    low-level motor force commands [u_left, u_right, head_w_norm] in [-1, 1],
    accounting for robot inertia, wheel track, and offset turret geometry.
    Tracks independent body motion state and turret control state for telemetry.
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
        self.physics = physics
        self.pos_tolerance = pos_tolerance
        self.angle_tolerance = angle_tolerance
        self.head_tolerance = head_tolerance
        self.vel_tolerance = vel_tolerance
        self.w_tolerance = w_tolerance

        # Current active command state
        self.command_type: ActionType = ActionType.HALT
        self.target_point: np.ndarray | None = None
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
        """Reset controller to HALT state."""
        self.set_halt(centre_head=False)

    def set_halt(self, centre_head: bool = False) -> None:
        """
        Command the robot chassis to brake and come to a full stop.
        If centre_head is True (e.g. watchdog timeout), also return the turret to 0.0 rad (front).
        """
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
        """Command the robot to drive forward (reverse=False) or backward (reverse=True) to target_xy."""
        self.command_type = ActionType.MOVE_TO_POINT
        self.centre_head_on_halt = False
        self.target_point = np.asarray(target_xy, dtype=np.float32)
        self.reverse = bool(reverse)
        self.body_motion_state = -1 if self.reverse else 1
        self.body_action_done = False
        self.head_control_state = 0
        self.head_action_done = True

    def set_rotate_to_angle(self, target_theta: float) -> None:
        """Command the robot chassis to rotate in place to global heading target_theta [rad]."""
        self.command_type = ActionType.ROTATE_TO_ANGLE
        self.centre_head_on_halt = False
        self.target_angle = _wrap_angle(float(target_theta))
        self.body_motion_state = 2
        self.body_action_done = False
        self.head_control_state = 0
        self.head_action_done = True

    def set_head_relative_angle(self, rel_angle: float) -> None:
        """Command the turret to rotate to rel_angle [rad] relative to the robot chassis."""
        self.command_type = ActionType.ROTATE_HEAD_RELATIVE
        self.centre_head_on_halt = False
        self.target_angle = float(
            np.clip(_wrap_angle(float(rel_angle)), -self.physics.max_head_angle, self.physics.max_head_angle)
        )
        self.body_motion_state = 0
        self.body_action_done = True
        self.head_control_state = 1
        self.head_action_done = False

    def set_point_head_at(
        self,
        target_xy: tuple[float, float] | np.ndarray,
        use_rear: bool = False,
        assist_body_rotation: bool = True,
    ) -> None:
        """
        Point either the front (use_rear=False) or rear (use_rear=True) of the offset turret
        towards global point target_xy. If assist_body_rotation is True and the target exceeds
        the turret's +/- 65 deg mechanical limit, the chassis rotates to bring it into range.
        """
        self.command_type = ActionType.POINT_HEAD_AT
        self.centre_head_on_halt = False
        self.target_point = np.asarray(target_xy, dtype=np.float32)
        self.use_rear_head = bool(use_rear)
        self.assist_body_rotation = bool(assist_body_rotation)
        self.body_motion_state = 0
        self.body_action_done = True
        self.head_control_state = 3 if self.use_rear_head else 2
        self.head_action_done = False

    def get_telemetry_vector(self) -> np.ndarray:
        """
        Return a 5-element float32 vector encoding active controller status:
        [
            command_type_norm,      # ActionType.value / 4.0 in [0.0, 1.0]
            body_motion_state_norm, # body_motion_state / 2.0 in [-0.5, 1.0] (0=halt, 0.5=fwd, -0.5=rev, 1.0=rot)
            body_action_done,       # 1.0 if body motion target is reached/stopped, else 0.0
            head_control_state_norm,# head_control_state / 3.0 in [0.0, 1.0] (0=idle, 0.33=rel, 0.67=front, 1.0=rear)
            head_action_done,       # 1.0 if head target is reached/idle, else 0.0
        ]
        """
        return np.array([
            float(self.command_type.value) / 4.0,
            float(self.body_motion_state) / 2.0,
            float(self.body_action_done),
            float(self.head_control_state) / 3.0,
            float(self.head_action_done),
        ], dtype=np.float32)

    def _compute_head_servo(self, head_angle: float, desired_head_angle: float, dt: float) -> tuple[float, bool]:
        """Compute normalised turret angular velocity command [-1, 1] and completion flag."""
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
        """PD controller returning normalised differential torque [-1, 1] for chassis rotation."""
        kp = 2.8
        kd = 0.85
        diff_drive = kp * angle_err - kd * (curr_w / self.physics.max_w)
        return float(np.clip(diff_drive, -1.0, 1.0))

    def compute_action(self, state: np.ndarray, dt: float = 0.1) -> tuple[np.ndarray, bool]:
        """
        Compute low-level motor commands [u_left, u_right, head_w_norm] in [-1, 1]
        for the current high-level command and update body/head status flags.
        """
        x, y, theta, curr_v, curr_w, head_angle = [float(val) for val in state]

        # 1. HALT: active braking on linear and angular velocities (+ optional front head centring)
        if self.command_type == ActionType.HALT:
            net_drive = float(np.clip(-3.0 * (curr_v / self.physics.max_v), -1.0, 1.0))
            diff_drive = float(np.clip(-2.5 * (curr_w / self.physics.max_w), -1.0, 1.0))
            u_left = float(np.clip(net_drive - diff_drive, -1.0, 1.0))
            u_right = float(np.clip(net_drive + diff_drive, -1.0, 1.0))
            is_stopped = abs(curr_v) <= self.vel_tolerance and abs(curr_w) <= self.w_tolerance
            self.body_motion_state = 0
            self.body_action_done = bool(is_stopped)

            if self.centre_head_on_halt:
                head_w_norm, head_done = self._compute_head_servo(head_angle, 0.0, dt)
                self.head_control_state = 0 if head_done else 1
                self.head_action_done = bool(head_done)
                return np.array([u_left, u_right, head_w_norm], dtype=np.float32), bool(is_stopped and head_done)

            self.head_control_state = 0
            self.head_action_done = True
            return np.array([u_left, u_right, 0.0], dtype=np.float32), is_stopped

        # 2. MOVE_TO_POINT: drive forward or backward towards self.target_point
        if self.command_type == ActionType.MOVE_TO_POINT and self.target_point is not None:
            dx = float(self.target_point[0]) - x
            dy = float(self.target_point[1]) - y
            dist = float(np.hypot(dx, dy))
            self.head_control_state = 0
            self.head_action_done = True

            if dist <= self.pos_tolerance:
                net_drive = float(np.clip(-3.0 * (curr_v / self.physics.max_v), -1.0, 1.0))
                diff_drive = float(np.clip(-2.5 * (curr_w / self.physics.max_w), -1.0, 1.0))
                u_left = float(np.clip(net_drive - diff_drive, -1.0, 1.0))
                u_right = float(np.clip(net_drive + diff_drive, -1.0, 1.0))
                done = abs(curr_v) <= self.vel_tolerance
                self.body_motion_state = 0 if done else (-1 if self.reverse else 1)
                self.body_action_done = bool(done)
                return np.array([u_left, u_right, 0.0], dtype=np.float32), done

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
            u_left = float(np.clip(net_drive - diff_drive, -1.0, 1.0))
            u_right = float(np.clip(net_drive + diff_drive, -1.0, 1.0))
            return np.array([u_left, u_right, 0.0], dtype=np.float32), False

        # 3. ROTATE_TO_ANGLE: rotate chassis in place to target global angle
        if self.command_type == ActionType.ROTATE_TO_ANGLE:
            angle_err = _wrap_angle(self.target_angle - theta)
            net_drive = float(np.clip(-3.0 * (curr_v / self.physics.max_v), -1.0, 1.0))
            self.head_control_state = 0
            self.head_action_done = True

            if abs(angle_err) <= self.angle_tolerance and abs(curr_w) <= self.w_tolerance:
                diff_drive = float(np.clip(-2.5 * (curr_w / self.physics.max_w), -1.0, 1.0))
                u_left = float(np.clip(net_drive - diff_drive, -1.0, 1.0))
                u_right = float(np.clip(net_drive + diff_drive, -1.0, 1.0))
                self.body_motion_state = 0
                self.body_action_done = True
                return np.array([u_left, u_right, 0.0], dtype=np.float32), True

            self.body_motion_state = 2
            self.body_action_done = False
            diff_drive = self._compute_body_angle_pd(angle_err, curr_w)
            u_left = float(np.clip(net_drive - diff_drive, -1.0, 1.0))
            u_right = float(np.clip(net_drive + diff_drive, -1.0, 1.0))
            return np.array([u_left, u_right, 0.0], dtype=np.float32), False

        # 4. ROTATE_HEAD_RELATIVE: rotate turret to relative angle wrt robot body
        if self.command_type == ActionType.ROTATE_HEAD_RELATIVE:
            net_drive = float(np.clip(-3.0 * (curr_v / self.physics.max_v), -1.0, 1.0))
            diff_drive = float(np.clip(-2.5 * (curr_w / self.physics.max_w), -1.0, 1.0))
            u_left = float(np.clip(net_drive - diff_drive, -1.0, 1.0))
            u_right = float(np.clip(net_drive + diff_drive, -1.0, 1.0))

            head_w_norm, head_done = self._compute_head_servo(head_angle, self.target_angle, dt)
            self.body_motion_state = 0
            self.body_action_done = abs(curr_v) <= self.vel_tolerance and abs(curr_w) <= self.w_tolerance
            self.head_control_state = 0 if head_done else 1
            self.head_action_done = bool(head_done)
            return np.array([u_left, u_right, head_w_norm], dtype=np.float32), head_done

        # 5. POINT_HEAD_AT: aim front or rear of the offset turret at global point target_xy
        if self.command_type == ActionType.POINT_HEAD_AT and self.target_point is not None:
            hx, hy = self.physics.get_head_world_pos(x, y, theta)
            dx = float(self.target_point[0]) - hx
            dy = float(self.target_point[1]) - hy
            world_bearing = float(np.arctan2(dy, dx))

            desired_head_world = _wrap_angle(world_bearing + np.pi) if self.use_rear_head else world_bearing
            desired_rel_head = _wrap_angle(desired_head_world - theta)

            net_drive = float(np.clip(-3.0 * (curr_v / self.physics.max_v), -1.0, 1.0))
            diff_drive = float(np.clip(-2.5 * (curr_w / self.physics.max_w), -1.0, 1.0))
            body_aligned = True

            if self.assist_body_rotation and abs(desired_rel_head) > self.physics.max_head_angle:
                excess = (
                    desired_rel_head - self.physics.max_head_angle
                    if desired_rel_head > 0.0
                    else desired_rel_head + self.physics.max_head_angle
                )
                diff_drive = self._compute_body_angle_pd(excess, curr_w)
                body_aligned = abs(excess) <= self.angle_tolerance
                self.body_motion_state = 0 if body_aligned else 2
                self.body_action_done = bool(body_aligned)
            else:
                self.body_motion_state = 0
                self.body_action_done = abs(curr_v) <= self.vel_tolerance and abs(curr_w) <= self.w_tolerance

            u_left = float(np.clip(net_drive - diff_drive, -1.0, 1.0))
            u_right = float(np.clip(net_drive + diff_drive, -1.0, 1.0))

            head_w_norm, head_done = self._compute_head_servo(head_angle, desired_rel_head, dt)
            within_mech_limit = abs(desired_rel_head) <= (self.physics.max_head_angle + self.head_tolerance)
            done = bool(head_done and within_mech_limit and body_aligned)

            active_mode = 3 if self.use_rear_head else 2
            self.head_control_state = 0 if done else active_mode
            self.head_action_done = bool(done)
            return np.array([u_left, u_right, head_w_norm], dtype=np.float32), done

        self.body_motion_state = 0
        self.body_action_done = True
        self.head_control_state = 0
        self.head_action_done = True
        return np.zeros(3, dtype=np.float32), True
