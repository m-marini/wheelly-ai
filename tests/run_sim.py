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

"""Standalone simulation runner for `WheellyEnv`.

Designed to execute from `/home/marco/git/wheelly-ai/tests/run_sim.py`
with the simulation package located in `/home/marco/git/wheelly-ai/wheely_ai/env/`.
Demonstrates a heuristic event-driven inference policy with a configurable
minimum interval combining ArUco landmark memory, obstacle disengagement,
periodic turret scans, and high-level movement behaviors. All robot actions
are issued through the high-level behavior API.
"""

import sys
from pathlib import Path
import numpy as np

# Ensure project root (`/home/marco/git/wheelly-ai`) is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wheelly_ai.env.behavior import HeadBehaviorType, MovementBehaviourType
from wheelly_ai.env.env import WheellyEnv
from wheelly_ai.env.path_planner import PathNotFoundError

def run_simulation(
    seed: int = 42,
    max_steps: int = 120000,
    minimum_inference_interval: float = 1.0,
) -> None:
    """Runs an interactive closed-loop simulation of `WheellyEnv` with live Pygame rendering.

    Instantiates the multi-rate simulation environment and executes a rule-based
    inference loop, waking on movement/head behavior events, but never more often
    than `minimum_inference_interval`:
        1. Uses high-level marker, obstacle, and unknown-cell navigation actions,
           or scan rotations when no eligible marker is memorised.
        2. Disengages from blocked sides and scans the turret for landmarks.
        3. Runs the full set of high-level movement macros every 20 cycles.

    Logs pruned ArUco markers, periodic telemetry diagnostics, and termination
    causes to stdout, cleanly releasing Pygame resources on exit.

    Args:
        seed: Random seed passed to `WheellyEnv.reset` for deterministic arena
            and landmark generation (default 42).
        max_steps: Maximum number of environment steps before truncation
            (default 120000).
        minimum_inference_interval: Minimum elapsed robot time in seconds
            between inference cycles (default 1.0).
    """
    env = WheellyEnv(
        world_size=13.8,
        num_obstacles=8,
        num_aruco_markers=4,
        goal_marker_id=1,
        max_steps=max_steps,
        inference_period=minimum_inference_interval,
        render_mode="human",
    )

    obs, info = env.reset(seed=seed)
    movement_macro = (
        MovementBehaviourType.OBSTACLE_DISENGAGE,
        MovementBehaviourType.MICRO_FORWARD,
        MovementBehaviourType.MICRO_BACKWARD,
        MovementBehaviourType.MICRO_ROTATE_LEFT,
        MovementBehaviourType.MICRO_ROTATE_RIGHT,
        MovementBehaviourType.SCAN_ROTATE_LEFT,
        MovementBehaviourType.SCAN_ROTATE_RIGHT,
        MovementBehaviourType.ROTATE_TO_NEAREST_MARKER,
        MovementBehaviourType.ROTATE_REAR_TO_NEAREST_MARKER,
        MovementBehaviourType.MOVE_TO_NEAREST_MARKER,
        MovementBehaviourType.MOVE_TO_NEAREST_OBSTACLE,
        MovementBehaviourType.MOVE_TO_NEAREST_UNKNOWN_CELL,
        MovementBehaviourType.ROTATE_TO_NEAREST_OBSTACLE,
        MovementBehaviourType.ROTATE_REAR_TO_NEAREST_OBSTACLE,
        MovementBehaviourType.HALT,
    )
    movement_macro_active = False
    movement_macro_index = 0
    movement_macro_interval = 20
    navigation_macro = (
        MovementBehaviourType.ROTATE_TO_NEAREST_MARKER,
        MovementBehaviourType.MICRO_FORWARD,
        MovementBehaviourType.ROTATE_REAR_TO_NEAREST_MARKER,
        MovementBehaviourType.MICRO_FORWARD,
    )
    navigation_macro_index = 0
    inference_count = 0
    pending_movement_inference = True
    pending_head_inference = True
    last_inference_time: float | None = None

    def has_eligible_known_marker() -> bool:
        return any(
            np.hypot(
                float(marker["x"]) - float(env.state[0]),
                float(marker["y"]) - float(env.state[1]),
            )
            >= env.minimum_marker_distance
            for marker in env.detected_aruco_memory.values()
        )

    def has_eligible_known_obstacle() -> bool:
        ix, iy = np.nonzero(env.mapper.log_odds > 0.0)
        points = np.column_stack(
            ((ix + 0.5) * env.mapper.resolution, (iy + 0.5) * env.mapper.resolution)
        )
        return bool(
            np.any(
                np.linalg.norm(points - env.state[:2], axis=1)
                >= env.minimum_marker_distance
            )
        )

    print("Simulation started. Close the Pygame window (X) at any time to stop cleanly.")

    try:
        while True:
            movement_inference_due = pending_movement_inference
            head_inference_due = pending_head_inference
            minimum_interval_elapsed = (
                last_inference_time is None
                or env.robot_time - last_inference_time + 1e-12
                >= minimum_inference_interval
            )
            if (
                (movement_inference_due or head_inference_due)
                and minimum_interval_elapsed
            ):
                if (
                    not movement_macro_active
                    and inference_count > 0
                    and inference_count % movement_macro_interval == 0
                ):
                    movement_macro_active = True
                    movement_macro_index = 0
                    print(
                        f"[t={env.robot_time:5.1f}s] "
                        "Starting high-level movement macro."
                    )

                running_movement_macro = movement_macro_active
                if movement_inference_due:
                    if running_movement_macro:
                        behavior = movement_macro[movement_macro_index]
                        if behavior in (
                            MovementBehaviourType.ROTATE_TO_NEAREST_MARKER,
                            MovementBehaviourType.ROTATE_REAR_TO_NEAREST_MARKER,
                            MovementBehaviourType.MOVE_TO_NEAREST_MARKER,
                        ) and not has_eligible_known_marker():
                            print(
                                f"[t={env.robot_time:5.1f}s] No eligible known marker; "
                                "skipping marker-directed rotation."
                            )
                            behavior = MovementBehaviourType.HALT
                        if behavior in (
                            MovementBehaviourType.ROTATE_TO_NEAREST_OBSTACLE,
                            MovementBehaviourType.ROTATE_REAR_TO_NEAREST_OBSTACLE,
                        ) and not has_eligible_known_obstacle():
                            print(
                                f"[t={env.robot_time:5.1f}s] No eligible known obstacle; "
                                "skipping obstacle-directed rotation."
                            )
                            behavior = MovementBehaviourType.HALT
                        if (
                            behavior == MovementBehaviourType.MICRO_FORWARD
                            and env.block_forward
                        ) or (
                            behavior == MovementBehaviourType.MICRO_BACKWARD
                            and env.block_backward
                        ):
                            behavior = MovementBehaviourType.HALT
                        try:
                            env.set_movement_behavior(behavior)
                        except (ValueError, PathNotFoundError) as error:
                            if behavior not in (
                                MovementBehaviourType.MOVE_TO_NEAREST_MARKER,
                                MovementBehaviourType.MOVE_TO_NEAREST_OBSTACLE,
                                MovementBehaviourType.MOVE_TO_NEAREST_UNKNOWN_CELL,
                            ):
                                raise
                            print(
                                f"[t={env.robot_time:5.1f}s] "
                                f"Could not plan navigation path: {error}. "
                                "Stopping this macro."
                            )
                            env.set_movement_behavior(MovementBehaviourType.HALT)
                    else:
                        behavior = navigation_macro[navigation_macro_index]
                        if env.block_forward or env.block_backward:
                            behavior = MovementBehaviourType.OBSTACLE_DISENGAGE
                        elif behavior in (
                            MovementBehaviourType.ROTATE_TO_NEAREST_MARKER,
                            MovementBehaviourType.ROTATE_REAR_TO_NEAREST_MARKER,
                        ) and not has_eligible_known_marker():
                            behavior = (
                                MovementBehaviourType.SCAN_ROTATE_LEFT
                                if navigation_macro_index % 2 == 0
                                else MovementBehaviourType.SCAN_ROTATE_RIGHT
                            )
                        env.set_movement_behavior(behavior)
                else:
                    env.set_movement_behavior(MovementBehaviourType.CONTINUE)

                if head_inference_due:
                    env.set_head_action(HeadBehaviorType.SCAN_FULL)
                else:
                    env.set_head_action(HeadBehaviorType.CONTINUE)
                inference_count += 1
                pending_movement_inference = False
                pending_head_inference = False
                last_inference_time = env.robot_time
            else:
                running_movement_macro = movement_macro_active

            obs, reward, terminated, truncated, info = env.step_command(
                until_behavior_event=True
            )
            pending_movement_inference |= info.get(
                "movement_behavior_event", False
            )
            pending_head_inference |= info.get("head_behavior_event", False)

            if (
                running_movement_macro
                and info["movement_behavior_event"]
                and info["movement_behavior_done"]
            ):
                movement_macro_index += 1
                if movement_macro_index == len(movement_macro):
                    movement_macro_active = False
                    print(f"[t={info['sim_time']:5.1f}s] Movement macro completed.")
            elif (
                not running_movement_macro
                and info["movement_behavior_event"]
                and info["movement_behavior_done"]
            ):
                navigation_macro_index = (navigation_macro_index + 1) % len(
                    navigation_macro
                )

            if info.get("aruco_forgotten_cycle"):
                print(f"[t={info['sim_time']:5.1f}s] Negative observation pruned markers: {info['aruco_forgotten_cycle']}")
            if (
                (inference_count > 0 and inference_count % 5 == 0)
                or terminated
                or truncated
            ):
                movement_behavior = info["movement_behavior"] or "-"
                movement_status = "RUNNING" if not info["movement_behavior_done"] else "DONE"
                print(
                    f"[t={info['sim_time']:5.1f}s | step={inference_count:3d}] "
                    f"macro={movement_behavior:<20s} [{movement_status}] | "
                    f"aruco_mem={list(info['aruco_memory'].keys())} | "
                    f"tlm_age={info['telemetry_age_ms']:.0f}ms | "
                    f"reward={reward:+.2f}"
                )

            if terminated or truncated:
                if info.get("quit_requested"):
                    print("Simulation interrupted by window close.")
                elif info.get("is_success"):
                    print(f"Goal reached in {info['sim_time']:.1f}s!")
                else:
                    print("Maximum inference steps reached.")
                break

    except KeyboardInterrupt:
        print("Simulation interrupted by user (Ctrl+C).")
    finally:
        env.close()


if __name__ == "__main__":
    run_simulation()
