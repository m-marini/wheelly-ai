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
Demonstrates a heuristic 1 Hz inference policy combining ArUco landmark
memory navigation, alternating forward/reverse target travel, obstacle-clearance
movement, and periodic turret scanning.
"""

import sys
from pathlib import Path
import numpy as np

# Ensure project root (`/home/marco/git/wheelly-ai`) is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wheelly_ai.env.env import WheellyEnv

def run_simulation(seed: int = 42, max_steps: int = 120000) -> None:
    """Runs an interactive closed-loop simulation of `WheellyEnv` with live Pygame rendering.

    Instantiates the multi-rate simulation environment and executes a rule-based
    1 Hz decision loop:
        1. Navigates towards the estimated world coordinates of the configured goal marker
           once memorised in `detected_aruco_memory`, alternating travel direction
           each time the logical target changes.
        2. Moves 0.6 m along the current heading if forward motion is inhibited
           by front bumpers or front LiDAR proximity.
        3. Sweeps the sensor turret across `[-55, 0, +55]` degrees every third
           inference cycle to actively search for landmarks.
        4. Advances directly towards the target coordinates otherwise.

    Logs pruned ArUco markers, periodic telemetry diagnostics, and termination
    causes to stdout, cleanly releasing Pygame resources on exit.

    Args:
        seed: Random seed passed to `WheellyEnv.reset` for deterministic arena
            and landmark generation (default 42).
        max_steps: Maximum number of 1000 ms inference cycles before truncation
            (default 120000).
    """
    env = WheellyEnv(
        world_size=13.8,
        num_obstacles=8,
        num_aruco_markers=4,
        goal_marker_id=1,
        max_steps=max_steps,
        render_mode="human",
    )

    obs, info = env.reset(seed=seed)
    scan_angles = [np.deg2rad(-55.0), np.deg2rad(0.0), np.deg2rad(55.0)]
    scan_idx = 0
    goal_marker_id = env.goal_marker_id
    last_target_key: str | None = None
    reverse_gear = False
    target_revision = 0

    print("Simulation started. Close the Pygame window (X) at any time to stop cleanly.")

    try:
        while True:
            # --- 1000 ms (1 Hz) Inference Decision Logic ---
            aruco_mem = env.get_memorised_aruco_dict()
            target_xy = None
            target_key = None

            # 1. If the configured goal marker is memorised, navigate to its estimated position
            if goal_marker_id is not None and goal_marker_id in aruco_mem:
                target_xy = (aruco_mem[goal_marker_id]["x"], aruco_mem[goal_marker_id]["y"])
                target_key = f"aruco:{goal_marker_id}:{target_revision}"

            # 2. If blocked in front, target a short clearance move
            elif env.block_forward:
                x, y, theta, _, _, _ = env.state
                back_xy = (x - 0.6 * np.cos(theta), y - 0.6 * np.sin(theta))
                target_xy = back_xy
                target_key = "obstacle-clearance"

            # 3. Sweep turret every 3 inference cycles while advancing towards the goal
            elif env.current_step % 3 == 0:
                target_head = float(scan_angles[scan_idx % len(scan_angles)])
                scan_idx += 1
                env.set_head_command("rotate_head_relative", rel_angle=target_head)

            # 4. Otherwise advance towards the goal coordinates
            else:
                target_xy = tuple(env.goal)
                target_key = "goal:" + ",".join(f"{float(value):.3f}" for value in env.goal)

            if target_key is not None and target_xy is not None:
                if target_key != last_target_key:
                    if last_target_key is not None:
                        reverse_gear = not reverse_gear
                    last_target_key = target_key
                env.set_movement_command(
                    "move_to_point",
                    target_xy=target_xy,
                    reverse=reverse_gear,
                )

            # Execute one 1000 ms cycle (10 physics substeps of 100 ms each)
            obs, reward, terminated, truncated, info = env.step_command()

            if info.get("aruco_forgotten_cycle"):
                print(f"[t={info['sim_time']:5.1f}s] Negative observation pruned markers: {info['aruco_forgotten_cycle']}")
            if info.get("goal_reached"):
                target_revision += 1

            if info["inference_step"] % 5 == 0 or terminated or truncated:
                print(
                    f"[t={info['sim_time']:5.1f}s | step={info['inference_step']:3d}] "
                    f"cmd={info['command_type']:<20s} | "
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
