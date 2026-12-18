"""
Standalone simulation runner for WheellyEnv.
Designed to run from `/home/marco/git/wheelly-ai/tests/run_sim.py`
with the simulation package located in `/home/marco/git/wheelly-ai/wheely_ai/env/`.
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
    env = WheellyEnv(
        world_size=14.0,
        num_obstacles=8,
        num_aruco_markers=4,
        goal_marker_id=10,
        max_steps=max_steps,
        render_mode="human",
    )

    obs, info = env.reset(seed=seed)
    scan_angles = [np.deg2rad(-55.0), np.deg2rad(0.0), np.deg2rad(55.0)]
    scan_idx = 0

    print("Simulation started. Close the Pygame window (X) at any time to stop cleanly.")

    try:
        while True:
            # --- 1000 ms (1 Hz) Inference Decision Logic ---
            aruco_mem = env.get_memorised_aruco_dict()

            # 1. If the goal ArUco marker (#10) has been spotted and memorised, navigate to its estimated position
            if 10 in aruco_mem:
                target_xy = (aruco_mem[10]["x"], aruco_mem[10]["y"])
                env.set_command("move_to_point", target_xy=target_xy, reverse=False)

            # 2. If blocked in front, reverse slightly to clear the obstacle
            elif env.block_forward:
                x, y, theta, _, _, _ = env.state
                back_xy = (x - 0.6 * np.cos(theta), y - 0.6 * np.sin(theta))
                env.set_command("move_to_point", target_xy=back_xy, reverse=True)

            # 3. Sweep turret every 3 inference cycles while advancing towards the goal
            elif env.current_step % 3 == 0:
                target_head = float(scan_angles[scan_idx % len(scan_angles)])
                scan_idx += 1
                env.set_command("rotate_head_relative", rel_angle=target_head)

            # 4. Otherwise advance towards the goal coordinates
            else:
                env.set_command("move_to_point", target_xy=tuple(env.goal), reverse=False)

            # Execute one 1000 ms cycle (10 physics substeps of 100 ms each)
            obs, reward, terminated, truncated, info = env.step_command()

            if info.get("aruco_forgotten_cycle"):
                print(f"[t={info['sim_time']:5.1f}s] Negative observation pruned markers: {info['aruco_forgotten_cycle']}")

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
