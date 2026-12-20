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

from wheelly_ai.env.env import WheellyEnv


def test_inference_interval_uses_robot_clock_without_shortening_physics_step():
    env = WheellyEnv(
        num_obstacles=0,
        num_aruco_markers=1,
        goal_marker_id=None,
        dt=0.3,
        telemetry_period=0.5,
        inference_period=1.0,
    )
    env.reset(seed=1)

    _, _, _, _, info = env.step(np.zeros(3, dtype=np.float32))

    assert info["sim_time"] == 1.2
    assert info["physics_substep"] == 4
    assert info["telemetry_updated"] is True
    assert np.isclose(env.last_telemetry_time, 1.2)
    env.close()


def test_telemetry_schedule_uses_absolute_robot_clock_deadlines():
    env = WheellyEnv(
        num_obstacles=0,
        num_aruco_markers=1,
        goal_marker_id=None,
        dt=0.2,
        telemetry_period=0.3,
        inference_period=0.2,
    )
    env.reset(seed=2)

    env.step(np.zeros(3, dtype=np.float32))
    _, _, _, _, info = env.step(np.zeros(3, dtype=np.float32))
    assert info["telemetry_updated"] is True
    assert np.isclose(env.last_telemetry_time, 0.4)

    _, _, _, _, info = env.step(np.zeros(3, dtype=np.float32))
    assert info["telemetry_updated"] is True
    assert np.isclose(env.last_telemetry_time, 0.6)
    env.close()


def test_watchdog_expires_using_elapsed_robot_time():
    env = WheellyEnv(
        num_obstacles=0,
        num_aruco_markers=1,
        goal_marker_id=None,
        dt=0.3,
        telemetry_period=0.5,
        inference_period=0.5,
    )
    env.reset(seed=3)
    env.set_movement_command("halt")

    _, _, _, _, info = env.step_command()

    assert info["sim_time"] == 0.6
    assert info["watchdog_triggered"] is True
    env.close()
