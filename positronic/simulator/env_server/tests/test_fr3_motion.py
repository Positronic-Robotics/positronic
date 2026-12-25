"""The FR3 limits of the DROID sims, their wire faults, and their import without Positronic."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from positronic.drivers.roboarm.standalone import motion_guard
from positronic.simulator.env_server import fr3_motion, protocol
from positronic.simulator.env_server.launcher import PYTHONPATH_ENV

_HOME = np.array([[0.0, -0.628, 0.0, -2.513, 0.0, 1.885, 0.0]])


def test_each_stop_of_the_guard_has_its_wire_fault():
    guard = motion_guard.MotionGuard(1, fr3_motion.FR3_LIMITS)
    assert fr3_motion.motion_faults(guard, _HOME, np.zeros((1, 7))) == [None]
    assert fr3_motion.motion_faults(guard, _HOME, np.full((1, 7), 9.0)) == [protocol.FAULT_JOINT_SPEED]
    for jump in (0.0, 0.5, 0.0):
        guard.command(_HOME + jump, [0])
    assert fr3_motion.motion_faults(guard, _HOME, np.zeros((1, 7))) == [protocol.FAULT_TARGET_JUMPS]


def test_the_fr3_speed_curve_is_the_curve_of_shared_kinematics():
    sk = pytest.importorskip('shared_kinematics')
    table = sk.arm_table('fr3').joint_speed
    speed = fr3_motion.FR3_LIMITS.speed
    np.testing.assert_allclose(speed.cap, [joint.max_speed for joint in table.joints])
    np.testing.assert_allclose(speed.offset, [joint.offset for joint in table.joints])
    np.testing.assert_allclose(speed.gain, [2 * joint.accel for joint in table.joints])
    np.testing.assert_allclose(speed.lower_stop, [joint.lower for joint in table.joints])
    np.testing.assert_allclose(speed.upper_stop, [joint.upper for joint in table.joints])


def test_the_guard_imports_in_an_interpreter_without_positronic():
    folders = (Path(fr3_motion.__file__).parent, Path(motion_guard.__file__).parent)
    code = "import sys, fr3_motion; assert not {'positronic', 'pimm'} & set(sys.modules)"
    env = {**os.environ, PYTHONPATH_ENV: os.pathsep.join(str(folder) for folder in folders)}
    subprocess.run([sys.executable, '-c', code], env=env, cwd=folders[0], check=True, timeout=60)
