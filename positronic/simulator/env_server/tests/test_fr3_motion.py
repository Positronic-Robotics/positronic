"""The FR3 limits of the DROID sims, the wire faults of their motion, and their import without Positronic."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from positronic.drivers.roboarm.standalone import motion_guard
from positronic.simulator.env_server import fr3_motion, motion_fault, protocol
from positronic.simulator.env_server.launcher import PYTHONPATH_ENV

_HOME = np.array([[0.0, -0.628, 0.0, -2.513, 0.0, 1.885, 0.0]])


def test_each_stop_of_the_guard_has_its_wire_fault():
    guard = motion_guard.MotionGuard(1, fr3_motion.FR3_LIMITS)
    assert motion_fault.motion_faults(guard, _HOME, np.zeros((1, 7))) == [None]
    assert motion_fault.motion_faults(guard, _HOME, np.full((1, 7), 9.0)) == [protocol.FAULT_JOINT_SPEED]
    for jump in (0.0, 0.5, 0.0):
        guard.command(_HOME + jump, [0])
    assert motion_fault.motion_faults(guard, _HOME, np.zeros((1, 7))) == [protocol.FAULT_TARGET_JUMPS]


def test_the_fr3_speed_curve_is_the_curve_of_shared_kinematics():
    sk = pytest.importorskip('shared_kinematics')
    table = sk.arm_table('fr3').joint_speed
    speed = fr3_motion.FR3_LIMITS.speed
    np.testing.assert_allclose(speed.cap, [joint.max_speed for joint in table.joints])
    np.testing.assert_allclose(speed.offset, [joint.offset for joint in table.joints])
    np.testing.assert_allclose(speed.gain, [2 * joint.accel for joint in table.joints])
    np.testing.assert_allclose(speed.lower_stop, [joint.lower for joint in table.joints])
    np.testing.assert_allclose(speed.upper_stop, [joint.upper for joint in table.joints])


def test_the_speed_limit_at_home_is_the_cap_of_each_joint():
    limit = fr3_motion.FR3_LIMITS.speed.limit(_HOME, np.ones((1, 7)))[0]
    np.testing.assert_allclose(limit, [2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])


def test_the_speed_limit_falls_to_zero_at_a_joint_stop_in_the_direction_of_the_stop():
    at_stop = _HOME.copy()
    at_stop[0, 3] = -0.1458
    assert fr3_motion.FR3_LIMITS.speed.limit(at_stop, np.ones((1, 7)))[0, 3] == 0.0
    assert fr3_motion.FR3_LIMITS.speed.limit(at_stop, -np.ones((1, 7)))[0, 3] == pytest.approx(2.62)


def test_the_modules_of_the_guard_import_no_package_but_numpy_beside_the_wire_protocol():
    folders = (Path(fr3_motion.__file__).parent, Path(motion_guard.__file__).parent)
    code = (
        'import sys, numpy, protocol; before = set(sys.modules); import fr3_motion, motion_fault; '
        "new = {name.partition('.')[0] for name in set(sys.modules) - before} - sys.stdlib_module_names; "
        "assert new == {'fr3_motion', 'motion_fault', 'motion_guard'}, new"
    )
    env = {**os.environ, PYTHONPATH_ENV: os.pathsep.join(str(folder) for folder in folders)}
    subprocess.run([sys.executable, '-c', code], env=env, cwd=folders[0], check=True, timeout=60)
