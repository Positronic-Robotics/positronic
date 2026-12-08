"""A YAM arm back in reach after targets that it cannot reach: it moves no joint past the speed cap in a tick, ramps the
joint speed, and keeps its posture. A target can come as joints or as a pose, and can leave reach by a move or by a
turn."""

import numpy as np
import pytest

from positronic.drivers.roboarm.tests import reach_return
from positronic.drivers.roboarm.tests import yam_harness as harness
from positronic.drivers.roboarm.yam import driver as yam
from positronic.drivers.roboarm.yam.kinematics import YamKinematics

JOINT_SPEED_CAP_RAD_S = yam._Arm._MAX_STREAMED_JOINT_SPEED_RAD_S
JOINT_ACCEL_BOUND_RAD_S2 = JOINT_SPEED_CAP_RAD_S / reach_return.RAMP_S
TIMING = reach_return.Timing()
SAME_JOINT_RAD = 0.01
SAME_POINT_M = 0.005
NO_ACCELERATION_CAP = 'The YAM driver has no acceleration cap on a streamed step'
LONG_TURN = 'The YAM IK turns the grip the long way round to reach a target'


@pytest.fixture(scope='module', params=[False, True], ids=['no_box', 'box'])
def box(request):
    """No box, or the box of the YAM guard."""
    if not request.param:
        return None
    pytest.importorskip('shared_kinematics')
    return harness.guard_box()


def _sent(case: harness.Case, box) -> tuple[np.ndarray, np.ndarray]:
    """The times from the case start and the joints that the driver sent, from the first far target to the case end."""
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=box)
    t = trace.times - trace.start_s
    inside = (t >= TIMING.hold_s) & (t <= trace.case.duration_s)
    return t[inside], trace.sent[inside, :6]


@pytest.fixture(scope='module')
def joint_return(box) -> tuple[np.ndarray, np.ndarray]:
    return _sent(harness.joint_return_case(TIMING), box)


@pytest.fixture(scope='module')
def pose_return(box) -> tuple[np.ndarray, np.ndarray]:
    return _sent(harness.reach_return_case(TIMING.hold_s, TIMING.far_s, TIMING.back_s, TIMING.rate_hz), box)


@pytest.fixture(scope='module')
def turn_return(box) -> tuple[np.ndarray, np.ndarray]:
    return _sent(harness.turn_return_case(TIMING), box)


def _grip_turn_rad(q: np.ndarray) -> float:
    kin = YamKinematics()
    return reach_return.largest_turn_rad([kin.fk(joints).rotation for joints in q])


def test_a_joint_target_return_ends_at_the_joints_back_in_reach(joint_return):
    _, back = harness.return_joints()
    np.testing.assert_allclose(joint_return[1][-1], back, atol=SAME_JOINT_RAD)


def test_a_joint_target_return_moves_no_joint_past_the_speed_cap_in_a_tick(joint_return):
    speeds = reach_return.joint_speeds(*joint_return)
    assert np.max(np.abs(speeds)) <= JOINT_SPEED_CAP_RAD_S * (1 + reach_return.CAP_ROUNDING)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=NO_ACCELERATION_CAP)
def test_a_joint_target_return_ramps_the_joint_speed(joint_return):
    accelerations = reach_return.joint_accelerations(*joint_return)
    assert np.max(np.abs(accelerations)) <= JOINT_ACCEL_BOUND_RAD_S2 * (1 + reach_return.CAP_ROUNDING)


def test_the_return_into_reach_turns_the_grip_less_than_30_degrees(pose_return):
    back = YamKinematics().fk(pose_return[1][-1]).translation
    np.testing.assert_allclose(back, harness.RETURN_XYZ, atol=SAME_POINT_M)
    assert _grip_turn_rad(pose_return[1]) < reach_return.MAX_GRIP_TURN_RAD


def test_a_turn_back_into_reach_moves_no_joint_past_the_speed_cap_in_a_tick(turn_return):
    speeds = reach_return.joint_speeds(*turn_return)
    assert np.max(np.abs(speeds)) <= JOINT_SPEED_CAP_RAD_S * (1 + reach_return.CAP_ROUNDING)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=LONG_TURN)
def test_a_turn_back_into_reach_turns_the_grip_less_than_30_degrees(turn_return):
    assert _grip_turn_rad(turn_return[1]) < reach_return.MAX_GRIP_TURN_RAD
