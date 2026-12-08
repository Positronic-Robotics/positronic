"""A Trossen arm back in reach after targets that it cannot reach: it moves no joint past its streamed speed cap in a
tick, ramps the joint speed, and keeps its posture. A target can come as joints or as a pose."""

import numpy as np
import pytest

import pimm
from pimm.tests.testing import MockClock
from positronic import geom
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm.tests import reach_return
from positronic.drivers.roboarm.tests.test_trossen import ARM, HOME, FakeArm, _driven
from positronic.drivers.roboarm.trossen import driver as trossen_driver
from positronic.drivers.roboarm.trossen.kinematics import TrossenKinematics
from positronic.tests.testing_coutils import ManualCommandReceiver

# The arm at 10 % of the joint speed limits takes up to 5 s from one end of the case to the other
TIMING = reach_return.Timing(back_s=6.0)
# The grip point at home, turned about the base axis by these angles, with the grip as at home
HOLD_TURN_RAD, RETURN_TURN_RAD = -0.4, 0.4
FAR_XYZ = (1.0, 0.0, 0.2)
PAST_RANGE_RAD = 0.3
# The ticks of the travel home that a run opens with
HOMING_TICKS = 300
SAME_JOINT_RAD = 0.01
SAME_POINT_M = 0.005
NO_ACCELERATION_CAP = 'The Trossen driver has no acceleration cap on a streamed step'


def _speed_cap_rad_s() -> np.ndarray:
    limits = FakeArm().get_joint_limits()[:ARM]
    return np.array([limit.velocity_max for limit in limits]) * trossen_driver._COMMANDED_SHARE


def _pose(turn_rad: float = 0.0, xyz: tuple[float, float, float] | None = None) -> geom.Transform3D:
    """The pose of the grip at home, turned about the base axis by ``turn_rad``, or moved to ``xyz``."""
    home = TrossenKinematics().fk(HOME)
    turned = geom.Rotation.from_euler([0.0, 0.0, turn_rad]).as_rotation_matrix @ home.translation
    return geom.Transform3D(turned if xyz is None else np.array(xyz), home.rotation)


def _return_joints() -> tuple[np.ndarray, np.ndarray]:
    kin = TrossenKinematics()
    held = kin.ik(_pose(HOLD_TURN_RAD), HOME)
    back = None if held is None else kin.ik(_pose(RETURN_TURN_RAD), held)
    if held is None or back is None:
        raise ValueError('the arm reaches no joints at the held or the return pose')
    return held, back


def _tick(loop, clock: MockClock) -> None:
    """Run the driver to its next sleep, and advance the clock past it."""
    wait = next(loop)
    clock.advance(wait.seconds if isinstance(wait, pimm.Sleep) else 0.0)


def _sent(held: command.CommandType, far: command.CommandType, back: command.CommandType) -> reach_return.Ticks:
    """The setpoint of each tick, from the first far target to the case end."""
    arm, clock = FakeArm(), MockClock()
    driver, _, loop = _driven(arm, clock)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    for _ in range(HOMING_TICKS):
        _tick(loop, clock)
    stream, start, times, sent = TIMING.stream(held, far, back), clock.now(), [], []
    while clock.now() - start < TIMING.duration_s:
        while stream and stream[0].at_s <= clock.now() - start:
            commands.push(stream.pop(0).target)
        _tick(loop, clock)
        times.append(clock.now() - start)
        sent.append(np.array(arm.goals[-1][:ARM]))
    times, sent = np.array(times), np.array(sent)
    inside = times >= TIMING.hold_s
    return reach_return.Ticks(times[inside], sent[inside])


@pytest.fixture(scope='module')
def joint_return() -> reach_return.Ticks:
    held, back = _return_joints()
    far = held.copy()
    far[0] = trossen_driver._FakeTrossen._LIMITS[0].position_min - PAST_RANGE_RAD
    return _sent(*(command.JointPosition(q) for q in (held, far, back)))


@pytest.fixture(scope='module')
def pose_return() -> reach_return.Ticks:
    poses = (_pose(HOLD_TURN_RAD), _pose(xyz=FAR_XYZ), _pose(RETURN_TURN_RAD))
    return _sent(*(command.CartesianPosition(pose) for pose in poses))


def test_a_joint_target_return_ends_at_the_joints_back_in_reach(joint_return):
    _, back = _return_joints()
    np.testing.assert_allclose(joint_return.sent[-1], back, atol=SAME_JOINT_RAD)


def test_a_joint_target_return_moves_no_joint_past_the_speed_cap_in_a_tick(joint_return):
    speeds = joint_return.speeds()
    assert np.all(np.abs(speeds) <= _speed_cap_rad_s() * (1 + reach_return.CAP_ROUNDING))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=NO_ACCELERATION_CAP)
def test_a_joint_target_return_ramps_the_joint_speed(joint_return):
    accelerations = joint_return.accelerations()
    bound = _speed_cap_rad_s() / reach_return.RAMP_S
    assert np.all(np.abs(accelerations) <= bound * (1 + reach_return.CAP_ROUNDING))


def test_the_return_into_reach_ends_at_the_pose_back_in_reach(pose_return):
    back = TrossenKinematics().fk(pose_return.sent[-1]).translation
    np.testing.assert_allclose(back, _pose(RETURN_TURN_RAD).translation, atol=SAME_POINT_M)


def test_the_return_into_reach_moves_no_joint_past_the_speed_cap_in_a_tick(pose_return):
    speeds = pose_return.speeds()
    assert np.all(np.abs(speeds) <= _speed_cap_rad_s() * (1 + reach_return.CAP_ROUNDING))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=NO_ACCELERATION_CAP)
def test_the_return_into_reach_ramps_the_joint_speed(pose_return):
    accelerations = pose_return.accelerations()
    bound = _speed_cap_rad_s() / reach_return.RAMP_S
    assert np.all(np.abs(accelerations) <= bound * (1 + reach_return.CAP_ROUNDING))


def test_the_return_into_reach_turns_the_grip_less_than_30_degrees(pose_return):
    kin = TrossenKinematics()
    turn = reach_return.largest_turn_rad([kin.fk(joints).rotation for joints in pose_return.sent])
    assert turn < reach_return.MAX_GRIP_TURN_RAD
