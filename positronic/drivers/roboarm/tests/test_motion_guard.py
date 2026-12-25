"""The motion for which the guard gives a reason to stop, with the limits of a made-up arm of three joints."""

import numpy as np
import pytest

from positronic.drivers.roboarm.standalone.motion_guard import JointSpeedCurve, MotionGuard, MotionLimits, MotionStop

_JOINTS = 3
_LIMITS = MotionLimits(
    jump_rad=0.25,
    jumps_to_stop=3,
    speed=JointSpeedCurve(
        cap=np.array([1.0, 2.0, 3.0]),
        offset=np.full(_JOINTS, 0.5),
        gain=np.full(_JOINTS, 16.0),
        lower_stop=np.full(_JOINTS, -2.0),
        upper_stop=np.full(_JOINTS, 2.0),
    ),
    speed_fraction=0.5,
    still_rad_s=0.125,
)
_HOME = np.zeros(_JOINTS)
_STILL = np.zeros(_JOINTS)


def _target(jump: float, joint: int = 0) -> np.ndarray:
    return (np.eye(_JOINTS)[joint] * jump)[None]


def _command_jumps(guard: MotionGuard, jumps: int, jump: float, joint: int = 0) -> None:
    """Command a first target, then ``jumps`` changes of ``jump`` rad on ``joint``."""
    for step in range(jumps + 1):
        guard.command(_target(jump * (step % 2), joint), [0])


def _stops(
    guard: MotionGuard, joint_vel: np.ndarray = _STILL, joint_pos: np.ndarray = _HOME
) -> list[MotionStop | None]:
    return guard.stops(joint_pos[None], joint_vel[None])


def test_a_still_arm_has_no_stop():
    assert _stops(MotionGuard(1, _LIMITS)) == [None]


@pytest.mark.parametrize('joint', range(_JOINTS))
def test_the_jump_that_reaches_the_count_on_any_joint_is_a_stop_and_the_one_before_is_not(joint: int):
    guard = MotionGuard(1, _LIMITS)
    _command_jumps(guard, _LIMITS.jumps_to_stop - 1, 0.26, joint)
    assert _stops(guard) == [None]
    guard = MotionGuard(1, _LIMITS)
    _command_jumps(guard, _LIMITS.jumps_to_stop, 0.26, joint)
    assert _stops(guard) == [MotionStop.TARGET_JUMPS]


def test_target_changes_at_the_bound_are_no_jumps():
    guard = MotionGuard(1, _LIMITS)
    _command_jumps(guard, 10, _LIMITS.jump_rad)
    assert _stops(guard) == [None]


def test_a_reset_starts_the_count_of_jumps_again_for_its_slots_alone():
    guard = MotionGuard(2, _LIMITS)
    for step in range(_LIMITS.jumps_to_stop + 1):
        guard.command(np.concatenate([_target(1.0 * (step % 2))] * 2), [0, 1])
    guard.reset([0])
    assert guard.stops(np.zeros((2, _JOINTS)), np.zeros((2, _JOINTS))) == [None, MotionStop.TARGET_JUMPS]


def test_a_slot_with_no_command_keeps_its_count():
    guard = MotionGuard(2, _LIMITS)
    guard.command(np.concatenate([_target(0.0)] * 2), [0, 1])
    for step in range(_LIMITS.jumps_to_stop):
        guard.command(_target(1.0 * ((step + 1) % 2)), [1])
    assert guard.stops(np.zeros((2, _JOINTS)), np.zeros((2, _JOINTS))) == [None, MotionStop.TARGET_JUMPS]


@pytest.mark.parametrize('joint', range(_JOINTS))
def test_a_joint_speed_above_the_part_of_its_limit_is_a_stop(joint: int):
    bound = _LIMITS.speed_fraction * _LIMITS.speed.cap[joint]
    below, above = (np.eye(_JOINTS)[joint] * (bound + d) for d in (-0.01, 0.01))
    assert _stops(MotionGuard(1, _LIMITS), below) == [None]
    assert _stops(MotionGuard(1, _LIMITS), -above) == [MotionStop.JOINT_SPEED]


def test_the_speed_limit_falls_toward_the_stop_that_the_joint_moves_to():
    near_upper = np.full((1, _JOINTS), 1.9375)
    np.testing.assert_allclose(_LIMITS.speed.limit(near_upper, np.ones((1, _JOINTS))), [[0.5, 0.5, 0.5]])
    np.testing.assert_allclose(_LIMITS.speed.limit(near_upper, -np.ones((1, _JOINTS))), [[1.0, 2.0, 3.0]])


def test_a_joint_that_jitters_at_a_zero_limit_has_no_stop():
    past_stop = np.full(_JOINTS, 2.1)
    assert _stops(MotionGuard(1, _LIMITS), np.full(_JOINTS, _LIMITS.still_rad_s), past_stop) == [None]
    assert _stops(MotionGuard(1, _LIMITS), np.full(_JOINTS, 0.13), past_stop) == [MotionStop.JOINT_SPEED]


def test_the_jump_stop_comes_before_the_speed_stop():
    guard = MotionGuard(1, _LIMITS)
    _command_jumps(guard, _LIMITS.jumps_to_stop, 1.0)
    assert _stops(guard, np.full(_JOINTS, 9.0)) == [MotionStop.TARGET_JUMPS]
