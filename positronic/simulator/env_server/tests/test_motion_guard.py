"""The motion of an FR3 arm that the guard stops, checked at a DROID home pose."""

import numpy as np
import pytest

from positronic.simulator.env_server import motion_guard, protocol
from positronic.simulator.env_server.motion_guard import MotionGuard, fr3_speed_limit

_HOME = np.array([0.0, -0.628, 0.0, -2.513, 0.0, 1.885, 0.0])
_STILL = np.zeros(7)


def _guard(slots: int) -> MotionGuard:
    return MotionGuard(slots, fr3_speed_limit)


def _target(jump: float, joint: int = 0) -> np.ndarray:
    return (_HOME + np.eye(7)[joint] * jump)[None]


def _faults(guard: MotionGuard, joint_vel: np.ndarray = _STILL) -> list[str | None]:
    return guard.faults(_HOME[None], joint_vel[None])


def test_a_still_arm_at_home_has_no_fault():
    assert _faults(_guard(1)) == [None]


def test_the_first_command_of_an_episode_is_no_jump():
    guard = _guard(1)
    guard.command(_target(1.0), [0])
    guard.command(_target(0.0), [0])
    assert _faults(guard) == [None]


@pytest.mark.parametrize('joint', range(7))
def test_the_second_target_jump_above_the_bound_on_any_joint_is_a_fault(joint: int):
    guard = _guard(1)
    jump = motion_guard.JUMP_RAD + 0.01
    for step in range(3):
        guard.command(_target(jump * (step % 2), joint), [0])
    assert _faults(guard) == [protocol.FAULT_TARGET_JUMPS]


def test_target_changes_at_the_bound_are_no_jumps():
    guard = _guard(1)
    for step in range(10):
        guard.command(_target(motion_guard.JUMP_RAD * (step % 2)), [0])
    assert _faults(guard) == [None]


def test_a_reset_starts_the_count_of_jumps_again_for_its_slots_alone():
    guard = _guard(2)
    for step in range(3):
        guard.command(np.concatenate([_target(0.5 * (step % 2))] * 2), [0, 1])
    guard.reset([0])
    assert guard.faults(np.stack([_HOME] * 2), np.zeros((2, 7))) == [None, protocol.FAULT_TARGET_JUMPS]


def test_a_slot_with_no_command_keeps_its_count():
    guard = _guard(2)
    guard.command(np.concatenate([_target(0.0)] * 2), [0, 1])
    guard.command(_target(0.5), [1])
    guard.command(_target(0.0), [1])
    assert guard.faults(np.stack([_HOME] * 2), np.zeros((2, 7))) == [None, protocol.FAULT_TARGET_JUMPS]


def test_the_fr3_speed_limit_at_home_is_the_cap_of_each_joint():
    limit = fr3_speed_limit(_HOME[None], np.ones((1, 7)))[0]
    np.testing.assert_allclose(limit, [2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])


def test_the_fr3_speed_limit_falls_to_zero_at_a_joint_limit_in_the_direction_of_the_limit():
    at_limit = _HOME.copy()
    at_limit[3] = -0.1458
    assert fr3_speed_limit(at_limit[None], np.ones((1, 7)))[0, 3] == 0.0
    assert fr3_speed_limit(at_limit[None], -np.ones((1, 7)))[0, 3] == pytest.approx(2.62)


@pytest.mark.parametrize('joint', range(7))
def test_a_joint_speed_above_the_part_of_its_fr3_limit_is_a_fault(joint: int):
    cap = fr3_speed_limit(_HOME[None], np.ones((1, 7)))[0, joint]
    below, above = (np.eye(7)[joint] * cap * (motion_guard.SPEED_FRACTION + d) for d in (-0.01, 0.01))
    assert _faults(_guard(1), below) == [None]
    assert _faults(_guard(1), -above) == [protocol.FAULT_JOINT_SPEED]


def test_a_joint_that_jitters_at_a_zero_limit_has_no_fault():
    at_limit = _HOME.copy()
    at_limit[3] = -0.1
    jitter = np.eye(7)[3] * motion_guard.STILL_RAD_S * 0.5
    assert _guard(1).faults(at_limit[None], jitter[None]) == [None]


def test_the_jump_fault_comes_before_the_speed_fault():
    guard = _guard(1)
    for step in range(3):
        guard.command(_target(0.5 * (step % 2)), [0])
    assert _faults(guard, np.full(7, 9.0)) == [protocol.FAULT_TARGET_JUMPS]
