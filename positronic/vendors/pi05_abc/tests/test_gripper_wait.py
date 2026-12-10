import numpy as np
import pytest

from positronic.vendors.pi05_abc import gripper_wait
from positronic.vendors.pi05_abc.gripper_wait import GripperWait

OPEN, CLOSED = 1.0, 0.0
LEFT, RIGHT = 0, 1
CHUNK_LENGTH = 50
# A call cadence that the still check reads as far enough apart.
CALL_SEC = 0.5


def _action(left_width: float, right_width: float, joints: float = 0.0) -> np.ndarray:
    arm_joints = joints + np.arange(6) / 10
    return np.concatenate([arm_joints, [left_width], arm_joints + 1, [right_width]])


def _chunk(left_widths, right_widths=None) -> np.ndarray:
    """A chunk whose joints move by 0.01 per action, with the given gripper widths per action."""
    right_widths = [OPEN] * len(left_widths) if right_widths is None else right_widths
    return np.stack([
        _action(lw, rw, 0.01 * i) for i, (lw, rw) in enumerate(zip(left_widths, right_widths, strict=True))
    ])


def _arm_joints(chunk: np.ndarray, arm: int) -> np.ndarray:
    return chunk[:, arm * gripper_wait.ARM_SIZE : arm * gripper_wait.ARM_SIZE + gripper_wait.GRIP_INDEX]


def _grips(chunk: np.ndarray) -> np.ndarray:
    return chunk[:, [gripper_wait.GRIP_INDEX, gripper_wait.ARM_SIZE + gripper_wait.GRIP_INDEX]]


def _closes_at(index: int) -> np.ndarray:
    return _chunk([OPEN] * index + [CLOSED] * (CHUNK_LENGTH - index))


def _held_chunk(wait: GripperWait, measured_left: float, now_sec: float, command_left: float = CLOSED) -> np.ndarray:
    """The edit of a chunk with no close, at a call where the left arm holds the command `command_left`."""
    chunk = _chunk([command_left] * CHUNK_LENGTH)
    return wait.edit(chunk, _action(command_left, OPEN, 0.5), _action(measured_left, OPEN), now_sec)


def _holds_left(edited: np.ndarray) -> bool:
    return bool(np.all(_arm_joints(edited, LEFT) == _arm_joints(edited, LEFT)[0]))


def test_a_chunk_that_closes_a_gripper_keeps_that_arm_at_the_first_closing_action():
    chunk = _closes_at(10)

    edited = GripperWait().edit(chunk, _action(OPEN, OPEN), _action(OPEN, OPEN), 0.0)

    np.testing.assert_array_equal(_arm_joints(edited, LEFT)[:10], _arm_joints(chunk, LEFT)[:10])
    np.testing.assert_array_equal(_arm_joints(edited, LEFT)[10:], np.tile(_arm_joints(chunk, LEFT)[10], (40, 1)))
    np.testing.assert_array_equal(_arm_joints(edited, RIGHT), _arm_joints(chunk, RIGHT))
    np.testing.assert_array_equal(_grips(edited), _grips(chunk))


@pytest.mark.parametrize(
    ('held_width', 'left_widths'),
    [(OPEN, [OPEN] * CHUNK_LENGTH), (OPEN, [OPEN - 0.05] * CHUNK_LENGTH), (0.3, [0.3] * 10 + [OPEN] * 40)],
    ids=['no close', 'a close within the tolerance', 'an open'],
)
def test_a_chunk_without_a_close_past_the_held_command_is_unchanged(held_width, left_widths):
    held = _action(held_width, OPEN)
    chunk = _chunk(left_widths)

    edited = GripperWait().edit(chunk, held, held, 0.0)

    np.testing.assert_array_equal(edited, chunk)


def test_an_arm_whose_gripper_trails_its_command_holds_at_the_held_command_until_it_reaches_it():
    wait = GripperWait()

    holding = _held_chunk(wait, measured_left=0.6, now_sec=0.0)
    still_closing = _held_chunk(wait, measured_left=0.3, now_sec=CALL_SEC)
    reached = _held_chunk(wait, measured_left=0.05, now_sec=2 * CALL_SEC)

    for edited in (holding, still_closing):
        np.testing.assert_array_equal(_arm_joints(edited, LEFT), np.tile(_action(CLOSED, OPEN, 0.5)[:6], (50, 1)))
        np.testing.assert_array_equal(_arm_joints(edited, RIGHT), _arm_joints(_chunk([CLOSED] * 50), RIGHT))
    np.testing.assert_array_equal(reached, _chunk([CLOSED] * CHUNK_LENGTH))


def test_the_first_call_of_a_hold_never_reads_the_gripper_as_still():
    wait = GripperWait()
    _held_chunk(wait, measured_left=0.6, now_sec=0.0)

    assert _holds_left(_held_chunk(wait, measured_left=0.6, now_sec=0.1))


def test_a_grip_that_stops_short_on_an_object_ends_the_hold_and_holds_no_more_for_that_command():
    wait = GripperWait()

    assert _holds_left(_held_chunk(wait, measured_left=0.3, now_sec=0.0))
    assert not _holds_left(_held_chunk(wait, measured_left=0.29, now_sec=CALL_SEC))
    assert not _holds_left(_held_chunk(wait, measured_left=0.29, now_sec=2 * CALL_SEC))
    assert not _holds_left(_held_chunk(wait, measured_left=0.29, now_sec=10.0))


def test_a_command_that_moves_while_the_gripper_holds_an_object_does_not_hold_again():
    wait = GripperWait()
    _held_chunk(wait, measured_left=0.3, now_sec=0.0)
    _held_chunk(wait, measured_left=0.3, now_sec=CALL_SEC)

    _held_chunk(wait, measured_left=0.3, now_sec=2 * CALL_SEC, command_left=0.15)

    assert not _holds_left(_held_chunk(wait, measured_left=0.3, now_sec=3 * CALL_SEC))


def test_a_close_after_the_command_opened_holds_again():
    wait = GripperWait()
    _held_chunk(wait, measured_left=0.3, now_sec=0.0)
    _held_chunk(wait, measured_left=0.3, now_sec=CALL_SEC)

    _held_chunk(wait, measured_left=OPEN, now_sec=2.0, command_left=OPEN)

    assert _holds_left(_held_chunk(wait, measured_left=0.8, now_sec=3.0))


def test_a_gripper_that_keeps_moving_holds_the_arm_for_at_most_the_max_hold():
    wait = GripperWait()
    times = np.arange(0.0, 5.0, CALL_SEC)
    widths = 0.9 - 0.1 * np.arange(len(times))

    holds = [_holds_left(_held_chunk(wait, measured_left=w, now_sec=t)) for t, w in zip(times, widths, strict=True)]

    assert holds == [t < gripper_wait.MAX_HOLD_SEC for t in times]


def test_each_arm_holds_on_its_own_gripper():
    chunk = _chunk([OPEN] * CHUNK_LENGTH, [CLOSED] * CHUNK_LENGTH)
    held = _action(OPEN, CLOSED)

    edited = GripperWait().edit(chunk, held, _action(OPEN, 0.7), 0.0)

    np.testing.assert_array_equal(_arm_joints(edited, LEFT), _arm_joints(chunk, LEFT))
    np.testing.assert_array_equal(_arm_joints(edited, RIGHT), np.tile(held[7:13], (50, 1)))


def test_a_gripper_that_opens_slower_than_its_command_does_not_hold_the_arm():
    chunk = _chunk([OPEN] * CHUNK_LENGTH)

    edited = GripperWait().edit(chunk, _action(OPEN, OPEN), _action(0.4, OPEN), 0.0)

    np.testing.assert_array_equal(edited, chunk)
