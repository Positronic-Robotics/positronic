from collections.abc import Sequence

import numpy as np
import pytest

from positronic.teleop.contact import ContactSense

# A force estimate that is not zero with no contact, as the Franka gives with a gripper on it
OFFSET = np.array([3.0, -2.0, 5.0, 0.1, 0.2, 0.3])


def _wrench(push: float) -> np.ndarray:
    """``OFFSET`` with ``push`` newtons more along z."""
    return OFFSET + np.array([0.0, 0.0, push, 0.0, 0.0, 0.0])


def _starts(sense: ContactSense, pushes: Sequence[float | None]) -> list[bool]:
    """Whether a contact started in each frame of ``pushes``. None is a frame with control off."""
    started = []
    for push in pushes:
        sense.update(None if push is None else _wrench(push))
        started.append(sense.contact_started)
    return started


def test_a_contact_starts_when_the_force_moves_past_the_limit_from_the_force_at_the_start_of_control():
    assert _starts(ContactSense(10.0), [0.0, 4.0, 9.0, 11.0, 12.0]) == [False, False, False, True, False]


def test_a_pull_away_from_the_force_at_the_start_of_control_also_starts_a_contact():
    assert _starts(ContactSense(10.0), [0.0, -11.0]) == [False, True]


def test_a_contact_ends_only_below_half_the_limit_so_a_force_near_the_limit_starts_one_contact():
    pushes = [0.0, 11.0, 9.0, 11.0, 6.0, 11.0, 4.0, 11.0]
    assert _starts(ContactSense(10.0), pushes) == [False, True, False, False, False, False, False, True]


def test_control_off_forgets_the_force_at_the_start_of_control_and_the_contact():
    # Control comes on again at 11 N, so 11 N is no contact, and 22 N is
    assert _starts(ContactSense(10.0), [0.0, 11.0, None, 11.0, 15.0, 22.0]) == [False, True, False, False, False, True]


def test_the_torque_of_the_wrench_does_not_count():
    sense = ContactSense(10.0)
    sense.update(OFFSET)
    sense.update(OFFSET + np.array([0.0, 0.0, 0.0, 50.0, 50.0, 50.0]))
    assert not sense.contact_started and sense.change == 0.0


@pytest.mark.parametrize('force', [0.0, -1.0, float('nan'), float('inf')])
def test_a_limit_that_is_not_finite_and_positive_is_refused(force):
    with pytest.raises(ValueError, match='force'):
        ContactSense(force)


def test_the_change_is_the_change_of_the_force_from_the_start_of_control_in_the_last_frame():
    sense = ContactSense(10.0)
    _starts(sense, [0.0, 4.0])
    assert sense.change == pytest.approx(4.0)
    sense.update(None)
    assert sense.change == 0.0
