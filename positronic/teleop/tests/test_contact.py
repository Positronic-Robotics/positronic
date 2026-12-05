from collections.abc import Sequence

import numpy as np
import pytest

from positronic.teleop.contact import ContactChange, ContactSense, ContactUpdate

# A force estimate that is not zero with no contact, as the Franka gives with a gripper on it
OFFSET = np.array([3.0, -2.0, 5.0, 0.1, 0.2, 0.3])
# The time between two frames, as at the 100 Hz of the frames of a session
STEP_SEC = 0.01


def _wrench(push: float) -> np.ndarray:
    """``OFFSET`` with ``push`` newtons more along z."""
    return OFFSET + np.array([0.0, 0.0, push, 0.0, 0.0, 0.0])


def _sense() -> ContactSense:
    return ContactSense(10.0, window_sec=0.3)


def _start_frames(sense: ContactSense, pushes: Sequence[float | None]) -> list[int]:
    """The frames of ``pushes``, one each ``STEP_SEC``, in which a contact started. None is a frame with control off."""
    updates = [
        sense.update(index * STEP_SEC, None if push is None else _wrench(push)) for index, push in enumerate(pushes)
    ]
    return [index for index, update in enumerate(updates) if update.contact is ContactChange.STARTED]


def _hold(push: float, seconds: float) -> list[float]:
    return [push] * round(seconds / STEP_SEC)


def _ramp(start: float, end: float, seconds: float) -> list[float]:
    """The pushes from ``start`` to ``end`` in ``seconds``, without ``start``."""
    return list(np.linspace(start, end, round(seconds / STEP_SEC) + 1)[1:])


def test_a_slow_drift_of_the_force_starts_no_contact():
    assert _start_frames(_sense(), _ramp(0.0, 20.0, 5.0)) == []


def test_a_fast_step_of_the_force_starts_one_contact():
    # The step passes 10 N at its ninth frame
    assert _start_frames(_sense(), _hold(0.0, 0.5) + _ramp(0.0, 12.0, 0.1) + _hold(12.0, 1.0)) == [50 + 8]


def test_a_pull_away_also_starts_a_contact():
    assert _start_frames(_sense(), _hold(0.0, 0.5) + [-11.0]) == [50]


def test_a_push_that_holds_and_drifts_after_a_step_starts_no_second_contact():
    pushes = _hold(0.0, 0.5) + [12.0] + _ramp(12.0, 32.0, 5.0)
    assert _start_frames(_sense(), pushes) == [50]


def test_a_release_starts_no_contact_and_a_new_step_after_it_starts_one():
    pushes = _hold(0.0, 0.5) + _ramp(0.0, 12.0, 0.1) + _hold(12.0, 1.0) + _ramp(12.0, 0.0, 0.1) + _hold(0.0, 1.0)
    second_step = len(pushes)
    pushes += _ramp(0.0, 12.0, 0.1) + _hold(12.0, 1.0)
    assert _start_frames(_sense(), pushes) == [50 + 8, second_step + 8]


def test_a_tap_shorter_than_the_window_starts_one_contact():
    pushes = _hold(0.0, 0.5) + _hold(12.0, 0.1) + _hold(0.0, 1.0)
    second_tap = len(pushes)
    pushes += _hold(12.0, 0.1) + _hold(0.0, 1.0)
    assert _start_frames(_sense(), pushes) == [50, second_tap]


def test_a_contact_ends_only_below_half_the_limit_so_a_force_near_the_limit_starts_one_contact():
    pushes = _hold(0.0, 0.5) + [11.0, 9.0, 11.0, 6.0, 11.0, 4.0, 11.0]
    assert _start_frames(_sense(), pushes) == [50, 56]


def test_a_change_of_exactly_half_the_limit_keeps_the_contact():
    assert _start_frames(_sense(), _hold(0.0, 0.5) + [11.0, 5.0, 11.0]) == [50]


def test_control_off_forgets_the_contact():
    pushes = _hold(0.0, 0.5) + _hold(12.0, 0.05) + [None] + _hold(0.0, 0.05) + _hold(12.0, 0.05)
    assert _start_frames(_sense(), pushes) == [50, 61]


def test_control_off_forgets_the_force_before_it():
    assert _start_frames(_sense(), _hold(0.0, 0.5) + [None] + _hold(12.0, 0.5)) == []


def test_the_window_counts_by_the_instant_of_the_frames_not_by_their_number():
    sense = _sense()
    # A step of 12 N in 0.1 s, in 100 frames 1 ms apart: 30 frames span only 3.6 N of it
    pushes = np.linspace(0.0, 12.0, 101)
    updates = [sense.update(index * 0.001, _wrench(push)) for index, push in enumerate(pushes)]
    assert [update.contact for update in updates].count(ContactChange.STARTED) == 1


def _starts_after_a_pause(pushes: Sequence[float]) -> list[int]:
    """The frames of ``pushes`` in which a contact started. The frames come one each ``STEP_SEC`` after 0.5 s of frames
    with no push and a pause of 2 s with control on."""
    sense = _sense()
    _start_frames(sense, _hold(0.0, 0.5))
    updates = [sense.update(2.5 + index * STEP_SEC, _wrench(push)) for index, push in enumerate(pushes)]
    return [index for index, update in enumerate(updates) if update.contact is ContactChange.STARTED]


def test_a_drift_during_a_pause_longer_than_the_window_starts_no_contact():
    assert _starts_after_a_pause(_hold(20.0, 0.5)) == []


def test_a_fast_step_after_a_pause_longer_than_the_window_starts_one_contact():
    assert _starts_after_a_pause(_hold(20.0, 0.5) + [32.0] + _hold(32.0, 0.5)) == [50]


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_a_force_that_is_not_finite_is_skipped_and_a_later_fast_step_starts_one_contact(bad):
    sense = _sense()
    _start_frames(sense, _hold(0.0, 0.5))
    assert sense.update(0.5, _wrench(bad)) == ContactUpdate(ContactChange.NONE, 0.0, non_finite_force=True)
    pushes = _hold(0.0, 0.5) + [12.0] + _hold(12.0, 0.5)
    updates = [sense.update(0.51 + index * STEP_SEC, _wrench(push)) for index, push in enumerate(pushes)]
    assert [index for index, update in enumerate(updates) if update.contact is ContactChange.STARTED] == [50]
    assert all(np.isfinite(update.force_change) and not update.non_finite_force for update in updates)


def test_an_all_zero_wrench_is_no_sample_so_entering_and_leaving_it_under_a_load_starts_no_contact():
    """A Franka sends six zeros when it has no estimate. The arm holds a load of 12 N before and after."""
    load = [_wrench(12.0)] * 50
    wrenches = load + [np.zeros(6)] * 20 + load + [_wrench(24.0)] * 50
    sense = _sense()
    updates = [sense.update(index * STEP_SEC, wrench) for index, wrench in enumerate(wrenches)]
    assert [index for index, update in enumerate(updates) if update.contact is ContactChange.STARTED] == [120]
    assert all(update == ContactUpdate(ContactChange.NONE, 0.0, non_finite_force=False) for update in updates[50:70])


def test_the_torque_of_the_wrench_does_not_count():
    sense = _sense()
    assert sense.update(0.0, OFFSET) == ContactUpdate(ContactChange.NONE, 0.0, non_finite_force=False)
    torque = OFFSET + np.array([0.0, 0.0, 0.0, 50.0, 50.0, 50.0])
    assert sense.update(0.01, torque) == ContactUpdate(ContactChange.NONE, 0.0, non_finite_force=False)


@pytest.mark.parametrize('force', [0.0, -1.0, float('nan'), float('inf')])
def test_a_limit_that_is_not_finite_and_positive_is_refused(force):
    with pytest.raises(ValueError, match='force'):
        ContactSense(force, window_sec=0.3)


@pytest.mark.parametrize('window_sec', [0.0, -1.0, float('nan'), float('inf')])
def test_a_window_that_is_not_finite_and_positive_is_refused(window_sec):
    with pytest.raises(ValueError, match='window_sec'):
        ContactSense(10.0, window_sec)


def test_each_update_gives_the_change_of_the_force_within_the_window_in_its_frame():
    sense = _sense()
    sense.update(0.0, _wrench(0.0))
    assert sense.update(0.1, _wrench(4.0)).force_change == pytest.approx(4.0)
    assert sense.update(0.5, _wrench(4.0)).force_change == pytest.approx(0.0)
    assert sense.update(0.6, None).force_change == 0.0
