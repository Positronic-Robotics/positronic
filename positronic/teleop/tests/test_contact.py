import math
from collections.abc import Collection, Sequence

import numpy as np
import pytest

from positronic.drivers.roboarm import RobotStatus
from positronic.teleop.contact import ContactChange, ContactSense, ContactUpdate

# A force estimate that is not zero with no contact, as the Franka gives with a gripper on it
OFFSET = np.array([3.0, -2.0, 5.0, 0.1, 0.2, 0.3])
# The time between two frames, near the 100 Hz of the frames of a session. A power of two keeps the instants exact.
STEP_SEC = 2.0**-7
TUNING = {'window_sec': 0.3, 'hold_sec': 0.15, 'gap_sec': 3.0, 'after_error_sec': 1.5, 'frozen_sec': 0.1}
# The frames from the frame that crosses the limit to the frame that starts the contact
HOLD_FRAMES = math.ceil(TUNING['hold_sec'] / STEP_SEC)


def _wrench(push: float, frame: int = 0) -> np.ndarray:
    """``OFFSET`` with ``push`` newtons more along z. The torque differs in each next ``frame``, as in an estimate."""
    return OFFSET + np.array([0.0, 0.0, push, 0.01 * (frame % 2), 0.0, 0.0])


def _sense(**tuning: float) -> ContactSense:
    return ContactSense(10.0, **TUNING | tuning)


def _pushes(pushes: Sequence[float | None]) -> list[np.ndarray | None]:
    """The wrench of each push. None is a frame with control off."""
    return [None if push is None else _wrench(push, frame) for frame, push in enumerate(pushes)]


def _updates(
    sense: ContactSense, wrenches: Sequence[np.ndarray | None], errors: Collection[int] = (), start: float = 0.0
) -> list[ContactUpdate]:
    """The update of each of ``wrenches``, one each ``STEP_SEC`` from ``start``. The frames in ``errors`` have an ERROR
    status."""
    return [
        sense.update(start + frame * STEP_SEC, wrench, RobotStatus.ERROR if frame in errors else RobotStatus.AVAILABLE)
        for frame, wrench in enumerate(wrenches)
    ]


def _starts(
    sense: ContactSense, wrenches: Sequence[np.ndarray | None], errors: Collection[int] = (), start: float = 0.0
) -> list[int]:
    """The frames of ``wrenches`` in which a contact started (see `_updates`)."""
    updates = _updates(sense, wrenches, errors, start)
    return [frame for frame, update in enumerate(updates) if update.contact is ContactChange.STARTED]


def _start_frames(sense: ContactSense, pushes: Sequence[float | None]) -> list[int]:
    return _starts(sense, _pushes(pushes))


def _hold(push: float, seconds: float) -> list[float]:
    return [push] * round(seconds / STEP_SEC)


def _ramp(start: float, end: float, seconds: float) -> list[float]:
    """The pushes from ``start`` to ``end`` in ``seconds``, without ``start``."""
    return list(np.linspace(start, end, round(seconds / STEP_SEC) + 1)[1:])


FREE = _hold(0.0, 0.5)


def test_a_slow_drift_of_the_force_starts_no_contact():
    assert _start_frames(_sense(), _ramp(0.0, 20.0, 5.0)) == []


def test_a_fast_step_of_the_force_starts_one_contact_when_it_holds():
    step = _ramp(0.0, 12.0, 0.1)
    crossing = len(FREE) + int(np.argmax(np.array(step) > 10.0))
    assert _start_frames(_sense(), FREE + step + _hold(12.0, 1.0)) == [crossing + HOLD_FRAMES]


def test_a_pull_away_also_starts_a_contact():
    assert _start_frames(_sense(), FREE + _hold(-11.0, 0.5)) == [len(FREE) + HOLD_FRAMES]


def test_a_push_that_holds_and_drifts_after_a_step_starts_no_second_contact():
    pushes = FREE + [12.0] + _ramp(12.0, 32.0, 5.0)
    assert _start_frames(_sense(), pushes) == [len(FREE) + HOLD_FRAMES]


def test_a_release_starts_no_contact_and_a_new_step_after_it_starts_one():
    pushes = FREE + _hold(12.0, 1.0) + _ramp(12.0, 0.0, 0.1) + _hold(0.0, 3.0)
    second_step = len(pushes)
    pushes += _hold(12.0, 1.0)
    assert _start_frames(_sense(), pushes) == [len(FREE) + HOLD_FRAMES, second_step + HOLD_FRAMES]


def test_a_spike_shorter_than_the_hold_time_starts_no_contact_and_a_push_that_holds_starts_one():
    pushes = FREE + _hold(12.0, 0.1) + _hold(0.0, 1.0)
    push = len(pushes)
    pushes += _hold(12.0, 0.5)
    assert _start_frames(_sense(), pushes) == [push + HOLD_FRAMES]


def test_two_spikes_one_hold_time_apart_start_no_contact():
    pushes = FREE + [12.0] + [0.0] * (HOLD_FRAMES - 1) + [12.0] + _hold(0.0, 1.0)
    assert _start_frames(_sense(), pushes) == []


def test_a_dip_of_a_push_that_stays_above_half_the_limit_still_starts_a_contact():
    pushes = FREE + [12.0] + [6.0] * 3 + _hold(12.0, 0.5)
    assert _start_frames(_sense(), pushes) == [len(FREE) + HOLD_FRAMES]


@pytest.mark.parametrize(('held', 'starts'), [(10.0, [len(FREE) + HOLD_FRAMES]), (9.9, [])])
def test_a_contact_starts_only_when_the_change_is_still_at_least_the_limit_after_the_hold_time(held, starts):
    assert _start_frames(_sense(), FREE + [12.0] + _hold(held, 0.5)) == starts


def test_a_contact_ends_only_below_half_the_limit_so_a_force_near_the_limit_starts_one_contact():
    # The short gap lets the second contact buzz
    pushes = FREE + [11.0] * (HOLD_FRAMES + 1) + [9.0, 11.0, 6.0, 11.0, 4.0]
    second = len(pushes)
    pushes += _hold(11.0, 0.3)
    assert _start_frames(_sense(gap_sec=0.01), pushes) == [len(FREE) + HOLD_FRAMES, second + HOLD_FRAMES]


def test_a_change_of_exactly_half_the_limit_keeps_the_contact():
    pushes = FREE + [11.0] * (HOLD_FRAMES + 1) + [5.0] + _hold(11.0, 0.3)
    assert _start_frames(_sense(gap_sec=0.01), pushes) == [len(FREE) + HOLD_FRAMES]


def test_control_off_forgets_a_change_that_has_not_held_yet():
    assert _start_frames(_sense(), FREE + _hold(12.0, 0.1) + [None] + _hold(12.0, 0.5)) == []


def test_control_off_forgets_the_force_before_it():
    assert _start_frames(_sense(), FREE + [None] + _hold(12.0, 0.5)) == []


def test_the_window_counts_by_the_instant_of_the_frames_not_by_their_number():
    sense = _sense()
    # A step of 12 N in 0.1 s, in 100 frames 1 ms apart: 30 frames span only 3.6 N of it. Then the push holds 0.3 s.
    pushes = list(np.linspace(0.0, 12.0, 101)) + [12.0] * 300
    updates = [
        sense.update(frame * 0.001, _wrench(push, frame), RobotStatus.AVAILABLE) for frame, push in enumerate(pushes)
    ]
    assert [update.contact for update in updates].count(ContactChange.STARTED) == 1


def _starts_after_a_pause(pushes: Sequence[float]) -> list[int]:
    """The frames of ``pushes`` in which a contact started. The frames come one each ``STEP_SEC`` after 0.5 s of frames
    with no push and a pause of 2 s with control on."""
    sense = _sense()
    _start_frames(sense, FREE)
    return _starts(sense, _pushes(pushes), start=2.5)


def test_a_drift_during_a_pause_longer_than_the_window_starts_no_contact():
    assert _starts_after_a_pause(_hold(20.0, 0.5)) == []


def test_a_fast_step_after_a_pause_longer_than_the_window_starts_one_contact():
    pushes = _hold(20.0, 0.5)
    assert _starts_after_a_pause(pushes + _hold(32.0, 0.5)) == [len(pushes) + HOLD_FRAMES]


def test_a_change_that_crossed_the_limit_before_a_pause_longer_than_the_window_starts_no_contact():
    sense = _sense()
    _start_frames(sense, FREE)
    crossed = _updates(sense, _pushes([0.0, 12.0]), start=2.0)
    resumed = _updates(sense, _pushes([20.0]), start=2.0 + 2 * STEP_SEC + 1.0)
    assert [update.contact for update in crossed + resumed] == [ContactChange.NONE] * 3


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_a_force_that_is_not_finite_is_skipped_and_a_later_fast_step_starts_one_contact(bad):
    sense = _sense()
    _start_frames(sense, FREE)
    update = sense.update(0.5, _wrench(bad), RobotStatus.AVAILABLE)
    assert update == ContactUpdate(ContactChange.NONE, 0.0, non_finite_force=True)
    updates = _updates(sense, _pushes(FREE + _hold(12.0, 0.5)), start=0.5 + STEP_SEC)
    assert [frame for frame, update in enumerate(updates) if update.contact is ContactChange.STARTED] == [
        len(FREE) + HOLD_FRAMES
    ]
    assert all(np.isfinite(update.force_change) and not update.non_finite_force for update in updates)


def test_an_all_zero_wrench_is_no_sample_so_entering_and_leaving_it_under_a_load_starts_no_contact():
    """A Franka sends six zeros when it has no estimate. The arm holds a load of 12 N before and after."""
    load = _hold(12.0, 0.5)
    wrenches = _pushes(load) + [np.zeros(6)] * 20 + _pushes(load + _hold(24.0, 0.5))
    updates = _updates(_sense(), wrenches)
    starts = [frame for frame, update in enumerate(updates) if update.contact is ContactChange.STARTED]
    assert starts == [2 * len(load) + 20 + HOLD_FRAMES]
    zeros = updates[len(load) : len(load) + 20]
    assert all(update == ContactUpdate(ContactChange.NONE, 0.0, non_finite_force=False) for update in zeros)


def test_the_torque_of_the_wrench_does_not_count():
    sense = _sense()
    expected = ContactUpdate(ContactChange.NONE, 0.0, non_finite_force=False)
    assert sense.update(0.0, OFFSET, RobotStatus.AVAILABLE) == expected
    torque = OFFSET + np.array([0.0, 0.0, 0.0, 50.0, 50.0, 50.0])
    assert sense.update(0.01, torque, RobotStatus.AVAILABLE) == expected


def test_a_contact_within_the_gap_after_the_last_buzz_gives_no_buzz_even_after_control_off():
    tap = _hold(12.0, 0.5) + _hold(0.0, 0.5)
    pushes = FREE + tap + [None] + FREE + tap
    third_push = len(pushes) + len(_hold(0.0, 1.5))
    pushes += _hold(0.0, 1.5) + tap
    assert (third_push - len(FREE)) * STEP_SEC > TUNING['gap_sec']
    assert _start_frames(_sense(), pushes) == [len(FREE) + HOLD_FRAMES, third_push + HOLD_FRAMES]


def test_an_error_status_gives_no_buzz_for_the_time_after_an_error():
    pushes = FREE + _hold(0.0, 0.1) + _hold(12.0, 0.5) + _hold(0.0, 1.0)
    late_push = len(pushes)
    pushes += _hold(12.0, 0.5)
    assert (late_push - len(FREE)) * STEP_SEC > TUNING['after_error_sec']
    assert _starts(_sense(), _pushes(pushes), errors={len(FREE)}) == [late_push + HOLD_FRAMES]


def test_a_wrench_that_reads_the_same_for_the_frozen_time_is_an_arm_error():
    # The frames that span the frozen time. A push of 0.2 N differs from the frames before and after them.
    frozen = [_wrench(0.2)] * (math.ceil(TUNING['frozen_sec'] / STEP_SEC) + 1)
    after = _pushes(_hold(0.0, 0.1) + _hold(12.0, 0.5))
    assert _starts(_sense(), _pushes(FREE) + frozen + after) == []
    short = frozen[1:]
    push = len(FREE) + len(short) + len(_hold(0.0, 0.1))
    assert _starts(_sense(), _pushes(FREE) + short + after) == [push + HOLD_FRAMES]


def test_the_force_drop_after_a_stop_starts_no_contact_and_a_push_after_it_starts_one():
    """A push loads the arm to 45 N and stops it. Its state then reads the same for 0.5 s, and the force restarts at
    4 N. The push starts from a held load of 30 N, so the force after the stop is further from the load than the frozen
    force."""
    loaded = FREE + _ramp(0.0, 30.0, 5.0) + _hold(30.0, 0.5)
    wrenches = _pushes(loaded + _hold(45.0, 0.3)) + [_wrench(45.0, 1)] * len(_hold(45.0, 0.5))
    wrenches += _pushes(_hold(4.0, 2.5))
    second_push = len(wrenches)
    wrenches += _pushes(_hold(20.0, 0.5))
    assert _starts(_sense(), wrenches) == [len(loaded) + HOLD_FRAMES, second_push + HOLD_FRAMES]


@pytest.mark.parametrize('name', ['force', *TUNING])
@pytest.mark.parametrize('value', [0.0, -1.0, float('nan'), float('inf')])
def test_a_limit_that_is_not_finite_and_positive_is_refused(name, value):
    with pytest.raises(ValueError, match=name):
        ContactSense(**{'force': 10.0} | TUNING | {name: value})


def test_each_update_gives_the_change_of_the_force_within_the_window_in_its_frame():
    sense = _sense()
    sense.update(0.0, _wrench(0.0, 0), RobotStatus.AVAILABLE)
    assert sense.update(0.1, _wrench(4.0, 1), RobotStatus.AVAILABLE).force_change == pytest.approx(4.0)
    assert sense.update(0.5, _wrench(4.0, 2), RobotStatus.AVAILABLE).force_change == pytest.approx(0.0)
    assert sense.update(0.6, None, RobotStatus.AVAILABLE).force_change == 0.0
