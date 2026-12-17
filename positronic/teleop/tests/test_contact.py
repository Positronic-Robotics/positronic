import math
from collections.abc import Collection, Sequence
from typing import Any

import numpy as np
import pytest

from positronic.drivers.roboarm import RobotStatus
from positronic.teleop.contact import ContactChange, ContactSense, ContactUpdate

# A force estimate that is not zero with no contact, as the Franka gives with a gripper on it
OFFSET = np.array([3.0, -2.0, 5.0, 0.1, 0.2, 0.3])
# The time between two frames, near the 100 Hz of the frames of a session. A power of two keeps the instants exact.
STEP_SEC = 2.0**-7
TUNING: dict[str, Any] = {
    'window_sec': 0.3,
    'hold_sec': 0.1,
    'gap_sec': 1.5,
    'after_error_sec': 1.5,
    'frozen_sec': 0.1,
    'lag': 0.02,
    'lag_down': 0.9,
    'approach': 0.025,
    'lag_hold_sec': 0.3,
    'approach_sec': 0.1,
    'bridge_frames': 2,
}
# The frames from the frame that crosses the limit to the frame that starts the contact
HOLD_FRAMES = math.ceil(TUNING['hold_sec'] / STEP_SEC)
# The gripper position of the arm in metres
ARM = np.array([0.4, 0.0, 0.2])


def _wrench(push: float, frame: int = 0) -> np.ndarray:
    """``OFFSET`` with ``push`` newtons more along z. The torque differs in each next ``frame``, as in an estimate."""
    return OFFSET + np.array([0.0, 0.0, push, 0.01 * (frame % 2), 0.0, 0.0])


def _sense(**tuning: Any) -> ContactSense:
    return ContactSense(10.0, **TUNING | tuning)


def _pushes(pushes: Sequence[float | None]) -> list[np.ndarray | None]:
    """The wrench of each push. None is a frame with control off."""
    return [None if push is None else _wrench(push, frame) for frame, push in enumerate(pushes)]


def _updates(
    sense: ContactSense, wrenches: Sequence[np.ndarray | None], errors: Collection[int] = (), start: float = 0.0
) -> list[ContactUpdate]:
    """The update of each of ``wrenches``, one each ``STEP_SEC`` from ``start``, with the target on the arm. None is a
    frame with control off, which has the wrench ``OFFSET`` and no target. The frames in ``errors`` have an ERROR
    status."""
    return [
        sense.update(
            start + frame * STEP_SEC,
            OFFSET if wrench is None else wrench,
            RobotStatus.ERROR if frame in errors else RobotStatus.AVAILABLE,
            ARM,
            None if wrench is None else ARM,
        )
        for frame, wrench in enumerate(wrenches)
    ]


def _starts(
    sense: ContactSense, wrenches: Sequence[np.ndarray | None], errors: Collection[int] = (), start: float = 0.0
) -> list[int]:
    """The frames of ``wrenches`` in which a contact started (see `_updates`)."""
    return _start_frames_of(_updates(sense, wrenches, errors, start))


def _start_frames_of(updates: Sequence[ContactUpdate]) -> list[int]:
    return [frame for frame, update in enumerate(updates) if update.contact is not ContactChange.NONE]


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
    pushes = FREE + _hold(12.0, 0.05) + _hold(0.0, 1.0)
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
    assert _start_frames(_sense(), FREE + _hold(12.0, 0.05) + [None] + _hold(12.0, 0.5)) == []


def test_control_off_forgets_the_force_before_it():
    assert _start_frames(_sense(), FREE + [None] + _hold(12.0, 0.5)) == []


def test_the_window_counts_by_the_instant_of_the_frames_not_by_their_number():
    sense = _sense()
    # A step of 12 N in 0.1 s, in 100 frames 1 ms apart: 30 frames span only 3.6 N of it. Then the push holds 0.3 s.
    pushes = list(np.linspace(0.0, 12.0, 101)) + [12.0] * 300
    updates = [
        sense.update(frame * 0.001, _wrench(push, frame), RobotStatus.AVAILABLE, ARM, ARM)
        for frame, push in enumerate(pushes)
    ]
    assert [update.contact for update in updates].count(ContactChange.FORCE) == 1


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
    update = sense.update(0.5, _wrench(bad), RobotStatus.AVAILABLE, ARM, ARM)
    assert update == ContactUpdate(ContactChange.NONE, 0.0, 0.0, non_finite_force=True)
    updates = _updates(sense, _pushes(FREE + _hold(12.0, 0.5)), start=0.5 + STEP_SEC)
    assert _start_frames_of(updates) == [len(FREE) + HOLD_FRAMES]
    assert all(np.isfinite(update.force_change) and not update.non_finite_force for update in updates)


def test_an_all_zero_wrench_is_no_sample_so_entering_and_leaving_it_under_a_load_starts_no_contact():
    """A Franka sends six zeros when it has no estimate. The arm holds a load of 12 N before and after."""
    load = _hold(12.0, 0.5)
    wrenches = _pushes(load) + [np.zeros(6)] * 20 + _pushes(load + _hold(24.0, 0.5))
    updates = _updates(_sense(), wrenches)
    assert _start_frames_of(updates) == [2 * len(load) + 20 + HOLD_FRAMES]
    zeros = updates[len(load) : len(load) + 20]
    assert all(update == ContactUpdate(ContactChange.NONE, 0.0, 0.0, non_finite_force=False) for update in zeros)


def test_the_torque_of_the_wrench_does_not_count():
    sense = _sense()
    expected = ContactUpdate(ContactChange.NONE, 0.0, 0.0, non_finite_force=False)
    assert sense.update(0.0, OFFSET, RobotStatus.AVAILABLE, ARM, ARM) == expected
    torque = OFFSET + np.array([0.0, 0.0, 0.0, 50.0, 50.0, 50.0])
    assert sense.update(0.01, torque, RobotStatus.AVAILABLE, ARM, ARM) == expected


def test_a_contact_within_the_gap_after_the_last_buzz_gives_no_buzz_even_after_control_off():
    tap = _hold(12.0, 0.5) + _hold(0.0, 0.4)
    pushes = FREE + tap + [None] + FREE + tap
    assert (len(pushes) - len(tap) - len(FREE)) * STEP_SEC < TUNING['gap_sec']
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


@pytest.mark.parametrize('name', ['force', *(name for name in TUNING if name != 'bridge_frames')])
@pytest.mark.parametrize('value', [0.0, -1.0, float('nan'), float('inf')])
def test_a_limit_that_is_not_finite_and_positive_is_refused(name, value):
    with pytest.raises(ValueError, match=name):
        limits: dict[str, Any] = {'force': 10.0, **TUNING, name: value}
        ContactSense(**limits)


@pytest.mark.parametrize('value', [-1, 1.5, True])
def test_a_bridge_that_is_not_a_count_of_frames_is_refused(value):
    with pytest.raises(ValueError, match='bridge_frames'):
        ContactSense(10.0, **TUNING | {'bridge_frames': value})


def test_each_update_gives_the_change_of_the_force_within_the_window_in_its_frame():
    sense = _sense()
    sense.update(0.0, _wrench(0.0, 0), RobotStatus.AVAILABLE, ARM, ARM)
    assert sense.update(0.1, _wrench(4.0, 1), RobotStatus.AVAILABLE, ARM, ARM).force_change == pytest.approx(4.0)
    assert sense.update(0.5, _wrench(4.0, 2), RobotStatus.AVAILABLE, ARM, ARM).force_change == pytest.approx(0.0)
    assert sense.update(0.6, _wrench(4.0, 3), RobotStatus.AVAILABLE, ARM, None).force_change == 0.0


def test_a_down_limit_above_one_is_refused():
    with pytest.raises(ValueError, match='lag_down'):
        _sense(lag_down=1.1)


# The lag of a press: the target 30 mm below the arm
PRESS = np.array([0.0, 0.0, -0.03])
NO_LAG = np.zeros(3)
# The frames from the first frame of a block to the frame that starts the contact
LAG_HOLD_FRAMES = math.ceil(TUNING['lag_hold_sec'] / STEP_SEC)


def _lags(lag: np.ndarray | None, seconds: float) -> list[np.ndarray | None]:
    return [lag] * round(seconds / STEP_SEC)


def _lag_updates(
    sense: ContactSense,
    lags: Sequence[np.ndarray | None],
    velocity: np.ndarray = NO_LAG,
    start: float = 0.0,
    wrench: np.ndarray | None = None,
    step: float = STEP_SEC,
) -> list[ContactUpdate]:
    """The update of each frame, one each ``step`` seconds from ``start``. The arm moves at ``velocity`` from ``ARM``,
    and its target is at the lag of the frame from it. None is a frame with control off, so with no target. The wrench
    is ``wrench``, or a free one with no push."""
    updates = []
    for frame, lag in enumerate(lags):
        now = start + frame * step
        position = ARM + velocity * (frame * step)
        target = None if lag is None else position + lag
        frame_wrench = _wrench(0.0, frame) if wrench is None else wrench
        updates.append(sense.update(now, frame_wrench, RobotStatus.AVAILABLE, position, target))
    return updates


def _tilted(degrees: float) -> np.ndarray:
    """A lag of 30 mm that points ``degrees`` away from straight down."""
    angle = math.radians(degrees)
    return 0.03 * np.array([math.sin(angle), 0.0, -math.cos(angle)])


def test_a_target_that_stays_below_a_still_arm_starts_one_contact_by_the_lag_after_the_lag_hold_time():
    still = _lags(NO_LAG, 0.5)
    updates = _lag_updates(_sense(), still + _lags(PRESS, 2.0))
    assert _start_frames_of(updates) == [len(still) + LAG_HOLD_FRAMES]
    started = updates[len(still) + LAG_HOLD_FRAMES]
    assert started.contact is ContactChange.LAG
    assert started.lag == pytest.approx(0.03)


@pytest.mark.parametrize(
    ('lag', 'starts'),
    [
        (_tilted(20.0), [LAG_HOLD_FRAMES]),
        (_tilted(30.0), []),
        (np.array([0.03, 0.0, 0.0]), []),
        (np.array([0.0, 0.0, 0.03]), []),
        (np.array([0.0, 0.0, -0.019]), []),
    ],
    ids=['20 deg from down', '30 deg from down', 'sideways', 'up', 'short'],
)
def test_only_a_target_below_the_arm_by_the_lag_limit_and_near_straight_down_starts_a_contact(lag, starts):
    assert _start_frames_of(_lag_updates(_sense(), _lags(lag, 1.0))) == starts


@pytest.mark.parametrize(
    ('velocity', 'starts'),
    [
        (np.array([0.0, 0.0, -0.05]), []),
        (np.array([0.0, 0.0, -0.02]), [LAG_HOLD_FRAMES]),
        (np.array([0.05, 0.0, 0.0]), [LAG_HOLD_FRAMES]),
    ],
    ids=['down fast', 'down slow', 'sideways'],
)
def test_an_arm_that_moves_toward_its_target_at_the_approach_limit_or_faster_starts_no_contact(velocity, starts):
    assert _start_frames_of(_lag_updates(_sense(), _lags(PRESS, 1.0), velocity=velocity)) == starts


def test_an_arm_that_moves_toward_its_target_in_frames_further_apart_than_the_approach_time_starts_no_contact():
    sense, step, velocity = _sense(), 0.2, np.array([0.0, 0.0, -0.05])
    updates = []
    for frame in range(10):
        position = ARM + velocity * (frame * step)
        updates.append(
            sense.update(frame * step, _wrench(0.0, frame), RobotStatus.AVAILABLE, position, position + PRESS)
        )
    assert _start_frames_of(updates) == []


def test_a_target_below_the_arm_with_an_all_zero_wrench_starts_no_contact():
    assert _start_frames_of(_lag_updates(_sense(), _lags(PRESS, 1.0), wrench=np.zeros(6))) == []


@pytest.mark.parametrize(
    ('bridge', 'missed', 'starts_again'), [(2, 2, False), (2, 3, True), (0, 1, True), (5, 5, False)]
)
def test_a_block_keeps_its_start_over_the_bridge_frames_with_no_block(bridge, missed, starts_again):
    before = _lags(PRESS, 0.2)
    lags = before + [NO_LAG] * missed + _lags(PRESS, 1.0)
    start = len(before) + missed + LAG_HOLD_FRAMES if starts_again else LAG_HOLD_FRAMES
    assert _start_frames_of(_lag_updates(_sense(bridge_frames=bridge), lags)) == [start]


def test_a_longer_approach_time_tells_a_stop_of_the_arm_later():
    def start(approach_sec: float) -> int:
        # The arm moves down at 0.04 m/s for 0.4 s and then stops, with its target 80 mm below where it starts
        sense, updates, target = _sense(approach_sec=approach_sec), [], ARM + np.array([0.0, 0.0, -0.08])
        for frame in range(round(1.5 / STEP_SEC)):
            position = ARM + np.array([0.0, 0.0, -0.04]) * min(frame * STEP_SEC, 0.4)
            updates.append(sense.update(frame * STEP_SEC, _wrench(0.0, frame), RobotStatus.AVAILABLE, position, target))
        [frame] = _start_frames_of(updates)
        return frame

    assert start(0.1) < start(0.5)


def test_a_lag_contact_ends_only_after_the_lag_hold_time_with_no_block():
    # The short gap lets the second contact buzz
    lags = _lags(PRESS, 1.0) + _lags(NO_LAG, 0.25) + _lags(PRESS, 1.0) + _lags(NO_LAG, 0.35)
    second = len(lags)
    lags += _lags(PRESS, 1.0)
    assert _start_frames_of(_lag_updates(_sense(gap_sec=0.01), lags)) == [LAG_HOLD_FRAMES, second + LAG_HOLD_FRAMES]


def test_a_block_after_a_lag_contact_that_ended_within_the_bridge_frames_needs_a_new_hold():
    # Frames 0.25 s apart: the lag contact ends in the second frame with no block, within the bridge frames
    lags = [PRESS] * 9 + [NO_LAG] * 2 + [PRESS] * 4
    assert _start_frames_of(_lag_updates(_sense(), lags, step=0.25)) == [2, 13]


def test_a_block_that_comes_back_the_lag_hold_time_after_its_last_frame_needs_a_new_hold():
    # Frames 0.125 s apart: the block comes back 0.375 s after its last frame, within the bridge frames
    lags = [PRESS] + [NO_LAG] * 2 + [PRESS] * 4
    assert _start_frames_of(_lag_updates(_sense(), lags, step=0.125)) == [6]


def test_a_lag_contact_ends_when_its_block_comes_back_the_lag_hold_time_after_its_last_frame():
    # Frames 0.125 s apart: the block comes back 0.375 s after its last frame, within the bridge frames
    lags = [PRESS] * 4 + [NO_LAG] * 2 + [PRESS] * 4
    assert _start_frames_of(_lag_updates(_sense(gap_sec=0.01), lags, step=0.125)) == [3, 9]


def test_a_frame_with_control_off_forgets_the_block_and_the_lag_contact():
    sense = _sense(gap_sec=0.01)
    first = _lag_updates(sense, _lags(PRESS, 1.0))
    sense.update(1.0, _wrench(0.0), RobotStatus.AVAILABLE, ARM, None)
    short = _lag_updates(sense, _lags(PRESS, 0.2), start=1.0 + STEP_SEC)
    sense.update(1.3, _wrench(0.0), RobotStatus.AVAILABLE, ARM, None)
    second = _lag_updates(sense, _lags(PRESS, 1.0), start=1.3 + STEP_SEC)
    assert _start_frames_of(first) == [LAG_HOLD_FRAMES]
    assert _start_frames_of(short) == []
    assert _start_frames_of(second) == [LAG_HOLD_FRAMES]


def test_a_block_before_a_pause_longer_than_the_window_starts_no_lag_contact_and_one_after_it_needs_a_new_hold():
    sense = _sense()
    before = _lag_updates(sense, _lags(PRESS, 0.2))
    after = _lag_updates(sense, _lags(PRESS, 1.0), start=2.0)
    assert _start_frames_of(before) == []
    assert _start_frames_of(after) == [LAG_HOLD_FRAMES]


def test_a_lag_contact_within_the_gap_after_a_force_buzz_gives_no_buzz_and_one_after_the_gap_buzzes():
    sense = _sense()
    pushes = FREE + _hold(12.0, 0.3)
    updates = _updates(sense, _pushes(pushes))
    assert _start_frames_of(updates) == [len(FREE) + HOLD_FRAMES]
    assert updates[len(FREE) + HOLD_FRAMES].contact is ContactChange.FORCE
    lags = _lags(PRESS, 0.5) + _lags(NO_LAG, 0.7)
    late = len(lags)
    lags += _lags(PRESS, 1.0)
    assert (len(pushes) - len(FREE) - HOLD_FRAMES + LAG_HOLD_FRAMES) * STEP_SEC < TUNING['gap_sec']
    assert (len(pushes) - len(FREE) - HOLD_FRAMES + late + LAG_HOLD_FRAMES) * STEP_SEC > TUNING['gap_sec']
    assert _start_frames_of(_lag_updates(sense, lags, start=len(pushes) * STEP_SEC)) == [late + LAG_HOLD_FRAMES]


def test_a_force_contact_within_the_gap_after_a_lag_buzz_gives_no_buzz():
    sense = _sense()
    lags = _lags(PRESS, 0.5)
    assert _start_frames_of(_lag_updates(sense, lags)) == [LAG_HOLD_FRAMES]
    assert (len(lags) - LAG_HOLD_FRAMES + len(FREE) + HOLD_FRAMES) * STEP_SEC < TUNING['gap_sec']
    assert _starts(sense, _pushes(FREE + _hold(12.0, 0.5)), start=len(lags) * STEP_SEC) == []


def test_an_arm_error_gives_no_lag_buzz_for_the_time_after_an_error():
    sense = _sense()
    sense.update(0.0, _wrench(0.0), RobotStatus.ERROR, ARM, ARM + PRESS)
    lags = _lags(PRESS, 1.0) + _lags(NO_LAG, 0.5)
    late = len(lags)
    lags += _lags(PRESS, 1.0)
    assert _start_frames_of(_lag_updates(sense, lags, start=STEP_SEC)) == [late + LAG_HOLD_FRAMES]


# The tuning with no limit of the lag rule
TUNING_BUT_LAG = {name: value for name, value in TUNING.items() if name != 'lag'}


def test_a_sense_needs_the_force_rule_or_the_lag_rule():
    with pytest.raises(ValueError, match='force rule, the lag rule or both'):
        ContactSense(None, lag=None, **TUNING_BUT_LAG)


@pytest.mark.parametrize(('force', 'wrench'), [(10.0, None), (None, OFFSET)], ids=['no wrench', 'wrench'])
def test_a_frame_must_have_a_wrench_exactly_when_the_force_rule_is_on(force, wrench):
    with pytest.raises(ValueError, match='wrench'):
        ContactSense(force, **TUNING).update(0.0, wrench, RobotStatus.AVAILABLE, ARM, ARM)


def _lag_only_starts(lags: Sequence[np.ndarray | None], errors: Collection[int] = ()) -> list[int]:
    """The frames of ``lags`` in which a contact of a sense with the force rule off started. The frames have no wrench,
    and come one each ``STEP_SEC`` from 0 (see `_lag_updates`). The frames in ``errors`` have an ERROR status."""
    sense = ContactSense(None, **TUNING)
    updates = [
        sense.update(
            frame * STEP_SEC,
            None,
            RobotStatus.ERROR if frame in errors else RobotStatus.AVAILABLE,
            ARM,
            None if lag is None else ARM + lag,
        )
        for frame, lag in enumerate(lags)
    ]
    assert all(update.contact in (ContactChange.NONE, ContactChange.LAG) for update in updates)
    return _start_frames_of(updates)


def test_an_arm_with_no_wrench_starts_a_contact_by_the_lag_rule():
    still = _lags(NO_LAG, 0.5)
    assert _lag_only_starts(still + _lags(PRESS, 2.0)) == [len(still) + LAG_HOLD_FRAMES]


def test_an_arm_with_no_wrench_gives_no_lag_buzz_for_the_time_after_an_error_status():
    lags = _lags(PRESS, 1.0) + _lags(NO_LAG, 0.5)
    late = len(lags)
    lags += _lags(PRESS, 1.0)
    assert _lag_only_starts(lags, errors={0}) == [late + LAG_HOLD_FRAMES]


def test_an_arm_with_no_wrench_forgets_the_block_at_control_off():
    lags = _lags(PRESS, 0.2) + [None] + _lags(PRESS, 1.0)
    assert _lag_only_starts(lags) == [len(_lags(PRESS, 0.2)) + 1 + LAG_HOLD_FRAMES]


def test_a_sense_with_the_lag_rule_off_starts_no_contact_by_the_lag():
    updates = _lag_updates(ContactSense(10.0, lag=None, **TUNING_BUT_LAG), _lags(PRESS, 2.0))
    assert _start_frames_of(updates) == []
    assert all(update.lag == 0.0 for update in updates)
