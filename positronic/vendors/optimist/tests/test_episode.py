import numpy as np
import pytest

from positronic import geom
from positronic.vendors.optimist.episode import HISTORY_SECONDS, ChunkClock, History, HistoryClock, Sample, Settle
from positronic.vendors.optimist.wire import bimanual_state

# A start on the clock of a client that counts nanoseconds since the epoch.
START_NS = 1_700_000_000_000_000_000
PERIOD_NS = 50_000_000


def _history(samples: int) -> History:
    """A history of `samples` samples, one each `PERIOD_NS` from `START_NS`, whose poses hold their index."""
    history = History(HISTORY_SECONDS)
    for index in range(samples):
        history.push(Sample(START_NS + index * PERIOD_NS, np.zeros((1, 1, 3), np.uint8), np.full(16, float(index))))
    return history


def test_a_lag_before_the_first_sample_reads_the_first_sample_as_a_pad():
    rows, is_pad = _history(3).poses(START_NS + 2 * PERIOD_NS, [0.15, 0.1, 0.05])

    assert rows[:, 0].tolist() == [0.0, 0.0, 1.0]
    assert is_pad.tolist() == [True, False, False]


def test_a_lag_one_nanosecond_before_the_first_sample_is_on_it():
    history = _history(3)

    _, is_pad = history.poses(START_NS + 2 * PERIOD_NS - 1, [0.1])
    _, is_pad_earlier = history.poses(START_NS + 2 * PERIOD_NS - 2, [0.1])

    assert is_pad.tolist() == [False]
    assert is_pad_earlier.tolist() == [True]


def test_a_lag_longer_than_the_composite_horizon_reads_its_own_sample():
    history = History(horizon_s=2.0)
    for index in range(61):
        history.push(Sample(START_NS + index * PERIOD_NS, np.zeros((1, 1, 3), np.uint8), np.full(16, float(index))))

    rows, is_pad = history.poses(START_NS + 60 * PERIOD_NS, [2.0])

    assert rows[:, 0].tolist() == [20.0]
    assert is_pad.tolist() == [False]


# A rotation axis of the gripper, and a composite, for the tests that read a pose between two samples.
AXIS = np.array([0.2, -0.5, 0.8]) / np.linalg.norm([0.2, -0.5, 0.8])
COMPOSITE = np.zeros((1, 1, 3), np.uint8)


def _state(position: list[float], angle: float, opening: float) -> np.ndarray:
    """Both arms at `position`, turned by `angle` about `AXIS`, open by `opening`."""
    pose = geom.Transform3D(np.array(position), geom.Rotation.from_rotvec(AXIS * angle))
    return bimanual_state([(pose, opening)] * 2)


def _angle_from(row: np.ndarray, angle: float) -> float:
    """The angle in radians between the rotation of the left arm in `row` and the turn of `angle` about `AXIS`."""
    rotation = geom.Rotation.from_quat_xyzw(row[3:7])
    return (geom.Rotation.from_rotvec(AXIS * angle).inv * rotation).angle


def test_a_lag_between_two_samples_reads_the_pose_between_them():
    # Samples 68 ms apart, as on the ABC sim. The lag lands 17 ms after the first: a quarter of the way.
    history = History(HISTORY_SECONDS)
    history.push(Sample(START_NS, COMPOSITE, _state([0.1, 0.2, 0.3], 0.4, 1.0)))
    history.push(Sample(START_NS + 68_000_000, COMPOSITE, _state([0.5, 0.0, 0.3], 1.2, 0.2)))
    history.push(Sample(START_NS + 136_000_000, COMPOSITE, _state([0.9, 0.0, 0.3], 2.0, 0.0)))

    rows, is_pad = history.poses(START_NS + 136_000_000, [0.119])

    (row,) = rows
    np.testing.assert_allclose(row[:3], [0.2, 0.15, 0.3], atol=1e-6)
    assert _angle_from(row, 0.6) == pytest.approx(0.0, abs=1e-5)
    assert row[7] == pytest.approx(0.8)
    np.testing.assert_array_equal(row[8:], row[:8])
    assert is_pad.tolist() == [False]


def test_a_rotation_between_two_samples_turns_on_the_shorter_arc_whatever_the_sign_of_the_quaternions():
    history = History(HISTORY_SECONDS)
    history.push(Sample(START_NS, COMPOSITE, _state([0.0, 0.0, 0.0], 0.4, 1.0)))
    later = _state([0.0, 0.0, 0.0], 0.8, 1.0)
    later[3:7] *= -1
    history.push(Sample(START_NS + PERIOD_NS, COMPOSITE, later))

    rows, _ = history.poses(START_NS + PERIOD_NS, [0.025])

    assert _angle_from(rows[0], 0.6) == pytest.approx(0.0, abs=1e-5)


def test_a_lag_on_a_sample_reads_that_sample():
    history = _history(5)

    rows, _ = history.poses(START_NS + 4 * PERIOD_NS, [0.15, 0.05])

    assert rows[:, 0].tolist() == [1.0, 3.0]


def _gap_history() -> History:
    """Samples at 0, 0.1, 1.0, 1.5 and 2.0 s, at the position of their time. No sample comes while a chunk call runs,
    so two samples can be far apart around the oldest lag."""
    history = History(HISTORY_SECONDS)
    for index, time_s in enumerate((0.0, 0.1, 1.0, 1.5, 2.0)):
        composite = np.full((1, 1, 3), index, np.uint8)
        history.push(Sample(START_NS + round(time_s * 1e9), composite, _state([time_s, 0.0, 0.0], 0.0, 1.0)))
    return history


def test_the_oldest_lag_reads_between_the_two_samples_around_it_across_a_long_gap():
    rows, is_pad = _gap_history().poses(START_NS + 2_000_000_000, [1.5])

    assert rows[0, 0] == pytest.approx(0.5, abs=1e-6)
    assert is_pad.tolist() == [False]


def test_the_oldest_composite_reads_the_nearest_sample_across_a_long_gap():
    composites = _gap_history().composites(START_NS + 2_000_000_000)

    # The oldest offset is 1.5 s before now, at 0.5 s: 0.4 s after the sample at 0.1 s, 0.5 s before the one at 1.0 s.
    assert composites[0, 0, 0, 0] == 1


def _at(time_s: float, height_m: float = 0.0) -> Sample:
    """A sample at `time_s` after `START_NS`, with both grasp points at `height_m`."""
    return Sample(START_NS + round(time_s * 1e9), COMPOSITE, _state([0.0, 0.0, height_m], 0.0, 1.0))


def _history_times(samples: list[Sample], chunks: ChunkClock) -> list[float | None]:
    """The history time of each sample, in seconds after `START_NS`, or `None` for a sample that the history clock
    does not add. The history covers its window from 1.5 s of history time."""
    clock = HistoryClock(Settle().speed_m_s)
    times = []
    for sample in samples:
        covered = clock.time_ns - START_NS >= round(HISTORY_SECONDS * 1e9)
        moved = clock.advance(sample, chunks, covered)
        times.append(round((clock.time_ns - START_NS) / 1e9, 6) if moved else None)
    return times


def test_the_history_clock_stops_while_the_arms_are_parked_and_the_history_covers_its_window():
    samples = [_at(0.05 * index) for index in range(40)]

    times = _history_times(samples, ChunkClock(Settle()))

    # Still arms and no chunk: the clock runs until the history covers 1.5 s, and then stops.
    assert times[:31] == [round(0.05 * index, 6) for index in range(31)]
    assert times[31:] == [None] * 9


def test_the_history_clock_runs_while_the_arms_move():
    # 2 mm per 50 ms is 40 mm/s, faster than the settle speed of 20 mm/s.
    samples = [_at(0.05 * index, 0.002 * index) for index in range(40)]

    times = _history_times(samples, ChunkClock(Settle()))

    assert times == [round(0.05 * index, 6) for index in range(40)]


def test_the_history_clock_runs_while_a_chunk_plays_and_skips_the_chunk_call():
    chunks = ChunkClock(Settle())
    # A chunk call at 1.5 s takes 1 s, and its chunk plays from 2.5 s to 4 s. No sample comes while the call runs.
    chunks.asked(call_id=1, time_ns=START_NS + 1_500_000_000, chunk_s=1.5)
    chunks.finished({1: 1.0})
    samples = [_at(0.05 * index) for index in range(31)] + [_at(2.5 + 0.05 * index) for index in range(34)]

    times = _history_times(samples, chunks)

    assert times[:31] == [round(0.05 * index, 6) for index in range(31)]
    # The sample at the start of the chunk adds no history time, and the history runs on while the chunk plays.
    assert times[31] is None
    assert times[32:62] == [round(1.5 + 0.05 * index, 6) for index in range(1, 31)]
    # The chunk ended at 4 s, and the arms stand still.
    assert times[62:] == [None] * 3
