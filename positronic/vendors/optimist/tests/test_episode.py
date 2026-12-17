import numpy as np

from positronic.vendors.optimist.episode import HISTORY_SECONDS, History, Sample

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
