import numpy as np
import pytest

from positronic.drivers.roboarm.joint_speed import Speed, SpeedLimit, SpeedWatch

LIMIT = SpeedLimit(rad_per_sec=1.0, seconds=0.5)
RATE_HZ = 10.0
STEP_RAD = LIMIT.rad_per_sec / RATE_HZ
FAST = 1.5 * STEP_RAD
START = np.zeros(4)
CHUNK_ROWS = 2


@pytest.fixture
def watch() -> SpeedWatch:
    return SpeedWatch({'left base': 0, 'right base': 2}, LIMIT, RATE_HZ)


def _play(watch: SpeedWatch, joint: int, *steps: float) -> list[Speed]:
    """The speed of each chunk of targets that move `joint` by `steps`, one step per row."""
    rows = np.zeros((len(steps), len(START)))
    rows[:, joint] = np.cumsum(steps)
    return [watch.update(START, rows[first : first + CHUNK_ROWS]) for first in range(0, len(rows), CHUNK_ROWS)]


@pytest.mark.parametrize('joint', [0, 2], ids=['left', 'right'])
@pytest.mark.parametrize('direction', [1, -1])
def test_a_turn_past_the_limit_over_several_chunks_is_too_fast(watch: SpeedWatch, joint: int, direction: int):
    assert _play(watch, joint, *[direction * FAST] * 4) == [Speed.WITHIN_LIMIT, Speed.TOO_FAST]


def test_a_long_turn_below_the_limit_is_within_it(watch: SpeedWatch):
    assert set(_play(watch, 0, *[0.9 * STEP_RAD] * 40)) == {Speed.WITHIN_LIMIT}


def test_a_short_fast_turn_is_within_the_limit(watch: SpeedWatch):
    assert set(_play(watch, 0, *[0.0] * 6, *[FAST] * 2, *[0.0] * 6, *[FAST] * 2)) == {Speed.WITHIN_LIMIT}


def test_a_jump_from_the_start_counts(watch: SpeedWatch):
    assert _play(watch, 0, 6 * STEP_RAD, 0.0) == [Speed.TOO_FAST]


def test_a_reset_forgets_the_earlier_targets(watch: SpeedWatch):
    assert _play(watch, 0, *[FAST] * 2) == [Speed.WITHIN_LIMIT]
    watch.reset()
    far = START + 2.0
    assert watch.update(far, np.tile(far, (CHUNK_ROWS, 1))) is Speed.WITHIN_LIMIT


def test_a_joint_that_is_not_watched_does_not_count(watch: SpeedWatch):
    assert set(_play(watch, 1, *[5 * FAST] * 6)) == {Speed.WITHIN_LIMIT}
