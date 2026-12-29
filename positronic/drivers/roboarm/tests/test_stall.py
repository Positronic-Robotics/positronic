import numpy as np
import pytest

from positronic.drivers.roboarm.stall import Stall, StallWatch, Tracking

LIMIT = Stall(gap_rad=0.4, seconds=1.0)
STEP_S = 1 / 6
STEPS = 6
TARGETS = np.zeros(4)
LEFT_AWAY = np.array([0.0, -0.5, 0.0, 0.0])
RIGHT_AWAY = np.array([0.0, 0.0, 0.5, 0.0])


@pytest.fixture
def watch() -> StallWatch:
    return StallWatch({'left': slice(0, 2), 'right': slice(2, 4)}, LIMIT)


def _track(watch: StallWatch, *joints: np.ndarray) -> list[Tracking]:
    return [watch.update(measured, TARGETS, STEP_S) for measured in joints]


@pytest.mark.parametrize('away', [LEFT_AWAY, RIGHT_AWAY], ids=['left', 'right'])
def test_an_arm_stalls_when_one_joint_stays_away_for_the_whole_limit(watch: StallWatch, away: np.ndarray):
    assert _track(watch, *[away] * STEPS) == [Tracking.FOLLOWS] * (STEPS - 1) + [Tracking.STALLED]


def test_an_arm_at_the_gap_limit_follows(watch: StallWatch):
    assert set(_track(watch, *[np.full(4, LIMIT.gap_rad)] * 2 * STEPS)) == {Tracking.FOLLOWS}


def test_the_times_of_two_arms_do_not_add_up(watch: StallWatch):
    assert set(_track(watch, *[LEFT_AWAY] * (STEPS - 1), *[RIGHT_AWAY] * (STEPS - 1))) == {Tracking.FOLLOWS}


def test_an_arm_that_comes_back_or_a_reset_starts_the_time_again(watch: StallWatch):
    almost = [LEFT_AWAY] * (STEPS - 1)
    assert set(_track(watch, *almost, TARGETS, *almost)) == {Tracking.FOLLOWS}
    watch.reset()
    assert set(_track(watch, *almost)) == {Tracking.FOLLOWS}


def test_a_joint_of_no_arm_does_not_count():
    watch = StallWatch({'left': slice(0, 2)}, LIMIT)
    assert set(_track(watch, *[RIGHT_AWAY] * 2 * STEPS)) == {Tracking.FOLLOWS}
