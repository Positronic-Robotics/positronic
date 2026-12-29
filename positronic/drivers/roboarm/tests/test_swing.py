from dataclasses import replace

import numpy as np
import pytest

from positronic.drivers.roboarm.swing import Swing, SwingLimit, SwingWatch

LIMIT = SwingLimit(step_rad=0.05, reversal_cos=-0.7, reversals=4)
ARMS = {'left': slice(0, 6), 'right': slice(7, 13)}
LONG = 2 * LIMIT.step_rad
SHORT = 0.5 * LIMIT.step_rad


@pytest.fixture
def watch() -> SwingWatch:
    return SwingWatch(ARMS, LIMIT)


def _follow(watch: SwingWatch, joint: int, *steps: float) -> list[Swing]:
    """The answer to each step of targets that moves `joint` by `steps`."""
    ends = np.zeros((len(steps) + 1, 14))
    ends[1:, joint] = np.cumsum(steps)
    return [watch.update(start, end) for start, end in zip(ends, ends[1:], strict=False)]


@pytest.mark.parametrize('joint', [1, 9], ids=['left', 'right'])
def test_an_arm_that_goes_back_and_forth_swings_at_the_last_reversal_of_the_limit(watch: SwingWatch, joint: int):
    steps = [LONG, -LONG] * LIMIT.reversals
    answers = _follow(watch, joint, *steps)
    assert answers.index(Swing.SWINGS) == LIMIT.reversals


@pytest.mark.parametrize(
    'steps',
    [
        [LONG] * 12,
        [SHORT, -SHORT] * 6,
        [LONG, -SHORT] * 6,
        [LONG, LONG, -LONG, -LONG] * 3,
        [*[LONG, -LONG] * 2, 0.0, *[LONG, -LONG] * 2],
    ],
    ids=['one way', 'short steps', 'every other step short', 'two steps each way', 'a rest between'],
)
def test_a_motion_with_fewer_long_reversals_in_a_row_does_not_swing(watch: SwingWatch, steps: list[float]):
    assert set(_follow(watch, 1, *steps)) == {Swing.NONE}


@pytest.mark.parametrize(('reversal_cos', 'swing'), [(-0.5, Swing.SWINGS), (-0.7, Swing.NONE)])
def test_a_step_goes_back_when_its_cosine_to_the_step_before_is_below_the_limit(reversal_cos: float, swing: Swing):
    watch = SwingWatch(ARMS, replace(LIMIT, reversal_cos=reversal_cos))
    steps = np.zeros((LIMIT.reversals + 1, 14))
    steps[::2, 1] = LONG
    steps[1::2, 1:3] = LONG * np.array([-0.6, 0.8])  # cosine -0.6 to each step beside it
    ends = np.cumsum([np.zeros(14), *steps], axis=0)
    answers = [watch.update(start, end) for start, end in zip(ends, ends[1:], strict=False)]
    assert answers[-1] is swing


def test_a_gripper_that_opens_and_closes_does_not_swing(watch: SwingWatch):
    assert set(_follow(watch, 6, *[1.0, -1.0] * 6)) == {Swing.NONE}


def test_a_reset_forgets_the_earlier_steps(watch: SwingWatch):
    steps = [LONG, -LONG] * (LIMIT.reversals // 2)
    assert set(_follow(watch, 1, *steps)) == {Swing.NONE}
    watch.reset()
    assert set(_follow(watch, 1, *steps)) == {Swing.NONE}
