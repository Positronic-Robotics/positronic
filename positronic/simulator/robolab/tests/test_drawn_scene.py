from collections.abc import Callable

import numpy as np
import pytest

from positronic.simulator.robolab.drawn_scene import body_drawn, surface_drawn

INTRINSICS = np.array([[50.0, 0.0, 50.0], [0.0, 50.0, 40.0], [0.0, 0.0, 1.0]])
POINTS = np.array([[x, 0.2, 1.0] for x in (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3)])
IsDrawn = Callable[[np.ndarray, np.ndarray, np.ndarray], bool]
BACKGROUNDS = [3.0, np.inf, np.nan]


def _depth(surface: float) -> np.ndarray:
    return np.full((80, 100), surface)


@pytest.mark.parametrize('drawn', [body_drawn, surface_drawn])
@pytest.mark.parametrize('background', BACKGROUNDS)
def test_only_the_background_at_the_points_is_not_drawn(drawn: IsDrawn, background: float):
    assert drawn(_depth(1.0), INTRINSICS, POINTS)
    assert not drawn(_depth(background), INTRINSICS, POINTS)


@pytest.mark.parametrize('drawn', [body_drawn, surface_drawn])
def test_points_out_of_view_say_nothing(drawn: IsDrawn):
    beside_and_back = np.array([[5.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    assert drawn(_depth(np.inf), INTRINSICS, beside_and_back)


def test_a_body_that_shows_one_link_is_drawn():
    depth = _depth(3.0)
    depth[:, :40] = 0.8  # the front of the link that holds the first point
    assert body_drawn(depth, INTRINSICS, POINTS)


@pytest.mark.parametrize(('beside_the_arm', 'drawn'), [(1.0, True), (3.0, False)])
def test_a_surface_behind_the_arm_is_judged_beside_the_arm(beside_the_arm: float, drawn: bool):
    depth = _depth(beside_the_arm)
    depth[:, 45:] = 0.5  # the arm, in front of most points
    assert surface_drawn(depth, INTRINSICS, POINTS) is drawn
