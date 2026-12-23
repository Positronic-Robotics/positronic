"""A streamed straight line to a random pose moves the Trossen arm a capped step a tick, and as near to the pose as its
posture allows."""

import numpy as np
import pytest

from positronic.drivers.roboarm.tests.test_trossen import HOME
from positronic.drivers.roboarm.tests.test_trossen_follow import KIN, _assert_smooth_and_near, _line


@pytest.mark.parametrize('seed', range(12))
def test_a_streamed_line_to_a_random_pose_moves_the_arm_smoothly_as_near_as_its_posture_reaches(seed: int):
    rng = np.random.default_rng(seed)
    while (goal := KIN.fk(rng.uniform(KIN.lower, KIN.upper))).translation[2] < 0.05:  # above the table
        pass
    _assert_smooth_and_near(_line(KIN.fk(HOME), goal))
