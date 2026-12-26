import numpy as np

from positronic.drivers.roboarm.joint_range import narrowed, reaching

CHAIN = np.array([-2.0, -1.0]), np.array([3.0, 1.0])


def test_a_narrowed_range_cuts_one_joint_and_keeps_the_limits_that_are_closer():
    lower, upper = narrowed(CHAIN, 0, (-5.0, 1.5))
    np.testing.assert_array_equal(lower, [-2.0, -1.0])
    np.testing.assert_array_equal(upper, [1.5, 1.0])
    np.testing.assert_array_equal(CHAIN[1], [3.0, 1.0])  # the range that it narrows stays


def test_a_range_reaches_to_joints_past_it_but_not_past_the_widest_range():
    targets = narrowed(CHAIN, 0, (-1.0, 1.5))
    for sent, reach in ((0.0, (-1.0, 1.5)), (2.0, (-1.0, 2.0)), (-1.5, (-1.5, 1.5)), (9.0, (-1.0, 3.0))):
        lower, upper = reaching(targets, np.array([sent, 0.0]), CHAIN)
        assert (lower[0], upper[0]) == reach
        assert (lower[1], upper[1]) == (-1.0, 1.0)
