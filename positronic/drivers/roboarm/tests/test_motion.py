import numpy as np
import pytest

from positronic.drivers.roboarm.motion import Motion, quintic_time, travel_has_arrived, travel_s, turned_step_range

ONES = np.ones(3)


def test_a_motion_takes_one_limit_per_joint():
    motion = Motion(ONES, 2 * ONES, 3 * ONES)
    assert np.array_equal(motion.accel, 2 * ONES) and np.array_equal(motion.jerk, 3 * ONES)


@pytest.mark.parametrize(
    'limits',
    [
        {'speed': np.ones((2, 3)), 'accel': np.ones((2, 3)), 'jerk': np.ones((2, 3))},
        {'speed': ONES, 'accel': np.ones(2), 'jerk': ONES},
        {'speed': ONES, 'accel': ONES, 'jerk': np.ones(4)},
        {'speed': np.float64(1.0), 'accel': np.float64(1.0), 'jerk': np.float64(1.0)},
    ],
)
def test_a_motion_refuses_limits_that_are_not_one_value_per_joint(limits):
    with pytest.raises(ValueError, match='shape'):
        Motion(**limits)


@pytest.mark.parametrize('bad', [0.0, -1.0, np.nan])
@pytest.mark.parametrize('name', ['speed', 'accel', 'jerk'])
def test_a_motion_refuses_a_limit_that_is_not_above_zero(name, bad):
    limits = {'speed': ONES.copy(), 'accel': ONES.copy(), 'jerk': ONES.copy()}
    limits[name][1] = bad
    with pytest.raises(ValueError, match=f'Motion {name} has a limit that is not above 0'):
        Motion(**limits)


@pytest.mark.parametrize(('distance', 'peak_speed', 'peak_accel'), [(0.1, 0.5, 1.0), (2.0, 0.5, 1.0), (1.0, 3.0, 0.2)])
def test_a_quintic_move_in_its_time_peaks_at_one_limit_and_within_the_other(
    distance: float, peak_speed: float, peak_accel: float
):
    seconds = quintic_time(distance, peak_speed, peak_accel)
    t = np.linspace(0.0, seconds, 20001)
    position = distance * (10 * (t / seconds) ** 3 - 15 * (t / seconds) ** 4 + 6 * (t / seconds) ** 5)
    speed = np.gradient(position, t)
    accel = np.abs(np.gradient(speed, t))
    assert speed.max() <= peak_speed * 1.001 and accel.max() <= peak_accel * 1.001
    assert np.isclose(speed.max(), peak_speed, rtol=1e-3) or np.isclose(accel.max(), peak_accel, rtol=1e-3)


def test_a_travel_takes_the_time_of_the_joint_that_travels_farthest_at_the_speed():
    assert travel_s(np.zeros(3), np.array([0.5, -1.2, 0.3]), speed=0.6, least_s=1.0) == pytest.approx(2.0)


def test_a_short_travel_takes_the_least_time():
    assert travel_s(np.zeros(3), np.array([0.0, 0.06, 0.0]), speed=0.6, least_s=1.0) == 1.0


@pytest.mark.parametrize(
    ('off', 'read_at', 'arrived'),
    [
        ([0.0, 0.04, -0.04], 2.0, True),
        ([0.0, 0.04, -0.04], 1.9, False),  # the travel still runs
        ([0.0, 0.0, -0.06], 2.0, False),
        ([0.0, 0.06, 0.0], 9.0, False),
        ([0.0, np.nan, 0.0], 2.0, False),
    ],
)
def test_a_travel_has_arrived_once_it_is_over_and_each_joint_is_within_the_tolerance(
    off: list[float], read_at: float, arrived: bool
):
    assert travel_has_arrived(ONES + off, read_at, ONES, ends_at=2.0, tolerance_rad=0.05) is arrived


def test_a_step_that_a_check_turns_stays_in_the_joint_range_and_the_bounds_and_may_always_rest():
    sk = pytest.importorskip('shared_kinematics')
    motion = {'max_speed': ONES, 'max_accel': np.full(3, 10.0), 'lower': -ONES, 'upper': ONES, 'max_dt': 0.1}
    bounds = sk.RateLimiter(sk.RateLimits(**motion)).step_bounds(np.zeros(3), np.array([0.5, 0.0, 0.0]), 0.01)
    joint_range = -ONES, ONES
    # Joint 1 moves at 0.5 rad/s, joint 2 is at its limit, and the step takes joint 3 past its range
    asked, sent = np.array([0.004, 0.0, 0.3]), np.array([0.0, 1.0, 1.0])

    least, most = turned_step_range(asked, sent, joint_range, None)
    np.testing.assert_allclose(least, [-1.0, -2.0, -2.0])
    np.testing.assert_allclose(most, [1.0, 0.0, 0.3])

    least, most = turned_step_range(asked, sent, joint_range, bounds)
    np.testing.assert_allclose(least, [0.0, -0.001, -0.001])
    np.testing.assert_allclose(most, [0.006, 0.0, 0.3])
