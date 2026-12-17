import numpy as np
import pytest

from positronic.drivers.roboarm.stream_cap import capped_turns, capped_turns_in_range, stop_turns

pytest.importorskip('shared_kinematics')

ACCEL = 12.0


@pytest.mark.parametrize('dt', [0.002, 0.01, 0.04])
def test_a_step_of_the_stop_turn_leaves_the_braking_distance_of_its_speed(dt: float):
    distance = np.array([1e-4, 0.01, 0.5])
    speed = stop_turns(distance, dt, ACCEL) / dt
    np.testing.assert_allclose(distance - speed * dt, speed**2 / (2 * ACCEL))


def test_the_stop_turn_is_zero_for_a_distance_that_is_not_positive():
    np.testing.assert_array_equal(stop_turns(np.array([0.0, -0.1]), 0.01, ACCEL), np.zeros(2))


def test_a_step_of_no_time_turns_no_joint():
    sent, joint_range = np.zeros(2), (np.full(2, -1.0), np.full(2, 1.0))
    least, most = capped_turns_in_range(sent, joint_range, np.array([1.0, -1.0]), 0.0, ACCEL)
    np.testing.assert_array_equal(least, np.zeros(2))
    np.testing.assert_array_equal(most, np.zeros(2))


def test_the_capped_turns_change_the_mean_speed_by_the_acceleration_cap_at_most():
    speed, elapsed = np.array([-1.0, 0.0, 2.0]), 0.01
    least, most = capped_turns(speed, elapsed, ACCEL)
    np.testing.assert_allclose(least / elapsed, speed - ACCEL * elapsed)
    np.testing.assert_allclose(most / elapsed, speed + ACCEL * elapsed)


def test_a_joint_far_from_its_limits_takes_the_capped_turns():
    speed, elapsed, sent = np.array([1.0, -1.0]), 0.01, np.zeros(2)
    turns = capped_turns_in_range(sent, (np.full(2, -3.0), np.full(2, 3.0)), speed, elapsed, ACCEL)
    np.testing.assert_allclose(turns, capped_turns(speed, elapsed, ACCEL))


def test_a_joint_that_runs_at_its_limit_turns_no_farther_than_it_can_stop_inside_its_range():
    speed, elapsed, upper = np.array([2.0]), 0.01, np.array([1.0])
    sent = upper - 0.01
    least, most = capped_turns_in_range(sent, (np.array([-1.0]), upper), speed, elapsed, ACCEL)
    stop = most / elapsed
    assert sent + most + stop**2 / (2 * ACCEL) <= upper + 1e-12
    np.testing.assert_allclose(least, most)  # too fast to keep the cap: the joint stops sharper
