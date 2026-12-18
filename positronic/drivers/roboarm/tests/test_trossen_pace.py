"""The speed limits of the Trossen arm: a capped stream step, the time of a planned move, and the stand-down trip."""

import numpy as np
import pytest

from positronic.drivers.roboarm.trossen import pace as trossen_pace

VELOCITY_MAX = np.array([1.0, 2.0, 4.0])
PACE = trossen_pace.Pace(VELOCITY_MAX, grip_velocity_max=0.1, grip_travel=0.05, hz=100)


def test_a_stream_step_moves_each_joint_at_most_its_share_of_its_velocity_limit_in_a_tick():
    sent = np.zeros(3)

    step = PACE.stream_step(sent, sent, np.array([1.0, -1.0, 0.0001]), guard=None)

    np.testing.assert_allclose(step, [0.001, -0.002, 0.0001])


def test_a_grip_step_moves_the_fingers_at_most_their_share_of_their_velocity_limit_in_a_tick():
    assert PACE.grip_step(0.0, 1.0) == pytest.approx(0.1 * trossen_pace.VELOCITY_HEADROOM / 100 / 0.05)
    assert PACE.grip_step(0.5, 0.5) == 0.5


@pytest.mark.parametrize(('travel', 'seconds'), [(0.06, trossen_pace.MIN_MOVE_TIME_S), (1.2, 2.0)])
def test_a_planned_move_takes_its_travel_at_the_move_speed_and_never_less_than_the_least_time(
    travel: float, seconds: float
):
    assert PACE.move_time(np.zeros(3), np.array([0.0, travel, 0.0])) == pytest.approx(seconds)


def test_the_joints_past_their_trip_are_named_the_fastest_share_first():
    trip = VELOCITY_MAX * trossen_pace.VELOCITY_HEADROOM

    assert PACE.tripped(trip) == []
    assert PACE.tripped(np.array([trip[0] * 1.1, -trip[1] * 1.5, trip[2] * 0.5])) == [1, 0]
