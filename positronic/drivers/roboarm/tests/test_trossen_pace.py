"""The speed limits of the Trossen arm: a capped stream step, the time of a planned move, and the stand-down trip."""

import numpy as np
import pytest

from positronic.drivers.roboarm.trossen import pace as trossen_pace

VELOCITY_MAX = np.array([1.0, 2.0, 4.0])
GRIP_SPEED_M_S, GRIP_UPPER_M = 0.25, 0.04  # what a wxai_v0 controller reports for the finger joint
PACE = trossen_pace.Pace(VELOCITY_MAX, grip_velocity_max=GRIP_SPEED_M_S, grip_upper=GRIP_UPPER_M, hz=100)


def test_a_stream_step_moves_each_joint_at_most_its_share_of_its_velocity_limit_in_a_tick():
    sent = np.zeros(3)

    step = PACE.stream_step(sent, sent, np.array([1.0, -1.0, 0.0001]), guard=None)

    np.testing.assert_allclose(step, [0.001, -0.002, 0.0001])


def test_a_finger_step_moves_the_fingers_at_most_their_share_of_their_velocity_limit_in_a_tick():
    assert PACE.finger_step(0.02, 0.0) == pytest.approx(0.02 - GRIP_SPEED_M_S * trossen_pace.VELOCITY_HEADROOM / 100)
    assert PACE.finger_step(0.02, 0.02) == 0.02


def test_an_open_brakes_onto_the_upper_limit_and_stops_short_of_it():
    """The fingers overshoot a setpoint that stops at speed, and a reading past the upper limit by the position
    tolerance of the controller faults it."""
    sent, path = 0.0, [0.0]
    for _ in range(100):
        sent = PACE.finger_step(sent, GRIP_UPPER_M)
        path.append(sent)

    assert sent == PACE.grip_open
    assert GRIP_UPPER_M - 0.0015 < PACE.grip_open < GRIP_UPPER_M - 0.0005
    speeds = np.diff(path) * 100
    assert speeds.max() == pytest.approx(GRIP_SPEED_M_S * trossen_pace.VELOCITY_HEADROOM)
    assert speeds[np.array(path[1:]) > PACE.grip_open - 0.001].max() < GRIP_SPEED_M_S / 5


def test_a_finger_setpoint_past_the_open_end_comes_back_inside_it():
    assert PACE.grip_open <= PACE.finger_step(GRIP_UPPER_M + 0.003, GRIP_UPPER_M) < GRIP_UPPER_M + 0.003


@pytest.mark.parametrize(('travel', 'seconds'), [(0.06, trossen_pace.MIN_MOVE_TIME_S), (1.2, 2.0)])
def test_a_planned_move_takes_its_travel_at_the_move_speed_and_never_less_than_the_least_time(
    travel: float, seconds: float
):
    assert PACE.move_time(np.zeros(3), np.array([0.0, travel, 0.0])) == pytest.approx(seconds)


def test_the_joints_past_their_trip_are_named_the_fastest_share_first():
    trip = VELOCITY_MAX * trossen_pace.VELOCITY_HEADROOM

    assert PACE.tripped(trip) == []
    assert PACE.tripped(np.array([trip[0] * 1.1, -trip[1] * 1.5, trip[2] * 0.5])) == [1, 0]


SLOW = trossen_pace.PaceLimits(commanded_share=0.05, move_speed=0.3, grip_brake=5.0, grip_brake_offset=0.02)
SLOW_PACE = trossen_pace.Pace(
    VELOCITY_MAX, grip_velocity_max=GRIP_SPEED_M_S, grip_upper=GRIP_UPPER_M, hz=100, limits=SLOW
)


def test_the_pace_limits_set_the_stream_step_the_move_time_and_the_move_timeout():
    sent = np.zeros(3)

    np.testing.assert_allclose(SLOW_PACE.stream_step(sent, sent, np.ones(3), guard=None), [0.0005, 0.001, 0.002])
    assert SLOW_PACE.move_time(np.zeros(3), np.array([0.0, 1.2, 0.0])) == pytest.approx(4.0)
    assert SLOW_PACE.move_timeout_s == pytest.approx(2 * trossen_pace.MOVE_TIMEOUT_S)
    assert PACE.move_timeout_s == trossen_pace.MOVE_TIMEOUT_S


def test_a_smaller_brake_offset_opens_the_fingers_nearer_the_upper_limit():
    assert PACE.grip_open < SLOW_PACE.grip_open < GRIP_UPPER_M


@pytest.mark.parametrize(
    'fields', [{'commanded_share': trossen_pace.VELOCITY_HEADROOM}, {'move_speed': 0.0}, {'grip_brake': float('nan')}]
)
def test_pace_limits_that_reach_the_stand_down_share_or_are_not_finite_and_positive_are_refused(
    fields: dict[str, float],
):
    with pytest.raises(ValueError):
        trossen_pace.PaceLimits(**fields)
