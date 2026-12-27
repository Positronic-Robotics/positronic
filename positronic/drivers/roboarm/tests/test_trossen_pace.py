"""The speed limits of the Trossen arm: a capped stream step, the time of a planned move, and the stand-down trip."""

import numpy as np
import pytest

from positronic.drivers.roboarm.guard import ArmGuard
from positronic.drivers.roboarm.trossen import pace as trossen_pace

VELOCITY_MAX = np.array([1.0, 2.0, 4.0])
UPPER = np.full(3, 3.0)
GRIP_SPEED_M_S, GRIP_UPPER_M = 0.25, 0.04  # what a wxai_v0 controller reports for the finger joint
PACE = trossen_pace.Pace(VELOCITY_MAX, -UPPER, UPPER, grip_velocity_max=GRIP_SPEED_M_S, grip_upper=GRIP_UPPER_M, hz=100)


TICK = 0.01
ACCEL = trossen_pace.PaceLimits(stream_accel=1.0)


def _streaming(sent: np.ndarray, limits: trossen_pace.PaceLimits = trossen_pace.DEFAULT_PACE_LIMITS):
    """A pace whose stream holds the joints ``sent`` from time 0."""
    pace = trossen_pace.Pace(
        VELOCITY_MAX, -UPPER, UPPER, grip_velocity_max=GRIP_SPEED_M_S, grip_upper=GRIP_UPPER_M, hz=100, limits=limits
    )
    pace.hold_stream(sent, 0.0)
    return pace


def test_a_stream_step_keeps_the_line_to_the_wanted_joints_at_most_each_share_of_its_velocity_limit():
    sent = np.zeros(3)

    step = _streaming(sent).stream_step(sent, np.array([1.0, -1.0, 0.0001]), guard=None, spring=None, now=TICK)

    np.testing.assert_allclose(step, [0.001, -0.001, 0.0000001])


def test_a_stream_step_reaches_wanted_joints_within_one_step_exactly():
    sent = np.array([0.1, 0.2, 0.3])
    wanted = sent + np.array([0.0005, -0.001, 0.003])

    assert np.array_equal(_streaming(sent).stream_step(sent, wanted, guard=None, spring=None, now=TICK), wanted)


def test_a_stream_step_at_a_top_speed_moves_no_joint_faster():
    sent = np.zeros(3)

    step = _streaming(sent).stream_step(sent, np.array([0.0, 1.0, 1.0]), guard=None, spring=None, now=TICK, top=0.15)

    np.testing.assert_allclose(step, [0.0, 0.0015, 0.0015])


def test_a_stream_speeds_up_from_tick_to_tick_at_its_acceleration_cap():
    pace = _streaming(np.zeros(3), ACCEL)

    path = [pace.stream_step(np.zeros(3), np.ones(3), guard=None, spring=None, now=tick * TICK) for tick in range(1, 6)]

    travel = np.diff(np.vstack([np.zeros(3), *path])[:, 0])
    assert travel[0] <= ACCEL.stream_accel * TICK**2 + 1e-12
    assert np.all(np.diff(travel) > 0), travel


def test_a_stream_step_covers_the_goal_time_of_one_tick_before_that_time_has_passed():
    pace = _streaming(np.zeros(3), ACCEL)
    late = _streaming(np.zeros(3), ACCEL)

    early = [pace.stream_step(np.zeros(3), np.ones(3), guard=None, spring=None, now=0.0) for _ in range(3)]

    on_time = [
        late.stream_step(np.zeros(3), np.ones(3), guard=None, spring=None, now=tick * TICK) for tick in range(1, 4)
    ]
    np.testing.assert_allclose(early, on_time)


def test_a_stream_step_after_a_gap_longer_than_a_hold_starts_from_rest():
    pace = _streaming(np.zeros(3), ACCEL)
    path = [pace.stream_step(np.zeros(3), np.ones(3), guard=None, spring=None, now=tick * TICK) for tick in range(1, 6)]
    sent = path[-1]
    late = 5 * TICK + ACCEL.stream_rest_s + TICK

    after_gap = pace.stream_step(np.zeros(3), np.ones(3), guard=None, spring=None, now=late)

    first = _streaming(sent, ACCEL).stream_step(sent, np.ones(3), guard=None, spring=None, now=TICK)
    np.testing.assert_allclose(after_gap, first)


def test_a_stream_goes_on_from_rest_at_the_joints_held_outside_it():
    pace = _streaming(np.zeros(3), ACCEL)
    for tick in range(1, 6):
        pace.stream_step(np.zeros(3), np.ones(3), guard=None, spring=None, now=tick * TICK)
    held = np.full(3, 0.5)

    pace.hold_stream(held, 6 * TICK)

    first = _streaming(held, ACCEL).stream_step(held, np.ones(3), guard=None, spring=None, now=TICK)
    np.testing.assert_allclose(pace.stream_step(held, np.ones(3), guard=None, spring=None, now=7 * TICK), first)


class _Stop(ArmGuard):
    """A guard that stops every step."""

    def step(
        self, sent: np.ndarray, read: np.ndarray, target: np.ndarray, dt: float, opening: object = None, **_: object
    ) -> np.ndarray:
        return sent


def test_a_stream_goes_on_from_the_joints_that_the_guard_stops_it_at():
    pace = _streaming(np.zeros(3), ACCEL)
    for tick in range(1, 6):
        pace.stream_step(np.zeros(3), np.ones(3), guard=None, spring=None, now=tick * TICK)

    stopped = pace.stream_step(np.zeros(3), np.ones(3), guard=_Stop(), spring=None, now=6 * TICK)

    first = _streaming(stopped, ACCEL).stream_step(stopped, np.ones(3), guard=None, spring=None, now=TICK)
    np.testing.assert_allclose(pace.stream_step(stopped, np.ones(3), guard=None, spring=None, now=7 * TICK), first)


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
    VELOCITY_MAX, -UPPER, UPPER, grip_velocity_max=GRIP_SPEED_M_S, grip_upper=GRIP_UPPER_M, hz=100, limits=SLOW
)


def test_the_pace_limits_set_the_stream_step_the_move_time_and_the_move_timeout():
    sent = np.zeros(3)

    step = _streaming(sent, SLOW).stream_step(sent, VELOCITY_MAX / 2, guard=None, spring=None, now=TICK)

    np.testing.assert_allclose(step, [0.0005, 0.001, 0.002])
    assert SLOW_PACE.move_time(np.zeros(3), np.array([0.0, 1.2, 0.0])) == pytest.approx(4.0)
    assert SLOW_PACE.move_timeout_s == pytest.approx(2 * trossen_pace.MOVE_TIMEOUT_S)
    assert PACE.move_timeout_s == trossen_pace.MOVE_TIMEOUT_S


def test_a_smaller_brake_offset_opens_the_fingers_nearer_the_upper_limit():
    assert PACE.grip_open < SLOW_PACE.grip_open < GRIP_UPPER_M


@pytest.mark.parametrize(
    'fields',
    [
        {'commanded_share': trossen_pace.VELOCITY_HEADROOM},
        {'move_speed': 0.0},
        {'grip_brake': float('nan')},
        {'stream_accel': 0.0},
        {'stream_rest_s': -1.0},
    ],
)
def test_pace_limits_that_reach_the_stand_down_share_or_are_not_finite_and_positive_are_refused(
    fields: dict[str, float],
):
    with pytest.raises(ValueError):
        trossen_pace.PaceLimits(**fields)
