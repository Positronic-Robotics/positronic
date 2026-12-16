import numpy as np
import pytest

from positronic.drivers.roboarm.joint_motion import (
    JointMotionLimits,
    accel_capped_turns,
    ramped_speeds,
    speed_share,
    stop_speed,
)


def test_the_limits_keep_a_read_only_copy_of_each_value():
    speed = np.array([1, 2])
    limits = JointMotionLimits(speed=speed, accel=np.array([3.0, 4.0]), jerk=np.array([5.0, 6.0]))
    speed[0] = 7
    np.testing.assert_array_equal(limits.speed, [1.0, 2.0])
    assert limits.speed.dtype == np.float64
    with pytest.raises(ValueError):
        limits.jerk[0] = 1.0


ONES = [1.0, 1.0]


@pytest.mark.parametrize(
    ('speed', 'accel', 'jerk'),
    [
        ([1.0, 0.0], ONES, ONES),
        ([1.0, -1.0], ONES, ONES),
        (ONES, [1.0, np.inf], ONES),
        (ONES, ONES, [1.0, np.nan]),
        ([ONES], ONES, ONES),
        ([1.0], ONES, ONES),
    ],
)
def test_the_limits_refuse_a_value_that_is_not_finite_and_positive_or_a_count_of_joints_that_differs(
    speed, accel, jerk
):
    with pytest.raises(ValueError):
        JointMotionLimits(speed=np.array(speed), accel=np.array(accel), jerk=np.array(jerk))


# Joints 2 and 3 have a lower speed limit than the others
SPEED = np.array([np.pi, 2.0, 2.0, np.pi, np.pi, np.pi])
TICK_S = 0.01


def test_a_share_of_a_step_keeps_each_joint_within_its_own_speed_limit_and_keeps_the_line():
    step = np.array([0.03, 0.03, -0.01, 0.0, 0.0, 0.0])
    share = speed_share(step, TICK_S, SPEED)
    assert share == pytest.approx(2.0 * TICK_S / 0.03)
    capped = step * share
    assert np.all(np.abs(capped) <= SPEED * TICK_S * (1 + 1e-12))
    assert capped[1] == pytest.approx(2.0 * TICK_S)


def test_a_step_within_the_speed_limits_is_taken_whole():
    assert speed_share(np.array([0.03, 0.02, 0.0, 0.0, 0.0, -0.03]), TICK_S, SPEED) == 1.0
    assert speed_share(np.zeros(6), TICK_S, SPEED) == 1.0


def test_no_time_takes_no_share_of_a_step():
    assert speed_share(np.full(6, 0.01), 0.0, SPEED) == 0.0


@pytest.mark.parametrize('dt', [0.001, 0.01, 0.04])
@pytest.mark.parametrize('distance', [1e-4, 0.05, 1.0])
def test_a_joint_at_its_stop_speed_stops_within_the_distance_at_its_acceleration_limit(distance, dt):
    speed = float(stop_speed(distance, dt, 12.0))
    left = distance - speed * dt
    assert left >= 0
    assert speed**2 / (2 * 12.0) <= left * (1 + 1e-9)


ACCEL = np.full(6, 12.0)


def test_a_joint_at_its_target_or_past_it_has_no_stop_speed():
    np.testing.assert_array_equal(stop_speed(np.array([0.0, -0.1]), TICK_S, ACCEL[:2]), [0.0, 0.0])


def test_the_turns_of_a_capped_step_change_its_mean_speed_by_the_acceleration_limit_at_most():
    speed = np.array([1.0, -0.5])
    least, most = accel_capped_turns(speed, TICK_S, ACCEL[:2])
    np.testing.assert_allclose((most / TICK_S - speed), ACCEL[:2] * TICK_S)
    np.testing.assert_allclose((speed - least / TICK_S), ACCEL[:2] * TICK_S)


JOINT_RANGE = (np.full(6, -3.0), np.full(6, 3.0))


def _ramp(sent: np.ndarray, target: np.ndarray, top: np.ndarray, ticks: int) -> np.ndarray:
    """The joints of each tick of a ramp from rest at ``sent`` toward ``target``."""
    speeds, joints = np.zeros_like(sent), [sent]
    for _ in range(ticks):
        speeds = ramped_speeds(joints[-1], speeds, target, TICK_S, top, ACCEL, JOINT_RANGE)
        joints.append(joints[-1] + speeds * TICK_S)
    return np.array(joints)


def test_a_ramp_keeps_each_joint_within_its_own_speed_limit_and_the_acceleration_limit_and_stops_on_the_target():
    start, target = np.zeros(6), np.array([2.0, 2.0, -1.0, 0.0, 0.5, 0.0])
    joints = _ramp(start, target, SPEED, 300)
    speeds = np.diff(joints, axis=0) / TICK_S
    assert np.all(np.abs(speeds) <= SPEED * (1 + 1e-9))
    assert np.max(np.abs(speeds[:, 1])) == pytest.approx(2.0)
    assert np.all(np.abs(np.diff(speeds, axis=0)) <= ACCEL * TICK_S * (1 + 1e-9))
    np.testing.assert_allclose(joints[-1], target, atol=1e-9)
    # From rest the joints keep the line to the target
    np.testing.assert_allclose(np.outer(joints[:, 0], target), joints * target[0], atol=1e-12)


def test_a_ramp_of_a_lower_top_keeps_it():
    joints = _ramp(np.zeros(6), np.full(6, 2.0), np.minimum(1.5, SPEED), 300)
    assert np.max(np.abs(np.diff(joints, axis=0))) / TICK_S == pytest.approx(1.5)


def test_a_ramp_at_speed_toward_the_joint_limit_brakes_to_stop_inside_the_range():
    speeds = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    sent = np.array([2.8, 0.0, 0.0, 0.0, 0.0, 0.0])
    target = np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(100):
        speeds = ramped_speeds(sent, speeds, target, TICK_S, SPEED, ACCEL, JOINT_RANGE)
        sent = sent + speeds * TICK_S
        assert sent[0] <= 3.0 + 1e-12
    assert speeds[0] == pytest.approx(0.0, abs=1e-9)


def test_a_ramp_with_a_joint_a_float_rounding_from_its_target_moves_the_others_on():
    sent, target = np.zeros(6), np.array([0.5, 1e-20, 0.0, 0.0, 0.0, 0.0])
    speeds = ramped_speeds(sent, np.zeros(6), target, TICK_S, SPEED, ACCEL, JOINT_RANGE)
    assert speeds[0] == pytest.approx(ACCEL[0] * TICK_S)
