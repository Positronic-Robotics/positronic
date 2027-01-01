import dataclasses

import mujoco as mj
import numpy as np
import pytest

from positronic import geom
from positronic.drivers.roboarm.motion import Motion
from positronic.drivers.roboarm.servo import Limit, Reach, Servo, ServoModel, ServoOutput, ServoTuning

# A 6-joint arm: a pan joint, a planar shoulder and elbow, and a spherical wrist of pitch, yaw and roll
ARM = """
<mujoco model="servo test arm">
  <compiler angle="radian"/>
  <worldbody>
    <body name="link1" pos="0 0 0.1">
      <joint name="joint1" axis="0 0 1" range="-3 3"/>
      <geom type="sphere" size="0.04"/>
      <body name="link2">
        <joint name="joint2" axis="0 1 0" range="-3 3"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.3" size="0.03"/>
        <body name="link3" pos="0 0 0.3">
          <joint name="joint3" axis="0 1 0" range="-3 3"/>
          <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.025"/>
          <body name="link4" pos="0.25 0 0">
            <joint name="joint4" axis="0 1 0" range="-3 3"/>
            <geom type="sphere" size="0.02"/>
            <body name="link5">
              <joint name="joint5" axis="0 0 1" range="-3 3"/>
              <geom type="sphere" size="0.02"/>
              <body name="link6">
                <joint name="joint6" axis="1 0 0" range="-3 3"/>
                <geom type="capsule" fromto="0 0 0 0.1 0 0" size="0.02"/>
                <site name="tool" pos="0.1 0 0" zaxis="1 0 0"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
REACH = Reach(center=np.array([0.0, 0.0, 0.1]), radius_m=0.5, wrist_offset=np.array([0, 0, 0.1]))
TICK_S = 0.01
STALL_AFTER_S = 0.04  # a tick later than this is a stall; a step covers one usual tick at most
START = np.array([0.0, 0.3, 0.5, 0.8, 0.0, 0.0])  # the tool points down
SPEED, ACCEL, JERK = np.pi, 12.0, 1000.0


def _servo(
    reach: Reach = REACH,
    joint_range: tuple[int, float, float] | None = None,
    arm: str = ARM,
    accel: float = ACCEL,
    **tuning: float,
) -> Servo:
    """A servo of ``arm``, with ``joint_range`` as (joint index, lower, upper) in place of the range of one joint."""
    model = mj.MjModel.from_xml_string(arm)
    if joint_range is not None:
        model.jnt_range[joint_range[0]] = joint_range[1:]
    motion = Motion(np.full(6, SPEED), np.full(6, accel), np.full(6, JERK))
    return Servo(ServoModel(model, 'tool', motion, reach, TICK_S, STALL_AFTER_S), ServoTuning(**tuning))


def _sent_from(servo: Servo, sent: np.ndarray, speed: np.ndarray, accel: np.ndarray, goal: np.ndarray) -> None:
    """Start ``servo`` with the IK state at ``goal`` and the sent state at ``sent``, ``speed`` and ``accel``."""
    servo.start(goal, 0.0)
    servo.record_sent(sent, ServoOutput(sent, speed, accel, goal, Limit.HELD, TICK_S, False), 0.0)


def test_a_joint_that_cannot_stop_inside_its_range_stops_at_its_limit_and_goes_on_within_the_motion_limits():
    servo = _servo()
    goal, sent, speed = START.copy(), START.copy(), np.zeros(6)
    upper = servo.arm.upper
    goal[1], sent[1], speed[1] = upper[1] - 0.01, upper[1] - 0.05, SPEED
    _sent_from(servo, sent, speed, np.zeros(6), goal)
    outputs = []
    for i in range(1, 101):
        outputs.append(servo.step(i * TICK_S))
        servo.record_sent(outputs[-1].q, outputs[-1], i * TICK_S)
    q = np.array([o.q for o in outputs])
    assert np.all(q <= upper + 1e-12)
    assert np.max(np.abs([o.dq for o in outputs])) <= SPEED + 1e-6
    np.testing.assert_allclose(q[-1], goal, atol=1e-6)


def test_a_state_at_rest_within_float_residues_of_the_goal_plans_no_move():
    # A state that a sim run logged, on which Ruckig raised an error in its step 2
    goal = np.array([
        -0.4526975138825928,
        2.469191010641394,
        2.588265401388985,
        -1.64297,
        -0.003931438419040365,
        1.123423897998691,
    ])
    sent = goal.copy()
    sent[3], sent[4] = -1.642969999999999, -0.003931438419040364
    speed = np.array([
        -7.797616892665729e-18,
        4.874223536103546e-18,
        -2.21006326799156e-18,
        7.565178494709827e-14,
        0,
        0,
    ])
    accel = np.array([
        -4.024558464266192e-16,
        9.71445146547012e-17,
        5.898059818321144e-16,
        -1.145984464278899e-11,
        0,
        0,
    ])
    servo = _servo()
    _sent_from(servo, sent, speed, accel, goal)
    out = servo.step(TICK_S)
    np.testing.assert_allclose(out.q, goal, atol=1e-12)
    assert not np.any(out.dq)


@dataclasses.dataclass(frozen=True)
class _JointState:
    q: np.ndarray
    dq: np.ndarray
    ddq: np.ndarray
    goal: np.ndarray


def _logged_no_plan_state() -> _JointState:
    """A state that a sim run logged, on which Ruckig raised an error in its step 1."""
    sent = np.array([
        1.17678017149596,
        1.780884460010227,
        0.3447107476171261,
        0.2763398163033198,
        0.2905922613057707,
        0.6456745240426831,
    ])
    goal = np.array([
        1.176896542162543,
        1.781000815113608,
        0.3448271034591563,
        0.2762234532951324,
        0.2907086222940733,
        0.6457926131211867,
    ])
    speed = np.array([
        0.03934888270465176,
        0.03934906966928686,
        0.03934819052988954,
        -0.03934906966928681,
        0.03934843014436776,
        0.0390668967469493,
    ])
    accel = np.array([
        -8.870827504453748,
        -8.871264294068329,
        -8.871048712849845,
        8.871264294068318,
        -8.870972133982336,
        -7.226670005602415,
    ])
    return _JointState(sent, speed, accel, goal)


def _capped_no_plan_state() -> _JointState:
    """Joint 1 in the last jerk phase of a stop from near the acceleration limit, with a speed 3e-6 rad/s over that
    phase, and the goal where the phase ends: Ruckig raises an error in its step 1."""
    q = START.copy()
    accel = np.zeros(6)
    accel[0] = -11.99
    speed = np.zeros(6)
    speed[0] = accel[0] ** 2 / (2 * JERK) + 3e-6
    t = -accel[0] / JERK
    goal = q.copy()
    goal[0] += speed[0] * t + accel[0] * t**2 / 2 + JERK * t**3 / 6
    return _JointState(q, speed, accel, goal)


@pytest.mark.parametrize('state', [_logged_no_plan_state(), _capped_no_plan_state()], ids=['logged', 'capped'])
def test_a_state_that_ruckig_finds_no_plan_from_keeps_the_jerk_limit_and_comes_to_rest_at_the_goal(state: _JointState):
    tick_s = 0.002
    servo = _servo()
    _sent_from(servo, state.q, state.dq, state.ddq, state.goal)
    outputs = []
    for i in range(1, 101):
        outputs.append(servo.step(i * tick_s))
        servo.record_sent(outputs[-1].q, outputs[-1], i * tick_s)
    accels = [state.ddq, *(out.ddq for out in outputs)]
    assert np.max(np.abs(np.diff(accels, axis=0))) <= JERK * tick_s * (1 + 1e-9)
    np.testing.assert_allclose(outputs[-1].q, state.goal, atol=1e-9)
    assert not np.any(outputs[-1].dq)


def _stream(
    servo: Servo,
    target: geom.Transform3D,
    seconds: float,
    aim_for_s: float | None = None,
    guard=None,
    driver=None,
    start: np.ndarray = START,
):
    """Tick ``servo`` from ``start`` for ``seconds`` at 100 Hz, aiming at ``target`` for ``aim_for_s``; return the
    outputs. The driver sends the joints of each output, or the joints that ``driver(now, out.q)`` gives."""
    servo.start(start, 0.0)
    outputs = []
    for i in range(1, int(round(seconds / TICK_S)) + 1):
        now = i * TICK_S
        if aim_for_s is None or now <= aim_for_s:
            servo.aim(target, now)
        out = servo.step(now, guard)
        servo.record_sent(out.q if driver is None else driver(now, out.q), out, now)
        outputs.append(out)
    return outputs


def _moved(servo: Servo, shift: tuple[float, float, float]) -> geom.Transform3D:
    pose = servo.fk(START)
    return geom.Transform3D(pose.translation + np.array(shift), pose.rotation)


def test_reaches_a_target_in_reach_within_the_motion_limits():
    servo = _servo()
    target = _moved(servo, (0.10, 0.08, -0.05))
    outputs = _stream(servo, target, 2.0)
    end = servo.fk(outputs[-1].q)
    assert np.linalg.norm(end.translation - target.translation) < 1e-3
    assert (end.rotation.inv * target.rotation).angle < np.radians(1.0)
    q = np.array([START] + [o.q for o in outputs])
    speed = np.diff(q, axis=0) / TICK_S
    accel = np.diff(speed, axis=0) / TICK_S
    assert np.max(np.abs(speed)) <= SPEED + 1e-6
    assert np.max(np.abs(accel)) <= ACCEL + 1e-6


def test_a_target_out_of_reach_stops_the_arm_at_the_nearest_pose_with_the_grip_kept():
    servo = _servo()
    target = geom.Transform3D(np.array([1.2, 0.0, 0.2]), servo.fk(START).rotation)
    outputs = _stream(servo, target, 3.0)
    assert outputs[-1].limits & Limit.OUT_OF_REACH
    assert np.max(np.abs(outputs[-1].dq)) < 1e-3
    end = servo.fk(outputs[-1].q)
    assert (end.rotation.inv * target.rotation).angle < np.radians(5.0)
    q = np.array([o.q for o in outputs])
    assert np.all(q >= servo.arm.lower - 1e-9) and np.all(q <= servo.arm.upper + 1e-9)
    assert abs(q[-1, 0] - START[0]) < 0.05  # the pan joint does not turn the arm to another posture


def _axis_streams(start: geom.Transform3D) -> list[list[np.ndarray]]:
    """Target points held on the axis and near it, and moved from ``start`` across the axis, or over the base, to
    either side of it, one point a tick."""
    x, z = start.translation[0], start.translation[2]
    streams = [[np.array([0.0, 0.0, z])] * 300, [np.array([0.01, 0.02, z])] * 300]
    for side, rise in ((0.0, 0.0), (0.01, 0.0), (-0.03, 0.0), (0.0, 0.2), (0.02, 0.2)):
        end = np.array([-x, side, z + rise])
        streams.append(list(np.linspace([x, 0.0, z], end, 150)) + [end] * 250)
    return streams


def _points_stream(servo: Servo, points: list[np.ndarray], rotation: geom.Rotation) -> list[ServoOutput]:
    """Tick ``servo`` from START at 100 Hz toward one point of ``points`` a tick, at ``rotation``."""
    servo.start(START, 0.0)
    outputs = []
    for i, point in enumerate(points, start=1):
        servo.aim(geom.Transform3D(point, rotation), i * TICK_S)
        outputs.append(servo.step(i * TICK_S))
        servo.record_sent(outputs[-1].q, outputs[-1], i * TICK_S)
    return outputs


def test_targets_on_near_and_across_the_base_axis_keep_the_motion_limits_and_a_held_one_is_reached():
    start = _servo().fk(START)
    for points in _axis_streams(start):
        servo = _servo()
        sent = np.array([START] + [o.q for o in _points_stream(servo, points, start.rotation)])
        speed = np.diff(sent, axis=0) / TICK_S
        assert np.all(sent >= servo.arm.lower - 1e-9) and np.all(sent <= servo.arm.upper + 1e-9)
        assert np.max(np.abs(speed)) <= SPEED + 1e-6
        assert np.max(np.abs(np.diff(speed, axis=0) / TICK_S)) <= ACCEL + 1e-6
        if np.all(points[0] == points[-1]):
            assert np.linalg.norm(servo.fk(sent[-1]).translation - points[-1]) < 1e-3


def test_an_arm_that_starts_near_the_base_axis_reaches_targets_away_from_it():
    near_axis = np.array([0.0, -0.2, 1.468, 0.303, 0.0, 0.0])  # the tool points down, 1.5 cm from the axis
    start = _servo().fk(near_axis)
    assert np.linalg.norm(start.translation[:2]) < 0.02
    for shift in ((0.25, 0.0, 0.15), (0.0, 0.25, 0.15)):
        servo = _servo()
        target = geom.Transform3D(start.translation + np.array(shift), start.rotation)
        outputs = _stream(servo, target, 3.0, start=near_axis)
        assert np.linalg.norm(servo.fk(outputs[-1].q).translation - target.translation) < 1e-3


def test_past_a_reach_wider_than_the_arm_the_arm_rests_near_the_nearest_point_that_it_passed():
    servo = _servo(reach=dataclasses.replace(REACH, radius_m=0.65))  # the arm stretches to 0.55 m
    target = geom.Transform3D(np.array([1.2, 0.0, 0.2]), servo.fk(START).rotation)
    outputs = _stream(servo, target, 3.0)
    gaps = [np.linalg.norm(servo.fk(o.q).translation - target.translation) for o in outputs]
    assert np.max(np.abs(outputs[-1].dq)) < 1e-3
    assert gaps[-1] < min(gaps) + 0.01


@pytest.mark.parametrize('stream_goes_on', [True, False])
@pytest.mark.parametrize('past_m', [0.002, 0.02, 0.1])
def test_a_target_that_passes_the_reach_with_a_joint_at_its_limit_does_not_send_the_tool_away_from_it(
    past_m: float, stream_goes_on: bool
):
    servo = _servo(joint_range=(3, -3.0, START[3]))
    start = servo.fk(START)
    tilted = start.rotation * geom.Rotation.from_rotvec(np.array([0.0, -0.6, 0.0]))  # joint 4 cannot tilt so far
    wrist = start.translation - tilted.as_rotation_matrix @ REACH.wrist_offset - REACH.center
    ray = wrist / np.linalg.norm(wrist)

    def target(radius_m: float) -> geom.Transform3D:
        wrist_at = REACH.center + radius_m * ray
        return geom.Transform3D(wrist_at + tilted.as_rotation_matrix @ REACH.wrist_offset, tilted)

    servo.start(START, 0.0)
    now, gaps, limits = 0.0, [], []
    radii = np.append(np.linspace(np.linalg.norm(wrist), REACH.radius_m - 0.001, 200), [REACH.radius_m - 0.001] * 100)
    for i, radius_m in enumerate(np.append(radii, [REACH.radius_m + past_m] * 200)):
        now += TICK_S
        if stream_goes_on or i <= len(radii):  # a stream that stops sends one target past the reach
            servo.aim(target(radius_m), now)
        out = servo.step(now)
        servo.record_sent(out.q, out, now)
        gaps.append(np.linalg.norm(servo.fk(out.q).translation - target(REACH.radius_m).translation))
        limits.append(out.limits)
    assert limits[len(radii) - 1] & Limit.JOINT_LIMIT and not limits[len(radii) - 1] & Limit.OUT_OF_REACH
    assert limits[len(radii)] & Limit.OUT_OF_REACH
    assert max(gaps[len(radii) :]) < gaps[len(radii) - 1] + 0.005


def test_the_target_of_an_ik_step_leads_the_ik_state_by_the_cap_at_most():
    servo = _servo(lead_m=0.05)
    target = _moved(servo, (0.0, 0.3, 0.0))
    servo.start(START, 0.0)
    servo.aim(target, TICK_S)
    out = servo.step(TICK_S)
    assert out.limits & Limit.LEAD_CAPPED
    lead = np.linalg.norm(servo.fk(out.goal).translation - servo.fk(START).translation)
    assert 0.03 < lead <= 0.05 + 1e-6


def test_the_target_of_an_ik_step_that_turns_the_tool_about_a_wrist_on_the_reach_keeps_the_wrist_in_the_reach():
    pose = _servo().fk(START)
    wrist = pose.translation - pose.rotation.as_rotation_matrix @ REACH.wrist_offset
    # The reach passes through the wrist, and the turn swings a site interpolation of the wrist out of it
    reach = Reach(center=wrist - np.array([0.5, 0.0, 0.0]), radius_m=0.5, wrist_offset=REACH.wrist_offset)
    servo = _servo(reach=reach)
    turned = geom.Rotation.from_rotvec(np.array([0.0, 0.95 * np.pi, 0.0])) * pose.rotation
    servo.start(START, 0.0)
    servo.aim(geom.Transform3D(wrist + turned.as_rotation_matrix @ REACH.wrist_offset, turned), TICK_S)
    out = servo.step(TICK_S)
    assert out.limits == Limit.LEAD_CAPPED
    goal = servo.fk(out.goal)
    assert np.linalg.norm(goal.translation - goal.rotation.as_rotation_matrix @ REACH.wrist_offset - reach.center) < 0.5
    assert np.linalg.norm(goal.translation - pose.translation) <= servo.tuning.lead_m + 1e-3
    assert (pose.rotation.inv * goal.rotation).angle <= servo.tuning.lead_rad + 1e-6


def test_a_late_tick_steps_one_tick_of_the_plan_on_at_its_speed():
    servo = _servo()
    target = _moved(servo, (0.0, 0.3, 0.0))
    moving = _stream(servo, target, 0.3)[-1]
    assert np.max(np.abs(moving.dq)) > 0.5, 'the arm was not at speed'
    late = 0.335  # the tick comes 35 ms after the last send
    servo.aim(target, late)
    out = servo.step(late)
    assert abs(out.elapsed - TICK_S) < 1e-12 and not out.stalled
    assert np.max(np.abs(out.q - moving.q)) <= SPEED * TICK_S + 1e-12
    assert np.max(np.abs(out.dq - moving.dq)) <= ACCEL * TICK_S + 1e-9, 'the plan did not go on at its speed'


def _on_ticks(servo: Servo, target: geom.Transform3D, ticks: np.ndarray) -> list[ServoOutput]:
    """Step ``servo`` from ``START`` toward ``target`` on ticks of the lengths ``ticks``, and return the outputs."""
    servo.start(START, 0.0)
    outputs = []
    for now in np.cumsum(ticks):
        servo.aim(target, now)
        outputs.append(servo.step(now))
        servo.record_sent(outputs[-1].q, outputs[-1], now)
    return outputs


@pytest.mark.parametrize('tick_s', [0.016, 0.025])
def test_a_loop_that_is_slower_than_its_nominal_tick_moves_the_arm_in_real_time(tick_s: float):
    slow, nominal = _servo(), _servo()
    target = _moved(slow, (0.10, 0.08, -0.05))
    _on_ticks(slow, _moved(slow, (0.0, 0.0, 0.0)), np.full(30, tick_s))  # the loop runs at its usual rate
    seconds = 0.4  # the arm still moves
    slow_q = _on_ticks(slow, target, np.full(round(seconds / tick_s), tick_s))[-1].q
    nominal_q = _on_ticks(nominal, target, np.full(round(seconds / TICK_S), TICK_S))[-1].q
    way = np.linalg.norm(nominal.fk(nominal_q).translation - nominal.fk(START).translation)
    behind = np.linalg.norm(slow.fk(slow_q).translation - nominal.fk(nominal_q).translation)
    assert behind < 0.05 * way


@pytest.mark.parametrize('usual_s', [TICK_S, 0.016])
@pytest.mark.parametrize('slow_ticks', [1, 2, 3])
def test_a_step_after_slow_ticks_covers_one_usual_tick_within_the_motion_limits(usual_s: float, slow_ticks: int):
    servo = _servo()
    ticks = np.full(40, usual_s)
    ticks[16 : 16 + slow_ticks] = 0.035
    outputs = _on_ticks(servo, _moved(servo, (0.10, 0.08, -0.05)), ticks)
    q = np.array([START] + [o.q for o in outputs])
    speed = np.diff(q, axis=0)[15:] / usual_s
    assert np.max(np.abs(speed[1])) > 0.5, 'the arm did not move at the slow ticks'
    assert np.max(np.abs(speed)) <= SPEED + 1e-6
    assert np.max(np.abs(np.diff(speed, axis=0))) <= ACCEL * usual_s + 1e-6


@pytest.mark.parametrize('slow_s', [0.016, 0.025, 0.035])
def test_a_loop_that_slows_down_while_the_arm_moves_keeps_the_acceleration_limit(slow_s: float):
    servo = _servo()
    fast = 15  # ticks: the arm moves at speed when the loop slows down
    ticks = np.concatenate([np.full(fast, TICK_S), np.full(60, slow_s)])
    outputs = _on_ticks(servo, _moved(servo, (0.10, 0.08, -0.05)), ticks)
    q = np.array([START] + [o.q for o in outputs])
    speed = np.diff(q, axis=0)[fast:] / slow_s
    assert np.max(np.abs(speed[0])) > 0.1, 'the arm did not move when the loop slowed down'
    assert np.max(np.abs(np.diff(speed, axis=0))) <= ACCEL * slow_s + 1e-6
    assert outputs[-1].elapsed == pytest.approx(slow_s, rel=0.01), 'the servo does not move in real time again'


def test_a_tick_later_than_the_stall_time_plans_one_tick_again_from_rest_at_the_joints_sent():
    servo = _servo()
    target = _moved(servo, (0.0, 0.3, 0.0))
    moving = _stream(servo, target, 0.3)[-1]
    assert np.max(np.abs(moving.dq)) > 0.5, 'the arm was not at speed'
    late = 0.5  # the loop stalls for 200 ms
    servo.aim(target, late)
    out = servo.step(late)
    assert abs(out.elapsed - TICK_S) < 1e-12 and out.stalled
    assert np.max(np.abs(out.q - moving.q)) <= 0.5 * ACCEL * TICK_S**2 + 1e-12


def test_a_tick_at_the_time_of_the_last_send_keeps_the_joints_sent_and_their_speed():
    servo = _servo()
    target = _moved(servo, (0.0, 0.3, 0.0))
    moving = _stream(servo, target, 0.3)[-1]
    assert np.max(np.abs(moving.dq)) > 0.5, 'the arm was not at speed'
    servo.aim(target, 0.3)
    again = servo.step(0.3)
    assert again.elapsed == 0.0
    np.testing.assert_array_equal(again.q, moving.q)
    np.testing.assert_array_equal(again.dq, moving.dq)


def test_a_stream_that_stops_brings_the_arm_to_rest_on_the_last_target_without_passing_it():
    servo = _servo(hold_after_s=0.3)
    target = _moved(servo, (0.0, 0.3, 0.0))
    outputs = _stream(servo, target, 2.0, aim_for_s=0.2)
    held = outputs[int(0.6 / TICK_S) :]
    assert all(o.limits & Limit.HELD for o in held)
    assert np.array_equal(held[0].goal, held[-1].goal)
    assert np.max(np.abs(held[-1].dq)) < 1e-6
    gaps = [np.linalg.norm(servo.fk(o.q).translation - target.translation) for o in outputs[int(0.2 / TICK_S) :]]
    assert gaps[-1] < 1e-3
    assert np.all(np.diff(gaps) < 1e-4)  # the arm closes on the last target and does not pass it


def test_a_target_past_a_joint_limit_settles_the_arm_near_the_target_without_a_swing():
    servo = _servo(joint_range=(3, -3.0, START[3] + 0.1))
    target = servo.fk(START + np.array([0.0, 0.0, 0.0, 0.6, 0.0, 0.0]))
    outputs = _stream(servo, target, 3.0)
    assert outputs[-1].limits & Limit.JOINT_LIMIT
    settled = outputs[int(2.0 / TICK_S) :]
    np.testing.assert_allclose(settled[0].goal, settled[-1].goal, atol=1e-4)
    assert np.max(np.abs(settled[-1].dq)) < 1e-6
    end = servo.fk(settled[-1].q).translation
    assert max(np.linalg.norm(servo.fk(o.q).translation - end) for o in settled) < 1e-3
    assert np.linalg.norm(end - target.translation) < 0.05


def test_a_target_past_a_joint_limit_keeps_the_point_before_the_tilt():
    servo = _servo(joint_range=(1, START[1] - 0.1, 3.0))
    target = servo.fk(START + np.array([0.0, -0.6, 0.0, 0.0, 0.0, 0.0]))
    outputs = _stream(servo, target, 3.0)
    assert outputs[-1].limits & Limit.JOINT_LIMIT
    # A tilt of 1 rad weighs as 0.1 m, so the IK tilts the tool to keep the point near the target
    assert np.linalg.norm(servo.fk(outputs[-1].q).translation - target.translation) < 0.11


# ARM with the tool 4 cm off the roll axis, as the grip of a YAM: a roll moves the tool point
TOOL_OFF_ROLL_AXIS_ARM = ARM.replace('<site name="tool" pos="0.1 0 0"', '<site name="tool" pos="0.1 0 0.04"')


def _twist_and_tilt_deg(target: geom.Transform3D, pose: geom.Transform3D) -> tuple[float, float]:
    """The turn of ``pose`` from ``target`` about the tool axis, and the tilt of its tool axis, in degrees."""
    w, _, _, z = (target.rotation.inv * pose.rotation).as_quat
    axes = pose.rotation.as_rotation_matrix[:, 2] @ target.rotation.as_rotation_matrix[:, 2]
    return float(np.degrees(2 * np.arctan2(abs(z), abs(w)))), float(np.degrees(np.arccos(np.clip(axes, -1.0, 1.0))))


def test_a_target_past_a_joint_limit_keeps_the_turn_about_the_tool_axis_of_a_tool_off_the_roll_axis():
    servo = _servo(joint_range=(3, -3.0, START[3]), arm=TOOL_OFF_ROLL_AXIS_ARM)
    target = servo.fk(START + np.array([0.0, 0.0, 0.0, 0.3, 0.0, 1.2]))
    outputs = _stream(servo, target, 3.0)
    assert outputs[-1].limits & Limit.JOINT_LIMIT
    twist, _ = _twist_and_tilt_deg(target, servo.fk(outputs[-1].q))
    assert twist < 3.0


def test_a_target_turned_past_the_roll_limit_keeps_the_tilt_of_a_tool_off_the_roll_axis():
    servo = _servo(joint_range=(5, -3.0, START[5]), arm=TOOL_OFF_ROLL_AXIS_ARM)
    target = servo.fk(START + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
    outputs = _stream(servo, target, 3.0)
    assert outputs[-1].limits & Limit.JOINT_LIMIT
    _, tilt = _twist_and_tilt_deg(target, servo.fk(outputs[-1].q))
    assert tilt < 10.0


def test_a_stream_from_a_joint_in_the_limit_margin_steps_in_the_tick_that_starts_it():
    servo = _servo()
    start = START.copy()
    start[1] = servo.arm.upper[1] - 0.01
    servo.start(start, 0.0)
    servo.aim(servo.fk(start), 0.0)
    out = servo.step(0.0)
    assert out.limits & Limit.JOINT_LIMIT
    assert out.goal[1] < start[1]


def test_a_wrist_with_its_roll_axis_on_its_pitch_axis_is_singular():
    servo = _servo()
    start = START + np.array([0.0, 0.0, 0.0, 0.0, np.pi / 2, 0.0])
    servo.start(start, 0.0)
    servo.aim(servo.fk(start), TICK_S)
    assert servo.step(TICK_S).limits & Limit.SINGULAR


def test_a_guard_that_cuts_the_goal_brings_the_arm_to_rest_at_the_cut():
    servo = _servo()
    stop_at = START[0] + 0.2

    def guard(sent: np.ndarray, goal: np.ndarray) -> np.ndarray:
        return np.where(np.arange(6) == 0, np.minimum(goal, stop_at), goal)

    outputs = _stream(servo, _moved(servo, (0.0, 0.3, 0.0)), 3.0, guard=guard)
    assert abs(outputs[-1].q[0] - stop_at) < 1e-3
    assert np.max(np.abs(outputs[-1].dq)) < 1e-6


def test_a_step_that_the_driver_held_back_starts_the_next_plan_from_the_joints_it_sent():
    servo = _servo()
    target = _moved(servo, (0.0, 0.3, 0.0))
    outputs = _stream(servo, target, 0.2)
    held = outputs[-1].q
    servo.aim(target, 0.21)
    out = servo.step(0.21)
    servo.record_sent(held, out, 0.21)  # the driver sends the joints of the tick before
    servo.aim(target, 0.22)
    after = servo.step(0.22)
    assert np.max(np.abs(out.dq)) > 0.5
    assert np.max(np.abs(after.q - held)) < 0.5 * ACCEL * TICK_S**2


def test_a_driver_that_changes_each_step_by_a_hair_brings_the_arm_to_the_target_as_fast_as_the_servo_plans():
    servo = _servo()
    target = _moved(servo, (0.10, 0.08, -0.05))

    def arrival(outputs: list[ServoOutput]) -> int:
        """The tick from which the tool stays within 1 mm of the target."""
        far = [bool(np.linalg.norm(servo.fk(o.q).translation - target.translation) >= 1e-3) for o in outputs]
        return len(far) - far[::-1].index(True)

    planned = _stream(_servo(), target, 1.0)
    moved = _stream(_servo(), target, 1.0, driver=lambda now, q: q + 1e-9)
    assert arrival(moved) <= arrival(planned) + 1


def test_the_steps_of_a_driver_that_slows_a_joint_within_the_acceleration_limit_and_lets_it_go_keep_the_limit():
    sent = [START.copy(), START.copy()]

    def driver(now: float, q: np.ndarray) -> np.ndarray:
        """From 0.1 s to 0.4 s, joint 2 slows at half the acceleration limit, or less where the servo slows it more."""
        q = q.copy()
        if 0.1 <= now <= 0.4:
            slowed = sent[-1][1] + (sent[-1][1] - sent[-2][1]) - 0.5 * ACCEL * TICK_S**2
            q[1] = slowed if sent[-1][1] < slowed < q[1] else q[1]
        sent.append(q)
        return q

    _stream(_servo(), _moved(_servo(), (0.0, 0.0, -0.3)), 1.0, driver=driver)
    q = np.array(sent[1:])
    assert np.max(np.abs(np.diff(q[:, 1]))) > 0.5 * SPEED * TICK_S
    assert np.max(np.abs(np.diff(q, n=2, axis=0))) <= ACCEL * TICK_S**2 * (1 + 1e-6)


def test_after_a_step_that_the_driver_changed_all_joints_turn_their_speed_by_one_fraction_toward_the_goal():
    servo = _servo()
    goal = START + np.array([0.0, 0.4, 0.1, 0.2, 0.0, 0.0])
    _sent_from(servo, START, np.zeros(6), np.zeros(6), goal)
    first = servo.step(TICK_S)
    servo.record_sent(START, first, TICK_S)  # the driver holds the arm
    out = servo.step(2 * TICK_S)
    np.testing.assert_allclose((out.q - START) / np.max(out.q - START), (goal - START) / 0.4, atol=1e-9)
    assert np.max(np.abs(out.ddq)) <= ACCEL * (1 + 1e-9)


def test_with_no_acceleration_limit_the_jerk_limit_caps_the_growth_of_the_acceleration_after_a_changed_step():
    servo = _servo(accel=np.inf)
    goal = START + np.array([0.0, 0.4, 0.1, 0.2, 0.0, 0.0])
    _sent_from(servo, START, np.zeros(6), np.zeros(6), goal)
    accel = np.zeros(6)
    for i in range(1, 11):
        out = servo.step(i * TICK_S)
        assert np.max(np.abs(out.ddq) - np.abs(accel)) <= JERK * TICK_S * (1 + 1e-9)
        servo.record_sent(out.q + np.array([0, 1e-5, 0, 0, 0, 0]), out, i * TICK_S)
        accel = out.ddq


def test_a_servo_started_at_a_speed_brakes_from_it_within_the_motion_limits():
    servo = _servo()
    speed = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    servo.start(START, 0.0, speed)
    outputs = []
    for i in range(1, 101):
        outputs.append(servo.step(i * TICK_S))
        servo.record_sent(outputs[-1].q, outputs[-1], i * TICK_S)
    q = np.array([START] + [o.q for o in outputs])
    speeds = np.vstack([speed, np.diff(q, axis=0) / TICK_S])
    assert np.max(np.abs(np.diff(speeds, axis=0))) <= ACCEL * TICK_S * (1 + 1e-6)
    assert np.max(np.abs(outputs[-1].dq)) < 1e-9
