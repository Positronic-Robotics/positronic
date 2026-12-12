import dataclasses

import mujoco as mj
import numpy as np
import pytest

from positronic import geom
from positronic.drivers.roboarm.servo import Limit, Motion, Reach, Servo, ServoModel, ServoOutput, ServoTuning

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
# ARM with every link along the vertical axis of the base at zero joints
UPRIGHT_ARM = (
    ARM
    .replace('fromto="0 0 0 0.25 0 0"', 'fromto="0 0 0 0 0 0.25"')
    .replace('pos="0.25 0 0"', 'pos="0 0 0.25"')
    .replace('fromto="0 0 0 0.1 0 0"', 'fromto="0 0 0 0 0 0.1"')
    .replace('pos="0.1 0 0" zaxis="1 0 0"', 'pos="0 0 0.1"')
)
REACH = Reach(center=np.array([0.0, 0.0, 0.1]), radius_m=0.5, axis_radius_m=0.05, wrist_offset=np.array([0, 0, 0.1]))
TICK_S = 0.01
START = np.array([0.0, 0.3, 0.5, 0.8, 0.0, 0.0])  # the tool points down
SPEED, ACCEL, JERK = np.pi, 12.0, 1000.0


def _servo(
    reach: Reach = REACH, joint_range: tuple[int, float, float] | None = None, arm: str = ARM, **tuning
) -> Servo:
    """A servo of ``arm``, with ``joint_range`` as (joint index, lower, upper) in place of the range of one joint."""
    model = mj.MjModel.from_xml_string(arm)
    if joint_range is not None:
        model.jnt_range[joint_range[0]] = joint_range[1:]
    motion = Motion(np.full(6, SPEED), np.full(6, ACCEL), np.full(6, JERK))
    return Servo(ServoModel(model, 'tool', motion, reach), ServoTuning(**tuning))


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


def _sent_from(servo: Servo, sent: np.ndarray, speed: np.ndarray, accel: np.ndarray, goal: np.ndarray) -> None:
    """Start ``servo`` with the IK state at ``goal`` and the sent state at ``sent``, ``speed`` and ``accel``."""
    servo.start(goal, 0.0)
    servo.record_sent(sent, ServoOutput(sent, speed, accel, goal, Limit.HELD), 0.0)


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


def test_a_target_on_the_base_axis_from_a_pose_on_it_moves_the_tool_out_to_the_axis_radius():
    servo = _servo(arm=UPRIGHT_ARM)
    pose = servo.fk(np.zeros(6))
    assert not np.any(pose.translation[:2])
    target = geom.Transform3D(pose.translation - np.array([0.0, 0.0, 0.2]), pose.rotation)
    outputs = _stream(servo, target, 2.0, start=np.zeros(6))
    assert outputs[-1].limits & Limit.OUT_OF_REACH
    assert np.linalg.norm(servo.fk(outputs[-1].q).translation[:2]) > REACH.axis_radius_m - 1e-3


def _axis_streams(start: geom.Transform3D) -> list[list[np.ndarray]]:
    """Target points held on the axis and near it, and moved from ``start`` across the axis, or over the base, to
    either side of it, one point a tick."""
    x, z = start.translation[0], start.translation[2]
    streams = [[np.array([0.0, 0.0, z])] * 300, [np.array([0.01, 0.02, z])] * 300]
    for side, rise in ((0.0, 0.0), (0.01, 0.0), (-0.03, 0.0), (0.0, 0.2), (0.02, 0.2)):
        end = np.array([-x, side, z + rise])
        streams.append(list(np.linspace([x, 0.0, z], end, 150)) + [end] * 250)
    return streams


@pytest.mark.parametrize('guarded', [False, True], ids=['unguarded', 'shoulder_held'])
def test_after_each_step_the_site_keeps_the_axis_radius_for_targets_on_and_near_the_axis_and_goes_round_it(guarded):
    def shoulder_held(sent: np.ndarray, goal: np.ndarray) -> np.ndarray:
        return np.where(np.arange(6) == 1, sent, goal)

    radius = REACH.axis_radius_m
    start = _servo().fk(START)
    for points in _axis_streams(start):
        servo = _servo()
        servo.start(START, 0.0)
        sites = []
        for i, point in enumerate(points, start=1):
            servo.aim(geom.Transform3D(point, start.rotation), i * TICK_S)
            out = servo.step(i * TICK_S, shoulder_held if guarded else None)
            servo.record_sent(out.q, out, i * TICK_S)
            sites.append(servo.fk(out.q).translation)
            assert np.linalg.norm(sites[-1][:2]) >= radius - 1e-9
            assert np.linalg.norm(servo.fk(out.goal).translation[:2]) >= radius - 1e-9
        if points[-1][0] < 0 and not guarded:
            assert sites[-1][0] < -0.2  # round the axis to the far side


def test_a_target_on_or_across_the_axis_leads_the_ik_state_by_the_cap_at_most_and_comes_no_nearer_to_the_axis():
    tuning, radius = ServoTuning(), REACH.axis_radius_m
    start = _servo().fk(START)
    for points in _axis_streams(start):
        servo = _servo()
        servo.start(START, 0.0)
        ik_pose = start
        for i, point in enumerate(points, start=1):
            servo.aim(geom.Transform3D(point, start.rotation), i * TICK_S)
            out = servo.step(i * TICK_S)
            servo.record_sent(out.q, out, i * TICK_S)
            assert out.target is not None
            assert np.linalg.norm(out.target.translation - ik_pose.translation) <= tuning.lead_m + 1e-9
            assert (ik_pose.rotation.inv * out.target.rotation).angle <= tuning.lead_rad + 1e-9
            least = min(radius, float(np.linalg.norm(ik_pose.translation[:2])))
            assert np.linalg.norm(out.target.translation[:2]) >= least - 1e-9
            ik_pose = servo.fk(out.goal)


def test_past_a_reach_wider_than_the_arm_the_arm_keeps_the_grip_and_gives_up_the_point():
    servo = _servo(reach=dataclasses.replace(REACH, radius_m=0.65))  # the arm stretches to 0.55 m
    target = geom.Transform3D(np.array([1.2, 0.0, 0.2]), servo.fk(START).rotation)
    outputs = _stream(servo, target, 3.0)
    end = servo.fk(outputs[-1].q)
    assert (end.rotation.inv * target.rotation).angle < np.radians(5.0)


def test_the_target_of_an_ik_step_leads_the_ik_state_by_the_cap_at_most():
    servo = _servo(lead_m=0.05)
    target = _moved(servo, (0.0, 0.3, 0.0))
    servo.start(START, 0.0)
    servo.aim(target, TICK_S)
    out = servo.step(TICK_S)
    assert out.limits & Limit.LEAD_CAPPED
    lead = np.linalg.norm(servo.fk(out.goal).translation - servo.fk(START).translation)
    assert 0.03 < lead <= 0.05 + 1e-6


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


def test_a_state_that_ruckig_finds_no_plan_from_steps_on_without_a_jump():
    # A state that a sim run logged, on which Ruckig raised an error in its step 1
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
    servo = _servo()
    _sent_from(servo, sent, speed, accel, goal)
    out = servo.step(TICK_S)
    assert np.max(np.abs(out.q - sent)) < 1e-3
