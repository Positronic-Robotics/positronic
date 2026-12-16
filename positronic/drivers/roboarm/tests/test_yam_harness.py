"""Random commands and chain faults through the YAM driver, judged by the independent Menagerie YAM model.

``YAM_HARNESS_CASES`` sets the count of random cases (default 8); the CI job of the YAM driver runs more.
"""

import dataclasses
import os

import mujoco
import numpy as np
import pytest

from positronic import geom
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm.servo import ServoTuning
from positronic.drivers.roboarm.tests import reach_return
from positronic.drivers.roboarm.tests import yam_harness as harness
from positronic.drivers.roboarm.tests.menagerie_judge import HalfSpace, MenagerieYam, Source, _nearest_on_simplex
from positronic.drivers.roboarm.yam import driver as yam
from positronic.drivers.roboarm.yam.guard import YamGuard
from positronic.drivers.roboarm.yam.kinematics import YamKinematics
from positronic.drivers.roboarm.yam.settle import PARK_SETTLE
from positronic.drivers.roboarm.yam.stream import DEFAULT_STREAM, StreamTuning

CASES = int(os.environ.get('YAM_HARNESS_CASES', '8'))
# The grip point of the bundled YAM model (``GRIPPER_SITE``) in the ``link_6`` frame of the Menagerie model
GRIPPER_SITE_IN_LINK_6 = np.array([0.0, -0.0408, 0.1380])
SAME_POINT_M = 0.0005
SAME_JOINT_RAD = 0.01


@pytest.fixture(scope='module')
def judge_model():
    return MenagerieYam(harness.RIGHT_MOUNT)


def test_the_judge_puts_the_grip_point_where_the_driver_puts_it(judge_model):
    kin = YamKinematics()
    link_6 = judge_model.model.body('link_6').id
    rng = np.random.default_rng(0)
    for q in rng.uniform(harness.JOINT_RANGES[:, 0], harness.JOINT_RANGES[:, 1], (200, 6)):
        judge_model.pose(q, 1.0)
        rotation = judge_model.data.xmat[link_6].reshape(3, 3)
        in_model = judge_model.data.xpos[link_6] + rotation @ GRIPPER_SITE_IN_LINK_6
        in_world = (harness.RIGHT_MOUNT * geom.Transform3D(np.array([0.0, 0.0, 0.0095]))).translation + in_model
        np.testing.assert_allclose(in_world, (harness.RIGHT_MOUNT * kin.fk(q)).translation, atol=SAME_POINT_M)


def test_a_side_distance_is_the_least_distance_over_every_mesh_vertex(judge_model):
    model, data = judge_model.model, judge_model.data
    sides = (HalfSpace('tilted', (0.3, -1.0, 0.2), 0.05), *harness.RIGHT_ARM_SIDES)
    rng = np.random.default_rng(1)
    for q in rng.uniform(harness.JOINT_RANGES[:, 0], harness.JOINT_RANGES[:, 1], (20, 6)):
        found = judge_model.side_distances(q, 0.5, sides)
        world = harness.RIGHT_MOUNT * geom.Transform3D(np.array([0.0, 0.0, 0.0095]))
        for row, part in enumerate(judge_model.parts):
            vertices = []
            for g in part.geoms:
                mesh = model.geom_dataid[g]
                local = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
                vertices.append(local @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
            points = np.vstack(vertices) @ world.rotation.as_rotation_matrix.T + world.translation
            for column, side in enumerate(sides):
                signed = (points @ np.asarray(side.normal) + side.offset) / np.linalg.norm(side.normal)
                assert found[row, column] == pytest.approx(signed.min(), abs=1e-9)


def test_the_judge_measures_each_moving_body_and_no_camera_that_the_rigs_lack(judge_model):
    bodies = {part.body for part in judge_model.parts}
    assert bodies == {f'link_{k}' for k in range(1, 7)} | {'left_finger', 'right_finger'}
    assert all(judge_model.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH for p in judge_model.parts for g in p.geoms)


def test_a_flat_simplex_off_the_origin_gives_the_point_of_its_plane_nearest_to_the_origin():
    """Rounding can make the 4-point simplex of GJK flat; the origin is then not inside it."""
    square = [np.array([x, y, 1.0]) for x, y in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))]
    nearest, held_by = _nearest_on_simplex(square)
    np.testing.assert_allclose(nearest, [0.0, 0.0, 1.0])
    assert len(held_by) == 1


def test_a_simplex_around_the_origin_gives_the_origin():
    corners = [np.array(p) for p in ((1.0, 0.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, -1.0), (0.0, 0.0, 1.0))]
    nearest, held_by = _nearest_on_simplex(corners)
    np.testing.assert_array_equal(nearest, np.zeros(3))
    assert len(held_by) == 4


def test_with_no_guard_a_target_across_the_mid_plane_takes_the_arm_past_it(judge_model):
    across = command.JointPosition(np.array([1.2, 1.2, 1.0, 0.0, 0.0, 0.0]))  # joint 1 turns toward the other arm
    case = harness.Case(0, (harness.Step(0.0, harness.Kind.JOINTS, across),), harness.Faults(), duration_s=3.0)
    verdict = harness.judge_trace(harness.run_case(case, base_pose=harness.RIGHT_MOUNT), judge_model)
    nearest = verdict.nearest[harness.MID_PLANE.name]
    assert nearest.distance < -0.1
    assert nearest.source is Source.ARM or any(c.source is Source.ARM for c in verdict.contacts)


def test_a_case_frees_its_driver_when_it_returns(added_yam_drivers):
    target = command.JointPosition(np.array([-0.3, 1.2, 1.0, 0.0, 0.0, 0.0]))
    case = harness.Case(0, (harness.Step(0.0, harness.Kind.JOINTS, target),), harness.Faults(), duration_s=1.0)
    harness.run_case(case, base_pose=harness.RIGHT_MOUNT)
    assert added_yam_drivers() == 0


@pytest.mark.parametrize('seed', range(CASES))
def test_a_random_case_sends_only_finite_joints_inside_the_joint_ranges(seed, judge_model):
    """A park presses joints 2 and 3 onto their stops, past the range by up to its largest correction."""
    trace = harness.run_case(harness.random_case(seed), base_pose=harness.RIGHT_MOUNT)
    assert len(trace.times) > 0
    assert np.all(np.isfinite(trace.sent))
    past = PARK_SETTLE.max_correction_rad + SAME_JOINT_RAD
    lower, upper = harness.JOINT_RANGES[:, 0] - past, harness.JOINT_RANGES[:, 1] + past
    assert np.all(trace.sent[:, :6] >= lower) and np.all(trace.sent[:, :6] <= upper)
    verdict = harness.judge_trace(trace, judge_model)
    assert set(verdict.nearest) == {side.name for side in harness.RIGHT_ARM_SIDES}


# The speed limit of each joint, and the highest joint speed and acceleration limit of the arm
JOINT_SPEED_RAD_S = yam.DEFAULT_MOTION.speed
JOINT_SPEED_CAP_RAD_S = float(np.max(JOINT_SPEED_RAD_S))
JOINT_ACCEL_CAP_RAD_S2 = float(np.max(yam.DEFAULT_MOTION.accel))
# A joint takes at least 0.25 s from rest to the speed cap
JOINT_ACCEL_BOUND_RAD_S2 = JOINT_SPEED_CAP_RAD_S / 0.25
REFUSED_FROM_S = 2.0


@pytest.fixture(scope='module', params=[False, True], ids=['no_box', 'box'])
def reach_return_motion(request) -> harness.JointMotion:
    """The commanded motion after the first target out of reach, with no box and with the box of the YAM guard."""
    box = None
    if request.param:
        pytest.importorskip('shared_kinematics')
        box = harness.guard_box()
    trace = harness.run_case(harness.reach_return_case(hold_s=REFUSED_FROM_S), base_pose=harness.RIGHT_MOUNT, box=box)
    return harness.commanded_motion(trace, REFUSED_FROM_S)


def test_the_return_into_reach_after_refused_targets_keeps_the_joint_speed_cap(reach_return_motion):
    assert np.max(reach_return_motion.speed_rad_s) > 0.5 * JOINT_SPEED_CAP_RAD_S  # the arm moves to the return target
    assert np.max(reach_return_motion.speed_rad_s) <= JOINT_SPEED_CAP_RAD_S * (1 + 1e-6)


# A tick later than this counts as a hold: the chain kept the joints, so a ramp starts again from rest
CATCH_UP_S = yam._Arm._MAX_CATCH_UP_S
# Ticks of every length: a tick in three comes up to 0.25 s late, and the one after it comes early
RANDOM_TICKS = {'late_tick_rate': 0.3, 'late_tick_s': 0.0, 'late_tick_max_s': 0.25}
# Joint targets, past the joint ranges at times, and blocking moves: no target that the driver refuses or cuts
CLEAN_WEIGHTS = (3, 2, 0, 0, 0, 0, 0, 1)


@dataclasses.dataclass(frozen=True)
class _StreamStep:
    """A streamed step: when the joints before it went out, when it went out, both joints, the target it stepped
    toward, whether the stream ramped, and whether the guard changed the step."""

    from_s: float
    at_s: float
    sent: np.ndarray
    taken: np.ndarray
    target: np.ndarray
    ramped: bool
    guard_changed: bool


def _record_stream_steps(monkeypatch) -> list[_StreamStep]:
    steps, changed = [], []
    step_toward, guard_step = yam._Arm.command_step_toward, YamGuard.step

    def recorded(arm, target, grip, receipt=None, top=None):
        sent, from_s, ramped = arm._setpoint.q.copy(), arm._sent_at, arm._ramping
        changed.clear()
        step_toward(arm, target, grip, receipt, top)
        taken = arm._setpoint.q.copy()
        steps.append(_StreamStep(from_s, arm._sent_at, sent, taken, np.array(target), ramped, any(changed)))

    def watched(guard, sent, read, target, dt):
        out = guard_step(guard, sent, read, target, dt)
        changed.append(not np.allclose(out, target, rtol=0.0, atol=1e-9))
        return out

    monkeypatch.setattr(yam._Arm, 'command_step_toward', recorded)
    monkeypatch.setattr(YamGuard, 'step', watched)
    return steps


def _ramp_speed_changes(steps: list[_StreamStep]) -> list[float]:
    """For each ramped step, and each step after a ramp ends, that the guard left whole: how far its speed change goes
    past the acceleration cap. The speed of a step is its travel over its tick, counted up to ``CATCH_UP_S``; a longer
    tick holds the joints. The first step of a ramp may brake harder, down to the speed that stops on its target. The
    step after a ramp ends counts one control tick at least, as the chain takes a setpoint once a control tick."""
    excess, before, before_at, before_ramped = [], np.zeros(6), None, False
    for step in steps:
        tick = step.at_s - step.from_s
        if tick <= 0:
            if before_at != step.from_s:
                before, before_ramped = np.zeros(6), False
            before_at = step.at_s
            continue
        counted = min(tick, CATCH_UP_S)
        speed = (step.taken - step.sent) / counted
        rest = tick > CATCH_UP_S or before_at != step.from_s
        start = np.zeros(6) if rest else before
        if step.ramped and not step.guard_changed:
            limit = JOINT_ACCEL_CAP_RAD_S2 * counted
            if before_ramped and not rest:
                excess.append(float(np.max(np.abs(speed - start))) - limit)
            else:
                excess.append(float(np.max(np.abs(speed)) - np.max(np.abs(start))) - limit)
        elif before_ramped and not rest and not step.guard_changed:
            limit = JOINT_ACCEL_CAP_RAD_S2 * max(counted, 1 / yam._CONTROL_HZ)
            excess.append(float(np.max(np.abs(speed - start))) - limit)
        before, before_at, before_ramped = speed, step.at_s, step.ramped
    return excess


def _random_ticks(case: harness.Case) -> harness.Case:
    return dataclasses.replace(case, faults=dataclasses.replace(case.faults, **RANDOM_TICKS))


@pytest.mark.parametrize('seed', range(CASES))
def test_a_ramp_keeps_the_acceleration_cap_on_every_tick_of_a_random_case(seed, monkeypatch):
    """Random targets, refusals, guard cuts and joint limits, at ticks of every length, with the box of the guard."""
    pytest.importorskip('shared_kinematics')
    steps = _record_stream_steps(monkeypatch)
    harness.run_case(_random_ticks(harness.random_case(seed)), base_pose=harness.RIGHT_MOUNT, box=harness.guard_box())
    assert max(_ramp_speed_changes(steps), default=0.0) <= 1e-6


@pytest.mark.parametrize('boxed', [False, True], ids=['no_box', 'box'])
def test_the_return_into_reach_after_refused_targets_ramps_the_joint_speed(boxed, monkeypatch):
    """In the box the return comes back along a side, where the guard bends ramped steps. As in the random cases, the
    cap holds on each step that the guard leaves whole."""
    box = None
    if boxed:
        pytest.importorskip('shared_kinematics')
        box = harness.guard_box()
    steps = _record_stream_steps(monkeypatch)
    harness.run_case(harness.reach_return_case(hold_s=REFUSED_FROM_S), base_pose=harness.RIGHT_MOUNT, box=box)
    changes = _ramp_speed_changes(steps)
    assert changes, 'the return took no ramped step'
    assert max(changes) <= 1e-6


def _unramped_step(step: _StreamStep) -> np.ndarray:
    """The joints that a stream with no ramp sends: toward the target, each joint at its speed limit at most, counting
    one tick at most."""
    toward = step.target - step.sent
    turns, most = np.abs(toward), JOINT_SPEED_RAD_S * min(step.at_s - step.from_s, 1 / yam._CONTROL_HZ)
    share = min(1.0, float(np.min(most[turns > 0] / turns[turns > 0]))) if np.any(turns > 0) else 1.0
    return step.target if share >= 1.0 else step.sent + toward * share


@pytest.mark.parametrize('seed', range(CASES))
def test_a_random_stream_with_no_refused_or_cut_target_steps_as_a_stream_with_no_ramp(seed, monkeypatch):
    steps = _record_stream_steps(monkeypatch)
    harness.run_case(_random_ticks(harness.random_case(seed, weights=CLEAN_WEIGHTS)), base_pose=harness.RIGHT_MOUNT)
    assert steps
    for step in steps:
        np.testing.assert_array_equal(step.taken, _unramped_step(step))


# The return into reach of joint targets, of a pose target, and of a turn
TIMING = reach_return.Timing()
# Joint 1 of the right arm past its upper limit turns the arm toward the other arm
TOWARD_THE_OTHER_ARM_RAD = harness.JOINT_RANGES[0, 1] + harness.PAST_RANGE_RAD
# How near the grip point ends to a pose target back in reach
REACHED_M = 0.005
CLIPPED_TARGET_STARTS_NO_RAMP = (
    'The YAM stream clips a joint target past the joint range before the cut check, so the target starts no ramp. '
    'The fix is the shared joint tracker of all arms'
)
LONG_TURN = 'The YAM IK turns the grip the long way round to reach a target'
STALL_AT_A_SIDE = 'The guard does not let an arm that touches a box side return along a path that dips into that side'


@pytest.fixture(scope='module', params=[False, True], ids=['no_box', 'box'])
def box(request):
    """No box, or the box of the YAM guard."""
    if not request.param:
        return None
    pytest.importorskip('shared_kinematics')
    return harness.guard_box()


def _sent(case: harness.Case, box, stream: StreamTuning = DEFAULT_STREAM) -> reach_return.Ticks:
    """The joints that the driver sent, from the first far target to the case end."""
    trace = harness.run_case(case, base_pose=harness.RIGHT_MOUNT, box=box, stream=stream)
    t = trace.times - trace.start_s
    inside = (t >= TIMING.hold_s) & (t <= trace.case.duration_s)
    return reach_return.Ticks(t[inside], trace.sent[inside, :6])


@pytest.fixture(scope='module')
def joint_return(box) -> reach_return.Ticks:
    return _sent(harness.joint_return_case(TIMING), box)


@pytest.fixture(scope='module')
def pose_return(box) -> reach_return.Ticks:
    return _sent(harness.reach_return_case(TIMING.hold_s, TIMING.far_s, TIMING.back_s, TIMING.rate_hz), box)


@pytest.fixture(scope='module')
def turn_return(box) -> reach_return.Ticks:
    return _sent(harness.turn_return_case(TIMING), box)


SERVO_STREAM = StreamTuning(servo=ServoTuning())


@pytest.fixture(scope='module')
def servo_pose_return(box) -> reach_return.Ticks:
    case = harness.reach_return_case(TIMING.hold_s, TIMING.far_s, TIMING.back_s, TIMING.rate_hz)
    return _sent(case, box, SERVO_STREAM)


@pytest.fixture(scope='module')
def servo_turn_return(box) -> reach_return.Ticks:
    return _sent(harness.turn_return_case(TIMING), box, SERVO_STREAM)


def test_a_joint_target_return_ends_at_the_joints_back_in_reach(joint_return):
    _, back = harness.return_joints()
    np.testing.assert_allclose(joint_return.sent[-1], back, atol=SAME_JOINT_RAD)


def test_a_joint_target_return_moves_no_joint_past_the_speed_cap_in_a_tick(joint_return):
    assert np.all(np.abs(joint_return.speeds()) <= JOINT_SPEED_RAD_S * (1 + reach_return.CAP_ROUNDING))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=CLIPPED_TARGET_STARTS_NO_RAMP)
def test_a_joint_target_return_ramps_the_joint_speed(joint_return):
    accelerations = joint_return.accelerations()
    assert np.max(np.abs(accelerations)) <= JOINT_ACCEL_BOUND_RAD_S2 * (1 + reach_return.CAP_ROUNDING)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=STALL_AT_A_SIDE)
def test_a_joint_target_return_from_the_side_toward_the_other_arm_ends_at_the_joints_back_in_reach():
    pytest.importorskip('shared_kinematics')
    ticks = _sent(harness.joint_return_case(TIMING, TOWARD_THE_OTHER_ARM_RAD), harness.guard_box())
    _, back = harness.return_joints()
    np.testing.assert_allclose(ticks.sent[-1], back, atol=SAME_JOINT_RAD)


def _grip_turn_rad(ticks: reach_return.Ticks) -> float:
    kin = YamKinematics()
    return reach_return.largest_turn_rad([kin.fk(joints).rotation for joints in ticks.sent])


def test_the_return_into_reach_ends_at_the_pose_back_in_reach(pose_return):
    back = YamKinematics().fk(pose_return.sent[-1]).translation
    np.testing.assert_allclose(back, harness.RETURN_XYZ, atol=REACHED_M)


REACH_TOWARD = (
    'The YAM stream follows a pose target out of reach to the nearest pose, and gives up the grip turn for the reach: '
    'at full stretch toward FAR_XYZ the grip turns about 79 degrees'
)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=REACH_TOWARD)
def test_the_return_into_reach_turns_the_grip_less_than_30_degrees(pose_return):
    assert _grip_turn_rad(pose_return) < reach_return.MAX_GRIP_TURN_RAD


def test_a_turn_back_into_reach_moves_no_joint_past_the_speed_cap_in_a_tick(turn_return):
    assert np.all(np.abs(turn_return.speeds()) <= JOINT_SPEED_RAD_S * (1 + reach_return.CAP_ROUNDING))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=LONG_TURN)
def test_a_turn_back_into_reach_turns_the_grip_less_than_30_degrees(turn_return):
    """The return turn is 129 degrees from the held one the short way, through turns that no posture reaches. An arm
    that keeps its posture stays near the end of the range of joint 6, and only the long way round reaches the
    target."""
    assert _grip_turn_rad(turn_return) < reach_return.MAX_GRIP_TURN_RAD


def test_the_return_into_reach_on_the_servo_ends_at_the_pose_back_in_reach(servo_pose_return):
    back = YamKinematics().fk(servo_pose_return.sent[-1]).translation
    np.testing.assert_allclose(back, harness.RETURN_XYZ, atol=REACHED_M)


def test_the_return_into_reach_on_the_servo_turns_the_grip_less_than_30_degrees(servo_pose_return):
    assert _grip_turn_rad(servo_pose_return) < reach_return.MAX_GRIP_TURN_RAD


def test_a_turn_back_into_reach_on_the_servo_moves_no_joint_past_the_speed_cap_in_a_tick(servo_turn_return):
    assert np.all(np.abs(servo_turn_return.speeds()) <= JOINT_SPEED_RAD_S * (1 + reach_return.CAP_ROUNDING))


def test_a_turn_back_into_reach_on_the_servo_turns_the_grip_less_than_30_degrees(servo_turn_return):
    assert _grip_turn_rad(servo_turn_return) < reach_return.MAX_GRIP_TURN_RAD
