"""The workspace guard of the Trossen driver: what reaches the arm with a guard and with none. The guard needs
``shared_kinematics`` 0.1.2 or later, which carries the WidowX AI tables."""

import pickle

import numpy as np
import pytest

import pimm
from pimm.tests.testing import MockClock, wire_call
from positronic import geom
from positronic.drivers.roboarm import BoxSide, GuardReport, command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.guard import Attachment, Guard, Side, WorkspaceBox, bounds_hash, shared_box
from positronic.drivers.roboarm.tests.fakes import StopFlag
from positronic.drivers.roboarm.tests.test_trossen import ARM, HOME, FakeArm, _drain, _held, _homed, _settle
from positronic.drivers.roboarm.trossen import driver as trossen_driver
from positronic.drivers.roboarm.trossen.guard import TrossenGuard
from positronic.drivers.roboarm.trossen.kinematics import TrossenKinematics
from positronic.drivers.utils import MoveStatus
from positronic.tests.testing_coutils import ManualCommandReceiver, RecordingEmitter

pytest.importorskip('shared_kinematics')

DESK = WorkspaceBox({BoxSide.DESK: Side('surface', (0.0, 0.0, 1.0), 0.0)})  # the desk top at the arm base
# Joint 1 leans the arm forward from home: with no guard the gripper goes 7 cm below the desk top
BELOW = np.array([0.0, 2.2, 1.178, 0.0, 0.0, 0.0])
# Joint 1 lifts the arm back from home: the gripper stays 20 cm above the desk top
ABOVE = np.array([0.0, 1.3, 1.178, 0.0, 0.0, 0.0])
# Joint 2 folds the forearm onto the upper arm, and joint 4 turns the gripper into the forearm
FOLDED = np.array([0.0, 1.571, 2.356, 0.0, 1.57, 0.0])
# Joint 1 at rest and the wrist turned: the guard cuts the straight travel to rest before the gripper meets the arm
CUT_PARK = np.array([0.0, 0.0, 0.5, -0.75, 0.0, 2.5])


def _driven(
    arm: FakeArm,
    guard: Guard | None,
    clock: MockClock | None = None,
    stop: StopFlag | None = None,
    states: RecordingEmitter | None = None,
):
    driver = trossen_driver.Robot('192.168.1.4', HOME.tolist(), guard=guard, connect=lambda ip: arm)
    states, clock = states or RecordingEmitter(), clock or MockClock()
    driver.state._bind(states, clock=clock)
    return driver, driver.run(stop or StopFlag(), clock)


def _gripper_height(joints: np.ndarray) -> float:
    return float(TrossenKinematics().fk(joints).translation[2])


def _streamed(
    guard: Guard | None, target: np.ndarray, states: RecordingEmitter | None = None
) -> tuple[FakeArm, np.ndarray]:
    """The setpoints that a streamed joint target puts on the link, after the travel home."""
    arm = FakeArm()
    driver, loop = _driven(arm, guard, states=states)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    arm.goals.clear()
    commands.push(command.JointPosition(target))
    _settle(loop, 600)
    return arm, np.array([goal[:ARM] for goal in arm.goals])


def test_with_no_guard_a_streamed_target_below_the_desk_reaches_the_arm():
    arm, _ = _streamed(None, BELOW)
    np.testing.assert_allclose(_held(arm), BELOW, atol=1e-6)
    assert _gripper_height(_held(arm)) < -0.05


def test_with_a_desk_no_setpoint_of_a_streamed_target_below_it_takes_the_gripper_under_the_desk_top():
    arm, setpoints = _streamed(Guard(DESK), BELOW)
    assert min(_gripper_height(q) for q in setpoints) > 0.0
    assert _gripper_height(_held(arm)) < _gripper_height(HOME)  # the arm moved toward the desk


def test_with_a_desk_a_streamed_target_above_it_reaches_the_arm():
    arm, _ = _streamed(Guard(DESK), ABOVE)
    np.testing.assert_allclose(_held(arm), ABOVE, atol=1e-6)


def test_the_self_collision_clip_stops_a_turn_of_the_gripper_into_the_forearm():
    off, _ = _streamed(Guard(box=None, clip_self_collision=False), FOLDED)
    on, _ = _streamed(Guard(box=None), FOLDED)
    np.testing.assert_allclose(_held(off), FOLDED, atol=1e-6)
    assert np.max(np.abs(_held(on) - FOLDED)) > 0.1


def _reported(guard: Guard | None, target: np.ndarray) -> GuardReport | None:
    """The report of the guard in the last state, after a streamed joint target."""
    states = RecordingEmitter()
    _streamed(guard, target, states)
    return states.emitted[-1][1].guard


def test_the_state_reports_a_streamed_target_that_the_guard_cut_at_the_desk():
    report = _reported(Guard(DESK), BELOW)
    assert report is not None
    assert report.bindings == {**dict.fromkeys(BoxSide, 0), BoxSide.DESK: 1}
    assert report.self_bindings == 0
    assert report.deepest == dict.fromkeys(BoxSide, 0.0)  # the arm follows its setpoints, which stay above the desk
    assert report.committed_target is not None
    assert _gripper_height(report.committed_target) > 0.0


def test_the_state_reports_a_streamed_target_that_the_guard_passed_whole():
    report = _reported(Guard(DESK), ABOVE)
    assert report is not None
    assert report.bindings == dict.fromkeys(BoxSide, 0)
    assert report.committed_target is not None
    np.testing.assert_allclose(report.committed_target, ABOVE)


def test_the_state_reports_a_turn_that_the_self_collision_clip_cut():
    report = _reported(Guard(DESK), FOLDED)
    assert report is not None
    assert report.self_bindings == 1


def test_an_arm_with_no_box_reports_no_guard():
    assert _reported(Guard(box=None), FOLDED) is None
    assert _reported(None, BELOW) is None


def test_the_state_reports_the_deepest_pass_of_the_arm_past_a_side():
    """The arm opens 7 cm below the desk top, and the report keeps that pass after the arm comes back above it."""
    arm, states = FakeArm(np.append(BELOW, 0.0)), RecordingEmitter()
    _, loop = _driven(arm, Guard(DESK), states=states)
    _homed(loop)
    report = states.emitted[-1][1].guard
    assert report is not None
    assert report.deepest[BoxSide.DESK] > 0.05
    assert _gripper_height(_held(arm)) > 0.0


def test_the_base_pose_places_the_arm_base_in_the_rig_frame_of_the_box():
    """The base pose puts the arm base 0.1 m below the desk top of the rig frame, so home is under it."""
    lowered = WorkspaceBox(DESK.sides, base_pose=geom.Transform3D(translation=np.array([0.0, 0.0, -0.1])))
    with pytest.raises(ValueError, match='rest'):
        trossen_driver.Robot('192.168.1.4', HOME.tolist(), guard=Guard(lowered), connect=lambda ip: FakeArm())


def test_a_box_that_the_arm_at_rest_breaks_is_refused():
    """The arm is idle at the end of a run, and the controller holds it only at rest."""
    raised = WorkspaceBox({BoxSide.DESK: Side('surface', (0.0, 0.0, 1.0), -0.05)})
    with pytest.raises(ValueError, match='rest'):
        trossen_driver.Robot('192.168.1.4', HOME.tolist(), guard=Guard(raised), connect=lambda ip: FakeArm())


def _moved(world, guard: Guard | None, target: np.ndarray) -> tuple[MoveStatus, np.ndarray]:
    arm = FakeArm()
    driver, loop = _driven(arm, guard)
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](driver)
    wire_call(world, caller, driver.sync_move)
    _homed(loop)
    answer = caller(command.JointPosition(target))
    for _ in range(1500):
        if answer.done():
            break
        next(loop)
    return answer.result(), _held(arm)


def test_a_blocking_move_that_the_guard_cuts_answers_bounded_where_it_stops(world):
    status, held = _moved(world, Guard(DESK), BELOW)
    assert status is MoveStatus.BOUNDED
    assert _gripper_height(held) > 0.0


def test_a_blocking_move_that_the_guard_does_not_cut_answers_arrived(world):
    status, held = _moved(world, Guard(DESK), ABOVE)
    assert status is MoveStatus.ARRIVED
    np.testing.assert_allclose(held, ABOVE, atol=1e-6)


def test_the_state_reports_a_blocking_move_that_the_guard_cut_at_the_desk(world):
    arm, states = FakeArm(), RecordingEmitter()
    driver, loop = _driven(arm, Guard(DESK), states=states)
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](driver)
    wire_call(world, caller, driver.sync_move)
    _homed(loop)
    answer = caller(command.JointPosition(BELOW))
    for _ in range(1500):
        if answer.done():
            break
        next(loop)
    assert answer.result() is MoveStatus.BOUNDED
    assert states.emitted[-1][1].guard.bindings[BoxSide.DESK] == 1


def test_with_no_guard_a_blocking_move_below_the_desk_answers_arrived(world):
    status, held = _moved(world, None, BELOW)
    assert status is MoveStatus.ARRIVED
    np.testing.assert_allclose(held, BELOW, atol=1e-6)


def test_with_a_desk_a_run_still_ends_with_the_arm_idle_at_rest():
    arm = FakeArm()
    stop = StopFlag()
    _, loop = _driven(arm, Guard(DESK), stop=stop)
    _homed(loop)
    stop.stopped = True
    _drain(loop)
    rested = np.asarray(arm.get_robot_output().joint.arm.positions)
    np.testing.assert_allclose(rested, np.zeros(ARM), atol=0.1)
    assert arm.mode is trossen_driver.trossen_arm.Mode.idle


def test_a_run_whose_travel_to_rest_the_guard_cuts_goes_by_home_and_ends_idle_at_rest(world):
    arm = FakeArm()
    stop = StopFlag()
    driver, loop = _driven(arm, Guard(DESK), stop=stop)
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](driver)
    wire_call(world, caller, driver.sync_move)
    _homed(loop)
    answer = caller(command.JointPosition(CUT_PARK))
    for _ in range(1500):
        if answer.done():
            break
        next(loop)
    assert answer.result() is MoveStatus.ARRIVED
    arm.goals.clear()

    stop.stopped = True
    _drain(loop)

    rested = np.asarray(arm.get_robot_output().joint.arm.positions)
    np.testing.assert_allclose(rested, np.zeros(ARM), atol=0.1)
    assert arm.mode is trossen_driver.trossen_arm.Mode.idle
    np.testing.assert_allclose(arm.goals[0][:ARM], HOME, atol=1e-6)


def test_a_run_that_opens_where_the_guard_cuts_the_travel_to_rest_goes_on_to_rest_past_the_guard():
    arm = FakeArm(np.append(CUT_PARK, 0.0))
    stop = StopFlag()
    driver = trossen_driver.Robot('192.168.1.4', CUT_PARK.tolist(), guard=Guard(DESK), connect=lambda ip: arm)
    loop = driver.run(stop, MockClock())
    _homed(loop)
    np.testing.assert_allclose(_held(arm), CUT_PARK, atol=1e-6)

    stop.stopped = True
    _drain(loop)

    rested = np.asarray(arm.get_robot_output().joint.arm.positions)
    np.testing.assert_allclose(rested, np.zeros(ARM), atol=0.1)
    assert arm.mode is trossen_driver.trossen_arm.Mode.idle


def test_a_driver_with_a_guard_pickles_for_a_background_run():
    driver = trossen_driver.Robot('192.168.1.4', HOME.tolist(), guard=Guard(DESK))
    assert isinstance(pickle.loads(pickle.dumps(driver)), trossen_driver.Robot)


def test_the_guard_checks_an_attachment_against_the_box():
    # A peg fixed to the arm base reaches 5 cm below the desk top, while the arm itself stays above it
    peg = Attachment('peg', 'rigid', 'base_link', a=(0.15, 0.0, 0.02), b=(0.15, 0.0, -0.05), radius=0.01)

    assert TrossenGuard(Guard(DESK)).sides_past(ABOVE) == []
    assert TrossenGuard(Guard(DESK, attachments=(peg,))).sides_past(ABOVE) == [BoxSide.DESK.value]


def _arm_meta(guard: Guard | None) -> dict:
    """The arm meta of a run of the driver, after the travel home."""
    arm, metas = FakeArm(), RecordingEmitter()
    driver, loop = _driven(arm, guard)
    driver.arm_meta._bind(metas, clock=MockClock())
    _homed(loop)
    assert len(metas.emitted) == 1
    return metas.emitted[0][1]


def test_the_arm_meta_carries_the_box_of_the_guard_with_the_base_pose_and_the_hash():
    base_pose = geom.Transform3D(translation=np.array([0.1, 0.0, 0.05]))
    box = WorkspaceBox(
        {BoxSide.FRONT: Side('virtual', (-1.0, 0.0, 0.0), 0.8), BoxSide.DESK: Side('surface', (0.0, 0.0, 1.0), 0.0)},
        finger_bend_travel=0.004,
        base_pose=base_pose,
    )
    meta = _arm_meta(Guard(box))[roboarm_keys.WORKSPACE_BOUNDS]
    pose = base_pose.as_matrix
    assert meta == {
        roboarm_keys.BOUNDS_HASH: bounds_hash(shared_box(box).planes(), pose),
        roboarm_keys.BOUNDS_BASE_POSE: pose.tolist(),
        roboarm_keys.BOUNDS_SIDES: [
            {
                roboarm_keys.SIDE_NAME: 'desk',
                roboarm_keys.SIDE_KIND: 'surface',
                roboarm_keys.SIDE_NORMAL: [0.0, 0.0, 1.0],
                roboarm_keys.SIDE_OFFSET: 0.0,
                roboarm_keys.SIDE_PAD_ALLOWANCE: 0.004,
                roboarm_keys.SIDE_RIGID_ALLOWANCE: -0.005,
            },
            {
                roboarm_keys.SIDE_NAME: 'front',
                roboarm_keys.SIDE_KIND: 'virtual',
                roboarm_keys.SIDE_NORMAL: [-1.0, 0.0, 0.0],
                roboarm_keys.SIDE_OFFSET: 0.8,
                roboarm_keys.SIDE_PAD_ALLOWANCE: 0.0,
                roboarm_keys.SIDE_RIGID_ALLOWANCE: -0.005,
            },
        ],
    }


def test_an_arm_with_no_box_sends_an_empty_arm_meta():
    assert _arm_meta(Guard(box=None)) == {}
    assert _arm_meta(None) == {}
