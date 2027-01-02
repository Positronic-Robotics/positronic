"""The workspace guard of the Trossen driver: what reaches the arm with a guard and with none. The guard needs
``shared_kinematics`` 0.1.2 or later, which carries the WidowX AI tables."""

import functools
import pickle
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

import pimm
from pimm.tests.testing import MockClock, wire_call
from positronic import geom, keys
from positronic.cfg import embodiment
from positronic.cfg.hardware import roboarm as roboarm_cfg
from positronic.drivers.roboarm import BoxSide, GuardReport, command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.guard import (
    BOUNDS_AT_REST_S,
    Attachment,
    Guard,
    Side,
    WorkspaceBox,
    bounds_hash,
    shared_box,
)
from positronic.drivers.roboarm.tests.fakes import StopFlag
from positronic.drivers.roboarm.tests.test_trossen import (
    ARM,
    GRIP_OPEN_M,
    HOME,
    FakeArm,
    _answered,
    _drain,
    _held,
    _homed,
    _settle,
)
from positronic.drivers.roboarm.trossen import driver as trossen_driver
from positronic.drivers.roboarm.trossen.guard import TrossenGuard
from positronic.drivers.roboarm.trossen.kinematics import TrossenKinematics
from positronic.drivers.utils import MoveStatus
from positronic.tests.testing_coutils import ManualCommandReceiver, RecordingEmitter

sk = pytest.importorskip('shared_kinematics')

DESK = WorkspaceBox({BoxSide.DESK: Side('surface', (0.0, 0.0, 1.0), 0.0)})  # the desk top at the arm base
NO_BOX_META = {roboarm_keys.GRIPPER_FORCE_CAP: None}  # the arm meta with no box and no gripper force cap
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
    guard: Guard | None, target: np.ndarray, states: RecordingEmitter | None = None, arm: FakeArm | None = None
) -> tuple[FakeArm, np.ndarray]:
    """The setpoints that a streamed joint target puts on the link, after the travel home."""
    arm = arm or FakeArm()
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


def test_a_desk_stops_the_gripper_at_its_capsules_unless_the_guard_turns_the_hulls_on():
    at_hulls, _ = _streamed(Guard(DESK, gripper_hulls=True), BELOW)
    at_capsules, _ = _streamed(Guard(DESK), BELOW)
    assert _gripper_height(_held(at_hulls)) < _gripper_height(_held(at_capsules)) - 0.003


# The desk with an allowance of 30 mm for each pad
SOFT_DESK = WorkspaceBox(DESK.sides, finger_bend_travel=0.03)


@functools.cache
def _over_the_desk() -> TrossenGuard:
    return TrossenGuard(Guard(DESK))


def _lowest_pad(joints: np.ndarray) -> float:
    rows = _over_the_desk()._guard.distances(joints).planes
    return min(row.distance for row in rows if row.floor == 0.0)


def test_a_streamed_target_takes_a_pad_into_the_allowance_of_the_desk():
    _, setpoints = _streamed(Guard(SOFT_DESK), BELOW)
    assert -0.03 <= min(_lowest_pad(q) for q in setpoints) < -0.02


def test_with_an_integral_gain_the_pads_of_a_stream_stop_at_the_desk():
    arm = FakeArm()
    arm.velocity_ki = 0.004
    _, setpoints = _streamed(Guard(SOFT_DESK), BELOW, arm=arm)
    assert min(_lowest_pad(q) for q in setpoints) >= 0.0


def test_a_planned_move_stops_the_pads_at_the_desk_and_leaves_the_allowance(world: pimm.World):
    arm = FakeArm()
    driver, loop = _driven(arm, Guard(SOFT_DESK))
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](driver)
    wire_call(world, caller, driver.sync_move)

    def moved(target: np.ndarray) -> MoveStatus:
        answer = caller(command.JointPosition(target))
        _answered(loop, answer, ticks=1500)
        return answer.result()

    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    assert moved(BELOW) is MoveStatus.BOUNDED
    assert _lowest_pad(_held(arm)) >= 0.0
    commands.push(command.JointPosition(BELOW))
    _settle(loop, 600)
    assert _lowest_pad(_held(arm)) < -0.02
    assert moved(ABOVE) is MoveStatus.ARRIVED


# Joint 1 leans the arm forward: the pads of an ArmOnTheDesk hang about 1 cm over the desk
JUST_OVER = np.array([0.0, 1.81, 1.178, 0.0, 0.0, 0.0])


class ArmOnTheDesk(FakeArm):
    """An arm that hangs under its goal by its weight, on a desk that carries its lowest pad and gives by
    ``give_m_per_n``."""

    STIFFNESS = np.array([128.0, 128.0, 128.0, 80.0, 40.0, 40.0])
    DESK_Z = -0.001  # just under the side of the box, so a pad on the desk is past the side

    def __init__(self, give_m_per_n: float = 0.0):
        super().__init__()
        self._give = give_m_per_n
        self.compensation_efforts = np.array([0.0, -16.0, 8.0, 0.0, 0.0, 0.0])
        self.stiffness = ArmOnTheDesk.STIFFNESS
        self.press = self.most_press = 0.0
        self._free = self._position.copy()
        self._guard = _over_the_desk()._guard

    def _servo(self) -> None:
        self._position = self._free
        super()._servo()
        self._free = self._position.copy()
        hanging = self._free[:ARM] - self.compensation_efforts / self.stiffness
        q, self.press = hanging, 0.0
        for _ in range(4):
            lowest = min(
                (row for row in self._guard.distances(q, opening=0.0).planes if row.floor == 0.0),
                key=lambda row: row.distance,
            )
            give = lowest.gradient / self.stiffness
            above = lowest.distance - self.DESK_Z + lowest.gradient @ (hanging - q)
            self.press = max(0.0, -above / (give @ lowest.gradient + self._give))
            q = hanging + self.press * give
        self._position[:ARM] = q
        self.most_press = max(self.most_press, self.press)


@pytest.mark.parametrize(
    ('box', 'give_m_per_n'),
    [(DESK, 0.0), (SOFT_DESK, 0.0), (DESK, 5e-4)],
    ids=['no allowance', 'allowance', 'a desk that gives'],
)
def test_a_blocking_move_onto_the_desk_ends_with_the_press_at_the_cap(
    world: pimm.World, box: WorkspaceBox, give_m_per_n: float
):
    arm = ArmOnTheDesk(give_m_per_n)
    clock = MockClock()
    driver, loop = _driven(arm, Guard(box), clock)
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](driver)
    wire_call(world, caller, driver.sync_move)
    _homed(loop)
    answer = caller(command.JointPosition(BELOW))
    presses = []
    for _ in range(1500):
        next(loop)
        clock.advance(0.01)
        presses.append(arm.press)
    assert answer.result() is MoveStatus.BOUNDED
    assert max(presses) > 1.5 * box.press_cap
    assert 0.9 * box.press_cap < presses[-1] < 1.01 * box.press_cap


def test_a_blocking_move_from_just_over_the_desk_starts_toward_its_target(world: pimm.World):
    arm = ArmOnTheDesk()
    clock = MockClock()
    driver, loop = _driven(arm, Guard(DESK), clock)
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](driver)
    wire_call(world, caller, driver.sync_move)

    def moved(target: np.ndarray) -> None:
        answer = caller(command.JointPosition(target))
        for _ in range(1000):
            next(loop)
            clock.advance(0.01)
        assert answer.done()

    _homed(loop)
    moved(JUST_OVER)
    over = _lowest_pad(arm._position[:ARM])
    assert 0.005 < over < 0.02 and arm.press == 0.0
    arm.goals.clear()
    moved(BELOW)
    assert _lowest_pad(np.array(arm.goals[0][:ARM])) == pytest.approx(0.0, abs=0.002)


@pytest.mark.parametrize('effort_correction', [1.0, 0.5])
def test_a_stream_onto_the_desk_presses_an_arm_that_hangs_by_its_weight_with_the_cap(effort_correction: float):
    arm = ArmOnTheDesk()
    arm.effort_corrections = [effort_correction] * 7
    arm.stiffness = ArmOnTheDesk.STIFFNESS / effort_correction
    _streamed(Guard(SOFT_DESK), BELOW, arm=arm)
    assert arm.most_press < 1.05 * SOFT_DESK.press_cap
    assert arm.press > 0.9 * SOFT_DESK.press_cap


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


def test_the_trossen_config_takes_its_guard_as_the_third_argument():
    raised = WorkspaceBox({BoxSide.DESK: Side('surface', (0.0, 0.0, 1.0), -0.05)})
    with pytest.raises(ValueError, match='rest'):
        roboarm_cfg.trossen.target('192.168.1.4', HOME.tolist(), Guard(raised))


def test_a_ready_call_fails_while_the_guard_holds_the_arm_short_of_home(world):
    arm = FakeArm()
    driver = trossen_driver.Robot('192.168.1.4', BELOW.tolist(), guard=Guard(DESK), connect=lambda ip: arm)
    caller = pimm.calls.ControlSystemCaller[None, None](driver)
    wire_call(world, caller, driver.ready)
    loop = driver.run(StopFlag(), MockClock())

    short = caller(None)
    _answered(loop, short)
    with pytest.raises(RuntimeError, match='short of'):
        short.result()
    assert _gripper_height(arm.get_robot_output().joint.arm.positions) >= -1e-3


def _moved(world, guard: Guard | None, target: np.ndarray, arm: FakeArm | None = None) -> tuple[MoveStatus, np.ndarray]:
    arm = arm or FakeArm()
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


def _holds_at_the_guard(arm: FakeArm, loop: Iterator[pimm.Command]) -> None:
    """Assert that the run holds ``arm`` short of rest, inside the box, and that it never travels home on its way."""
    _settle(loop, 600)
    assert arm.mode is trossen_driver.trossen_arm.Mode.position, 'the run holds the arm, and does not let it go'
    assert not TrossenGuard(Guard(DESK)).blocks(_held(arm))
    assert np.abs(_held(arm)).max() > 0.1, 'the arm holds short of rest'
    assert not any(np.allclose(goal[:ARM], HOME, atol=1e-6) for goal in arm.goals), 'no travel goes by home'


def test_a_run_whose_travel_to_rest_the_guard_cuts_holds_the_arm_where_the_guard_stops_it(world: pimm.World):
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
    _holds_at_the_guard(arm, loop)


def test_a_run_that_opens_where_the_guard_cuts_the_travel_to_rest_holds_the_arm_where_the_guard_stops_it():
    arm = FakeArm(np.append(CUT_PARK, 0.0))
    stop = StopFlag()
    driver = trossen_driver.Robot('192.168.1.4', CUT_PARK.tolist(), guard=Guard(DESK), connect=lambda ip: arm)
    loop = driver.run(stop, MockClock())
    _homed(loop)
    np.testing.assert_allclose(_held(arm), CUT_PARK, atol=1e-6)
    arm.goals.clear()

    stop.stopped = True
    _holds_at_the_guard(arm, loop)


def test_a_driver_with_a_guard_pickles_for_a_background_run():
    driver = trossen_driver.Robot('192.168.1.4', HOME.tolist(), guard=Guard(DESK))
    assert isinstance(pickle.loads(pickle.dumps(driver)), trossen_driver.Robot)


def test_the_guard_checks_an_attachment_against_the_box():
    # A peg fixed to the upper arm reaches below the desk top at ABOVE, while the arm itself stays above it
    peg = Attachment('peg', 'rigid', 'link_2', a=(0.0, 0.0, 0.0), b=(0.1, 0.0, 0.0), radius=0.01)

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
        touch_speed=0.02,
        press_cap=6.0,
        base_pose=base_pose,
    )
    meta = _arm_meta(Guard(box))[roboarm_keys.WORKSPACE_BOUNDS]
    pose = base_pose.as_matrix
    assert meta == {
        roboarm_keys.BOUNDS_HASH: bounds_hash(shared_box(box).planes(), pose, 0.02, 6.0),
        roboarm_keys.BOUNDS_BASE_POSE: pose.tolist(),
        roboarm_keys.BOUNDS_TOUCH_SPEED: 0.02,
        roboarm_keys.BOUNDS_PRESS_CAP: 6.0,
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


def test_an_arm_with_no_box_sends_an_arm_meta_with_no_box():
    assert _arm_meta(Guard(box=None)) == NO_BOX_META
    assert _arm_meta(None) == NO_BOX_META


@dataclass
class _Bench:
    """A driver over a fake arm with its calls wired, and its states and its arm meta recorded."""

    world: pimm.World
    guard: Guard | None
    arm: FakeArm = field(default_factory=FakeArm)
    clock: MockClock = field(default_factory=MockClock)
    states: RecordingEmitter = field(default_factory=RecordingEmitter)
    metas: RecordingEmitter = field(default_factory=RecordingEmitter)
    commands: ManualCommandReceiver = field(default_factory=ManualCommandReceiver)

    def __post_init__(self):
        self.driver, self.loop = _driven(self.arm, self.guard, self.clock, states=self.states)
        self.driver.arm_meta._bind(self.metas, clock=self.clock)
        self.driver.commands._bind(self.commands)
        self.bounds = pimm.calls.ControlSystemCaller[WorkspaceBox | None, str | None](self.driver)
        wire_call(self.world, self.bounds, self.driver.set_bounds)
        self.move = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](self.driver)
        wire_call(self.world, self.move, self.driver.sync_move)

    def run_for(self, seconds: float) -> None:
        for _ in range(round(seconds * trossen_driver._HZ)):
            next(self.loop)
            self.clock.advance(1.0 / trossen_driver._HZ)

    def at_rest(self) -> '_Bench':
        """Run past the travel home, and then for ``BOUNDS_AT_REST_S``."""
        _homed(self.loop)
        self.run_for(3.0 + BOUNDS_AT_REST_S)  # the controller plans the travel home from rest over 2.6 s
        return self

    def set_bounds(self, box: WorkspaceBox | None) -> pimm.calls.Answer[str | None]:
        answer = self.bounds(box)
        self.run_for(0.05)
        assert answer.done()
        return answer

    @property
    def arm_meta(self) -> dict:
        return self.metas.emitted[-1][1]

    @property
    def report(self) -> GuardReport | None:
        return self.states.emitted[-1][1].guard


def test_with_an_old_gripper_report_a_stream_presses_an_open_finger_no_deeper_past_the_press_cap(world: pimm.World):
    """Joint 5 rolls the hand by 1 rad, so an open finger is about 25 mm lower than the closed ones."""
    on_the_desk, below = np.array([0.0, 1.985, 1.178, 0.0, 0.0, 1.0]), np.array([0.0, 2.1, 1.178, 0.0, 0.0, 1.0])
    guard = Guard(WorkspaceBox(DESK.sides, finger_bend_travel=0.03, press_cap=3.0), gripper_hulls=True)
    bench = _Bench(world, guard).at_rest()
    grip = ManualCommandReceiver()
    bench.driver.target_grip._bind(grip)
    grip.push(0.0)

    model = TrossenGuard(guard)._guard

    def finger_height(joints: np.ndarray, opening: float) -> float:
        return min(row.distance for row in model.distances(joints, opening=opening).planes)

    bench.commands.push(command.JointPosition(on_the_desk))
    bench.run_for(3.0)
    assert finger_height(bench.arm._position[:ARM], 1.0) < 0.0 < finger_height(bench.arm._position[:ARM], 0.0)
    bench.arm.blocked = True  # the desk holds the arm there
    bench.commands.push(command.JointPosition(below))
    bench.run_for(2.0)
    capped = _held(bench.arm)
    assert finger_height(below, 1.0) < finger_height(capped, 1.0) - 0.01

    bench.clock.set(np.ceil(bench.clock.now()))
    next(bench.loop)
    bench.arm.frozen = True
    bench.clock.advance(sk.GripperReport.FRESH_S)  # the oldest report with which the link still counts as up
    next(bench.loop)
    assert finger_height(_held(bench.arm), 1.0) >= finger_height(capped, 1.0) - 1e-6


DESK_HASH = bounds_hash(shared_box(DESK).planes(), np.eye(4), DESK.touch_speed, DESK.press_cap)


def test_a_set_bounds_call_at_rest_gives_the_arm_the_box_and_answers_the_hash_of_its_arm_meta(world):
    bench = _Bench(world, Guard(box=None)).at_rest()
    assert bench.arm_meta == NO_BOX_META
    assert bench.set_bounds(DESK).result() == DESK_HASH
    assert bench.arm_meta[roboarm_keys.WORKSPACE_BOUNDS][roboarm_keys.BOUNDS_HASH] == DESK_HASH
    assert bench.report == GuardReport(dict.fromkeys(BoxSide, 0), 0, dict.fromkeys(BoxSide, 0.0), None)


def test_the_box_of_a_set_bounds_call_holds_across_a_power_off(world: pimm.World):
    bench = _Bench(world, Guard(box=None)).at_rest()
    switch = ManualCommandReceiver()
    bench.driver.power_off._bind(switch)
    bench.set_bounds(DESK).result()

    switch.push(True)
    bench.run_for(6.0)
    switch.push(False)
    bench.run_for(6.0)

    assert bench.arm_meta[roboarm_keys.WORKSPACE_BOUNDS][roboarm_keys.BOUNDS_HASH] == DESK_HASH


def test_the_command_after_a_set_bounds_call_stops_the_arm_short_of_the_desk(world):
    bench = _Bench(world, Guard(box=None)).at_rest()
    bench.set_bounds(DESK).result()
    bench.commands.push(command.JointPosition(BELOW))
    bench.run_for(6.0)
    assert _gripper_height(_held(bench.arm)) > 0.0
    assert bench.report is not None
    assert bench.report.bindings[BoxSide.DESK] == 1


@pytest.mark.parametrize(
    'cmd',
    [
        command.JointPosition(BELOW),
        command.CartesianPosition(TrossenKinematics().fk(BELOW)),
        command.CartesianDelta(geom.Transform3D(np.array([0.0, 0.0, -0.35]))),
    ],
    ids=['joints', 'pose', 'delta'],
)
def test_each_streamed_command_that_the_desk_holds_counts_once(world: pimm.World, cmd: command.CommandType):
    bench = _Bench(world, Guard(DESK)).at_rest()

    def held_after(commands: int) -> int:
        for _ in range(commands):
            bench.commands.push(cmd)
            bench.run_for(0.2)
        assert bench.report is not None
        assert bench.report.self_bindings == 0
        assert sum(bench.report.bindings.values()) == bench.report.bindings[BoxSide.DESK]
        return bench.report.bindings[BoxSide.DESK]

    at_the_desk = held_after(40)
    assert 0 < at_the_desk <= 40
    assert held_after(3) == at_the_desk + 3


def test_a_set_bounds_call_while_the_arm_moves_is_refused_and_changes_nothing(world):
    bench = _Bench(world, Guard(box=None)).at_rest()
    bench.commands.push(command.JointPosition(BELOW))
    bench.run_for(0.1)
    refused = bench.set_bounds(DESK)
    bench.run_for(6.0)
    with pytest.raises(RuntimeError, match='at rest'):
        refused.result()
    assert bench.arm_meta == NO_BOX_META
    assert bench.report is None
    np.testing.assert_allclose(_held(bench.arm), BELOW, atol=1e-6)


def test_a_set_bounds_call_during_a_blocking_move_is_refused_and_changes_nothing(world):
    bench = _Bench(world, Guard(box=None)).at_rest()
    move = bench.move(command.JointPosition(BELOW))
    bench.run_for(0.3)
    refused = bench.set_bounds(DESK)
    bench.run_for(6.0)
    assert move.result() is MoveStatus.ARRIVED
    with pytest.raises(RuntimeError, match='at rest'):
        refused.result()
    assert bench.arm_meta == NO_BOX_META


def test_a_set_bounds_call_after_a_blocking_move_waits_for_the_end_of_its_plan(world):
    """The controller plans a blocking move over its goal time, and the setpoint rests from the end of the plan."""
    bench = _Bench(world, Guard(box=None)).at_rest()
    move = bench.move(command.JointPosition(ABOVE))
    bench.run_for(0.05)
    goal_time = bench.arm.goal_times[-1]
    bench.run_for(goal_time - 0.05)
    with pytest.raises(RuntimeError, match='at rest'):
        bench.set_bounds(DESK).result()
    bench.run_for(BOUNDS_AT_REST_S)
    assert move.result() is MoveStatus.ARRIVED
    assert bench.set_bounds(DESK).result() == DESK_HASH


def test_a_set_bounds_call_during_the_travel_home_is_refused(world):
    bench = _Bench(world, Guard(box=None))
    refused = bench.bounds(DESK)
    bench.run_for(4.0)
    with pytest.raises(RuntimeError, match='travelled home'):
        refused.result()
    assert bench.arm_meta == NO_BOX_META


def test_a_set_bounds_call_with_no_box_turns_the_box_off_and_keeps_the_self_collision_clip(world):
    bench = _Bench(world, Guard(DESK)).at_rest()
    assert bench.set_bounds(None).result() is None
    assert bench.arm_meta == NO_BOX_META
    bench.commands.push(command.JointPosition(BELOW))
    bench.run_for(6.0)
    np.testing.assert_allclose(_held(bench.arm), BELOW, atol=1e-6)
    assert bench.report is None
    bench.commands.push(command.JointPosition(FOLDED))
    bench.run_for(6.0)
    assert np.max(np.abs(_held(bench.arm) - FOLDED)) > 0.1


def test_with_no_guard_a_set_bounds_call_with_a_box_is_refused_and_one_with_none_answers_none(world):
    bench = _Bench(world, None).at_rest()
    with pytest.raises(ValueError, match='needs a guard'):
        bench.set_bounds(DESK).result()
    assert bench.set_bounds(None).result() is None
    assert bench.arm_meta == NO_BOX_META


def test_each_arm_of_the_trossen_embodiment_takes_a_box_at_rest(monkeypatch: pytest.MonkeyPatch, world: pimm.World):
    guards: list[Guard | None] = []
    robot = trossen_driver.Robot

    def recorded(
        ip: str, home_joints: Sequence[float], *, guard: Guard | None, **settings: Any
    ) -> trossen_driver.Robot:
        guards.append(guard)
        return robot(ip, home_joints, guard=guard, **settings)

    with monkeypatch.context() as patch:
        patch.setattr(trossen_driver, 'Robot', recorded)
        embodiment.trossen.override(cameras={}).instantiate()
    assert len(guards) == len(keys.BIMANUAL_ARMS)
    for guard in guards:
        assert _Bench(world, guard).at_rest().set_bounds(DESK).result() == DESK_HASH


def test_a_set_bounds_call_with_a_box_that_the_arm_at_rest_breaks_is_refused_and_keeps_the_box(world):
    raised = WorkspaceBox({BoxSide.DESK: Side('surface', (0.0, 0.0, 1.0), -0.05)})
    bench = _Bench(world, Guard(DESK)).at_rest()
    with pytest.raises(ValueError, match='rest'):
        bench.set_bounds(raised).result()
    assert bench.arm_meta[roboarm_keys.WORKSPACE_BOUNDS][roboarm_keys.BOUNDS_HASH] == DESK_HASH
    bench.commands.push(command.JointPosition(BELOW))
    bench.run_for(6.0)
    assert _gripper_height(_held(bench.arm)) > 0.0


def test_a_set_bounds_call_while_the_link_is_down_answers_with_a_connection_error(world):
    bench = _Bench(world, Guard(box=None)).at_rest()
    bench.arm.raises = trossen_driver.trossen_arm.RuntimeError('Broken pipe')
    with pytest.raises(ConnectionError):
        bench.set_bounds(DESK).result()
    assert bench.arm_meta == NO_BOX_META


def test_a_set_bounds_call_while_a_stream_holds_one_pose_gives_the_arm_the_box(world):
    bench = _Bench(world, Guard(box=None)).at_rest()
    hold = command.CartesianPosition(TrossenKinematics().fk(ABOVE))
    for _ in range(300):
        bench.commands.push(hold)
        bench.run_for(0.01)
    answer = bench.bounds(DESK)
    for _ in range(30):
        bench.commands.push(hold)
        bench.run_for(0.01)
    assert answer.result() == DESK_HASH


def test_the_guard_blocks_joints_past_a_side_or_with_a_self_pair_too_near():
    guard = TrossenGuard(Guard(DESK))

    assert guard.blocks(BELOW)
    assert not guard.blocks(ABOVE)
    gripper_on_upper_arm = np.array([0.0, 0.75, 0.6, -1.28, -0.73, 1.58])
    assert TrossenGuard(Guard(None)).blocks(gripper_on_upper_arm)


# How far the fingertip of `fingertip_table` rises along the hand while the gripper opens, in m
TIP_RISE = 0.03


@pytest.fixture
def fingertip_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gripper with one fingertip, whose hull moves with the opening, in place of its fingers."""
    table = sk.gripper_table('wxai_v0_follower')
    hull = {
        'hull': [(0.16, 0.024, 0.0)],
        'hull_offsets': [{'opening': 0, 'offset': (0, 0, 0)}, {'opening': 1, 'offset': (-TIP_RISE, 0, 0)}],
    }
    changes = {'left_finger': hull, 'right_finger': {'in_planes': False}}
    capsules = [{**capsule.model_dump(), **changes.get(capsule.name, {})} for capsule in table.capsules]
    changed = type(table).model_validate({**table.model_dump(), 'capsules': capsules})
    monkeypatch.setattr(sk, 'gripper_table', lambda gripper, *, hulls: changed)


def _tip_height(joints: np.ndarray, opening: float) -> float:
    distances = TrossenGuard(Guard(DESK))._guard.distances(joints, opening=opening)
    return next(row.distance for row in distances.planes if row.body == 'left_finger')


def _streamed_down(gripper: float, grip: float | None = None) -> np.ndarray:
    """The setpoints of a streamed target below the desk, with the finger joint at ``gripper`` of its travel and the
    command ``grip`` in the same tick."""
    arm = FakeArm([0.0] * ARM + [gripper * GRIP_OPEN_M])
    driver, loop = _driven(arm, Guard(DESK))
    commands, grips = ManualCommandReceiver(), ManualCommandReceiver()
    driver.commands._bind(commands)
    driver.target_grip._bind(grips)
    _homed(loop)
    arm.goals.clear()
    commands.push(command.JointPosition(BELOW))
    if grip is not None:
        grips.push(grip)
    _settle(loop, 600)
    return np.array([goal[:ARM] for goal in arm.goals])


@pytest.mark.usefixtures('fingertip_table')
@pytest.mark.parametrize('opening', [0.0, 0.5, 1.0])
def test_a_streamed_target_below_the_desk_stops_the_fingertip_at_its_measured_opening_at_the_desk_top(opening: float):
    heights = [_tip_height(q, opening) for q in _streamed_down(opening)]
    assert min(heights) == pytest.approx(0.0, abs=0.001)


@pytest.mark.usefixtures('fingertip_table')
def test_a_gripper_that_closes_on_the_way_down_stops_the_arm_at_the_closed_fingertip():
    heights = [_tip_height(q, 0.0) for q in _streamed_down(1.0, grip=1.0)]
    assert min(heights) == pytest.approx(0.0, abs=0.001)


@pytest.mark.usefixtures('fingertip_table')
def test_a_blocking_move_stops_at_the_lowest_fingertip_of_all_openings(world: pimm.World):
    _, held = _moved(world, Guard(DESK), BELOW, FakeArm([0.0] * ARM + [GRIP_OPEN_M]))
    assert _tip_height(held, 0.0) == pytest.approx(0.0, abs=0.001)


@pytest.mark.usefixtures('fingertip_table')
@pytest.mark.parametrize('opening', [0.0, 1.0])
def test_the_state_reports_the_deepest_pass_of_the_fingertip_at_its_measured_opening(opening: float):
    states = RecordingEmitter()
    arm = FakeArm([*BELOW, opening * GRIP_OPEN_M])
    _, loop = _driven(arm, Guard(DESK), states=states)
    next(loop)
    report = states.emitted[0][1].guard
    assert report is not None
    assert report.deepest[BoxSide.DESK] == pytest.approx(-_tip_height(BELOW, opening), abs=1e-4)


@pytest.mark.usefixtures('fingertip_table')
def test_with_the_telemetry_stopped_the_deepest_pass_is_that_of_the_lowest_fingertip_of_all_openings():
    states, clock = RecordingEmitter(), MockClock()
    arm = FakeArm([*BELOW, GRIP_OPEN_M])
    _, loop = _driven(arm, Guard(DESK), clock, states=states)
    next(loop)
    arm.frozen = True
    clock.advance(trossen_driver._STALE_AFTER_S + 0.1)
    next(loop)
    assert states.emitted[-1][1].guard.deepest[BoxSide.DESK] == pytest.approx(-_tip_height(BELOW, 0.0), abs=1e-4)


@pytest.mark.usefixtures('fingertip_table')
def test_a_read_that_fails_once_leaves_the_deepest_pass_at_the_opening_read_just_before():
    states, clock = RecordingEmitter(), MockClock()
    arm = FakeArm([*BELOW, GRIP_OPEN_M])
    _, loop = _driven(arm, Guard(DESK), clock, states=states)
    next(loop)
    arm.raises = trossen_driver.trossen_arm.RuntimeError('the link dropped one read')
    clock.advance(0.01)
    next(loop)
    assert states.emitted[-1][1].guard.deepest[BoxSide.DESK] == pytest.approx(-_tip_height(BELOW, 1.0), abs=1e-4)
