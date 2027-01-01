"""What the Trossen driver puts on the link, and what a caller waiting on a move hears."""

import logging
import math
from collections.abc import Iterator, Sequence
from enum import StrEnum

import numpy as np
import pytest

import pimm
from pimm.tests.testing import MockClock, wire_call
from positronic import geom, keys
from positronic.dataset.serializers import Serializers
from positronic.drivers.faults import DeviceFault, FaultKind
from positronic.drivers.roboarm import RobotStatus, command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.guard import WorkspaceBox
from positronic.drivers.roboarm.ik import frame_transform
from positronic.drivers.roboarm.models import GRIPPER_SITE, bundled_trossen_model
from positronic.drivers.roboarm.tests import reach_return
from positronic.drivers.roboarm.tests.fakes import StopFlag
from positronic.drivers.roboarm.trossen import driver as trossen_driver
from positronic.drivers.roboarm.trossen import pace as trossen_pace
from positronic.drivers.roboarm.trossen.kinematics import TrossenKinematics
from positronic.drivers.utils import _GRIP_TIMEOUT_S, MoveAbandoned, MoveStatus, RecoveryOutcome
from positronic.teleop.leader import DEFAULT_REST_CHECK
from positronic.tests.testing_coutils import ManualCommandReceiver, RecordingEmitter

GRIP_SPEED_M_S = 0.25  # what the controller reports the finger drive may do
GRIP_TRAVEL_M = 0.04  # the gripper joint's range, which the arm reports
GRIP_OPEN_M = GRIP_TRAVEL_M - 0.001  # where the fingers open to, which grip is normalized against
JOGGED = np.array([0.2, 0.4, 0.3, 0.0, 0.1, 0.0])
# Mid-range on every joint. The arm rests on the lower limit of joints 1 and 2, where Cartesian targets have
# no solution in half the directions, so every Cartesian test starts from here instead.
HOME = np.array([0.0, 1.571, 1.178, 0.0, 0.0, 0.0])
ARM = trossen_driver._ARM_JOINTS
OBJECT_AT_M = 0.02  # the finger joint position at which an object between the fingers stops them
OBJECT_N_PER_M = 2000.0  # the force on that object for each metre of finger setpoint past it
CAP_N = 10.0
# The force of one finger step at the speed limit of the fingers: a cap stops a close by at most this much past it
STEP_N = OBJECT_N_PER_M * GRIP_SPEED_M_S * trossen_pace.VELOCITY_HEADROOM / trossen_driver._HZ


class FakeArm(trossen_driver._FakeTrossen):
    """The driver's fake with the link under the test's control.

    ``blocked`` holds the joints where they stand while the controller keeps streaming; ``frozen`` stops
    the stream, as a dropped link does. ``raises`` is what reading the arm raises, ``write_raises`` what
    a write raises, and ``velocities`` what the joints read as running at. ``object_at_m`` is where an object stops
    the fingers, and the gripper effort then reads the force of the finger setpoint past it.
    """

    def __init__(self, position=None):
        super().__init__()
        if position is not None:
            self._position = np.asarray(position, dtype=np.float64)
        self.raises: Exception | None = None
        self.write_raises: Exception | None = None
        self.configure_raises: Exception | None = None
        self.velocities: np.ndarray | None = None
        self.attempts = 0
        self.blocked = False
        self.object_at_m: float | None = None

    def configure(self, model, end_effector, serv_ip, clear_error, timeout=20.0) -> None:
        self.attempts += 1
        if self.configure_raises is not None:
            raise self.configure_raises
        super().configure(model, end_effector, serv_ip, clear_error, timeout)

    def get_robot_output(self):
        if self.raises is not None:
            raise self.raises
        out = super().get_robot_output()
        if self.velocities is not None:
            out.joint.arm.velocities = np.asarray(self.velocities, dtype=np.float64)
        return out

    def set_all_modes(self, mode) -> None:
        if self.write_raises is not None:
            raise self.write_raises
        super().set_all_modes(mode)

    def set_all_positions(self, goal_positions, goal_time=2.0, blocking=True) -> None:
        if self.write_raises is not None:
            raise self.write_raises
        super().set_all_positions(goal_positions, goal_time, blocking)

    def set_gripper_position(self, goal_position, goal_time=2.0, blocking=True) -> None:
        if self.write_raises is not None:
            raise self.write_raises
        super().set_gripper_position(goal_position, goal_time, blocking)

    def _servo(self) -> None:
        if self.blocked:
            return
        super()._servo()
        if self.object_at_m is not None and self._gripper_goal is not None:
            finger = trossen_driver._GRIPPER_JOINT
            self._position[finger] = max(self._position[finger], self.object_at_m)
            # A push toward the lower limit of the joint, which is closed, reads negative
            self.gripper_effort = -OBJECT_N_PER_M * max(0.0, self.object_at_m - self._gripper_goal)


def _at_rate(loop: Iterator[pimm.Command], clock: MockClock) -> Iterator[pimm.Command]:
    """``loop``, with ``clock`` one tick later at each step."""
    for step in loop:
        yield step
        clock.advance(1 / trossen_driver._HZ)


def _driven(
    arm: FakeArm,
    clock: MockClock | None = None,
    stop: StopFlag | None = None,
    base_pose: geom.Transform3D | None = None,
    pace: trossen_pace.PaceLimits = trossen_pace.DEFAULT_PACE_LIMITS,
    gripper_force_cap_n: float | None = None,
    rest_tolerance_rad: float = DEFAULT_REST_CHECK.tolerance_rad,
):
    """A driver over ``arm`` with its state recorded, and its loop ready to pump."""
    driver = trossen_driver.Robot(
        '192.168.1.4',
        HOME.tolist(),
        base_pose=base_pose,
        pace=pace,
        gripper_force_cap_n=gripper_force_cap_n,
        rest_tolerance_rad=rest_tolerance_rad,
        connect=lambda ip: arm,
    )
    states, clock = RecordingEmitter(), clock or MockClock()
    driver.state._bind(states, clock=clock)
    return driver, states, _at_rate(driver.run(stop or StopFlag(), clock), clock)


def _settle(loop, ticks: int = 400) -> None:
    """Run the loop long enough for the arm to reach what it was last asked for.

    Every setpoint is held to what the joints may travel in one tick, so arriving takes many of them.
    """
    for _ in range(ticks):
        next(loop)


def _homed(loop, ticks: int = 60) -> None:
    """Run the loop past the travel the driver makes to the pose a run opens at."""
    _settle(loop, ticks)


def test_the_link_is_written_only_once_something_has_asked_for_a_setpoint():
    """An arm already held where it stands is not written to again."""
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    grip = ManualCommandReceiver()
    driver.target_grip._bind(grip)
    _homed(loop)

    next(loop)
    written = len(arm.goals) + len(arm.gripper_goals)
    for _ in range(3):  # and nothing has asked since
        next(loop)
    assert len(arm.goals) + len(arm.gripper_goals) == written

    grip.push(0.25)
    next(loop)
    assert len(arm.goals) + len(arm.gripper_goals) == written + 1


def test_an_open_grip_reaches_the_arm_as_the_joint_a_margin_short_of_its_upper_limit():
    """positronic counts 1 as closed; the joint counts its lower limit as closed."""
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    grip = ManualCommandReceiver()
    driver.target_grip._bind(grip)
    _homed(loop)

    grip.push(0.0)
    _settle(loop, 40)  # the fingers are paced by their own velocity limit

    assert arm.gripper_goals[-1] == pytest.approx(GRIP_OPEN_M)


def test_a_closed_grip_reaches_the_arm_as_the_joint_at_its_lower_limit():
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    grip = ManualCommandReceiver()
    driver.target_grip._bind(grip)
    _homed(loop)

    grip.push(1.0)
    _settle(loop, 40)

    assert arm.gripper_goals[-1] == pytest.approx(0.0)


def test_the_fingers_are_never_asked_for_more_than_they_may_travel_in_a_tick():
    """A trigger let go of asks for the whole range at once, which is metres a second past the joint's own
    limit -- and a joint past its limit faults the controller."""
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    grip = ManualCommandReceiver()
    driver.target_grip._bind(grip)
    _homed(loop)
    grip.push(1.0)  # the fingers start closed and are asked to stay there
    next(loop)
    was = arm.gripper_goals[-1]

    grip.push(0.0)  # from closed to fully open in one message
    next(loop)

    travelled = abs(arm.gripper_goals[-1] - was) * trossen_driver._HZ
    assert travelled < GRIP_SPEED_M_S, travelled


def test_an_open_lands_the_fingers_slowly_and_short_of_their_upper_limit():
    """A finger goal that stops at speed is overshot, and a reading past the upper limit and its tolerance faults the
    controller and drops the arm."""
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    grip = ManualCommandReceiver()
    driver.target_grip._bind(grip)
    _homed(loop)
    grip.push(1.0)
    _settle(loop, 40)
    start = len(arm.gripper_goals)

    grip.push(0.0)
    _settle(loop, 100)

    goals = np.array(arm.gripper_goals[start - 1 :])
    assert goals.max() <= GRIP_OPEN_M + 1e-12
    speeds = np.abs(np.diff(goals)) * trossen_driver._HZ
    near_the_end = goals[1:] > GRIP_OPEN_M - 0.001
    assert speeds[near_the_end].max() < GRIP_SPEED_M_S / 5


def test_the_joint_the_arm_reports_comes_back_as_a_normalized_grip():
    """The reading crosses the same conversion as the goal, the other way."""
    arm = FakeArm(position=np.append(np.zeros(6), GRIP_OPEN_M / 4))
    driver, _, loop = _driven(arm)
    grips = RecordingEmitter()
    driver.grip._bind(grips, clock=MockClock())

    next(loop)  # the reading goes out before the arm is moved anywhere

    assert grips.emitted[-1][1] == pytest.approx(0.75)


def test_a_joint_reading_just_outside_its_range_still_comes_back_a_grip():
    """A closed gripper reads a shade below its lower limit, and the port carries 0..1."""
    arm = FakeArm(position=np.append(np.zeros(6), -0.000945))
    driver, _, loop = _driven(arm)
    grips = RecordingEmitter()
    driver.grip._bind(grips, clock=MockClock())

    next(loop)  # the reading goes out before the arm is moved anywhere

    assert grips.emitted[-1][1] == pytest.approx(1.0)


def _closing_on_an_object(
    gripper_force_cap_n: float | None = None,
) -> tuple[FakeArm, trossen_driver.Robot, ManualCommandReceiver, Iterator[pimm.Command]]:
    """A run whose open fingers have an object between them, and whose grip input asks for them closed."""
    arm = FakeArm()
    driver, _, loop = _driven(arm, gripper_force_cap_n=gripper_force_cap_n)
    grip = ManualCommandReceiver()
    driver.target_grip._bind(grip)
    _homed(loop)
    grip.push(0.0)
    _settle(loop, 100)
    arm.object_at_m = OBJECT_AT_M
    grip.push(1.0)
    return arm, driver, grip, loop


def _squeeze_n(arm: FakeArm) -> float:
    """The force on the object of the finger setpoint last written."""
    return OBJECT_N_PER_M * (OBJECT_AT_M - arm.gripper_goals[-1])


def test_with_no_gripper_force_cap_the_fingers_are_asked_to_close_through_an_object():
    arm, _, _, loop = _closing_on_an_object()
    _settle(loop, 200)

    assert arm.gripper_goals[-1] == pytest.approx(0.0)


def test_a_gripper_force_cap_stops_a_close_on_an_object_within_one_finger_step_past_the_cap():
    arm, _, _, loop = _closing_on_an_object(CAP_N)
    _settle(loop, 200)

    assert CAP_N <= _squeeze_n(arm) <= CAP_N + STEP_N + 1e-9


def test_a_gripper_force_cap_holds_the_finger_setpoint_where_the_cap_stopped_it():
    arm, _, _, loop = _closing_on_an_object(CAP_N)
    _settle(loop, 200)
    held = arm.gripper_goals[-1]

    _settle(loop, 300)

    assert arm.gripper_goals[-1] == held


def test_a_gripper_force_cap_leaves_an_open_alone():
    arm, _, grip, loop = _closing_on_an_object(CAP_N)
    _settle(loop, 200)

    grip.push(0.0)
    _settle(loop, 100)

    assert arm.gripper_goals[-1] == pytest.approx(GRIP_OPEN_M)


def test_a_gripper_force_cap_from_its_input_is_in_force_at_the_next_tick():
    arm, driver, _, loop = _closing_on_an_object()
    caps = ManualCommandReceiver()
    driver.gripper_force_cap_n._bind(caps)
    caps.push(CAP_N)
    _settle(loop, 200)
    assert CAP_N <= _squeeze_n(arm) <= CAP_N + STEP_N + 1e-9

    caps.push(None)
    _settle(loop, 200)
    assert arm.gripper_goals[-1] == pytest.approx(0.0)


def test_the_arm_meta_carries_the_gripper_force_cap_in_force():
    arm, metas = FakeArm(), RecordingEmitter()
    driver, _, loop = _driven(arm, gripper_force_cap_n=CAP_N)
    driver.arm_meta._bind(metas, clock=MockClock())
    caps = ManualCommandReceiver()
    driver.gripper_force_cap_n._bind(caps)
    _homed(loop)
    assert metas.emitted[-1][1] == {roboarm_keys.GRIPPER_FORCE_CAP: CAP_N}

    caps.push(0.0)
    next(loop)
    assert metas.emitted[-1][1] == {roboarm_keys.GRIPPER_FORCE_CAP: None}


@pytest.mark.parametrize('cap_n', [-1.0, math.nan, math.inf])
def test_a_gripper_force_cap_input_that_is_not_a_finite_force_puts_the_arm_back_at_rest_and_raises(cap_n: float):
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    caps = ManualCommandReceiver()
    driver.gripper_force_cap_n._bind(caps)
    _homed(loop)

    caps.push(cap_n)
    with pytest.raises(ValueError, match='gripper_force_cap_n'):
        _drain(loop)

    rested = np.asarray(arm.get_robot_output().joint.arm.positions)
    np.testing.assert_allclose(rested, np.zeros(ARM), atol=0.1)
    assert arm.mode is trossen_driver.trossen_arm.Mode.idle


def _held(arm: FakeArm) -> np.ndarray:
    return np.asarray(arm.goals[-1][:ARM])


def test_a_run_opens_by_taking_the_arm_off_its_rest_pose():
    """The arm rests on the lower limit of joints 1 and 2, where half the directions out have no solution.
    A Cartesian setpoint from there is refused, so the run does not begin there."""
    arm = FakeArm()
    driver, states, loop = _driven(arm)
    _homed(loop)

    np.testing.assert_allclose(_held(arm), HOME, atol=1e-3)
    assert states.emitted[-1][1].status == RobotStatus.AVAILABLE


def test_a_run_reads_busy_until_the_arm_is_home():
    """The driver reads no command on its way home, so a policy must not act on that state."""
    arm = FakeArm()
    _, states, loop = _driven(arm)
    for _ in range(5):  # the arm is on its way home
        next(loop)
    assert states.emitted[-1][1].status == RobotStatus.BUSY

    _homed(loop)
    assert states.emitted[-1][1].status == RobotStatus.AVAILABLE


def test_a_run_that_opens_on_a_moving_arm_waits_for_it_before_it_writes():
    """Position mode on a joint past its limit faults the controller. A goal sent before the mode change is
    refused, and that refusal reads as a dead command channel and sends the run through link recovery."""
    arm = FakeArm()
    arm.velocities = np.full(ARM, 10.0)  # past every joint's limit when the session opens
    driver, states, loop = _driven(arm)

    for _ in range(20):
        next(loop)
    assert arm.goals == [], 'the arm was written to before it was in position mode'
    assert arm.mode is not trossen_driver.trossen_arm.Mode.position

    arm.velocities = np.zeros(ARM)
    _homed(loop)

    assert arm.mode is trossen_driver.trossen_arm.Mode.position
    np.testing.assert_allclose(_held(arm), HOME, atol=1e-3)


def test_a_run_whose_first_mode_change_is_refused_takes_a_new_session_and_goes_home():
    arm = FakeArm()
    arm.write_raises = trossen_driver.trossen_arm.RuntimeError('Broken pipe')
    clock = MockClock()
    _, states, loop = _driven(arm, clock)

    for _ in range(5):
        next(loop)
    assert states.emitted[-1][1].status == RobotStatus.ERROR

    arm.write_raises = None
    clock.advance(trossen_driver._RECONNECT_AFTER_S + 0.01)
    _homed(loop)

    assert arm.sessions == 2
    np.testing.assert_allclose(_held(arm), HOME, atol=1e-3)


def test_a_link_that_drops_while_the_run_waits_for_a_moving_arm_gets_a_new_session():
    arm = FakeArm()
    arm.velocities = np.full(ARM, 10.0)
    clock = MockClock()
    _, _, loop = _driven(arm, clock)
    for _ in range(5):
        next(loop)

    arm.frozen = True
    next(loop)
    clock.advance(trossen_driver._STALE_AFTER_S + 0.1)
    next(loop)
    clock.advance(trossen_driver._RECONNECT_AFTER_S + 0.01)
    next(loop)

    assert arm.sessions == 2


class DropsAfterTheFirstRead(FakeArm):
    """The read that opens the run answers, and every read after it raises until ``raises`` is cleared."""

    def __init__(self):
        super().__init__()
        self._answered = False

    def get_robot_output(self):
        out = super().get_robot_output()
        if not self._answered:
            self._answered, self.raises = True, trossen_driver.trossen_arm.RuntimeError('Broken pipe')
        return out


def test_a_link_that_drops_before_the_run_takes_control_does_not_end_the_run():
    arm = DropsAfterTheFirstRead()
    _, states, loop = _driven(arm)

    for _ in range(3):
        next(loop)
    assert states.emitted[-1][1].status == RobotStatus.ERROR

    arm.raises = None
    _homed(loop)

    np.testing.assert_allclose(_held(arm), HOME, atol=1e-3)
    assert states.emitted[-1][1].status == RobotStatus.AVAILABLE


def test_a_link_that_drops_on_the_way_home_gets_a_new_session_and_goes_home():
    """The arm rests where Cartesian targets have no solution in half the directions, so a run homes first."""
    arm = FakeArm()
    clock = MockClock()
    _, states, loop = _driven(arm, clock)
    for _ in range(5):  # the arm is on its way home
        next(loop)

    arm.frozen = True
    clock.advance(trossen_driver._STALE_AFTER_S + 0.1)
    next(loop)
    clock.advance(trossen_driver._RECONNECT_AFTER_S + 0.01)
    next(loop)
    assert arm.sessions == 2

    arm.frozen = False
    _homed(loop, ticks=200)

    np.testing.assert_allclose(_held(arm), HOME, atol=1e-3)
    assert states.emitted[-1][1].status == RobotStatus.AVAILABLE


def test_a_joint_that_runs_too_fast_on_the_way_home_holds_the_arm_until_it_slows():
    """Past its limit the controller faults and drops the arm, so the travel home stops until it slows."""
    arm = FakeArm()
    _, states, loop = _driven(arm)
    for _ in range(5):  # the arm is on its way home
        next(loop)

    arm.velocities = np.full(ARM, 10.0)
    for _ in range(3):
        next(loop)
    assert states.emitted[-1][1].status == RobotStatus.ERROR
    np.testing.assert_allclose(_held(arm), states.emitted[-1][1].q, atol=1e-3)

    arm.velocities = np.zeros(ARM)
    _homed(loop, ticks=200)

    np.testing.assert_allclose(_held(arm), HOME, atol=1e-3)
    assert states.emitted[-1][1].status == RobotStatus.AVAILABLE


def test_an_arm_that_cannot_reach_home_is_held_where_it_stopped():
    """A goal left at home would move the arm on its own once whatever blocked it goes away."""
    arm = FakeArm()
    clock = MockClock()
    _, states, loop = _driven(arm, clock)
    for _ in range(5):  # the arm is on its way home
        next(loop)

    arm.blocked = True
    clock.advance(trossen_pace.MOVE_TIMEOUT_S + 1)
    for _ in range(3):
        next(loop)

    np.testing.assert_allclose(_held(arm), states.emitted[-1][1].q, atol=1e-3)


def test_a_new_session_on_an_arm_too_fast_to_take_waits_for_it_to_slow():
    """The controller goes idle with the session it had, so the new one writes nothing until it takes control."""
    arm = FakeArm()
    clock = MockClock()
    _, states, loop = _driven(arm, clock)
    _homed(loop)

    arm.frozen = True
    clock.advance(trossen_driver._STALE_AFTER_S + 0.1)
    next(loop)
    arm.velocities = np.full(ARM, 10.0)
    clock.advance(trossen_driver._RECONNECT_AFTER_S + 0.01)
    next(loop)
    assert arm.sessions == 2

    arm.frozen = False
    for _ in range(5):
        next(loop)
    assert states.emitted[-1][1].status == RobotStatus.ERROR

    arm.velocities = np.zeros(ARM)
    for _ in range(5):
        next(loop)

    assert arm.mode is trossen_driver.trossen_arm.Mode.position
    assert states.emitted[-1][1].status == RobotStatus.AVAILABLE
    assert arm.sessions == 2


@pytest.mark.parametrize('home_joints', [[0.5], [0.0, 1.571, np.nan, 0.0, 0.0, 0.0]])
def test_home_joints_that_are_not_six_finite_joints_are_refused(home_joints):
    with pytest.raises(ValueError, match='six finite joints'):
        trossen_driver.Robot('192.168.1.4', home_joints, connect=lambda ip: FakeArm())


def _drain(loop, ticks: int = 1200) -> None:
    """Run the loop to its end. A run rests the arm before it gives the handle back."""
    for _ in range(ticks):
        try:
            next(loop)
        except StopIteration:
            return
    raise AssertionError('the run did not end')


def test_a_run_ends_by_putting_the_arm_back_on_it():
    """The controller holds the arm only at rest: `_opened` sets it idle, and idle anywhere else falls."""
    arm = FakeArm()
    stop = StopFlag()
    _, _, loop = _driven(arm, stop=stop)
    _homed(loop)

    stop.stopped = True
    _drain(loop)

    rested = np.asarray(arm.get_robot_output().joint.arm.positions)
    np.testing.assert_allclose(rested, np.zeros(ARM), atol=0.05)
    assert arm.mode is trossen_driver.trossen_arm.Mode.idle
    assert arm.cleaned_up


class PlanningArm(FakeArm):
    """A fake whose joints take the goal time of each goal to arrive, on a quintic. They end ``sag`` rad from the goal,
    and an idle arm stands where it is."""

    def __init__(self, clock: MockClock, sag: float = 0.0):
        super().__init__()
        self._clock = clock
        self._sag = sag
        self._start = np.zeros(ARM)
        self._started_at = 0.0

    def set_all_positions(self, goal_positions: Sequence[float], goal_time: float = 2.0, blocking: bool = True) -> None:
        super().set_all_positions(goal_positions, goal_time, blocking)
        self._start, self._started_at = self._position[:ARM].copy(), self._clock.now()

    def _servo(self) -> None:
        if self.blocked or not self.goals or self.mode is not trossen_driver.trossen_arm.Mode.position:
            return
        s = min(1.0, (self._clock.now() - self._started_at) / self.goal_times[-1])
        end = np.asarray(self.goals[-1][:ARM]) + self._sag
        self._position[:ARM] = self._start + (10 * s**3 - 15 * s**4 + 6 * s**5) * (end - self._start)


@pytest.mark.parametrize('run_s', [3.0, 63.5], ids=['from home', 'from the middle of an idle park'])
def test_a_run_that_ends_lets_the_arm_go_only_once_its_travel_to_rest_is_over(run_s: float):
    clock, stop = MockClock(), StopFlag()
    arm = PlanningArm(clock)
    _, _, loop = _driven(arm, clock, stop=stop)
    _settle(loop, round(run_s * trossen_driver._HZ))
    assert _joints(arm)[1] > 0.2, 'the arm is away from rest'

    stop.stopped = True
    _drain(loop)

    assert arm.cleaned_up
    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=1e-3)


def _ending_with_sag(
    sag: float, rest_tolerance_rad: float = DEFAULT_REST_CHECK.tolerance_rad
) -> tuple[PlanningArm, Iterator[pimm.Command]]:
    """A run that ends with the arm away from rest, where each goal leaves the joints ``sag`` rad off."""
    clock, stop = MockClock(), StopFlag()
    arm = PlanningArm(clock, sag)
    _, _, loop = _driven(arm, clock, stop=stop, rest_tolerance_rad=rest_tolerance_rad)
    _settle(loop)
    stop.stopped = True
    return arm, loop


def test_a_run_that_ends_lets_go_of_an_arm_whose_joints_stand_a_little_off_rest_under_load():
    arm, loop = _ending_with_sag(0.04)
    _drain(loop, ticks=400)
    assert arm.cleaned_up


def test_a_run_that_ends_holds_an_arm_that_stands_outside_the_rest_tolerance():
    arm, loop = _ending_with_sag(0.08)
    _settle(loop, 2 * round(trossen_pace.MOVE_TIMEOUT_S) * trossen_driver._HZ)
    assert arm.mode is trossen_driver.trossen_arm.Mode.position


def test_a_wider_rest_tolerance_lets_go_of_an_arm_that_stands_farther_off_rest():
    arm, loop = _ending_with_sag(0.08, rest_tolerance_rad=0.09)
    _drain(loop, ticks=400)
    assert arm.cleaned_up


def test_a_world_that_stops_waits_for_the_arm_to_reach_rest():
    """The World runs the shutdown of the driver to its end. A loop that it closes sets the arm idle where it stands."""
    arm = FakeArm()
    robot = trossen_driver.Robot('192.168.1.4', HOME.tolist(), connect=lambda ip: arm)
    with pimm.World(virtual_time=True) as world:
        loop = world.start([robot])
        _homed(loop)

    rested = np.asarray(arm.get_robot_output().joint.arm.positions)
    np.testing.assert_allclose(rested, np.zeros(ARM), atol=0.1)
    assert arm.mode is trossen_driver.trossen_arm.Mode.idle


class _FailsOnce(FakeArm):
    """An arm whose next read raises ``fault`` once."""

    def __init__(self):
        super().__init__()
        self.fault: Exception | None = None

    def get_robot_output(self):
        if (fault := self.fault) is not None:
            self.fault = None
            raise fault
        return super().get_robot_output()


def test_a_run_that_fails_puts_the_arm_back_at_rest_and_raises():
    arm = _FailsOnce()
    _, _, loop = _driven(arm)
    _homed(loop)

    arm.fault = ValueError('a reading the driver cannot take')
    with pytest.raises(ValueError, match='cannot take'):
        _drain(loop)

    rested = np.asarray(arm.get_robot_output().joint.arm.positions)
    np.testing.assert_allclose(rested, np.zeros(ARM), atol=0.1)
    assert arm.mode is trossen_driver.trossen_arm.Mode.idle
    assert arm.cleaned_up


def test_a_streamed_joint_command_reaches_the_arm():
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)

    commands.push(command.JointPosition(JOGGED))
    _settle(loop)

    np.testing.assert_allclose(_held(arm), JOGGED, atol=1e-6)


def test_a_setpoint_never_asks_a_joint_for_more_than_it_may_travel_in_a_tick():
    """Past its velocity limit the controller faults and drops the arm, so no goal may ask for that.

    The ramp also comes up to speed rather than starting at it, so the first steps are smaller still.
    """
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    arm.goals.clear()  # the travel a run opens with is its own move, planned by the firmware

    commands.push(command.JointPosition(np.array([3.0, 3.0, 2.0, 1.5, 1.5, 3.0])))
    for _ in range(40):
        next(loop)

    per_tick = np.array([limit.velocity_max for limit in arm.get_joint_limits()[:ARM]])
    per_tick = per_tick * trossen_pace.DEFAULT_PACE_LIMITS.commanded_share / trossen_driver._HZ
    steps = np.abs(np.diff(np.array([goal[:ARM] for goal in arm.goals]), axis=0))
    assert np.all(steps <= per_tick + 1e-9), steps.max(axis=0)


def test_a_streamed_joint_target_is_stepped_on_the_straight_joint_line_to_it():
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    arm.goals.clear()
    target = HOME + np.array([0.5, -0.3, 0.2, 0.4, -0.4, 0.6])

    commands.push(command.JointPosition(target))
    for _ in range(40):
        next(loop)

    shares = (np.array([goal[:ARM] for goal in arm.goals]) - HOME) / (target - HOME)
    assert np.all(np.ptp(shares, axis=1) < 1e-9), 'a step left the line to the target'
    assert shares[-1, 0] > 0.0


def test_a_streamed_joint_target_speeds_up_from_tick_to_tick_at_the_acceleration_cap():
    arm = FakeArm()
    driver, _, loop = _driven(arm, pace=trossen_pace.PaceLimits(stream_accel=2.0))
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    arm.goals.clear()

    commands.push(command.JointPosition(HOME + 0.5))
    for _ in range(10):
        next(loop)

    path = np.array([HOME, *(goal[:ARM] for goal in arm.goals)])
    travel = np.diff(path[:, 0])
    assert np.all(np.diff(travel[travel > 0]) > 0), travel


def test_a_joint_target_outside_the_range_is_clipped_to_it_and_said_so(caplog):
    """The second joint has no negative half, and a target below it is held at the limit, not refused. A
    leader pushed past the follower's range carries it as far as the range goes, and says where it stopped."""
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)

    with caplog.at_level(logging.WARNING):
        commands.push(command.JointPosition(np.array([0.0, -1.0, 0.0, 0.0, 0.0, 0.0])))
        _settle(loop)

    assert _held(arm)[1] == pytest.approx(0.0)
    assert 'Joint 1' in caplog.text and 'outside' in caplog.text
    assert [r.levelname for r in caplog.records if 'outside' in r.message] == ['WARNING']


def test_a_joint_target_that_is_not_six_finite_joints_moves_nothing(caplog):
    """One number broadcasts across all six joints, and a NaN clips to itself: neither may reach the arm."""
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    home = _held(arm)

    for cmd in (
        command.JointPosition(np.array([0.5])),
        command.JointPosition(np.array([0.5, np.nan, 0.5, 0.0, 0.0, 0.0])),
        command.JointDelta(np.array([0.1])),
    ):
        commands.push(cmd)
        _settle(loop, ticks=5)

    np.testing.assert_allclose(_held(arm), home)
    assert 'not applied' in caplog.text


def test_a_grip_that_is_not_a_number_leaves_the_fingers_alone(caplog):
    """``np.clip`` carries a NaN through, and the controller takes whatever finger position it is handed."""
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    grip = ManualCommandReceiver()
    driver.target_grip._bind(grip)
    _homed(loop)
    written = len(arm.goals) + len(arm.gripper_goals)

    grip.push(float('nan'))
    next(loop)

    assert len(arm.goals) + len(arm.gripper_goals) == written
    assert 'nan is not a grip width' in caplog.text


def test_a_streamed_command_the_arm_cannot_be_put_at_leaves_it_where_it_is(monkeypatch):
    """A command stream cannot end the run: the next command supersedes one that could not be applied.

    The follow gives every target an answer, so a follow that raises stands in for a command that fails.
    """
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    where_it_is = _held(arm)

    def refused(*_args, **_kwargs) -> np.ndarray:
        raise ValueError('out of reach')

    monkeypatch.setattr(TrossenKinematics, 'follow', refused)
    commands.push(command.CartesianPosition(geom.Transform3D(np.array([3.0, 0.0, 0.2]))))
    next(loop)

    np.testing.assert_allclose(_held(arm), where_it_is, atol=1e-6)


def test_a_read_that_raises_reads_error_and_the_run_carries_on():
    arm = FakeArm()
    _, states, loop = _driven(arm)

    next(loop)
    arm.raises = trossen_driver.trossen_arm.RuntimeError('the controller stopped answering')
    next(loop)
    assert states.emitted[-1][1].status == RobotStatus.ERROR

    arm.raises = None
    next(loop)
    assert states.emitted[-1][1].status == RobotStatus.BUSY  # back, and on its way home again


def test_an_arm_that_stops_streaming_reads_error_though_the_read_still_answers():
    """A dropped link does not make the read raise: it hands back the last telemetry, over and over."""
    arm = FakeArm()
    clock = MockClock()
    _, states, loop = _driven(arm, clock)
    _homed(loop)

    next(loop)
    assert states.emitted[-1][1].status == RobotStatus.AVAILABLE

    arm.frozen = True
    clock.advance(trossen_driver._STALE_AFTER_S + 0.1)
    next(loop)
    assert states.emitted[-1][1].status == RobotStatus.ERROR

    arm.frozen = False
    next(loop)
    assert states.emitted[-1][1].status == RobotStatus.AVAILABLE


def _reject_writes(arm: FakeArm, commands: ManualCommandReceiver, loop) -> None:
    """Break the command half of the link, and give the driver a setpoint that finds out."""
    arm.write_raises = trossen_driver.trossen_arm.RuntimeError('Broken pipe')
    commands.push(command.JointPosition(JOGGED))
    next(loop)


def test_a_setpoint_the_link_refuses_reads_error_and_stops_the_writes():
    arm = FakeArm()
    driver, states, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)

    written = len(arm.goals)
    _reject_writes(arm, commands, loop)
    assert states.emitted[-1][1].status == RobotStatus.ERROR

    for _ in range(5):  # a refused write is not retried a hundred times a second
        next(loop)
    assert len(arm.goals) == written


def test_telemetry_alone_does_not_bring_a_refused_command_channel_back():
    """The controller keeps streaming over a link whose command half is gone, so freshness proves nothing."""
    arm = FakeArm()
    driver, states, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)

    _reject_writes(arm, commands, loop)
    arm.write_raises = None  # the wire is back, but the session the controller dropped is not
    for _ in range(5):
        next(loop)

    assert states.emitted[-1][1].status == RobotStatus.ERROR
    assert arm.sessions == 1


def test_a_link_that_stays_down_gets_a_new_session_and_the_arm_answers_again():
    arm = FakeArm()
    clock = MockClock()
    driver, states, loop = _driven(arm, clock)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    assert arm.sessions == 1

    _reject_writes(arm, commands, loop)
    assert states.emitted[-1][1].status == RobotStatus.ERROR

    arm.write_raises = None
    clock.advance(trossen_driver._RECONNECT_AFTER_S + 0.01)
    next(loop)

    assert arm.sessions == 2
    assert states.emitted[-1][1].status == RobotStatus.AVAILABLE


def test_a_new_session_holds_the_arm_where_it_finds_it():
    """The arm ends up wherever the lost session left it, and driving it back to an old target is a jump."""
    arm = FakeArm()
    clock = MockClock()
    driver, _, loop = _driven(arm, clock)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)

    commands.push(command.JointPosition(JOGGED))
    _settle(loop)
    where_it_is = np.asarray(arm.get_robot_output().joint.arm.positions)

    _reject_writes(arm, commands, loop)
    arm.write_raises = None
    clock.advance(trossen_driver._RECONNECT_AFTER_S + 0.01)
    next(loop)

    np.testing.assert_allclose(_held(arm), where_it_is, atol=1e-3)


def test_a_move_in_flight_when_the_link_drops_is_failed_by_the_new_session(world):
    """A new session holds the arm where it reads, so the target of a move in flight is never sent again."""
    arm = FakeArm()
    clock = MockClock()
    driver, states, loop = _driven(arm, clock)
    caller = pimm.calls.ControlSystemCaller[command.CommandType, None](driver)
    wire_call(world, caller, driver.sync_move)
    _homed(loop)

    answer = caller(command.JointPosition(JOGGED))
    arm.write_raises = trossen_driver.trossen_arm.RuntimeError('Broken pipe')
    for _ in range(4):  # the link goes before the target reaches the controller
        next(loop)
    assert not answer.done()

    arm.write_raises = None
    clock.advance(trossen_driver._RECONNECT_AFTER_S + 0.01)
    next(loop)

    assert clock.now() < trossen_pace.MOVE_TIMEOUT_S, 'the move waited out its deadline'
    with pytest.raises(ConnectionError, match='dropped during the move'):
        answer.result()
    assert states.emitted[-1][1].status is RobotStatus.ERROR  # the arm is not where the driver put it


def test_a_new_session_that_fails_is_tried_again_further_and_further_apart():
    """A fault the controller latches outlives a new session, so retrying at the same pace stalls the loop."""
    arm = FakeArm()
    clock = MockClock()
    driver, _, loop = _driven(arm, clock)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)

    _reject_writes(arm, commands, loop)
    arm.configure_raises = trossen_driver.trossen_arm.RuntimeError('Network is unreachable')
    clock.advance(trossen_driver._RECONNECT_AFTER_S + 0.01)
    for _ in range(20):  # many ticks inside one reconnect interval, one attempt between them
        next(loop)
    assert arm.attempts == 1

    clock.advance(trossen_driver._RECONNECT_EVERY_S + 0.01)
    for _ in range(5):
        next(loop)
    assert arm.attempts == 1  # the interval doubled after the first attempt failed

    clock.advance(trossen_driver._RECONNECT_EVERY_S + 0.01)
    next(loop)
    assert arm.attempts == 2
    assert arm.sessions == 1  # none of them took


def test_a_sync_move_answers_once_the_arm_reads_back_at_its_target(world):
    arm = FakeArm()
    clock = MockClock()
    driver, states, loop = _driven(arm, clock)
    caller = pimm.calls.ControlSystemCaller[command.CommandType, None](driver)
    wire_call(world, caller, driver.sync_move)

    answer = caller(command.JointPosition(JOGGED))
    for _ in range(400):
        if answer.done():
            break
        next(loop)
    answer.result()

    np.testing.assert_allclose(states.emitted[-1][1].q, JOGGED, atol=0.1)


def test_the_setpoint_that_goes_out_is_the_joints_and_the_grip_last_written_to_the_arm():
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    setpoints, commands, grip = RecordingEmitter(), ManualCommandReceiver(), ManualCommandReceiver()
    driver.setpoint._bind(setpoints, clock=MockClock())
    driver.commands._bind(commands)
    driver.target_grip._bind(grip)
    _homed(loop)

    commands.push(command.JointPosition(JOGGED))
    grip.push(1.0)
    _settle(loop)

    sent = setpoints.emitted[-1][1]
    np.testing.assert_allclose(sent.q, _held(arm), atol=1e-9)
    np.testing.assert_allclose(sent.q, JOGGED, atol=1e-6)
    assert sent.grip == pytest.approx(1.0)
    assert not sent.from_servo


def _answered(loop, answer, ticks: int = 400) -> None:
    for _ in range(ticks):
        if answer.done():
            return
        next(loop)
    raise AssertionError('the call got no answer')


IDLE_S = 60.0  # the idle time after which a run parks the arm, by default


def _joints(arm: FakeArm) -> np.ndarray:
    return np.asarray(arm.get_robot_output().joint.arm.positions)


def _idle(clock: MockClock, loop: Iterator[pimm.Command], seconds: float) -> None:
    clock.advance(seconds)
    _settle(loop)


def test_an_arm_with_no_command_parks_at_rest_after_the_idle_time_and_stays_in_position_mode():
    arm, clock = FakeArm(), MockClock()
    _, _, loop = _driven(arm, clock)
    _settle(loop)

    _idle(clock, loop, IDLE_S - 10)
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)
    _idle(clock, loop, 10)
    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=0.1)
    assert arm.mode is trossen_driver.trossen_arm.Mode.position


def test_a_command_starts_the_idle_time_again():
    arm, clock = FakeArm(), MockClock()
    driver, _, loop = _driven(arm, clock)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _settle(loop)

    clock.advance(IDLE_S - 10)
    commands.push(command.JointPosition(JOGGED))
    _settle(loop)
    _idle(clock, loop, IDLE_S - 10)
    np.testing.assert_allclose(_joints(arm), JOGGED, atol=0.1)
    _idle(clock, loop, 10)
    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=0.1)


def test_an_idle_park_turned_on_again_parks_after_the_idle_time_counted_from_then():
    arm, clock = FakeArm(), MockClock()
    driver, _, loop = _driven(arm, clock)
    switch = ManualCommandReceiver()
    driver.idle_park_on._bind(switch)
    switch.push(False)
    _settle(loop)

    _idle(clock, loop, IDLE_S + 1)
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)
    switch.push(True)
    _idle(clock, loop, IDLE_S - 10)
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)
    _idle(clock, loop, 10)
    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=0.1)


def _part_way_to_rest(arm: FakeArm, clock: MockClock, loop: Iterator[pimm.Command]) -> np.ndarray:
    """Start the idle park and run it part of the way to rest; return where the arm reads then."""
    _settle(loop)
    clock.advance(IDLE_S)
    _settle(loop, 20)
    q = _joints(arm)
    assert 0.2 < q[1] < HOME[1] - 0.2, 'the idle park runs'
    return q


def test_a_command_during_the_idle_park_takes_the_arm():
    arm, clock = FakeArm(), MockClock()
    driver, _, loop = _driven(arm, clock)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    stopped = _part_way_to_rest(arm, clock, loop)

    commands.push(command.JointPosition(HOME))
    lowest = stopped[1]
    for _ in range(400):
        next(loop)
        lowest = min(lowest, _joints(arm)[1])
    assert lowest > stopped[1] - 0.1, 'the arm went on toward rest'
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)


def test_a_grip_during_the_idle_park_holds_the_arm_where_it_stopped():
    arm, clock = FakeArm(), MockClock()
    driver, _, loop = _driven(arm, clock)
    grip = ManualCommandReceiver()
    driver.target_grip._bind(grip)
    stopped = _part_way_to_rest(arm, clock, loop)

    grip.push(1.0)
    _settle(loop)
    np.testing.assert_allclose(_joints(arm), stopped, atol=0.1)


def test_an_idle_park_turned_off_while_it_runs_holds_the_arm_where_it_stopped():
    arm, clock = FakeArm(), MockClock()
    driver, _, loop = _driven(arm, clock)
    switch = ManualCommandReceiver()
    driver.idle_park_on._bind(switch)
    switch.push(True)
    stopped = _part_way_to_rest(arm, clock, loop)

    switch.push(False)
    _settle(loop)
    np.testing.assert_allclose(_joints(arm), stopped, atol=0.1)


def test_a_ready_call_during_the_idle_park_takes_the_arm_home_at_once(world: pimm.World):
    arm, clock = FakeArm(), MockClock()
    driver, _, loop = _driven(arm, clock)
    caller = pimm.calls.ControlSystemCaller[None, None](driver)
    wire_call(world, caller, driver.ready)
    stopped = _part_way_to_rest(arm, clock, loop)

    home = caller(None)
    lowest = stopped[1]
    for _ in range(400):
        next(loop)
        lowest = min(lowest, _joints(arm)[1])
    home.result()
    assert lowest > stopped[1] - 0.1, 'the arm went on toward rest'
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)


def test_a_box_during_the_idle_park_is_refused_at_once_and_the_park_goes_on(world: pimm.World):
    arm, clock = FakeArm(), MockClock()
    driver, _, loop = _driven(arm, clock)
    caller = pimm.calls.ControlSystemCaller[WorkspaceBox | None, str | None](driver)
    wire_call(world, caller, driver.set_bounds)
    _part_way_to_rest(arm, clock, loop)

    bounds = caller(None)
    _settle(loop, 3)
    assert bounds.done(), 'the call is open while the park runs'
    assert not np.allclose(_joints(arm), np.zeros(ARM), atol=0.1), 'the arm is at rest before the answer'
    with pytest.raises(RuntimeError, match='moves'):
        bounds.result()
    _settle(loop)
    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=0.1)


def test_an_idle_park_that_the_link_drops_in_goes_on_to_rest_on_a_new_session():
    arm, clock = FakeArm(), MockClock()
    _, _, loop = _driven(arm, clock)
    _part_way_to_rest(arm, clock, loop)

    arm.frozen = True
    next(loop)  # the driver reads the last reading, which the test took
    clock.advance(trossen_driver._STALE_AFTER_S + 0.1)
    next(loop)
    clock.advance(trossen_driver._RECONNECT_AFTER_S + 0.01)
    next(loop)
    assert arm.sessions == 2
    arm.frozen = False
    _settle(loop)

    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=0.1)


def test_an_idle_park_that_a_joint_runs_too_fast_in_goes_on_to_rest_once_it_slows():
    arm, clock = FakeArm(), MockClock()
    _, _, loop = _driven(arm, clock)
    _part_way_to_rest(arm, clock, loop)

    arm.velocities = np.full(ARM, 10.0)
    _settle(loop, 3)
    arm.velocities = np.zeros(ARM)
    _settle(loop)

    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=0.1)


def test_an_arm_parks_once_and_a_ready_call_takes_it_home_again(world: pimm.World):
    arm, clock = FakeArm(), MockClock()
    driver, _, loop = _driven(arm, clock)
    caller = pimm.calls.ControlSystemCaller[None, None](driver)
    wire_call(world, caller, driver.ready)
    _settle(loop)
    _idle(clock, loop, IDLE_S)
    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=0.1)
    written = len(arm.goals)

    _idle(clock, loop, 2 * IDLE_S)
    assert len(arm.goals) == written

    home = caller(None)
    _answered(loop, home)
    home.result()
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)


def test_a_run_with_no_idle_time_does_not_park_the_arm():
    arm, clock = FakeArm(), MockClock()
    driver = trossen_driver.Robot('192.168.1.4', HOME.tolist(), park_after_idle_s=None, connect=lambda ip: arm)
    loop = driver.run(StopFlag(), clock)
    _settle(loop)

    _idle(clock, loop, 10 * IDLE_S)
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)


def test_a_ready_call_answers_once_the_arm_is_home_and_with_the_error_while_the_link_is_down(world):
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    caller = pimm.calls.ControlSystemCaller[None, None](driver)
    wire_call(world, caller, driver.ready)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)

    home = caller(None)
    _answered(loop, home)
    home.result()
    np.testing.assert_allclose(arm.get_robot_output().joint.arm.positions, HOME, atol=0.1)

    _reject_writes(arm, commands, loop)
    down = caller(None)
    _answered(loop, down)
    with pytest.raises(ConnectionError):
        down.result()


def test_a_ready_call_after_a_travel_home_that_stopped_short_travels_home_again_and_fails_until_it_arrives(world):
    arm = FakeArm()
    clock = MockClock()
    driver, _, loop = _driven(arm, clock)
    caller = pimm.calls.ControlSystemCaller[None, None](driver)
    wire_call(world, caller, driver.ready)
    for _ in range(5):  # the arm is on its way home
        next(loop)
    arm.blocked = True
    clock.advance(trossen_pace.MOVE_TIMEOUT_S + 1)
    next(loop)

    short = caller(None)
    for _ in range(5):  # the call sends the arm home again
        next(loop)
    assert not short.done()
    clock.advance(trossen_pace.MOVE_TIMEOUT_S + 1)  # and that travel times out too
    _answered(loop, short)
    with pytest.raises(RuntimeError, match='short of'):
        short.result()

    arm.blocked = False
    home = caller(None)
    _answered(loop, home)
    home.result()
    np.testing.assert_allclose(arm.get_robot_output().joint.arm.positions, HOME, atol=0.1)


def test_a_ready_call_while_a_joint_runs_too_fast_on_the_way_home_answers_with_the_error(world):
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    caller = pimm.calls.ControlSystemCaller[None, None](driver)
    wire_call(world, caller, driver.ready)
    for _ in range(5):  # the arm is on its way home
        next(loop)
    arm.velocities = np.full(ARM, 10.0)

    fast = caller(None)
    _answered(loop, fast, ticks=20)
    with pytest.raises(RuntimeError, match='too fast'):
        fast.result()


def test_a_ready_call_whose_travel_home_a_joint_runs_too_fast_in_answers_with_the_error(world):
    arm = FakeArm()
    clock = MockClock()
    driver, _, loop = _driven(arm, clock)
    caller = pimm.calls.ControlSystemCaller[None, None](driver)
    wire_call(world, caller, driver.ready)
    for _ in range(5):  # the arm is on its way home
        next(loop)
    arm.blocked = True
    clock.advance(trossen_pace.MOVE_TIMEOUT_S + 1)
    next(loop)
    arm.blocked = False

    fast = caller(None)
    for _ in range(5):  # the call sends the arm home again
        next(loop)
    arm.velocities = np.full(ARM, 10.0)
    _answered(loop, fast, ticks=20)
    with pytest.raises(RuntimeError, match='too fast'):
        fast.result()


def test_a_ready_call_fails_while_the_joint_limits_hold_the_arm_short_of_home(world):
    arm = FakeArm()
    past_the_limit = [10.0, *HOME[1:]]
    driver = trossen_driver.Robot('192.168.1.4', past_the_limit, connect=lambda ip: arm)
    caller = pimm.calls.ControlSystemCaller[None, None](driver)
    wire_call(world, caller, driver.ready)
    loop = driver.run(StopFlag(), MockClock())

    short = caller(None)
    _answered(loop, short)
    with pytest.raises(RuntimeError, match='short of'):
        short.result()


def test_a_sync_grip_answers_once_the_fingers_read_back_at_it(world):
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    caller = pimm.calls.ControlSystemCaller[float, None](driver)
    wire_call(world, caller, driver.sync_grip)
    _homed(loop)

    answer = caller(0.0)
    next(loop)
    assert not answer.done(), 'the fingers had not travelled yet'
    for _ in range(400):
        if answer.done():
            break
        next(loop)
    answer.result()

    assert arm.gripper_goals[-1] == pytest.approx(GRIP_OPEN_M)


def test_a_sync_grip_fails_at_its_deadline_while_every_new_session_fails(world):
    """The grip deadline runs on the link-down path, so the asker hears back with no session to fail it."""
    arm = FakeArm()
    clock = MockClock()
    driver, _, loop = _driven(arm, clock)
    caller = pimm.calls.ControlSystemCaller[float, None](driver)
    wire_call(world, caller, driver.sync_grip)
    _homed(loop)

    answer = caller(0.0)
    next(loop)
    assert not answer.done(), 'the fingers had not travelled yet'
    arm.write_raises = trossen_driver.trossen_arm.RuntimeError('Broken pipe')
    arm.configure_raises = trossen_driver.trossen_arm.RuntimeError('Network is unreachable')
    for _ in range(4):
        next(loop)
    assert not answer.done()

    clock.advance(_GRIP_TIMEOUT_S + 0.01)
    next(loop)

    with pytest.raises(TimeoutError):
        answer.result()


def test_a_slower_move_speed_plans_a_longer_move_and_waits_longer_before_it_gives_up(world: pimm.World):
    arm, clock = FakeArm(), MockClock()
    driver, _, loop = _driven(arm, clock, pace=trossen_pace.PaceLimits(move_speed=0.3))
    _, move = _callers(world, driver)
    _homed(loop)

    arm.blocked = True
    answer = move(command.JointPosition(HOME + np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0])))
    next(loop)
    assert arm.goal_times[-1] == pytest.approx(4.0)
    clock.advance(trossen_pace.MOVE_TIMEOUT_S + 1)
    _settle(loop, 3)
    assert not answer.done()

    clock.advance(trossen_pace.MOVE_TIMEOUT_S)
    _answered(loop, answer)
    with pytest.raises(TimeoutError):
        answer.result()


def _power_off(arm: FakeArm, clock: MockClock, loop: Iterator[pimm.Command]) -> None:
    """Power the arm off by hand, as a person does for an arm that holds short of rest, and run the loop to its end."""
    arm.frozen = True
    next(loop)
    clock.advance(trossen_driver._STALE_AFTER_S + 0.1)
    _drain(loop)


def test_a_move_the_world_stops_under_is_handed_back_to_its_asker(world):
    arm = FakeArm()
    clock = MockClock()
    stop = StopFlag()
    driver, _, loop = _driven(arm, clock, stop=stop)
    caller = pimm.calls.ControlSystemCaller[command.CommandType, None](driver)
    wire_call(world, caller, driver.sync_move)
    _homed(loop)

    arm.blocked = True  # it never reaches the target, so the move is still in flight when the run ends
    answer = caller(command.JointPosition(JOGGED))
    next(loop)
    stop.stopped = True
    next(loop)  # the run leaves its loop and starts resting the arm
    clock.advance(trossen_pace.MOVE_TIMEOUT_S + 1)  # an arm that cannot move cannot be rested either
    _settle(loop, 5)
    assert answer.done()
    _power_off(arm, clock, loop)
    with pytest.raises(MoveAbandoned):
        answer.result()


def _resting(arm: FakeArm) -> np.ndarray:
    return np.asarray(arm.get_robot_output().joint.arm.positions)


def test_a_park_that_starts_with_a_joint_running_too_fast_sends_no_goal_until_it_slows():
    """A goal to an arm with a joint that runs too fast drives it on at speed: the arm holds where it reads."""
    arm = FakeArm()
    stop = StopFlag()
    _, _, loop = _driven(arm, stop=stop)
    _homed(loop)
    arm.velocities = np.full(ARM, 10.0)
    next(loop)  # the run reads the fast joint and stands down
    arm.goals.clear()

    stop.stopped = True
    for _ in range(5):
        next(loop)
    assert all(np.allclose(goal[:ARM], HOME, atol=0.05) for goal in arm.goals), 'no goal goes towards rest'

    arm.velocities = np.zeros(ARM)
    _drain(loop)
    np.testing.assert_allclose(_resting(arm), np.zeros(ARM), atol=0.1)


def test_a_park_that_a_joint_runs_too_fast_in_is_tried_again_before_the_arm_goes_idle():
    """Idle anywhere but rest, the arm falls, so a park that stands down for a fast joint goes on once it slows."""
    arm = FakeArm()
    stop = StopFlag()
    _, _, loop = _driven(arm, stop=stop)
    _homed(loop)

    stop.stopped = True
    for _ in range(5):  # the run is on its way to rest
        next(loop)
    arm.velocities = np.full(ARM, 10.0)
    for _ in range(3):
        next(loop)
    arm.velocities = np.zeros(ARM)
    _drain(loop)

    np.testing.assert_allclose(_resting(arm), np.zeros(ARM), atol=0.1)
    assert arm.mode is trossen_driver.trossen_arm.Mode.idle


def test_a_park_that_the_link_drops_in_is_tried_again_on_a_new_session():
    arm = FakeArm()
    clock = MockClock()
    stop = StopFlag()
    _, _, loop = _driven(arm, clock, stop=stop)
    _homed(loop)

    stop.stopped = True
    for _ in range(5):  # the run is on its way to rest
        next(loop)
    arm.frozen = True
    clock.advance(trossen_driver._STALE_AFTER_S + 0.1)
    next(loop)
    clock.advance(trossen_driver._RECONNECT_AFTER_S + 0.01)
    next(loop)
    arm.frozen = False
    _drain(loop)

    assert arm.sessions == 2
    np.testing.assert_allclose(_resting(arm), np.zeros(ARM), atol=0.1)
    assert arm.mode is trossen_driver.trossen_arm.Mode.idle


def test_a_park_that_stays_blocked_holds_the_arm_until_its_link_drops():
    """Let go away from rest, the arm falls: the run holds it where it stopped until a person powers it off."""
    arm = FakeArm()
    clock = MockClock()
    stop = StopFlag()
    _, _, loop = _driven(arm, clock, stop=stop)
    _homed(loop)

    arm.blocked = True
    stop.stopped = True
    next(loop)
    clock.advance(2 * trossen_pace.MOVE_TIMEOUT_S + 1)
    _settle(loop, 600)

    assert arm.mode is trossen_driver.trossen_arm.Mode.position, 'the run holds the arm, and does not let it go'
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)

    _power_off(arm, clock, loop)
    assert arm.cleaned_up


def test_a_run_that_ends_on_a_dead_link_still_gives_the_handle_back():
    """Setting the arm idle is what the run tries last, and an arm it cannot reach must not end it badly."""
    arm = FakeArm()
    clock = MockClock()
    stop = StopFlag()
    _, _, loop = _driven(arm, clock, stop=stop)
    _homed(loop)

    arm.write_raises = trossen_driver.trossen_arm.RuntimeError('Connection reset by peer')
    stop.stopped = True
    next(loop)
    clock.advance(2 * trossen_pace.MOVE_TIMEOUT_S + 1)  # the park is tried again until this runs out
    _drain(loop)

    assert arm.cleaned_up


def test_an_arm_running_past_a_joint_limit_is_left_alone_until_it_slows():
    """Past its limit the controller faults and drops the arm, so the driver stops driving before that."""
    arm = FakeArm()
    driver, states, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)

    arm.velocities = np.array([0.0, 0.0, 0.0, 0.0, 9.0, 0.0])  # joint 4 stops at 9.4248 rad/s
    commands.push(command.JointPosition(JOGGED))
    for _ in range(5):
        next(loop)

    assert states.emitted[-1][1].status == RobotStatus.ERROR
    np.testing.assert_allclose(_held(arm), states.emitted[-1][1].q, atol=1e-3)

    arm.velocities = np.zeros(6)
    commands.push(command.JointPosition(JOGGED))
    _settle(loop)
    np.testing.assert_allclose(_held(arm), JOGGED, atol=1e-6)


# --- Cartesian, which the driver solves itself ---


def _ee(states: RecordingEmitter) -> geom.Transform3D:
    return states.emitted[-1][1].ee_pose


# The tool frame of the SDK, the URDF's ``ee_gripper_link``, as the controller reported it on the arm at rest
TOOL_AT_REST = np.array([0.2537, 0.0, 0.1635])
# rules-allow: hardcoded-keys — the tool frame link of the vendored URDF is this test's input, not a shared name
TOOL_LINK = 'ee_gripper_link'


def test_the_pose_that_goes_out_is_at_gripper_on_the_tool_frame_the_controller_reports():
    arm = FakeArm()
    _, states, loop = _driven(arm)
    tool_in_gripper = frame_transform(bundled_trossen_model()[roboarm_keys.URDF], GRIPPER_SITE, TOOL_LINK)

    next(loop)

    np.testing.assert_allclose((_ee(states) * tool_in_gripper).translation, TOOL_AT_REST, atol=5e-4)


def test_a_streamed_cartesian_command_takes_the_end_effector_there():
    arm = FakeArm()
    driver, states, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    target = geom.Transform3D(_ee(states).translation + np.array([0.0, 0.04, -0.03]), _ee(states).rotation)

    for _ in range(60):  # the target is held, as a teleoperator holds one
        commands.push(command.CartesianPosition(target))
        _settle(loop, 10)

    np.testing.assert_allclose(_ee(states).translation, target.translation, atol=2e-3)


def test_a_cartesian_delta_composes_onto_the_pose_the_joints_put_the_arm_at():
    arm = FakeArm()
    driver, states, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    started = _ee(states).translation.copy()

    commands.push(command.CartesianDelta(geom.Transform3D(np.array([0.0, 0.01, 0.0]))))
    _settle(loop)

    np.testing.assert_allclose(_ee(states).translation, started + np.array([0.0, 0.01, 0.0]), atol=2e-3)


def test_an_arm_records_the_rotor_and_driver_temperature_of_each_motor():
    arm = FakeArm([*JOGGED, 0.0])  # the fingers closed
    arm.rotor_temperatures = np.arange(30.0, 37.0)
    arm.driver_temperatures = np.arange(40.0, 47.0)
    _, states, loop = _driven(arm)

    next(loop)

    state = states.emitted[-1][1]
    recorded = Serializers.robot_state(state)
    np.testing.assert_array_equal(recorded[keys.MOTOR_TEMP_ROTOR_SUFFIX], arm.rotor_temperatures)
    np.testing.assert_array_equal(recorded[keys.MOTOR_TEMP_MOS_SUFFIX], arm.driver_temperatures)
    np.testing.assert_allclose(state.q, JOGGED, atol=1e-6)


def test_an_arm_records_the_effort_of_its_gripper():
    arm = FakeArm()
    arm.gripper_effort = -3.5
    _, states, loop = _driven(arm)

    next(loop)

    state = states.emitted[-1][1]
    assert state.gripper_effort == pytest.approx(-3.5)
    assert Serializers.robot_state(state)[keys.GRIPPER_EFFORT_SUFFIX] == pytest.approx(-3.5)


RECHECK_S = 60.0  # how long a hot Trossen arm cools before a ready call reads its motors again, by default
IDLE = trossen_driver.trossen_arm.Mode.idle
POSITION = trossen_driver.trossen_arm.Mode.position


def _heat(arm: FakeArm, celsius: float) -> None:
    """Warm the rotor of the joint_3 motor to ``celsius``, with each other reading at 30 C."""
    arm.rotor_temperatures = np.full(7, 30.0)
    arm.rotor_temperatures[3] = celsius


def _callers(world: pimm.World, driver: trossen_driver.Robot):
    ready = pimm.calls.ControlSystemCaller[None, None](driver)
    wire_call(world, ready, driver.ready)
    move = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](driver)
    wire_call(world, move, driver.sync_move)
    return ready, move


def test_a_motor_at_its_stop_level_parks_the_arm_at_rest_and_sets_it_idle_with_an_overheat_fault():
    arm = FakeArm()
    _, states, loop = _driven(arm)
    _homed(loop)

    _heat(arm, 80.0)
    _settle(loop)

    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=0.1)
    assert arm.mode is IDLE
    fault = states.emitted[-1][1]
    assert isinstance(fault, DeviceFault) and fault.kind is FaultKind.OVERHEAT
    assert 'the joint_3 motor reads rotor 80 C, at or above its stop level 80 C' in str(fault)


def test_a_hot_arm_refuses_each_move_and_a_ready_call_takes_it_home_once_each_motor_reads_below_the_resume_level(
    world: pimm.World,
):
    arm, clock = FakeArm(), MockClock()
    driver, _, loop = _driven(arm, clock)
    ready, move = _callers(world, driver)
    _homed(loop)
    _heat(arm, 80.0)
    _settle(loop)

    refused = move(command.JointPosition(JOGGED))
    _answered(loop, refused)
    with pytest.raises(DeviceFault):
        refused.result()

    _heat(arm, 61.0)
    early = ready(None)
    _settle(loop)
    assert not early.done()  # the motors cool for RECHECK_S before a call reads them
    clock.advance(RECHECK_S)
    _answered(loop, early)
    with pytest.raises(DeviceFault, match='the resume level 60 C'):
        early.result()
    _settle(loop)  # the session parks the arm at rest, then lets it go
    assert arm.mode is IDLE

    _heat(arm, 59.0)
    clock.advance(RECHECK_S)
    home = ready(None)
    _answered(loop, home, ticks=1000)
    home.result()
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)
    assert arm.mode is POSITION


def test_an_arm_that_opens_warm_cools_idle_at_rest_before_a_ready_call_takes_it_home(world: pimm.World):
    arm, clock = FakeArm(), MockClock()
    _heat(arm, 65.0)
    driver, _, loop = _driven(arm, clock)
    ready, _ = _callers(world, driver)
    _settle(loop)
    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=0.1)
    assert arm.mode is IDLE

    _heat(arm, 40.0)
    clock.advance(RECHECK_S)
    home = ready(None)
    _answered(loop, home, ticks=1000)
    home.result()
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)


def test_power_off_sets_the_arm_idle_at_rest_with_no_fault_and_takes_it_home_once_off(world: pimm.World):
    arm = FakeArm()
    driver, states, loop = _driven(arm)
    _, move = _callers(world, driver)
    switch = ManualCommandReceiver()
    driver.power_off._bind(switch)
    _homed(loop)

    switch.push(True)
    _settle(loop)
    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=0.1)
    assert arm.mode is IDLE
    refused = move(command.JointPosition(JOGGED))
    _answered(loop, refused)
    with pytest.raises(RuntimeError, match='power_off'):
        refused.result()
    assert not any(isinstance(state, DeviceFault) for _, state in states.emitted)

    switch.push(False)
    _settle(loop, 1000)
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)
    assert arm.mode is POSITION


def test_a_run_that_stops_while_the_arm_cools_refuses_each_waiting_call_and_leaves_the_arm_idle_at_rest(
    world: pimm.World,
):
    arm, stop = FakeArm(), StopFlag()
    driver, _, loop = _driven(arm, stop=stop)
    ready, _ = _callers(world, driver)
    _homed(loop)
    _heat(arm, 80.0)
    _settle(loop)
    waiting = ready(None)
    _settle(loop, 5)

    stop.stopped = True
    _drain(loop)

    with pytest.raises(DeviceFault):
        waiting.result()
    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=0.1)
    assert arm.mode is IDLE


def test_a_run_that_opens_with_power_off_on_keeps_the_arm_idle_at_rest():
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    switch = ManualCommandReceiver()
    driver.power_off._bind(switch)
    switch.push(True)

    farthest = 0.0
    for _ in range(400):
        next(loop)
        farthest = max(farthest, float(np.max(np.abs(_joints(arm)))))

    assert farthest < 0.1
    assert arm.mode is not POSITION


def test_an_arm_still_warm_when_power_off_turns_off_cools_at_rest_with_an_overheat_fault():
    arm = FakeArm()
    driver, states, loop = _driven(arm)
    switch = ManualCommandReceiver()
    driver.power_off._bind(switch)
    _homed(loop)
    switch.push(True)
    _settle(loop)

    _heat(arm, 65.0)
    switch.push(False)
    _settle(loop)

    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=0.1)
    assert arm.mode is IDLE
    fault = states.emitted[-1][1]
    assert isinstance(fault, DeviceFault) and fault.kind is FaultKind.OVERHEAT


def test_an_arm_that_cools_closes_its_session_and_a_ready_call_opens_a_new_one(world: pimm.World):
    arm, clock, opens = FakeArm(), MockClock(), []

    def connect(ip: str) -> FakeArm:
        opens.append(ip)
        return arm

    driver = trossen_driver.Robot('192.168.1.4', HOME.tolist(), connect=connect)
    loop = _at_rate(driver.run(StopFlag(), clock), clock)
    ready, _ = _callers(world, driver)
    _homed(loop)
    _heat(arm, 80.0)
    _settle(loop)
    assert arm.cleaned_up and arm.mode is IDLE
    assert len(opens) == 1

    _heat(arm, 40.0)
    clock.advance(RECHECK_S)
    home = ready(None)
    _answered(loop, home, ticks=1000)
    home.result()
    assert len(opens) == 2
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)


def test_a_ready_call_that_reopens_an_arm_whose_controller_does_not_answer_gets_the_error(world: pimm.World):
    arm, clock, opens = FakeArm(), MockClock(), []

    def connect(ip: str) -> FakeArm:
        opens.append(ip)
        if len(opens) > 1:
            raise ConnectionError(f'no answer from the arm at {ip}')
        return arm

    driver = trossen_driver.Robot('192.168.1.4', HOME.tolist(), connect=connect)
    loop = _at_rate(driver.run(StopFlag(), clock), clock)
    ready, _ = _callers(world, driver)
    _homed(loop)
    _heat(arm, 80.0)
    _settle(loop)

    _heat(arm, 40.0)
    clock.advance(RECHECK_S)
    home = ready(None)
    with pytest.raises(ConnectionError):
        _settle(loop, 1000)

    assert home.done()
    with pytest.raises(ConnectionError, match='no answer'):
        home.result()


def test_an_arm_that_power_off_cannot_park_holds_where_it_stopped_with_an_error_state():
    arm, clock = FakeArm(), MockClock()
    driver, states, loop = _driven(arm, clock)
    switch = ManualCommandReceiver()
    driver.power_off._bind(switch)
    _homed(loop)

    arm.blocked = True
    switch.push(True)
    next(loop)
    clock.advance(trossen_pace.MOVE_TIMEOUT_S + 1)
    _settle(loop, 5)

    assert arm.mode is not IDLE, 'an arm short of rest is held, not let go'
    assert states.emitted[-1][1].status == RobotStatus.ERROR


def test_an_arm_that_stops_hot_short_of_rest_holds_where_it_stopped():
    arm, clock = FakeArm(), MockClock()
    _, _, loop = _driven(arm, clock)
    _homed(loop)

    arm.blocked = True
    _heat(arm, 80.0)
    next(loop)
    clock.advance(trossen_pace.MOVE_TIMEOUT_S + 1)
    _settle(loop)

    assert arm.mode is POSITION
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)


def test_an_arm_that_opens_warm_away_from_rest_parks_at_rest_before_it_goes_idle():
    arm = FakeArm(position=np.append(JOGGED, 0.0))
    _heat(arm, 65.0)
    _, states, loop = _driven(arm)

    _settle(loop, 600)

    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=0.1)
    assert arm.mode is IDLE
    fault = states.emitted[-1][1]
    assert isinstance(fault, DeviceFault) and fault.kind is FaultKind.OVERHEAT


class Stop(StrEnum):
    """A condition that stops each move of the arm."""

    OVERHEAT = 'overheat'
    POWER_OFF = 'power_off'
    STOP_REQUEST = 'stop request'


def _raise(stop: Stop, arm: FakeArm, power_off: ManualCommandReceiver, flag: StopFlag) -> None:
    match stop:
        case Stop.OVERHEAT:
            _heat(arm, 80.0)
        case Stop.POWER_OFF:
            power_off.push(True)
        case Stop.STOP_REQUEST:
            flag.stopped = True


@pytest.mark.parametrize('stop', [Stop.POWER_OFF, Stop.OVERHEAT])
def test_a_ready_call_on_the_tick_the_arm_must_stop_leaves_a_parked_arm_at_rest(world: pimm.World, stop: Stop):
    arm, clock, flag = FakeArm(), MockClock(), StopFlag()
    driver, _, loop = _driven(arm, clock, flag)
    ready, _ = _callers(world, driver)
    switch = ManualCommandReceiver()
    driver.power_off._bind(switch)
    _settle(loop)
    _idle(clock, loop, IDLE_S)  # the idle park takes the arm to rest

    _raise(stop, arm, switch, flag)
    ready(None)
    farthest = 0.0
    for _ in range(400):
        next(loop)
        farthest = max(farthest, float(np.max(np.abs(_joints(arm)))))

    assert farthest < 0.1
    assert arm.mode is IDLE


FAR = HOME + np.array([1.5, 0.0, 0.0, 0.0, 0.0, 0.0])  # farther from rest than home is


class Move(StrEnum):
    """A move of the arm: each travel the driver makes on its own, and each move a caller asks for."""

    OPEN_HOME = 'open home'
    READY_HOME = 'ready home'
    COOL_DOWN_RETURN = 'cool-down return'
    IDLE_PARK = 'idle park'
    STREAMED = 'streamed move'
    BLOCKING = 'blocking move'


@pytest.mark.parametrize('stop', list(Stop))
@pytest.mark.parametrize('move', list(Move))
def test_a_stop_condition_in_any_move_turns_the_arm_back_to_rest_and_sets_it_idle(
    world: pimm.World, move: Move, stop: Stop
):
    arm, clock, flag = FakeArm(), MockClock(), StopFlag()
    driver, _, loop = _driven(arm, clock, flag)
    ready, sync_move = _callers(world, driver)
    commands, switch = ManualCommandReceiver(), ManualCommandReceiver()
    driver.commands._bind(commands)
    driver.power_off._bind(switch)
    if move is not Move.OPEN_HOME:
        _settle(loop)
    match move:
        case Move.READY_HOME:
            _idle(clock, loop, IDLE_S)
            ready(None)
        case Move.COOL_DOWN_RETURN:
            _heat(arm, 80.0)
            _settle(loop)
            _heat(arm, 40.0)
            clock.advance(RECHECK_S)
            ready(None)
        case Move.IDLE_PARK:
            clock.advance(IDLE_S)
        case Move.STREAMED:
            commands.push(command.JointPosition(FAR))
        case Move.BLOCKING:
            sync_move(command.JointPosition(FAR))
    _settle(loop, 15)  # the arm is on its way

    reached = float(np.linalg.norm(_joints(arm)))
    _raise(stop, arm, switch, flag)
    farthest = reached
    for _ in range(600):
        try:
            next(loop)
        except StopIteration:
            break
        farthest = max(farthest, float(np.linalg.norm(_joints(arm))))

    assert farthest < reached + 0.1  # a tick or two of the travel, and no more
    np.testing.assert_allclose(_joints(arm), np.zeros(ARM), atol=0.1)
    assert arm.mode is IDLE


@pytest.mark.parametrize('park_stops_short', [False, True], ids=['park arrives', 'park stops short'])
def test_each_state_from_an_overheat_to_the_reopen_carries_the_overheat_fault(
    world: pimm.World, park_stops_short: bool
):
    arm, clock = FakeArm(), MockClock()
    driver, states, loop = _driven(arm, clock)
    ready, _ = _callers(world, driver)
    switch = ManualCommandReceiver()
    driver.power_off._bind(switch)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    commands.push(command.JointPosition(FAR))
    _settle(loop, 15)
    arm.blocked = park_stops_short
    before = len(states.emitted)

    _heat(arm, 80.0)
    _settle(loop)  # the park, or the hold where it stopped
    clock.advance(RECHECK_S / 2)
    _settle(loop)  # the cool-down
    switch.push(True)
    _settle(loop)  # the power_off hold
    switch.push(False)
    _settle(loop)

    after = [state for _, state in states.emitted[before:]]
    assert after
    assert all(isinstance(state, DeviceFault) and state.kind is FaultKind.OVERHEAT for state in after)


def test_a_recover_call_on_an_arm_with_no_fault_answers_cleared_once_the_arm_is_home(world: pimm.World):
    arm = FakeArm()
    driver, _, loop = _driven(arm)
    recover = pimm.calls.ControlSystemCaller[None, RecoveryOutcome](driver)
    wire_call(world, recover, driver.recover)

    cleared = recover(None)
    _answered(loop, cleared, ticks=1000)

    assert cleared.result() is RecoveryOutcome.CLEARED
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)


def test_a_recover_call_after_a_move_that_timed_out_answers_cleared_only_once_the_arm_is_home(world: pimm.World):
    arm, clock = FakeArm(), MockClock()
    driver, states, loop = _driven(arm, clock)
    _, move = _callers(world, driver)
    recover = pimm.calls.ControlSystemCaller[None, RecoveryOutcome](driver)
    wire_call(world, recover, driver.recover)
    _homed(loop)
    arm.blocked = True
    timed_out = move(command.JointPosition(JOGGED))
    next(loop)
    clock.advance(trossen_pace.MOVE_TIMEOUT_S + 1)
    _answered(loop, timed_out)
    with pytest.raises(TimeoutError):
        timed_out.result()
    assert states.emitted[-1][1].status == RobotStatus.ERROR

    arm.blocked = False
    cleared = recover(None)
    _answered(loop, cleared, ticks=1000)

    assert cleared.result() is RecoveryOutcome.CLEARED
    np.testing.assert_allclose(_joints(arm), HOME, atol=0.1)
    next(loop)
    assert states.emitted[-1][1].status != RobotStatus.ERROR


# An arm base in the world frame: off the origin, and a quarter turn about z
MOUNT = geom.Transform3D(np.array([0.3, 0.305, 0.3]), geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.pi / 2])))


def test_a_mounted_arm_states_its_pose_in_the_world_frame():
    _, at_base, loop = _driven(FakeArm())
    _, mounted, mounted_loop = _driven(FakeArm(), base_pose=MOUNT)

    next(loop)
    next(mounted_loop)

    world = MOUNT * _ee(at_base)
    np.testing.assert_allclose(_ee(mounted).translation, world.translation, atol=1e-6)
    np.testing.assert_allclose(_ee(mounted).rotation.as_rotation_matrix, world.rotation.as_rotation_matrix, atol=1e-6)


def test_a_mounted_arm_takes_a_streamed_pose_in_the_world_frame():
    driver, states, loop = _driven(FakeArm(), base_pose=MOUNT)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    target = geom.Transform3D(_ee(states).translation + np.array([0.0, 0.04, -0.03]), _ee(states).rotation)

    for _ in range(60):
        commands.push(command.CartesianPosition(target))
        _settle(loop, 10)

    np.testing.assert_allclose(_ee(states).translation, target.translation, atol=2e-3)


def test_a_mounted_arm_moves_a_delta_along_the_world_axes():
    driver, states, loop = _driven(FakeArm(), base_pose=MOUNT)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    started = _ee(states).translation.copy()

    commands.push(command.CartesianDelta(geom.Transform3D(np.array([0.0, 0.01, 0.0]))))
    _settle(loop)

    np.testing.assert_allclose(_ee(states).translation, started + np.array([0.0, 0.01, 0.0]), atol=2e-3)


def test_a_delta_longer_than_one_step_is_walked_the_whole_way():
    """A delta is consumed once, and it asks for a travel: paced to a step a tick, the rest of it would
    have nowhere to live and the arm would stop a step in."""
    arm = FakeArm()
    driver, states, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    started = _ee(states).translation.copy()
    travel = np.array([0.0, 0.05, 0.0])  # more than three times `_MAX_STEP_M`
    assert np.linalg.norm(travel) > trossen_driver._MAX_STEP_M

    commands.push(command.CartesianDelta(geom.Transform3D(travel)))
    _settle(loop)  # nothing else is streamed at the arm

    np.testing.assert_allclose(_ee(states).translation, started + travel, atol=2e-3)


def test_a_pose_the_stream_stops_at_holds_the_arm_a_step_in():
    """A pose says where the arm is wanted now, and the next one supersedes it. An arm whose stream stops
    holds where it stands rather than finishing a travel nobody is asking for any more."""
    arm = FakeArm()
    driver, states, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    started = _ee(states).translation.copy()

    commands.push(command.CartesianPosition(geom.Transform3D(started + np.array([0.0, 0.05, 0.0]))))
    _settle(loop)  # the stream stops after that one pose

    assert np.linalg.norm(_ee(states).translation - started) < trossen_driver._MAX_STEP_M + 2e-3


def test_a_cartesian_target_out_of_reach_is_solved_one_step_at_a_time():
    """A teleoperator reaching past the arm asks for a target that runs away from it."""
    arm = FakeArm()
    driver, states, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    started = _ee(states).translation.copy()

    commands.push(command.CartesianPosition(geom.Transform3D(started + np.array([0.0, 5.0, 0.0]))))
    next(loop)

    step = np.linalg.norm(_ee(states).translation - started)
    assert step < trossen_driver._MAX_STEP_M + 1e-6


def test_a_pose_streamed_after_a_joint_move_steps_from_where_the_joints_put_the_arm(world):
    """The rig is readied by a joint move between episodes, and a Cartesian step measured from the pose the
    stream asked for before it would drive the arm back towards the last episode's target."""
    arm = FakeArm()
    driver, states, loop = _driven(arm)
    caller = pimm.calls.ControlSystemCaller[command.CommandType, None](driver)
    wire_call(world, caller, driver.sync_move)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)

    away = geom.Transform3D(_ee(states).translation + np.array([0.0, 0.06, 0.0]), _ee(states).rotation)
    for _ in range(40):  # a teleoperator drives the arm away from home
        commands.push(command.CartesianPosition(away))
        _settle(loop, 10)

    answer = caller(command.JointPosition(HOME))
    for _ in range(400):
        if answer.done():
            break
        next(loop)
    answer.result()
    _settle(loop)  # the arm takes up the last of the travel with nothing streamed at it
    homed = _ee(states).translation.copy()

    commands.push(command.CartesianPosition(_ee(states)))  # asked to stand where it now is
    _settle(loop, 20)

    np.testing.assert_allclose(_ee(states).translation, homed, atol=2e-3)


def test_an_arm_that_runs_too_fast_tells_the_move_it_was_making(world):
    """Standing down holds the arm where it reads, and a move in flight refuses every request that could
    send its target again -- so nothing would finish it and its asker would wait out the deadline."""
    arm = FakeArm()
    clock = MockClock()
    driver, _, loop = _driven(arm, clock)
    caller = pimm.calls.ControlSystemCaller[command.CommandType, None](driver)
    wire_call(world, caller, driver.sync_move)
    _homed(loop)

    answer = caller(command.JointPosition(JOGGED))
    next(loop)
    arm.velocities = np.full(6, 10.0)  # past every joint's limit
    next(loop)

    assert clock.now() < trossen_pace.MOVE_TIMEOUT_S, 'the move waited out its deadline'
    with pytest.raises(RuntimeError, match='ran too fast'):
        answer.result()


class SaggingArm(FakeArm):
    """The arm's fake, holding itself up with a following error, as the real one does.

    The joints settle a fixed distance short of every goal. The values are what the arm at the rig reads
    against what it was asked for at the nominal pose.
    """

    DROOP = np.array([0.0, 0.071, -0.064, -0.051, 0.0, 0.0])

    def _servo(self) -> None:
        super()._servo()
        if self.goals:
            settled = np.append(np.asarray(self.goals[-1])[:ARM] + SaggingArm.DROOP, self._position[ARM])
            self._position = self._position + 0.1 * (settled - self._position)


def test_a_streamed_turn_is_walked_the_whole_way_by_an_arm_that_sags():
    """A teleoperator turns the end effector over many ticks, and the setpoint moves a fraction of a degree
    in each: the turn arrives however many that takes, on an arm holding itself up with a following error."""
    arm = SaggingArm(position=np.append(HOME, 0.0))
    driver, states, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    here = _ee(states)
    asked = geom.Transform3D(
        here.translation, geom.Rotation.from_rotvec(np.array([0.0, np.radians(30), 0.0])) * here.rotation
    )

    for _ in range(1500):  # a teleoperator's stream: the same target, tick after tick
        commands.push(command.CartesianPosition(asked))
        next(loop)

    turned = np.degrees(np.linalg.norm((here.rotation.inv * _ee(states).rotation).as_rotvec))
    assert turned > 25, turned


@pytest.mark.parametrize(
    'zero',
    [command.JointDelta(np.zeros(ARM)), command.CartesianDelta(geom.Transform3D.identity)],
    ids=['joint', 'cartesian'],
)
def test_a_zero_delta_streamed_to_an_arm_that_sags_holds_its_command(zero):
    """The arm settles short of each command under gravity, so a delta composed onto the joints it reads would
    lower the command by that sag each tick and walk the arm down while the operator holds still."""
    arm = SaggingArm(position=np.append(HOME, 0.0))
    driver, _, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop, ticks=300)
    held = _held(arm).copy()

    for _ in range(300):
        commands.push(zero)
        next(loop)

    np.testing.assert_allclose(_held(arm), held, atol=1e-6)


def test_a_sync_move_to_a_pose_is_answered_like_any_other(world):
    """A pose says which joints reach it once the driver solves for them, so a caller may wait on one.

    Arrival is judged from the joints, within the following error the controller says it allows. The arm
    carries that error holding itself up, so the tolerance cannot be tighter — and at half a metre of
    reach it is centimetres at the end effector, which is why the pose is only checked that closely.
    """
    arm = FakeArm()
    driver, states, loop = _driven(arm)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)
    caller = pimm.calls.ControlSystemCaller[command.CommandType, None](driver)
    wire_call(world, caller, driver.sync_move)
    # Further than a streamed target is ever paced to, so a move that only stepped once would fall short
    target = geom.Transform3D(_ee(states).translation + np.array([0.0, 0.05, -0.04]), _ee(states).rotation)

    answer = caller(command.CartesianPosition(target))
    for _ in range(400):
        if answer.done():
            break
        next(loop)
    answer.result()

    np.testing.assert_allclose(_ee(states).translation, target.translation, atol=6e-2)


def test_a_stream_of_poses_the_arm_cannot_follow_says_so_once(caplog, monkeypatch):
    """The pose differs every tick and the fault that refuses it does not, so one complaint stands for all."""
    arm = FakeArm()
    clock = MockClock()
    driver, _, loop = _driven(arm, clock)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    _homed(loop)

    def refused(*_args, **_kwargs) -> np.ndarray:
        raise ValueError('out of reach')

    monkeypatch.setattr(TrossenKinematics, 'follow', refused)
    for tick in range(5):
        commands.push(command.CartesianPosition(geom.Transform3D(np.array([0.4, 0.001 * tick, 0.2]))))
        next(loop)
        clock.advance(1.0 / trossen_driver._HZ)

    assert caplog.text.count('not applied') == 1


GRIP_TOLERANCE_M = 0.004  # how far past its joint range the controller lets the gripper read before it faults


@pytest.mark.parametrize('reading', [-0.0001, GRIP_TRAVEL_M + 0.0034])
def test_an_arm_reading_within_the_tolerance_past_a_joint_range_takes_control_with_no_complaint(
    caplog: pytest.LogCaptureFixture, reading: float
):
    """The controller faults only past a range padded by its position tolerance: the fingers read a shade below zero
    when closed, and past their upper limit after an open that overshoots."""
    arm = FakeArm(position=np.append(np.zeros(6), reading))

    _, states, loop = _driven(arm)
    _homed(loop)

    assert 'joint 6 reads' not in caplog.text
    assert states.emitted[-1][1].status == RobotStatus.AVAILABLE


class FingerLog(FakeArm):
    """Records every finger joint position the driver sends, in order."""

    def __init__(self, position: np.ndarray | None = None):
        super().__init__(position)
        self.fingers: list[float] = []

    def set_all_positions(self, goal_positions: list[float], goal_time: float = 2.0, blocking: bool = True) -> None:
        super().set_all_positions(goal_positions, goal_time, blocking)
        self.fingers.append(float(goal_positions[-1]))

    def set_gripper_position(self, goal_position: float, goal_time: float = 2.0, blocking: bool = True) -> None:
        super().set_gripper_position(goal_position, goal_time, blocking)
        self.fingers.append(float(goal_position))


def test_fingers_that_read_past_the_open_end_at_connect_come_back_at_their_pace():
    """A reconnect after an open that overshoots reads the fingers past where an open lands, and a jump back in one
    tick runs them past their speed limit."""
    reading = GRIP_TRAVEL_M + 0.0034
    arm = FingerLog(position=np.append(np.zeros(6), reading))

    _, _, loop = _driven(arm)
    _homed(loop)

    sent = np.array([reading, *arm.fingers])
    assert np.abs(np.diff(sent)).max() * trossen_driver._HZ <= GRIP_SPEED_M_S
    assert sent[-1] == pytest.approx(GRIP_OPEN_M)


def test_an_arm_reading_past_a_joint_range_and_its_tolerance_says_so_and_is_driven_anyway(
    caplog: pytest.LogCaptureFixture,
):
    """A new session clears the fault of the controller, and whether it holds is the controller's to say."""
    arm = FakeArm(position=np.append(np.zeros(6), -GRIP_TOLERANCE_M - 0.0022))  # the gripper past its own zero

    _, states, loop = _driven(arm)
    next(loop)

    assert 'joint 6 reads' in caplog.text
    _homed(loop)
    assert states.emitted[-1][1].status == RobotStatus.AVAILABLE


# --- The return into reach after targets out of reach ---


# The arm at 10 % of the joint speed limits takes up to 5 s from one end of the case to the other
TIMING = reach_return.Timing(back_s=6.0)
# The grip point at home, turned about the base axis by these angles, with the grip as at home
HOLD_TURN_RAD, RETURN_TURN_RAD = -0.4, 0.4
FAR_XYZ = (1.0, 0.0, 0.2)
PAST_RANGE_RAD = 0.3
# The ticks of the travel home that a run opens with
HOMING_TICKS = 300
SAME_JOINT_RAD = 0.01
SAME_POINT_M = 0.005
NO_ACCELERATION_CAP = 'The Trossen driver has no acceleration cap on a streamed step'


def _tick(loop, clock: MockClock) -> None:
    """Run the driver to its next sleep, and advance the clock past it."""
    wait = next(loop)
    clock.advance(wait.seconds if isinstance(wait, pimm.Sleep) else 0.0)


def _sent(held: command.CommandType, far: command.CommandType, back: command.CommandType) -> reach_return.Ticks:
    """The setpoint of each tick, from the first far target to the case end."""
    arm, clock = FakeArm(), MockClock()
    driver, _, loop = _driven(arm, clock)
    commands = ManualCommandReceiver()
    driver.commands._bind(commands)
    for _ in range(HOMING_TICKS):
        _tick(loop, clock)
    stream, start, times, sent = TIMING.stream(held, far, back), clock.now(), [], []
    while clock.now() - start < TIMING.duration_s:
        while stream and stream[0].at_s <= clock.now() - start:
            commands.push(stream.pop(0).target)
        _tick(loop, clock)
        times.append(clock.now() - start)
        sent.append(np.array(arm.goals[-1][:ARM]))
    times, sent = np.array(times), np.array(sent)
    inside = times >= TIMING.hold_s
    return reach_return.Ticks(times[inside], sent[inside])


def _pose(turn_rad: float = 0.0, xyz: tuple[float, float, float] | None = None) -> geom.Transform3D:
    """The pose of the grip at home, turned about the base axis by ``turn_rad``, or moved to ``xyz``."""
    home = TrossenKinematics().fk(HOME)
    turned = geom.Rotation.from_euler([0.0, 0.0, turn_rad]).as_rotation_matrix @ home.translation
    return geom.Transform3D(turned if xyz is None else np.array(xyz), home.rotation)


def _return_joints() -> tuple[np.ndarray, np.ndarray]:
    kin = TrossenKinematics()
    held = kin.ik(_pose(HOLD_TURN_RAD), HOME, kin.lower, kin.upper)
    back = None if held is None else kin.ik(_pose(RETURN_TURN_RAD), held, kin.lower, kin.upper)
    if held is None or back is None:
        raise ValueError('the arm reaches no joints at the held or the return pose')
    return held, back


@pytest.fixture(scope='module')
def joint_return() -> reach_return.Ticks:
    held, back = _return_joints()
    far = held.copy()
    far[0] = trossen_driver._FakeTrossen._LIMITS[0].position_min - PAST_RANGE_RAD
    return _sent(*(command.JointPosition(q) for q in (held, far, back)))


def test_a_joint_target_return_ends_at_the_joints_back_in_reach(joint_return):
    _, back = _return_joints()
    np.testing.assert_allclose(joint_return.sent[-1], back, atol=SAME_JOINT_RAD)


def _speed_cap_rad_s() -> np.ndarray:
    limits = FakeArm().get_joint_limits()[:ARM]
    return np.array([limit.velocity_max for limit in limits]) * trossen_pace.DEFAULT_PACE_LIMITS.commanded_share


def test_a_joint_target_return_moves_no_joint_past_the_speed_cap_in_a_tick(joint_return):
    speeds = joint_return.speeds()
    assert np.all(np.abs(speeds) <= _speed_cap_rad_s() * (1 + reach_return.CAP_ROUNDING))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=NO_ACCELERATION_CAP)
def test_a_joint_target_return_ramps_the_joint_speed(joint_return):
    accelerations = joint_return.accelerations()
    bound = _speed_cap_rad_s() / reach_return.RAMP_S
    assert np.all(np.abs(accelerations) <= bound * (1 + reach_return.CAP_ROUNDING))


@pytest.fixture(scope='module')
def pose_return() -> reach_return.Ticks:
    poses = (_pose(HOLD_TURN_RAD), _pose(xyz=FAR_XYZ), _pose(RETURN_TURN_RAD))
    return _sent(*(command.CartesianPosition(pose) for pose in poses))


def test_the_return_into_reach_ends_at_the_pose_back_in_reach(pose_return):
    back = TrossenKinematics().fk(pose_return.sent[-1]).translation
    np.testing.assert_allclose(back, _pose(RETURN_TURN_RAD).translation, atol=SAME_POINT_M)


def test_the_return_into_reach_moves_no_joint_past_the_speed_cap_in_a_tick(pose_return):
    speeds = pose_return.speeds()
    assert np.all(np.abs(speeds) <= _speed_cap_rad_s() * (1 + reach_return.CAP_ROUNDING))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=NO_ACCELERATION_CAP)
def test_the_return_into_reach_ramps_the_joint_speed(pose_return):
    accelerations = pose_return.accelerations()
    bound = _speed_cap_rad_s() / reach_return.RAMP_S
    assert np.all(np.abs(accelerations) <= bound * (1 + reach_return.CAP_ROUNDING))


def test_the_return_into_reach_turns_the_grip_less_than_30_degrees(pose_return):
    kin = TrossenKinematics()
    turn = reach_return.largest_turn_rad([kin.fk(joints).rotation for joints in pose_return.sent])
    assert turn < reach_return.MAX_GRIP_TURN_RAD
