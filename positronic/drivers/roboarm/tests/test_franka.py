import dataclasses
import hashlib
import importlib.util
import logging
import threading
import time
from collections.abc import Callable, Iterator, Set
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pimm
from pimm.tests.testing import MockClock, wire_call
from pimm.time import EMITTED_WALL, EMITTED_WORLD
from positronic import geom, keys, telemetry, wire
from positronic.cfg import embodiment
from positronic.cfg.hardware import roboarm as roboarm_cfg
from positronic.cfg.hardware.roboarm import DROID_WRIST_CAMERA
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.drivers.fakes.robotiq import FakeRobotiq2F
from positronic.drivers.faults import DeviceFault, FaultKind
from positronic.drivers.gripper.aperture import GripperMove
from positronic.drivers.recording import COMMAND_EMITTED_WALL, HARNESS_STEP, REQUESTED_JOINTS
from positronic.drivers.roboarm import BoxSide, GuardReport, MoveHold, RobotStatus, command, franka, models
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.guard import Attachment, Guard, Side, WorkspaceBox, shared_box
from positronic.drivers.roboarm.models import DROID_EE_FRAME, FLANGE_LINK, GRIPPER_SITE
from positronic.drivers.roboarm.tests.fakes import StopFlag
from positronic.drivers.utils import MoveAbandoned, Moves, MoveStatus, RecoveryOutcome, RecoveryStep
from positronic.eval import Embodiment, Task
from positronic.eval import keys as eval_keys
from positronic.policy import At, Policy, PolicyEnd, PolicyGenerator, Runtime, Step
from positronic.policy.base import Capabilities, Signature
from positronic.policy.harness import Harness, Rollout
from positronic.policy.keys import OBS
from positronic.telemetry_keys import ATTR_COMMAND_SYNC, SPAN_DRIVER_COMMAND
from positronic.tests.testing_coutils import ManualCommandReceiver, RecordingEmitter

PARK = np.array([0.0, -0.31, 0.0, -1.65, 0.0, 1.522, 0.0])
JOGGED = PARK + np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
# Joint 4's upper soft limit in the bundled FR3 model, and the highest target the driver sends it.
J4_UPPER = -0.1518
J4_HIGHEST = J4_UPPER - franka._Arm._TARGET_MARGIN_INSIDE_SOFT_LIMITS_RAD


def _park_with_j4(j4: float) -> np.ndarray:
    return np.where(np.arange(7) == 3, j4, PARK)


PAST_J4 = _park_with_j4(-0.05)
IMPEDANCE = command.Impedance(kq=(40.0,) * 7, kqd=(4.0,) * 7, kx=(750.0,) * 6, kxd=(37.0,) * 6)
QUAT = geom.Rotation.Representation.QUAT
TURN = geom.Rotation.from_euler([0.1, -0.2, 0.3])
# The longest that a recovery of `FakeArm` waits for a control box that does not answer, so a test ends.
RECOVERY_WAIT_LIMIT_S = 1.0
# The emergency stop (x31), released and pressed.
CLEAR = 'Active'
STOPPED = 'Inactive'


class Call(StrEnum):
    """The calls the fakes record: the vendor calls of ``FakeArm``, and the Desk operations of ``FakeDesk``."""

    STATE = 'state'
    GOAL = 'goal'
    SET_TARGET_JOINTS = 'set_target_joints'
    RECOVER_FROM_ERRORS = 'recover_from_errors'
    STOP = 'stop'
    SET_COLLISION_BEHAVIOR = 'set_collision_behavior'
    SET_CONTROL_MODE = 'set_control_mode'
    INVERSE_KINEMATICS = 'inverse_kinematics'
    FORWARD_KINEMATICS = 'forward_kinematics'
    SET_LOAD = 'set_load'
    SET_WORKSPACE_BOUNDS = 'set_workspace_bounds'
    OPEN_BRAKES = 'open_brakes'
    CLOSE_BRAKES = 'close_brakes'
    DEACTIVATE_FCI = 'deactivate_fci'
    PREPARE = 'prepare'
    ENSURE_CONTROL = 'ensure_control'
    REBOOT = 'reboot'


class _MemberFromCpp:
    """An enum member as pybind11 hands one back: equal to the canonical member, and not identical to it.

    The type in play is the stub on a default sync, and the real pybind11 enum with the franka extra.
    """

    def __init__(self, member: 'franka.pf.GoalStatus | franka.pf.RobotMode'):
        self._member = member

    def __eq__(self, other: object) -> bool:
        return self._member == other

    def __hash__(self) -> int:
        return hash(self._member)

    def __repr__(self) -> str:
        return repr(self._member)


@dataclass
class _Goal:
    """A goal as pf hands one back: reading ``status`` crosses from C++."""

    _status: franka.pf.GoalStatus
    reason: str | None

    @property
    def status(self) -> _MemberFromCpp:
        return _MemberFromCpp(self._status)


# A goal the arm would not take, and one it did.
REFUSED = _Goal(franka.pf.GoalStatus.ABORTED, 'scripted')
ACCEPTED = _Goal(franka.pf.GoalStatus.IN_FLIGHT, None)
ARRIVED = _Goal(franka.pf.GoalStatus.REACHED, None)


@dataclass
class _ArmState:
    q: np.ndarray
    dq: np.ndarray
    flange_pose: np.ndarray
    ee_wrench: np.ndarray
    error: int
    error_message: str
    bounds_enabled: bool = False
    bindings: dict[str, int] = field(default_factory=dict)
    deepest: dict[str, float] = field(default_factory=dict)
    committed_target: np.ndarray | None = None
    robot_mode: _MemberFromCpp = field(default_factory=lambda: _MemberFromCpp(franka.pf.RobotMode.Idle))
    reference_braked_ticks: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.int64))
    reference_band_clamps: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.int64))


class _SideKind(Enum):
    SURFACE = 0
    VIRTUAL = 1


@dataclass(frozen=True)
class _Side:
    """A ``pf.Side``: what the guard reports of one side of the box."""

    name: str
    kind: _SideKind
    n: np.ndarray
    d: float
    pad_allowance: float
    rigid_allowance: float


@dataclass(frozen=True)
class _Bounds:
    """A ``pf.WorkspaceBounds``: the box that the guard holds."""

    sides: list[_Side]
    base_pose: np.ndarray
    hash: str
    touch_speed: float = 0.05
    press_cap: float = 10.0


def _held_bounds(bounds) -> _Bounds:
    """``bounds``, a ``pf.WorkspaceBounds``, as the arm holds it, with a hash of its names, kinds and numbers."""
    sides = [
        _Side(
            side.name, _SideKind[side.kind.name], np.asarray(side.n), side.d, side.pad_allowance, side.rigid_allowance
        )
        for side in bounds.sides
    ]
    base_pose = np.asarray(bounds.base_pose, dtype=np.float64)
    numbers = (base_pose.tolist(), bounds.touch_speed, bounds.press_cap)
    digest = hashlib.sha256(repr(([dataclasses.astuple(side) for side in sides], numbers)).encode())
    return _Bounds(sides, base_pose, digest.hexdigest()[:16], bounds.touch_speed, bounds.press_cap)


def _flange_at(q: np.ndarray) -> geom.Transform3D:
    """The flange pose that ``FakeArm`` solves for the joints ``q``: a made-up map, distinct per joint vector."""
    return geom.Transform3D(np.array([0.4, 0.0, 0.3]) + 0.1 * np.asarray(q, dtype=np.float64)[:3], TURN)


@dataclass(frozen=True)
class _PoseIkAnswer:
    """A ``pf.PoseIkAnswer``: the joints for a pose, and what holds them short of it."""

    q: np.ndarray
    held_by: set[str]


class FakeArm:
    """In-memory ``pf.Robot``: a commanded joint target is reached after ``polls_to_reach`` reads of ``goal``.

    ``goal_status`` pins the reported status, so a move that never lands can be scripted; ``raises``, once
    set, is what every call but ``stop`` raises, ``ik_raises`` what only the solver raises,
    ``recover_raises`` what only ``recover_from_errors`` raises, and ``stop_raises`` what only ``stop``
    raises; ``error`` is the vendor fault flag every state carries beside ``error_message``, and
    ``recover_clears`` whether a recovery puts it back to 0. ``robot_mode`` is the mode every state carries; a
    recovery takes the arm out of ``Reflex``. ``during_recovery``, once set, runs inside each ``recover_from_errors``,
    as the time that a recovery blocks the caller. ``recover_waits_for``, once set, is an event that
    ``recover_from_errors`` waits on for up to ``RECOVERY_WAIT_LIMIT_S``, as a control box that does not answer.
    ``mode_raises``, once set, is what ``set_control_mode`` raises for a ``SoftwareImpedance`` mode, with the mode in
    force unchanged. ``robot_curve_travel_s``, once set, is the reference travel that ``reference_travel_s`` answers
    after a ``SoftwareImpedance`` mode has read the speed curve of the robot.
    """

    def __init__(self, q, *, polls_to_reach: int = 2, goal_status: 'franka.pf.GoalStatus | None' = None):
        self.q = np.asarray(q, dtype=np.float64)
        self.error = 0
        self.error_message = ''
        self.robot_mode = franka.pf.RobotMode.Idle
        self.calls: list[Call] = []
        self.targets: list[np.ndarray] = []
        self.modes: list[Any] = []
        self.raises: Exception | None = None
        self.raises_once: Exception | None = None
        self.ik_raises: Exception | None = None
        self.recover_raises: Exception | None = None
        self.during_recovery: Callable[[], None] | None = None
        self.recover_waits_for: threading.Event | None = None
        self.stop_raises: Exception | None = None
        self.recover_clears = False
        self.polls_to_reach = polls_to_reach
        self._polls = 0
        self.goal_status = goal_status
        # The flange pose every state reports, and the flange pose each IK call was asked for.
        self.flange_pose = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        self.workspace_bounds: _Bounds | None = None
        # The measured and the commanded opening of each gripper report.
        self.gripper_openings: list[tuple[float, float]] = []
        # What the guard reports in each state while the arm holds a box.
        self.bindings: dict[str, int] = {}
        self.deepest: dict[str, float] = {}
        self.committed_target: np.ndarray | None = None
        # What the joint range brake reports in each state.
        self.reference_braked_ticks = np.zeros(7, dtype=np.int64)
        self.reference_band_clamps = np.zeros(7, dtype=np.int64)
        self.ik_targets: list[np.ndarray] = []
        # The sides, or 'self', that hold each IK answer short of its pose, and whether a side holds the last target.
        self.ik_held_by: set[str] = set()
        self.held_at_a_side = False
        # The joint speeds every state reports, and what only the forward kinematics raises.
        self.dq = np.zeros(7)
        self.fk_raises: Exception | None = None
        # The arguments of the last `set_collision_behavior` and `set_load` calls.
        self.collision_thresholds: dict[str, list[float]] = {}
        self.load: tuple = ()
        self.mode_raises: Exception | None = None
        self.robot_curve_travel_s: float | None = None
        self._robot_curve_read = False

    def _record(self, call: Call) -> None:
        self.calls.append(call)
        if self.raises_once is not None:
            once, self.raises_once = self.raises_once, None
            raise once
        if self.raises is not None:
            raise self.raises

    def state(self) -> _ArmState:
        self._record(Call.STATE)
        return _ArmState(
            self.q.copy(),
            self.dq.copy(),
            self.flange_pose.copy(),
            np.zeros(6),
            self.error,
            self.error_message,
            self.workspace_bounds is not None,
            dict(self.bindings),
            dict(self.deepest),
            self.committed_target,
            _MemberFromCpp(self.robot_mode),
            self.reference_braked_ticks.copy(),
            self.reference_band_clamps.copy(),
        )

    def goal(self) -> _Goal:
        self._record(Call.GOAL)
        self._polls += 1
        if self.goal_status is not None:
            return _Goal(self.goal_status, 'scripted')
        if self._polls >= self.polls_to_reach:
            self.q = self.targets[-1].copy()
            settled = franka.pf.GoalStatus.BOUNDED if self.held_at_a_side else franka.pf.GoalStatus.REACHED
            return _Goal(settled, None)
        return _Goal(franka.pf.GoalStatus.IN_FLIGHT, None)

    def set_target_joints(self, target: np.ndarray, *, held_by: Set[str] = frozenset()) -> None:
        """Take ``target``, and count it once at each name in ``held_by``."""
        self._record(Call.SET_TARGET_JOINTS)
        for key in held_by:
            self.bindings[key] = self.bindings.get(key, 0) + 1
        self.held_at_a_side = any(key != 'self' for key in held_by)
        self.targets.append(np.asarray(target, dtype=np.float64))
        self._polls = 0

    def recover_from_errors(self) -> bool:
        self._record(Call.RECOVER_FROM_ERRORS)
        if self.during_recovery is not None:
            self.during_recovery()
        if self.recover_waits_for is not None:
            self.recover_waits_for.wait(RECOVERY_WAIT_LIMIT_S)
        if self.recover_raises is not None:
            raise self.recover_raises
        if self.robot_mode == franka.pf.RobotMode.Reflex:
            self.robot_mode = franka.pf.RobotMode.Idle
        if self.recover_clears:
            self.error, self.error_message = 0, ''
        return self.error == 0

    def stop(self) -> None:
        self.calls.append(Call.STOP)
        if self.stop_raises is not None:
            raise self.stop_raises

    def get_robot_model(self) -> str:
        return (Path(franka.__file__).parent / 'fr3.urdf').read_text()

    def set_collision_behavior(self, **thresholds) -> None:
        self._record(Call.SET_COLLISION_BEHAVIOR)
        self.collision_thresholds = thresholds

    def solve_pose(self, pose: np.ndarray) -> _PoseIkAnswer:
        self._record(Call.INVERSE_KINEMATICS)
        self.ik_targets.append(np.asarray(pose, dtype=np.float64))
        if self.ik_raises is not None:
            raise self.ik_raises
        return _PoseIkAnswer(self.q.copy(), set(self.ik_held_by))

    def forward_kinematics(self, q) -> np.ndarray:
        self._record(Call.FORWARD_KINEMATICS)
        if self.fk_raises is not None:
            raise self.fk_raises
        return _flange_at(q).as_vector(QUAT)

    def set_control_mode(self, mode) -> None:
        self._record(Call.SET_CONTROL_MODE)
        if isinstance(mode, franka.pf.SoftwareImpedance):
            if self.mode_raises is not None:
                raise self.mode_raises
            self._robot_curve_read = True
        self.modes.append(mode)

    def reference_travel_s(self, q_from: np.ndarray, target: np.ndarray, mode: Any) -> float:
        """The time in which the reference of ``mode`` moves from ``q_from`` to ``target``: at the flat speed cap of
        ``mode``, or ``robot_curve_travel_s`` once a ``SoftwareImpedance`` mode has read the curve of the robot."""
        if self._robot_curve_read and self.robot_curve_travel_s is not None:
            return self.robot_curve_travel_s
        step = np.abs(np.asarray(target, dtype=np.float64) - np.asarray(q_from, dtype=np.float64))
        return float(np.max(step / np.asarray(mode.max_reference_speed)))

    def set_load(self, *load) -> None:
        self._record(Call.SET_LOAD)
        self.load = load

    def set_gripper_opening(self, measured: float, commanded: float) -> None:
        self.gripper_openings.append((measured, commanded))

    def set_workspace_bounds(self, bounds) -> None:
        """Hold ``bounds``, a ``pf.WorkspaceBounds``, or no box for None; raise as pf does while a move is in flight."""
        self._record(Call.SET_WORKSPACE_BOUNDS)
        if self.goal_status == franka.pf.GoalStatus.IN_FLIGHT or (
            self.goal_status is None and self.targets and self._polls < self.polls_to_reach
        ):
            raise RuntimeError('workspace bounds change only at rest: a move is in flight or the arm moves')
        self.workspace_bounds = None if bounds is None else _held_bounds(bounds)


# The safe inputs as the lab control box reports them while the arm moves under a policy.
MOVING = {'guidingEnableButton': 'Inactive', 'x31': 'Active', 'x32': 'Inactive', 'x33': 'Inactive', 'x4': 'Inactive'}
# The safe inputs as the lab control box reports them in SafetyError, with nobody at the arm.
IN_SAFETY_ERROR = dict.fromkeys(MOVING, 'Active')


class FakeDesk:
    """In-memory ``Desk``: records every prepare, brake, FCI and reboot operation the driver asked for, records whether
    the last session released control, and reports whatever ``safe_inputs`` holds.

    An operation named in ``raises`` raises the exception it maps to. ``safety_error``, ``fsoe_error``,
    ``programming_mode`` and ``holder`` script the control box states that only a reboot clears, where
    ``reboot_clears`` is set. A reboot ends the
    session: a later call on it raises until a new ``with Desk(...)`` enters it again.
    """

    def __init__(self):
        self.released = False
        self.calls: list[Call] = []
        self.safe_inputs = dict(MOVING)
        # A control box that has stopped answering. The driver swallows the error and the reading goes stale.
        self.unreachable = False
        self.raises: dict[Call, Exception] = {}
        # Each joint brake as Desk reports it; a run starts with them open.
        self.brakes = [franka._BrakeState.UNLOCKED] * 7
        self.safety_error = False
        self.fsoe_error = False
        # A joint fault that Desk holds and that its prepare acknowledges.
        self.generic_joint_error = False
        # The TD2 self-test deadline passed: the safety controller stopped the arm, and prepare acknowledges it.
        self.td2_timeout = False
        self.safe_input_error = False
        self.programming_mode = False
        # The seconds until the next TD2 self-test is due. A run starts a day away from it.
        self.time_to_td2 = 86400
        self.status_reads = 0
        # The Desk login that holds robot control, where a session of the driver does not.
        self.holder: str | None = None
        # The error that the release of control raises, where Desk does not answer it.
        self.release_refused: Exception | None = None
        self.reboot_clears = True
        # What a reboot does to the box beside clearing it, as a test scripts it.
        self.on_reboot: Callable[[], None] = lambda: None
        self.entries = 0
        self._ended = False

    def __enter__(self) -> 'FakeDesk':
        if self.holder is not None:
            raise franka.ControlHeldElsewhere('192.0.2.1', self.holder)
        self.entries += 1
        self.released = False
        self._ended = False
        return self

    def __exit__(self, *exc_info) -> bool:
        if self.release_refused is not None:
            raise self.release_refused
        self.released = True
        return False

    def _record(self, call: Call) -> None:
        self.calls.append(call)
        if self._ended:
            raise ConnectionError('a reboot ended this Desk session')
        if call in self.raises:
            raise self.raises[call]

    def reboot(self, wait: bool = False) -> None:
        assert wait, 'the driver goes on before the control box is back'
        self.calls.append(Call.REBOOT)
        self.on_reboot()
        if self.reboot_clears:
            self.safety_error = self.fsoe_error = self.programming_mode = False
            self.holder = None
        self.brakes = [franka._BrakeState.LOCKED] * 7
        self._ended = True

    def open_brakes(self) -> None:
        self._record(Call.OPEN_BRAKES)
        self.brakes = [franka._BrakeState.UNLOCKED] * 7

    def close_brakes(self) -> None:
        self._record(Call.CLOSE_BRAKES)
        self.brakes = [franka._BrakeState.LOCKED] * 7

    def deactivate_fci(self) -> None:
        self._record(Call.DEACTIVATE_FCI)

    def prepare(self) -> None:
        self._record(Call.PREPARE)
        if self.safety_error:
            raise franka.SafetyControllerError(['scripted'])
        if self.fsoe_error:
            raise RuntimeError('424 Client Error: Failed Dependency for url: /desk/api/joints/unlock')
        if self.programming_mode:
            raise franka.ProgrammingModeError()
        self.generic_joint_error = False
        self.td2_timeout = False
        self.brakes = [franka._BrakeState.UNLOCKED] * 7

    def ensure_control(self) -> None:
        self._record(Call.ENSURE_CONTROL)
        if self.holder is not None:
            raise franka.ControlHeldElsewhere('192.0.2.1', self.holder)

    def _authenticate(self) -> None:
        pass

    def safety_status(self) -> dict[str, Any]:
        if self.unreachable:
            raise ConnectionError('the control box is not answering')
        self.status_reads += 1
        # Desk sends each brake state as a plain string.
        brakes = [str(brake) for brake in self.brakes]
        return {
            franka.SAFE_INPUT_STATE: dict(self.safe_inputs),
            franka.BRAKE_STATE: brakes,
            franka.TIME_TO_TD2: self.time_to_td2,
            franka.SAFETY_CONTROLLER_STATUS: franka.SAFETY_ERROR if self.safety_error else 'Work',
            # The reason that `prepare` names in its SafetyControllerError.
            franka.SAFETY_CONTROLLER_STATUS_REASON: {'scripted': self.safety_error},
            franka.RECOVERABLE_ERRORS: {
                franka.FSOE_CONNECTION_ERROR: self.fsoe_error,
                franka.ControlBoxFault.GENERIC_JOINT_ERROR: self.generic_joint_error,
                franka.ControlBoxFault.TD2_TIMEOUT: self.td2_timeout,
                # A recoverable error of the emergency stop's own input, which a person's press leaves.
                'safeInputErrorX31': self.safe_input_error,
            },
        }


@pytest.fixture
def desk(monkeypatch) -> FakeDesk:
    monkeypatch.setenv(franka.DESK_USER_ENV, 'user')
    monkeypatch.setenv(franka.DESK_PASSWORD_ENV, 'password')
    session = FakeDesk()
    monkeypatch.setattr(franka, 'Desk', lambda *credentials: session)
    return session


def _driver(arm: FakeArm, **kwargs) -> franka.Robot:
    robot = franka.Robot('192.0.2.1', **kwargs)
    robot._robot = arm  # `_vendor` hands back an already-set handle, which is how the fake arm gets in
    return robot


def _drive(loop, clock: MockClock | None = None) -> None:
    """Pump a driver loop to exhaustion, standing in for the world by advancing ``clock`` through each wait."""
    clock = clock or MockClock()
    for wait in loop:
        if isinstance(wait, pimm.Sleep):
            clock.advance(wait.seconds)


def _safe_inputs(driver: franka.Robot) -> franka._SafeInputs:
    """The watch the driver builds for itself, from the Desk credentials its configuration reaches."""
    return franka._SafeInputs(driver._ip, driver._desk_credentials)


def _arm(driver: franka.Robot, clock: MockClock) -> franka._Arm:
    """The driver's arm, watching the safe inputs its own configuration reaches.

    The watch takes its first reading here because `_SafeInputs.__enter__` does, and a driver that has
    never read the box declines to clear a fault — a state no run reaches.
    """
    watch = _safe_inputs(driver)
    watch.sample()
    return _connected_arm(driver, clock, watch)


def _connected_arm(driver: franka.Robot, clock: MockClock, watch: franka._SafeInputs) -> franka._Arm:
    """The driver's arm, driven over the handle the driver holds, as a run that came up clean drives it."""
    arm = driver._arm(StopFlag(), clock, watch)
    arm.connect(driver._robot)
    return arm


def _drive_park(driver: franka.Robot, arm: FakeArm) -> MockClock:
    """Park ``arm`` under a clock that moves only by the waits the park itself asks for."""
    clock = MockClock()
    _drive(_arm(driver, clock).park(), clock)
    return clock


def _mover(world: pimm.World, driver: franka.Robot) -> pimm.calls.Caller[command.CommandType, MoveStatus]:
    """A caller on ``driver.sync_move``, for a test that pumps its generator rather than running a World."""
    caller = pimm.calls.ControlSystemCaller[command.CommandType, MoveStatus](driver)
    wire_call(world, caller, driver.sync_move)
    return caller


def _readier(world: pimm.World, driver: franka.Robot) -> pimm.calls.Caller[None, None]:
    """A caller on ``driver.ready``, for a test that pumps its generator rather than running a World."""
    caller = pimm.calls.ControlSystemCaller[None, None](driver)
    wire_call(world, caller, driver.ready)
    return caller


def _recoverer(world: pimm.World, driver: franka.Robot) -> pimm.calls.Caller[None, RecoveryOutcome]:
    """A caller on ``driver.recover``, for a test that pumps its generator rather than running a World."""
    caller = pimm.calls.ControlSystemCaller[None, RecoveryOutcome](driver)
    wire_call(world, caller, driver.recover)
    return caller


def test_park_drives_the_arm_to_the_park_pose():
    arm = FakeArm(JOGGED)

    _drive_park(_driver(arm, manage_desk=False), arm)

    np.testing.assert_allclose(arm.targets, [PARK])
    np.testing.assert_allclose(arm.q, PARK)


def test_the_park_waits_by_yielding_rather_than_blocking():
    """A driver's waits are the world's to honour, teardown included: the park asks for them, never sleeps."""
    arm = FakeArm(JOGGED, polls_to_reach=3)

    commands = list(_arm(_driver(arm, manage_desk=False), MockClock()).park())

    assert commands and all(isinstance(command, pimm.Sleep | pimm.Yield) for command in commands)


def test_park_gives_up_when_the_goal_stops_advancing():
    arm = FakeArm(JOGGED, goal_status=franka.pf.GoalStatus.ABORTED)

    _drive_park(_driver(arm, manage_desk=False), arm)

    assert arm.calls.count(Call.GOAL) == 1
    np.testing.assert_allclose(arm.q, JOGGED)


def test_park_gives_up_when_the_arm_does_not_arrive_in_time():
    arm = FakeArm(JOGGED, polls_to_reach=10**9)
    clock = MockClock()
    parking = _arm(_driver(arm, manage_desk=False), clock)
    budget = parking._travel_s(JOGGED, PARK, None)

    _drive(parking.park(), clock)

    # It waits out the travel the pose is worth and gives up within a poll of it.
    assert budget <= clock.now() < budget + 0.01
    assert arm.calls.count(Call.GOAL) > 1
    np.testing.assert_allclose(arm.q, JOGGED)


def test_park_swallows_a_robot_that_fails_mid_move():
    arm = FakeArm(JOGGED)
    arm.raises = RuntimeError('libfranka: connection lost')

    _drive_park(_driver(arm, manage_desk=False), arm)

    np.testing.assert_allclose(arm.q, JOGGED)


def test_the_driver_puts_the_arm_at_the_park_pose_when_it_takes_control():
    """Both ends of a run leave the arm at the same pose, so a run starts from where the last one left off."""
    arm = FakeArm(JOGGED)
    loop = _driver(arm, manage_desk=False).run(StopFlag(), MockClock())

    for _ in range(2):  # through the opening move
        next(loop)

    np.testing.assert_allclose(arm.targets, [PARK])
    np.testing.assert_allclose(arm.q, PARK)


def test_a_command_the_arm_cannot_reach_leaves_the_running_law_alone(desk):
    """A rejected command must not half-apply: the arm would hold its old target under new dynamics."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    stop = StopFlag()
    clock = MockClock()
    loop = driver.run(stop, clock)

    for _ in range(3):
        next(loop)
    mark = len(arm.modes)
    arm.ik_raises = ValueError('out of reach')
    feed.push(command.CartesianPosition(pose=geom.Transform3D.identity, mode=IMPEDANCE))
    for _ in range(2):
        next(loop)

    assert arm.modes[mark:] == [], 'the arm changed law for a command it never executed'


def test_the_law_changes_only_where_the_target_is_published(desk, world):
    """A switch with anything between it and the target can leave the arm holding its last one under it."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    move = _mover(world, driver)
    stop = StopFlag()
    clock = MockClock()
    loop = driver.run(stop, clock)

    for _ in range(3):
        next(loop)  # init + the opening move
    mark = len(arm.calls)
    feed.push(command.JointPosition(positions=JOGGED, mode=IMPEDANCE))
    for _ in range(2):
        next(loop)
    answer = move(command.JointPosition(positions=PARK))  # a travel switches law too, from inside the driver
    for _ in range(20):
        if answer.done():
            break
        next(loop)

    switches = [i for i, c in enumerate(arm.calls[mark:], start=mark) if c is Call.SET_CONTROL_MODE]
    assert switches, 'the commands applied no mode at all'
    assert all(arm.calls[i + 1] is Call.SET_TARGET_JOINTS for i in switches), arm.calls[mark:]


def test_a_joint_target_the_vendor_would_refuse_leaves_the_running_law_alone(desk):
    """A joint command is passed straight through, so what the vendor rejects has to be caught here."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    stop = StopFlag()
    clock = MockClock()
    loop = driver.run(stop, clock)

    for _ in range(3):
        next(loop)
    mark = len(arm.modes)
    feed.push(command.JointPosition(positions=np.full(7, np.nan), mode=IMPEDANCE))
    for _ in range(2):
        next(loop)

    assert arm.modes[mark:] == [], 'the arm changed law for a target it never held'
    assert not any(np.isnan(t).any() for t in arm.targets), 'a NaN target reached the arm'


def _streamed_target(cmd: command.CommandType) -> np.ndarray:
    """The joint target the arm gets for ``cmd``, streamed to a driver whose arm stands at the park pose."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    loop = driver.run(StopFlag(), MockClock())

    for _ in range(3):  # init + the opening move
        next(loop)
    feed.push(cmd)
    for _ in range(2):
        next(loop)
    return arm.targets[-1]


@pytest.mark.parametrize(
    'cmd, asked',
    [
        (command.JointPosition(positions=PAST_J4), -0.05),
        (command.JointDelta(velocities=PAST_J4 - PARK), -0.05),
        (command.JointPosition(positions=_park_with_j4(-0.17)), -0.17),
    ],
    ids=['position-past-the-limit', 'delta-past-the-limit', 'inside-the-margin'],
)
def test_a_joint_command_near_or_past_a_soft_limit_reaches_the_arm_a_margin_inside_it(desk, caplog, cmd, asked):
    """The arm freezes on a target past a limit, and stays frozen for the rest of the episode."""
    np.testing.assert_allclose(_streamed_target(cmd), _park_with_j4(J4_HIGHEST), atol=1e-6)
    assert f'clamping joint4 {asked:.4f} to {J4_HIGHEST:.4f}' in caplog.text


@pytest.mark.parametrize('target', [JOGGED, _park_with_j4(J4_HIGHEST)], ids=['inside', 'at-the-margin'])
def test_a_joint_command_a_margin_inside_the_soft_limits_reaches_the_arm_unchanged(desk, caplog, target):
    np.testing.assert_array_equal(_streamed_target(command.JointPosition(positions=target)), target)
    assert 'soft limits' not in caplog.text


def test_the_recorder_refuses_a_second_source_of_joint_requests(desk: FakeDesk):
    driver = _driver(FakeArm(PARK))
    rig = embodiment.droid.target(driver, FakeRobotiq2F(), {})
    assert isinstance(rig, Embodiment)
    with pimm.World(virtual_time=True) as world, pytest.raises(ValueError, match=REQUESTED_JOINTS):
        wire.wire_embodiment(world, Harness(rig), rig, privileged={REQUESTED_JOINTS: driver.state})


def test_a_report_keeps_the_target_and_time_of_one_command_across_shared_memory(
    desk: FakeDesk, world: pimm.World, monkeypatch: pytest.MonkeyPatch
) -> None:
    arm = FakeArm(PARK)
    arm.committed_target = JOGGED
    driver = _driver(arm, guard=Guard(attachments=(DROID_WRIST_CAMERA,)))
    feed = ManualCommandReceiver[command.CommandType]()
    driver.commands._bind(feed)
    sender, reports = world.mp_pipes()
    assert isinstance(reports, pimm.SignalReceiver)
    driver.commands.requested_joints._bind(sender, clock=world.clock)
    run = _start_run(world, driver)
    assert reports.read() is None

    monkeypatch.setattr(arm, 'solve_pose', lambda pose: _PoseIkAnswer(PAST_J4, set()))
    pose = command.CartesianPosition(geom.Transform3D.identity)
    stamp = 2**53 + 1
    feed.push(pose, ts=stamp)
    run.tick()
    first = pimm.read_updated(reports)
    assert first is not None
    assert first.time[COMMAND_EMITTED_WALL] == stamp
    np.testing.assert_array_equal(first.data.array, arm.targets[-1])
    np.testing.assert_array_equal(first.data.array, _park_with_j4(J4_HIGHEST))
    run.tick()
    assert pimm.read_updated(reports) is None

    # The later request replaces the unread pose report. Only its own command can match it.
    feed.push(pose, ts=stamp + 1)
    run.tick()
    feed.push(command.JointPosition(JOGGED), ts=stamp + 2)
    run.tick()
    last = pimm.read_updated(reports)
    assert last is not None
    assert last.time[COMMAND_EMITTED_WALL] == stamp + 2
    np.testing.assert_array_equal(last.data.array, JOGGED)
    assert pimm.read_updated(reports) is None

    arm.error = 1
    feed.push(pose, ts=stamp + 3)
    run.tick()
    arm.error = 0
    run.tick()
    run.stop.stopped = True
    _drive(run.loop)
    assert pimm.read_updated(reports) is None


def test_a_command_without_an_emission_time_still_moves_but_produces_no_report(
    desk: FakeDesk, world: pimm.World, monkeypatch: pytest.MonkeyPatch
) -> None:
    arm = FakeArm(PARK)
    driver = _driver(arm)
    reports = RecordingEmitter[pimm.shared_memory.NumpySMAdapter]()
    driver.commands.requested_joints._bind(reports, clock=world.clock)
    run = _start_run(world, driver)
    unstamped = pimm.Message(command.JointPosition(JOGGED), time=pimm.Time(**{EMITTED_WORLD: 100}))
    monkeypatch.setattr(driver.commands, 'read', lambda: unstamped)
    run.tick()
    np.testing.assert_array_equal(arm.targets[-1], JOGGED)
    assert reports.emitted == []


def test_a_lost_report_leaves_the_arm_running_and_logs_only_the_recording_failure(
    desk: FakeDesk, world: pimm.World, caplog: pytest.LogCaptureFixture
) -> None:
    reason = 'recording pipe closed'

    class Disconnected(pimm.SignalEmitter[pimm.shared_memory.NumpySMAdapter]):
        def _emit(self, data: pimm.shared_memory.NumpySMAdapter, time: pimm.Time) -> None:
            raise BrokenPipeError(reason)

    arm = FakeArm(PARK)
    driver = _driver(arm)
    feed = ManualCommandReceiver[command.CommandType]()
    driver.commands._bind(feed)
    driver.commands.requested_joints._bind(Disconnected(), clock=world.clock)
    run = _start_run(world, driver)
    feed.push(command.JointPosition(JOGGED), ts=100)
    run.tick()
    feed.push(command.JointPosition(PARK), ts=200)
    run.tick()
    np.testing.assert_array_equal(arm.targets[-2:], [JOGGED, PARK])
    failures = [record for record in caplog.records if reason in record.message]
    assert all(record.levelno == logging.ERROR for record in failures)
    for stamp in (100, 200):
        assert any(str(stamp) in record.message for record in failures)


@pytest.mark.parametrize('failure', [Call.INVERSE_KINEMATICS, Call.SET_CONTROL_MODE, Call.SET_TARGET_JOINTS])
def test_a_failed_streamed_command_adds_no_joint_request(
    desk: FakeDesk, world: pimm.World, monkeypatch: pytest.MonkeyPatch, failure: Call
) -> None:
    arm = FakeArm(PARK)
    driver = _driver(arm)
    feed = ManualCommandReceiver[command.CommandType]()
    driver.commands._bind(feed)
    reports = RecordingEmitter[pimm.shared_memory.NumpySMAdapter]()
    driver.commands.requested_joints._bind(reports, clock=world.clock)
    run = _start_run(world, driver)
    pose = command.CartesianPosition(geom.Transform3D.identity, mode=IMPEDANCE)
    feed.push(pose, ts=100)
    run.tick()

    def refuse(target: np.ndarray) -> None:
        raise RuntimeError('send failed')

    if failure is Call.INVERSE_KINEMATICS:
        arm.ik_raises = ValueError('out of reach')
    elif failure is Call.SET_CONTROL_MODE:
        arm.mode_raises = ValueError('mode refused')
    else:
        monkeypatch.setattr(arm, 'set_target_joints', refuse)
    feed.push(pose, ts=200)
    run.tick()
    if failure is Call.SET_TARGET_JOINTS:
        _reconnect_to(monkeypatch, FakeArm(PARK, goal_status=franka.pf.GoalStatus.REACHED))
        answer = run.recover(None)
        for _ in range(20):
            if answer.done():
                break
            run.tick()
        assert answer.result() is RecoveryOutcome.CLEARED
    run.tick()
    assert [time[COMMAND_EMITTED_WALL] for time, _ in reports.emitted] == [100]


def test_droid_records_each_joint_request_at_its_command_time_outside_policy_inputs(
    desk: FakeDesk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arm = FakeArm(PARK)
    monkeypatch.setattr(arm, 'solve_pose', lambda pose: _PoseIkAnswer(PAST_J4, set()))
    driver = _driver(arm, guard=Guard(attachments=(DROID_WRIST_CAMERA,)))
    gripper = FakeRobotiq2F()
    rig = embodiment.droid.target(driver, gripper, {})
    assert isinstance(rig, Embodiment)
    rig.ready_handlers.pop(eval_keys.GRIPPER)
    rig.simulated = True
    pose = command.CartesianPosition(geom.Transform3D.identity)

    class Requests(Policy):
        def __init__(self, *moves: command.CommandType):
            self.moves = moves

        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            frames = {keys.TARGET_EE_POSE: models.EEFrame(site=GRIPPER_SITE)}
            observation = yield Signature(optional=capabilities.observations, ee_frames=frames)
            for request in self.moves:
                assert REQUESTED_JOINTS not in observation
                observation = yield Step({keys.ROBOT_COMMAND: request}, At(observation[OBS.TIME_NS] + 20_000_000))
            return PolicyEnd.COMPLETE

    with pimm.World(virtual_time=True) as world:
        harness = Harness(rig)
        wire.wire_embodiment(world, harness, rig)
        ask = world.pair(harness.perform_task)
        loop = world.start([harness, driver, gripper])
        gripper.grip.emit(0.5)
        moves = Requests(pose, command.JointPosition(JOGGED), pose)
        for trial in (
            Rollout(Task('Move without recording', 1.0), moves, None),
            Rollout(Task('Wait', 1.0), Requests(), LocalDatasetWriter(tmp_path)),
            Rollout(Task('Move', 1.0), moves, LocalDatasetWriter(tmp_path)),
            Rollout(Task('Move', 1.0), moves, LocalDatasetWriter(tmp_path)),
        ):
            answer = ask(trial)
            for _ in range(2000):
                next(loop)
                if answer.done():
                    break
            assert answer.result()[eval_keys.POLICY_END] == PolicyEnd.COMPLETE
        world.request_stop()
        list(loop)

    episodes = LocalDataset(tmp_path)
    assert len(episodes) == 3
    assert REQUESTED_JOINTS not in episodes[0]
    for episode in episodes[1:]:
        reports = episode[REQUESTED_JOINTS]
        first, last = episode[keys.TARGET_EE_POSE].timestamps(EMITTED_WALL)
        [middle] = episode[keys.TARGET_JOINTS].timestamps(EMITTED_WALL)
        assert list(reports.timestamps(COMMAND_EMITTED_WALL)) == [first, middle, last]
        assert list(reports.timestamps(HARNESS_STEP)) == [1, 2, 3]
        clamped = _park_with_j4(J4_HIGHEST)
        np.testing.assert_array_equal(list(reports.values()), [clamped, JOGGED, clamped])


def test_a_run_of_clamped_commands_logs_its_first_command_and_its_length(desk, caplog):
    """A policy that pushes against a limit does so on every step, and a line per step buries the one that names it."""
    watching = _arm(_driver(FakeArm(PARK)), MockClock())

    for _ in range(3):
        watching.to_joints(command.JointPosition(positions=PAST_J4))
    watching.to_joints(command.JointPosition(positions=JOGGED))

    assert [r.message for r in caplog.records if 'lamp' in r.message] == [
        'A command asks for joints less than 0.05 rad inside their soft limits; clamping joint4 -0.0500 to -0.2018',
        'Clamped 3 commands in a row; the next command needed no clamp',
    ]


def test_park_puts_the_arm_under_its_native_law():
    """The park pose is far off, and only the native law shapes the reference on the way there."""
    arm = FakeArm(JOGGED)

    _drive_park(_driver(arm, manage_desk=False), arm)

    assert isinstance(arm.modes[0], franka.pf.InternalImpedance)


def test_teardown_parks_the_arm_before_stopping_control(desk):
    arm = FakeArm(PARK)
    stop = StopFlag()
    clock = MockClock()
    loop = _driver(arm).run(stop, clock)

    for _ in range(3):
        next(loop)
    arm.q = JOGGED  # the operator jogs the arm, then finishes the run from there
    mark = len(arm.calls)
    stop.stopped = True
    _drive(loop, clock)

    teardown = arm.calls[mark:]
    assert teardown.index(Call.SET_TARGET_JOINTS) < teardown.index(Call.STOP)
    np.testing.assert_allclose(arm.targets[-1], PARK)
    np.testing.assert_allclose(arm.q, PARK)
    assert Call.PREPARE in desk.calls and desk.released


def test_teardown_stops_control_and_releases_desk_when_parking_fails(desk):
    arm = FakeArm(PARK)
    stop = StopFlag()
    clock = MockClock()
    loop = _driver(arm).run(stop, clock)

    for _ in range(3):
        next(loop)
    arm.q = JOGGED
    arm.raises = RuntimeError('libfranka: connection lost')
    mark = len(arm.calls)
    stop.stopped = True
    _drive(loop, clock)

    # the park was attempted, and its failure went no further
    assert arm.calls[mark:] == [Call.RECOVER_FROM_ERRORS, Call.STOP]
    assert desk.released


def test_a_control_fault_stops_the_arm_without_parking_it(desk):
    arm = FakeArm(PARK)
    stop = StopFlag()
    clock = MockClock()
    loop = _driver(arm).run(stop, clock)

    for _ in range(3):
        next(loop)
    arm.q = JOGGED
    arm.raises_once = RuntimeError('libfranka: connection lost')  # the fault, not a dead arm — a park could move it
    mark = len(arm.calls)
    for _ in range(3):
        next(loop)
    stop.stopped = True
    _drive(loop, clock)

    assert Call.SET_TARGET_JOINTS not in arm.calls[mark:]  # a fault is not answered with autonomous motion
    assert arm.calls[-1] == Call.STOP
    assert desk.released


def test_a_stop_during_the_opening_move_ends_the_run_without_a_fault(desk):
    """The event that ends the world also cancels the in-flight goal, so a poll taken after the stop
    reports failure. Reading it would turn a clean shutdown into a control fault — which skips the park."""
    arm = FakeArm(JOGGED, polls_to_reach=10**9)  # the opening move never lands on its own
    stop = StopFlag()
    clock = MockClock()
    loop = _driver(arm).run(stop, clock)

    next(loop)  # suspended inside the opening move's travel
    stop.stopped = True
    arm.goal_status = franka.pf.GoalStatus.ABORTED

    _drive(loop, clock)

    assert arm.calls[-1] == Call.STOP


def test_the_brakes_close_once_no_command_comes_for_the_idle_time(desk):
    arm = FakeArm(PARK)
    desk.calls = arm.calls  # one log for both fakes, so the halt and the brakes are ordered against each other
    driver = _driver(arm, brake_after_idle_s=30.0)
    clock = MockClock()
    loop = driver.run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    mark = len(arm.calls)
    clock.advance(30.0)
    next(loop)

    braking = [c for c in arm.calls[mark:] if c in (Call.STOP, Call.CLOSE_BRAKES)]
    assert braking == [Call.STOP, Call.CLOSE_BRAKES], 'the brakes closed on an arm the control loop still drives'


def test_an_idle_brake_lock_that_desk_refuses_streams_the_fault_and_the_run_goes_on(desk, world, monkeypatch):
    driver = _driver(FakeArm(PARK), brake_after_idle_s=30.0)
    clock = MockClock()
    states = RecordingEmitter()
    driver.state._bind(states, clock=clock)
    loop = driver.run(StopFlag(), clock)
    for _ in range(3):  # init + the opening move
        next(loop)
    desk.raises[Call.CLOSE_BRAKES] = RuntimeError('500 Server Error for url: /desk/api/joints/lock')

    clock.advance(30.0)
    next(loop)

    error = states.emitted[-1][1]
    assert str(error).startswith(franka.NO_CONNECTION) and '500 Server Error' in str(error), error
    del desk.raises[Call.CLOSE_BRAKES]
    _reconnect_to(monkeypatch, FakeArm(PARK))
    answer = _recoverer(world, driver)(None)
    clock.advance(franka.Robot._CONTROL_CALL_PERIOD_S)
    next(loop)
    assert answer.result() is RecoveryOutcome.CLEARED


def test_a_command_opens_the_brakes_the_idle_time_closed(desk):
    arm = FakeArm(PARK)
    driver = _driver(arm, brake_after_idle_s=30.0)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    clock = MockClock()
    loop = driver.run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    clock.advance(30.0)
    next(loop)
    assert desk.calls == [Call.PREPARE, Call.CLOSE_BRAKES]
    feed.push(command.JointPosition(positions=JOGGED, mode=IMPEDANCE))
    for _ in range(2):
        next(loop)

    assert desk.calls == [Call.PREPARE, Call.CLOSE_BRAKES, Call.OPEN_BRAKES]
    np.testing.assert_allclose(arm.targets[-1], JOGGED)


def test_a_streamed_command_holds_the_brakes_open_until_the_arm_arrives(desk):
    """A streamed setpoint is published and done with, so only the goal says the arm is still travelling."""
    arm = FakeArm(PARK)
    driver = _driver(arm, brake_after_idle_s=30.0)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    clock = MockClock()
    loop = driver.run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.polls_to_reach = 4  # from here the streamed move takes a few ticks to land
    feed.push(command.JointPosition(positions=JOGGED, mode=IMPEDANCE))
    for _ in range(2):
        next(loop)
    clock.advance(30.0)
    next(loop)
    assert desk.calls == [Call.PREPARE], 'the brakes closed on an arm still travelling'

    for _ in range(3):  # the arm arrives
        next(loop)
    clock.advance(30.0)
    next(loop)

    assert desk.calls == [Call.PREPARE, Call.CLOSE_BRAKES]
    np.testing.assert_allclose(arm.q, JOGGED)


def test_a_travel_longer_than_the_idle_time_leaves_the_brakes_open(desk, world):
    """The idle time is time with nothing to do, and an arm still travelling has something to do."""
    arm = FakeArm(PARK)
    driver = _driver(arm, brake_after_idle_s=1.0)
    clock = MockClock()
    loop = driver.run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.polls_to_reach = 4  # from here a travel takes longer than the idle time
    answer = _mover(world, driver)(command.JointPosition(JOGGED))
    for _ in range(20):
        if answer.done():
            break
        clock.advance(1.0)
        next(loop)
    answer.result()
    next(loop)

    assert desk.calls == [Call.PREPARE]


def test_the_teardown_park_opens_the_brakes_the_idle_time_closed(desk):
    """The park on the way out has to move an arm the idle time braked."""
    arm = FakeArm(PARK)
    desk.calls = arm.calls  # one log for both fakes, so the brakes and the travel are ordered against each other
    driver = _driver(arm, brake_after_idle_s=30.0)
    stop = StopFlag()
    clock = MockClock()
    loop = driver.run(stop, clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    clock.advance(30.0)
    next(loop)
    arm.q = JOGGED  # the operator jogs the arm, then finishes the run from there
    mark = len(arm.calls)
    stop.stopped = True
    _drive(loop, clock)

    teardown = arm.calls[mark:]
    assert teardown.index(Call.OPEN_BRAKES) < teardown.index(Call.SET_TARGET_JOINTS)
    np.testing.assert_allclose(arm.q, PARK)
    assert desk.released


def test_the_brakes_stay_open_for_a_run_with_no_idle_time(desk):
    arm = FakeArm(PARK)
    clock = MockClock()
    loop = _driver(arm).run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    clock.advance(3600.0)
    for _ in range(3):
        next(loop)

    assert desk.calls == [Call.PREPARE]


def test_an_idle_time_the_driver_cannot_act_on_is_refused():
    """Without a Desk session the driver never reaches the brakes, and an idle time it drops reads as set."""
    with pytest.raises(ValueError, match='manage_desk'):
        franka.Robot('192.0.2.1', manage_desk=False, brake_after_idle_s=30.0)


def test_an_arm_that_will_not_park_reads_error_rather_than_ending_the_run():
    """The driver's own move is the one that can fail before a caller exists to hear about it, so the run
    goes on and the arm reads as it is."""
    arm = FakeArm(JOGGED, goal_status=franka.pf.GoalStatus.ABORTED)  # the opening move never lands
    driver = _driver(arm, manage_desk=False)
    states = RecordingEmitter()
    clock = MockClock()
    driver.state._bind(states, clock=clock)
    stop = StopFlag()
    loop = driver.run(stop, clock)

    for _ in range(5):
        next(loop)

    assert states.emitted, 'the driver published nothing'
    assert states.emitted[-1][1].status == RobotStatus.ERROR


def test_a_sync_move_answers_once_the_arm_is_there(world):
    """What a sync move adds over a command: something to wait on that means the arm is in place."""
    arm = FakeArm(PARK, polls_to_reach=3)  # more than one poll, so an answer cannot land in the asking round
    driver = _driver(arm, manage_desk=False)
    stop = StopFlag()
    clock = MockClock()
    loop = driver.run(stop, clock)

    for _ in range(2):  # through the opening move
        next(loop)
    answer = _mover(world, driver)(command.JointPosition(JOGGED))
    next(loop)
    assert not answer.done(), 'answered before the arm could have arrived'

    for _ in range(20):
        if answer.done():
            break
        next(loop)

    assert answer.result() is MoveStatus.ARRIVED
    np.testing.assert_allclose(arm.targets[-1], JOGGED)
    np.testing.assert_allclose(arm.q, JOGGED)


def test_a_sync_move_that_the_guard_shortened_answers_bounded(world):
    """The guard holds the arm short of the asked target, so the asker hears BOUNDED and not ARRIVED."""
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False)
    stop = StopFlag()
    clock = MockClock()
    loop = driver.run(stop, clock)

    for _ in range(2):  # through the opening move
        next(loop)
    arm.goal_status = franka.pf.GoalStatus.BOUNDED
    answer = _mover(world, driver)(command.JointPosition(JOGGED))
    for _ in range(20):
        if answer.done():
            break
        next(loop)

    assert answer.result() is MoveStatus.BOUNDED
    # A settled goal is not a miss: the arm is not held where it stands
    np.testing.assert_allclose(arm.targets[-1], JOGGED)


def _held_at(arm: FakeArm, *keys: str) -> None:
    """Make the guard of ``arm`` count a hold at each of ``keys`` for each joint target it takes, and settle each
    move BOUNDED where it stands."""
    take = arm.set_target_joints

    def held(target: np.ndarray, **kwargs: Any) -> None:
        take(target, **kwargs)
        for key in keys:
            arm.bindings[key] = arm.bindings.get(key, 0) + 1

    arm.set_target_joints = held
    arm.goal_status = franka.pf.GoalStatus.BOUNDED


def _bounded_hold(world, arm: FakeArm, *keys: str, **kwargs) -> MoveHold:
    """The hold that the driver of ``arm`` sends for one sync move to ``JOGGED`` that the guard holds at ``keys``."""
    driver = _driver(arm, manage_desk=False, **kwargs)
    holds = RecordingEmitter()
    clock = MockClock()
    driver.move_holds._bind(holds, clock=clock)
    move = _mover(world, driver)
    loop = driver.run(StopFlag(), clock)
    for _ in range(2):  # through the opening move
        next(loop)
    _held_at(arm, *keys)
    answer = move(command.JointPosition(JOGGED))
    for _ in range(20):
        if answer.done():
            break
        next(loop)
    assert answer.result() is MoveStatus.BOUNDED
    assert len(holds.emitted) == 1
    return holds.emitted[0][1]


needs_arm_model = pytest.mark.skipif(
    importlib.util.find_spec('shared_kinematics') is None, reason='the guard model needs shared-kinematics'
)


def test_a_bounded_move_names_each_side_of_the_box_that_held_it(world, caplog):
    arm = FakeArm(PARK, polls_to_reach=1)
    caplog.set_level(logging.INFO, logger=franka.__name__)
    hold = _bounded_hold(world, arm, BoxSide.DESK.value, BoxSide.FRONT.value, guard=GUARD)

    assert hold.sides == (BoxSide.DESK, BoxSide.FRONT) and hold.self_pair is None and not hold.joint_limit
    np.testing.assert_allclose(hold.target, JOGGED)
    np.testing.assert_allclose(hold.reached, PARK)
    line = 'The arm stopped short of its target, held by the desk and front sides of the box: target [0.500'
    assert line in caplog.text
    assert 'reached [0.000, -0.310, 0.000, -1.650, 0.000, 1.522, 0.000] rad' in caplog.text


def test_a_bounded_move_held_by_the_box_builds_no_arm_model(world: pimm.World, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(franka.Robot, '_arm_model', lambda _guard: pytest.fail('the driver built an arm model'))

    hold = _bounded_hold(world, FakeArm(PARK, polls_to_reach=1), BoxSide.DESK.value, guard=GUARD)

    assert hold.sides == (BoxSide.DESK,)


def _built_guard(guard: Guard):
    """The shared kinematics guard of the arm model that the driver builds for ``guard``."""
    import shared_kinematics as sk  # noqa: PLC0415

    return sk.guard(franka.Robot._guard_arguments(guard, None)['arm_model'])


def _floor(kinematics, name: str) -> float:
    """The least distance that the guard keeps between the two parts of the self pair ``name``, m."""
    index = [pair.name for pair in kinematics.model.self_collision.pairs].index(name)
    return kinematics.self_pair_limit(index)


BELOW_THE_DESK = command.CartesianPosition(geom.Transform3D(np.array([0.5, 0.0, -0.1]), TURN))


@needs_arm_model
@pytest.mark.parametrize(
    ('held_by', 'status', 'holds_named'),
    [
        ({'desk'}, MoveStatus.BOUNDED, [((BoxSide.DESK,), False)] * 2),
        ({'desk', 'self'}, MoveStatus.BOUNDED, [((BoxSide.DESK,), True)] * 2),
        ({'self'}, MoveStatus.ARRIVED, []),
    ],
    ids=['the desk', 'the desk and the links', 'only the links'],
)
def test_each_sync_move_that_the_ik_holds_at_a_side_answers_bounded_and_names_what_held_it(
    world: pimm.World, held_by: set[str], status: MoveStatus, holds_named: list[tuple[tuple[BoxSide, ...], bool]]
):
    arm = FakeArm(PARK, polls_to_reach=1)
    arm.ik_held_by = held_by
    driver = _driver(arm, manage_desk=False, guard=roboarm_cfg.droid_guard.instantiate())
    holds, clock = RecordingEmitter(), MockClock()
    driver.move_holds._bind(holds, clock=clock)
    move = _mover(world, driver)
    loop = driver.run(StopFlag(), clock)
    for _ in range(2):  # through the opening move
        next(loop)
    for _ in range(2):
        answer = move(BELOW_THE_DESK)
        for _ in range(20):
            if not answer.done():
                next(loop)
        assert answer.result() is status
    assert [(hold.sides, hold.self_pair is not None) for _, hold in holds.emitted] == holds_named


@needs_arm_model
def test_a_bounded_move_that_the_self_clip_held_names_the_nearest_self_pair_with_no_box(world, caplog):
    """With no box the arm sends no guard report, and the self clip still holds moves."""
    arm = FakeArm(PARK, polls_to_reach=1)
    caplog.set_level(logging.INFO, logger=franka.__name__)
    hold = _bounded_hold(world, arm, 'self', guard=roboarm_cfg.droid_guard.instantiate())

    kinematics = _built_guard(roboarm_cfg.droid_guard.instantiate())
    nearest = min(kinematics.distances(PARK).pairs, key=lambda row: row.clearance - _floor(kinematics, row.pair))
    assert hold.sides == () and hold.self_pair is not None and hold.self_pair.parts == tuple(nearest.pair.split('-'))
    assert hold.self_pair.distance == pytest.approx(nearest.clearance)
    first, second = hold.self_pair.parts
    assert f'held by the parts {first} and {second} at {nearest.clearance * 1000:.1f} mm: target' in caplog.text


def test_a_bounded_move_that_no_side_and_no_self_pair_held_names_a_joint_limit(world, caplog):
    arm = FakeArm(PARK, polls_to_reach=1)
    caplog.set_level(logging.INFO, logger=franka.__name__)
    hold = _bounded_hold(world, arm, guard=Guard())

    assert hold.joint_limit and hold.held_by == 'a joint limit'
    assert 'The arm stopped short of its target, held by a joint limit: target' in caplog.text


def test_a_move_that_arrives_sends_no_hold(world):
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False, guard=Guard())
    holds = RecordingEmitter()
    clock = MockClock()
    driver.move_holds._bind(holds, clock=clock)
    move = _mover(world, driver)
    loop = driver.run(StopFlag(), clock)
    for _ in range(2):
        next(loop)
    answer = move(command.JointPosition(JOGGED))
    for _ in range(20):
        if answer.done():
            break
        next(loop)

    assert answer.result() is MoveStatus.ARRIVED and holds.emitted == []


def test_a_move_the_world_stops_under_is_handed_back_to_its_asker(world):
    """A stop ends the travel with no arrival to report, and silence would hold the asker for good."""
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False)
    stop = StopFlag()
    clock = MockClock()
    loop = driver.run(stop, clock)

    for _ in range(2):  # through the opening move
        next(loop)
    arm.polls_to_reach = 1000  # the move is still travelling when the stop lands
    answer = _mover(world, driver)(command.JointPosition(JOGGED))
    next(loop)
    assert not answer.done()

    stop.stopped = True
    for _ in range(5):
        if answer.done():
            break
        next(loop)

    with pytest.raises(MoveAbandoned):
        answer.result()


def test_a_sync_move_the_arm_cannot_make_fails_the_asker(world):
    """A move that stops advancing is the asker's failure to hear about."""
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False)
    stop = StopFlag()
    clock = MockClock()
    loop = driver.run(stop, clock)

    for _ in range(2):
        next(loop)
    arm.goal_status = franka.pf.GoalStatus.ABORTED
    answer = _mover(world, driver)(command.JointPosition(JOGGED))
    for _ in range(20):
        if answer.done():
            break
        next(loop)

    with pytest.raises(DeviceFault, match='stopped short') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)


def test_a_sync_move_whose_mode_the_speed_curve_of_the_robot_refuses_fails_the_asker_and_keeps_the_connection(
    world: pimm.World, monkeypatch: pytest.MonkeyPatch
):
    """pf refuses a torque loop whose reference does not fit the speed curve of the robot, and keeps the mode in
    force; the driver answers the move with that cause, and the next move needs no new connection."""
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False)
    loop = driver.run(StopFlag(), MockClock())
    for _ in range(2):  # through the opening move
        next(loop)
    monkeypatch.setattr(franka.pf, 'Robot', lambda *_args, **_kwargs: pytest.fail('the driver connected again'))
    refusal = franka.pf.ReferenceEnvelopeError('joint 3: the reference reaches 0.85 of the speed curve of the robot')
    arm.mode_raises = refusal
    move = _mover(world, driver)

    refused = move(command.JointPosition(JOGGED, mode=IMPEDANCE))
    for _ in range(20):
        if refused.done():
            break
        next(loop)
    with pytest.raises(DeviceFault, match='0.85') as answered:
        refused.result()
    assert answered.value.__cause__ is refusal

    arrived = move(command.JointPosition(JOGGED))
    for _ in range(20):
        if arrived.done():
            break
        next(loop)
    assert arrived.result() is MoveStatus.ARRIVED


def test_a_sync_move_with_a_malformed_command_answers_its_own_error_and_not_a_device_fault(world):
    """A command the driver cannot turn into a target is the asker's error, and the arm never sees it."""
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False)
    loop = driver.run(StopFlag(), MockClock())

    for _ in range(2):
        next(loop)
    answer = _mover(world, driver)(command.JointPosition(np.full(7, np.nan)))
    for _ in range(20):
        if answer.done():
            break
        next(loop)

    with pytest.raises(ValueError, match='does not name a joint target'):
        answer.result()


def test_an_arm_that_stopped_short_reads_error_until_a_move_lands(world):
    """A stall is not a fault the vendor reports, so without this the arm reads AVAILABLE at a pose nobody
    asked for."""
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False)
    states = RecordingEmitter()
    clock = MockClock()
    driver.state._bind(states, clock=clock)
    move = _mover(world, driver)
    stop = StopFlag()
    loop = driver.run(stop, clock)

    for _ in range(2):  # through the opening move
        next(loop)
    arm.goal_status = franka.pf.GoalStatus.ABORTED
    answer = move(command.JointPosition(JOGGED))
    for _ in range(20):
        if answer.done():
            break
        next(loop)
    next(loop)

    assert states.emitted[-1][1].status == RobotStatus.ERROR

    arm.goal_status = None  # whatever stalled the arm is cleared
    answer = move(command.JointPosition(PARK))
    for _ in range(20):
        if answer.done():
            break
        next(loop)
    answer.result()
    next(loop)

    assert states.emitted[-1][1].status == RobotStatus.AVAILABLE


def _stop_short(world, driver: franka.Robot, arm: FakeArm, loop) -> None:
    """Drive ``loop`` through a sync move the arm never lands, so the driver marks the arm as not where it put it."""
    arm.goal_status = franka.pf.GoalStatus.ABORTED
    answer = _mover(world, driver)(command.JointPosition(JOGGED))
    for _ in range(20):
        if answer.done():
            break
        next(loop)
    arm.goal_status = None


def _paced(loop: Iterator[pimm.Command], clock: MockClock) -> Iterator[pimm.Command]:
    """``loop`` with ``clock`` moved on by the control call period before each tick, so each tick reads the calls."""
    for wait in loop:
        yield wait
        clock.advance(franka.Robot._CONTROL_CALL_PERIOD_S)


def test_a_console_recover_call_that_clears_makes_an_arm_that_stopped_short_read_available(world):
    """The console reads the streamed status to decide whether a person may start an episode. A clear the arm
    answers CLEARED leaves it holding where it is, so ERROR would keep Start off until a move nobody can send."""
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False)
    states = RecordingEmitter()
    clock = MockClock()
    driver.state._bind(states, clock=clock)
    loop = _paced(driver.run(StopFlag(), clock), clock)
    for _ in range(2):  # through the opening move
        next(loop)
    _stop_short(world, driver, arm, loop)
    next(loop)
    assert states.emitted[-1][1].status == RobotStatus.ERROR

    answer = _recoverer(world, driver)(None)
    next(loop)
    next(loop)

    assert answer.result() is RecoveryOutcome.CLEARED
    assert states.emitted[-1][1].status == RobotStatus.AVAILABLE


def test_an_arm_in_reflex_with_no_error_flag_reads_error_and_the_driver_recovers_it(caplog):
    """A reflex with an empty reflex list leaves the arm in Reflex with error 0, and the arm refuses every streamed
    target. The driver reads ERROR and recovers on its own, as for a reflex that sets the error flag."""
    caplog.set_level(logging.WARNING, logger=franka.__name__)
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    states = RecordingEmitter()
    clock = MockClock()
    driver.state._bind(states, clock=clock)
    loop = _paced(driver.run(StopFlag(), clock), clock)
    for _ in range(2):  # through the opening move
        next(loop)
    arm.robot_mode = franka.pf.RobotMode.Reflex
    recoveries = arm.calls.count(Call.RECOVER_FROM_ERRORS)
    feed.push(command.JointPosition(positions=PARK))
    next(loop)

    assert states.emitted[-1][1].status == RobotStatus.ERROR
    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == recoveries + 1
    assert arm.robot_mode == franka.pf.RobotMode.Idle

    feed.push(command.JointPosition(positions=JOGGED))
    next(loop)

    assert states.emitted[-1][1].status == RobotStatus.AVAILABLE
    np.testing.assert_allclose(arm.targets[-1], JOGGED)
    assert caplog.messages.count(f'Robot error: {franka.EMPTY_REFLEX}') == 1


def test_a_ready_call_recovers_an_arm_in_reflex_with_no_error_flag(desk, world):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    ready = _readier(world, driver)
    loop = _paced(driver.run(StopFlag(), clock), clock)
    for _ in range(3):  # init + the opening move
        next(loop)
    arm.robot_mode = franka.pf.RobotMode.Reflex
    recoveries = arm.calls.count(Call.RECOVER_FROM_ERRORS)

    answer = ready(None)
    next(loop)

    assert answer.result() is None
    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == recoveries + 1
    assert arm.robot_mode == franka.pf.RobotMode.Idle


def test_a_sync_move_recovers_an_arm_that_enters_reflex_with_no_error_flag(world):
    arm = FakeArm(PARK, polls_to_reach=3)
    driver = _driver(arm, manage_desk=False)
    loop = driver.run(StopFlag(), MockClock())
    for _ in range(2):  # through the opening move
        next(loop)
    answer = _mover(world, driver)(command.JointPosition(JOGGED))
    next(loop)  # the move goes out
    recoveries = arm.calls.count(Call.RECOVER_FROM_ERRORS)
    arm.robot_mode = franka.pf.RobotMode.Reflex
    next(loop)

    assert not answer.done()
    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == recoveries + 1
    assert arm.robot_mode == franka.pf.RobotMode.Idle


def test_a_console_recover_call_that_does_not_clear_leaves_the_arm_reading_error(world, monkeypatch):
    """Only a clear that worked lifts the mark: a recovery that leaves the fault keeps the arm reading ERROR."""
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False)
    states = RecordingEmitter()
    clock = MockClock()
    driver.state._bind(states, clock=clock)
    loop = _paced(driver.run(StopFlag(), clock), clock)
    for _ in range(2):  # through the opening move
        next(loop)
    _stop_short(world, driver, arm, loop)
    monkeypatch.setattr(arm, 'recover_from_errors', lambda: False)

    answer = _recoverer(world, driver)(None)
    next(loop)
    next(loop)

    assert answer.result() is RecoveryOutcome.NOT_CLEARED
    assert states.emitted[-1][1].status == RobotStatus.ERROR


def test_the_state_answering_a_sync_move_carries_the_pose_the_arm_reached(world):
    """The sample before the arriving poll was taken mid-travel, and would read AVAILABLE at the pose the
    arm set out from."""
    arm = FakeArm(PARK, polls_to_reach=3)
    driver = _driver(arm, manage_desk=False)
    states = RecordingEmitter()
    clock = MockClock()
    driver.state._bind(states, clock=clock)
    stop = StopFlag()
    loop = driver.run(stop, clock)

    for _ in range(2):  # through the opening move
        next(loop)
    answer = _mover(world, driver)(command.JointPosition(JOGGED))
    for _ in range(20):
        if answer.done():
            break
        next(loop)

    answer.result()
    arrived = states.emitted[-1][1]
    assert arrived.status == RobotStatus.AVAILABLE
    np.testing.assert_allclose(arrived.q, JOGGED)


def test_a_move_that_lands_as_its_deadline_expires_is_an_arrival():
    """The deadline stops the poll loop before it asks again, so a goal that landed just then is unseen."""
    arm = FakeArm(PARK, polls_to_reach=10**9)  # it never lands on a poll of its own
    driver = _driver(arm, manage_desk=False)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    travel = _arm(driver, clock).move_to(JOGGED, None)

    next(travel)  # the first poll: the goal is in flight
    clock.advance(60.0)  # the deadline expires
    arm.goal_status = franka.pf.GoalStatus.REACHED  # and the goal lands in the same moment

    with pytest.raises(StopIteration) as done:
        next(travel)
    assert done.value.value is franka.MoveStatus.ARRIVED
    # Only the goal itself was commanded: an arrival is not answered with a hold at where the arm stands
    assert arm.calls.count(Call.SET_TARGET_JOINTS) == 1


def test_a_move_that_the_guard_shortened_as_its_deadline_expires_is_bounded():
    """The deadline hides the last poll, so the late read of the goal reports how it settled."""
    arm = FakeArm(PARK, polls_to_reach=10**9)  # it never lands on a poll of its own
    driver = _driver(arm, manage_desk=False)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    travel = _arm(driver, clock).move_to(JOGGED, None)

    next(travel)  # the first poll: the goal is in flight
    clock.advance(60.0)  # the deadline expires
    arm.goal_status = franka.pf.GoalStatus.BOUNDED  # and the guard settles the goal in the same moment

    with pytest.raises(StopIteration) as done:
        next(travel)
    assert done.value.value is MoveStatus.BOUNDED
    assert arm.calls.count(Call.SET_TARGET_JOINTS) == 1


def test_a_fault_that_lands_with_the_arrival_reads_error_rather_than_available():
    """The state answering a move reports the arm as the vendor describes it, not as the goal reported."""
    arm = FakeArm(PARK, polls_to_reach=1)  # the first poll of the goal already reports it reached
    driver = _driver(arm, manage_desk=False)
    states = RecordingEmitter()
    clock = MockClock()
    driver.state._bind(states, clock=clock)
    travel = _arm(driver, clock).move_to(JOGGED, None)

    arm.error = 1
    with pytest.raises(StopIteration) as done:
        next(travel)

    assert done.value.value is franka.MoveStatus.ARRIVED
    assert states.emitted[-1][1].status == RobotStatus.ERROR


def test_a_sync_move_that_never_arrives_times_out_and_holds_where_the_arm_stopped(world):
    """A goal the controller never converges on is not an error the vendor reports, so the deadline is what
    ends the move."""
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False)
    states = RecordingEmitter()
    clock = MockClock()
    driver.state._bind(states, clock=clock)
    move = _mover(world, driver)
    stop = StopFlag()
    loop = driver.run(stop, clock)

    for _ in range(2):  # through the opening move, which still lands
        next(loop)
    arm.polls_to_reach = 10**9  # from here the goal stays in flight
    answer = move(command.JointPosition(JOGGED))
    for _ in range(int(franka._Arm._MOVE_GRACE_S) * 4):
        if answer.done():
            break
        clock.advance(1.0)
        next(loop)

    with pytest.raises(DeviceFault, match='stopped short') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, TimeoutError)
    np.testing.assert_allclose(arm.targets[-1], PARK)
    np.testing.assert_allclose(arm.targets[-2], JOGGED)
    # Published before the asker heard: a caller that starts recovering must not read the arm as available
    assert states.emitted[-1][1].status == RobotStatus.ERROR


def _refusals(caplog) -> list[str]:
    """The lines the refusal log wrote."""
    return [record.message for record in caplog.records if record.message.startswith('The arm refused a move')]


def test_a_status_read_off_a_goal_is_equal_to_its_member_and_not_identical():
    status = REFUSED.status

    assert status == franka.pf.GoalStatus.ABORTED
    assert status is not franka.pf.GoalStatus.ABORTED


def test_a_reading_the_driver_does_not_recognise_counts_as_a_triggered_safe_input():
    """A level or an input the driver does not recognise reads as triggered, never as clear."""
    level = franka._SafeInputs._level
    assert not franka._SafeInputs._triggered('x31', level(CLEAR))
    assert franka._SafeInputs._triggered('x31', level(STOPPED))
    assert franka._SafeInputs._triggered('x31', level('a state this control box has never sent'))
    assert franka._SafeInputs._triggered('x5', level('Inactive'))


def test_the_safe_inputs_of_an_arm_moving_under_a_policy_read_as_clear(desk):
    """The reading the lab control box sends while the arm moves normally lets the driver clear a fault."""
    watch = _safe_inputs(_driver(FakeArm(PARK)))

    watch.sample()

    assert watch.confirmed_clear


@pytest.mark.parametrize(
    ('name', 'state'),
    [
        ('x31', 'Inactive'),
        ('x31', 'AcknowledgeRequired'),
        ('x4', 'Active'),
        ('guidingEnableButton', 'Active'),
        ('x32', 'AcknowledgeRequired'),
        ('x33', 'Invalid'),
    ],
)
def test_a_pressed_stop_a_held_enabling_device_or_a_pending_acknowledge_is_not_clear(desk, name, state):
    """Each state that means a person acts on the arm, or that Desk wants a person to confirm, holds the driver."""
    watch = _safe_inputs(_driver(FakeArm(PARK)))
    desk.safe_inputs[name] = state

    watch.sample()

    assert watch.triggered == [name]
    assert not watch.confirmed_clear


def test_the_driver_logs_a_safe_input_that_changes(desk, caplog):
    """A safe input that goes triggered logs a prohibition, and one that clears logs a permission."""
    caplog.set_level(logging.INFO)
    watch = _safe_inputs(_driver(FakeArm(PARK)))

    watch.sample()
    desk.safe_inputs['x31'] = STOPPED
    watch.sample()
    desk.safe_inputs['x31'] = CLEAR
    watch.sample()

    assert "safe inputs ['x31'] are triggered" in caplog.text
    assert 'permits motion' in caplog.text


def test_entering_the_watch_leaves_a_reading_in_hand(desk):
    """The watch samples before it returns, so it never reports a clear box it has not read."""
    watch = _safe_inputs(_driver(FakeArm(PARK)))
    desk.safe_inputs['x31'] = STOPPED

    with watch:
        assert watch.triggered == ['x31']


def test_the_refusal_the_arm_logs_names_the_safe_input_that_prohibits_motion(desk, caplog):
    """libfranka's own words name no cause, so the refused move carries the input the control box reports."""
    driver = _driver(FakeArm(PARK))
    watch = _safe_inputs(driver)
    desk.safe_inputs['x31'] = STOPPED
    watch.sample()

    _connected_arm(driver, MockClock(), watch).note_refusals(REFUSED)

    assert _refusals(caplog) == ["The arm refused a move: scripted; safe inputs ['x31'] are triggered"]


def test_a_refusal_names_no_safe_input_where_nothing_reads_them(desk, caplog):
    """Without a reading there is nothing to attribute the refusal to, and the line says only what the arm said."""
    driver = _driver(FakeArm(PARK), manage_desk=False)

    _arm(driver, MockClock()).note_refusals(REFUSED)

    assert _refusals(caplog) == ['The arm refused a move: scripted']


def test_a_refusal_names_no_safe_input_the_control_box_has_stopped_confirming(desk, caplog):
    """A trip nobody can confirm still standing is not evidence about the move the arm refuses now."""
    driver = _driver(FakeArm(PARK))
    watch = _safe_inputs(driver)
    desk.safe_inputs['x31'] = STOPPED
    watch.sample()  # a trip is on the record, and then the control box goes quiet

    def unreachable() -> dict[str, Any]:
        raise ConnectionError('the control box stopped answering')

    desk.safety_status = unreachable
    watch.sample()
    _connected_arm(driver, MockClock(), watch).note_refusals(REFUSED)

    assert _refusals(caplog) == ['The arm refused a move: scripted']


def test_the_driver_logs_one_line_for_a_wall_of_refusals(desk, caplog):
    """The wall is hundreds of lines libfranka prints itself, so a line per refusal buries the one that names why."""
    driver = _driver(FakeArm(PARK))
    watching = _arm(driver, MockClock())

    watching.note_refusals(REFUSED)
    watching.note_refusals(REFUSED)

    assert _refusals(caplog) == ['The arm refused a move: scripted'], 'the wall of refusals was logged in full'


def test_a_second_move_the_arm_refuses_is_counted_with_the_first(desk, caplog):
    """The count is the diagnosis, so refusals spanning two moves must not read as one."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    watching = _arm(driver, clock)

    watching.note_refusals(REFUSED)  # the arm refuses one move
    watching.command_target(PARK, None)  # the next is dispatched
    watching.note_refusals(REFUSED)  # and refused in its turn
    clock.advance(franka._Arm._REFUSAL_QUIET_S)
    watching.note_refusals(ACCEPTED)  # then the arm takes a goal again

    assert 'The arm refused 2 moves in a row' in caplog.text


def test_a_refusal_that_never_lets_up_is_not_reported_as_recovered(desk, caplog):
    """The summary says the arm accepts moves again, so a goal it has accepted is what earns it."""
    driver = _driver(FakeArm(PARK))
    clock = MockClock()
    watching = _arm(driver, clock)

    watching.note_refusals(REFUSED)
    watching.command_target(PARK, None)
    watching.note_refusals(REFUSED)  # and every goal after it stays refused
    clock.advance(franka._Arm._REFUSAL_QUIET_S * 3)
    watching.note_refusals(REFUSED)

    assert 'accepts them again' not in caplog.text


def test_a_move_a_safe_input_stopped_fails_rather_than_going_again(desk):
    """The driver cannot tell a bouncing contact from a person's hand, so a trip ends the move every time."""
    arm = FakeArm(PARK, goal_status=franka.pf.GoalStatus.ABORTED)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    desk.safe_inputs['x31'] = STOPPED
    travel = _arm(driver, clock).move_to(JOGGED, None)

    with pytest.raises(RuntimeError, match='stopped short'):
        _drive(travel, clock)

    assert clock.now() == 0.0, 'the move waited on the safe input rather than failing'
    assert arm.calls.count(Call.SET_TARGET_JOINTS) == 1, 'the arm was sent to the target a second time'
    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == 0, 'a triggered safe input was answered with a recovery'


def test_a_move_clears_a_fault_the_arm_holds_and_lands(desk):
    """A latched reflex rejects every move and sets no error flag, so the refused goal is what the driver reads."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    driving = _arm(driver, clock)
    driving.note_refusals(REFUSED)  # the arm rejected the last goal and still holds the fault

    _drive(driving.move_to(JOGGED, None), clock)

    np.testing.assert_allclose(arm.q, JOGGED)
    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == 1
    assert arm.calls.count(Call.SET_TARGET_JOINTS) == 1, 'the move went out once, into an arm that takes it'


def test_a_fault_the_recovery_cannot_clear_says_what_the_operator_must_do(desk):
    """Nothing here can lift such a fault, so the move fails naming the state rather than a missed target."""
    arm = FakeArm(PARK)
    arm.error = 1  # the recovery runs and reports the fault still there
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    driving = _arm(driver, clock)
    driving.note_refusals(REFUSED)

    with pytest.raises(RuntimeError, match='clear the error in Desk'):
        _drive(driving.move_to(JOGGED, None), clock)

    assert arm.calls.count(Call.SET_TARGET_JOINTS) == 0, 'the move went out into an arm that rejects it'


def test_a_fault_is_left_alone_while_the_safe_inputs_have_never_been_read(desk):
    """`manage_desk=False` takes no reading at all, and an unread box names no input — which is not
    the same as a clear one. The recovery waits for a reading rather than assuming the arm is free."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    unread = franka._SafeInputs(driver._ip, None)  # no credentials: `sample` returns without reading
    driving = _connected_arm(driver, clock, unread)
    driving.note_refusals(REFUSED)

    assert not unread.triggered, 'the flattened view is what made this look clear'
    assert not unread.confirmed_clear

    _drive(driving.move_to(JOGGED, None), clock)

    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == 0, 'an unknown safe-input state was recovered through'


def test_a_fault_is_left_alone_when_the_last_reading_failed_over_a_triggered_input(desk):
    """A control box that stops answering keeps the run going and marks the reading unsampled, retaining
    the inputs it last found triggered. Recovering there releases a fault a person is still holding."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    watch = _safe_inputs(driver)
    desk.safe_inputs['x31'] = STOPPED
    watch.sample()
    desk.unreachable = True  # the box stops answering, so the next sample keeps the reading and unsets `sampled`
    watch.sample()
    driving = _connected_arm(driver, clock, watch)
    driving.note_refusals(REFUSED)

    assert not watch.triggered, 'an unsampled reading names no input, which is what hid the trip'
    assert not watch.confirmed_clear

    _drive(driving.move_to(JOGGED, None), clock)

    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == 0, 'a retained trip was recovered through'


def test_a_fault_is_cleared_on_a_reading_that_found_every_safe_input_clear(desk):
    """The boundary the two tests above must not cross: a real clear reading still recovers, or the
    guard has turned the whole fault-clearing off."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    watch = _safe_inputs(driver)
    watch.sample()
    driving = _connected_arm(driver, clock, watch)
    driving.note_refusals(REFUSED)

    assert watch.confirmed_clear

    _drive(driving.move_to(JOGGED, None), clock)

    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == 1, 'a clear reading no longer clears the fault'


def test_a_fault_a_triggered_safe_input_holds_is_left_for_the_person_to_clear(desk):
    """A safe input trips on a hand as much as on a reflex, so the driver clears nothing until the person does."""
    arm = FakeArm(PARK, goal_status=franka.pf.GoalStatus.ABORTED)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    watch = _safe_inputs(driver)
    desk.safe_inputs['x31'] = STOPPED
    watch.sample()
    driving = _connected_arm(driver, clock, watch)
    driving.note_refusals(REFUSED)

    with pytest.raises(RuntimeError, match='stopped short'):
        _drive(driving.move_to(JOGGED, None), clock)

    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == 0


def test_a_refused_sync_move_logs_the_refusal_itself(desk, world, caplog):
    """The move that fails logs the refusal itself."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    move = _mover(world, driver)
    watch = _safe_inputs(driver)
    desk.safe_inputs['x4'] = 'Active'  # a held enabling device; a pressed emergency stop refuses before the arm
    watch.sample()
    driving = _connected_arm(driver, clock, watch)
    answer = move(command.JointPosition(JOGGED))
    asked = driving.moves.next_request()
    assert isinstance(asked, pimm.calls.Call)
    arm.goal_status = franka.pf.GoalStatus.ABORTED  # the arm refuses only once the move is under way

    _drive(driving.sync_move(asked), clock)

    with pytest.raises(DeviceFault, match='stopped short') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)
    assert _refusals(caplog) == ["The arm refused a move: scripted; safe inputs ['x4'] are triggered"]


def test_a_sync_move_answers_the_release_instruction_while_the_emergency_stop_is_pressed(desk, world):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    move = _mover(world, driver)
    watch = _safe_inputs(driver)
    desk.safe_inputs[franka.EMERGENCY_STOP_INPUT] = STOPPED
    watch.sample()
    driving = _connected_arm(driver, clock, watch)
    answer = move(command.JointPosition(JOGGED))
    asked = driving.moves.next_request()
    assert isinstance(asked, pimm.calls.Call)

    _drive(driving.sync_move(asked), clock)

    with pytest.raises(DeviceFault, match=franka.EMERGENCY_STOP_PRESSED) as raised:
        answer.result()
    assert raised.value.kind is FaultKind.E_STOP
    assert not arm.targets


def test_the_teardown_park_logs_the_move_the_arm_refused(desk, caplog):
    """The park swallows its own failure, so the refusal has to be recorded before it does."""
    arm = FakeArm(PARK, goal_status=franka.pf.GoalStatus.ABORTED)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    watch = _safe_inputs(driver)
    desk.safe_inputs['x31'] = STOPPED
    watch.sample()

    _drive(_connected_arm(driver, clock, watch).park(at_teardown=True), clock)

    assert _refusals(caplog) == ["The arm refused a move: scripted; safe inputs ['x31'] are triggered"]


def test_a_move_the_arm_refused_as_its_deadline_expired_is_still_logged(desk, caplog):
    """The hold target the deadline sets replaces the goal, so nothing after this reading can name the refusal."""
    arm = FakeArm(PARK, polls_to_reach=10**9)  # it never lands on a poll of its own
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    watch = _safe_inputs(driver)
    desk.safe_inputs['x31'] = STOPPED
    watch.sample()
    travel = _connected_arm(driver, clock, watch).move_to(JOGGED, None)

    next(travel)  # the first poll: the goal is in flight
    clock.advance(60.0)  # the deadline expires
    arm.goal_status = franka.pf.GoalStatus.ABORTED  # and the arm refuses in the same moment

    with pytest.raises(TimeoutError, match='stopped short'):
        next(travel)

    assert _refusals(caplog) == ["The arm refused a move: scripted; safe inputs ['x31'] are triggered"]


def test_a_move_that_merely_ran_out_of_time_is_no_refusal(desk, caplog):
    """The count is of refusals, and a goal still in flight at the deadline has refused nothing."""
    arm = FakeArm(PARK, polls_to_reach=10**9)  # it never lands on a poll of its own
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    watch = _safe_inputs(driver)
    desk.safe_inputs['x31'] = STOPPED
    watch.sample()
    travel = _connected_arm(driver, clock, watch).move_to(JOGGED, None)

    next(travel)  # the first poll: the goal is in flight
    clock.advance(60.0)  # the deadline expires, and the goal is still in flight

    with pytest.raises(TimeoutError, match='stopped short'):
        next(travel)

    assert _refusals(caplog) == []


def _move_under_a_slow_reference(mode: command.ControlModeType | None) -> Iterator[pimm.Command]:
    """A move of 0.5 rad on joint 1 under ``mode``, by a driver whose reference moves 0.1 rad/s, never arriving."""
    arm = FakeArm(PARK, polls_to_reach=10**9)
    driver = _driver(arm, max_reference_speed=0.1)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    travel = _connected_arm(driver, clock, _safe_inputs(driver)).move_to(JOGGED, mode)
    next(travel)  # the first poll: the goal is in flight
    clock.advance(8.0)  # the 0.5 rad take 5 s at 0.1 rad/s; the dynamics factor allows the move about 6 s
    return travel


def test_an_impedance_move_gets_the_time_its_reference_speed_cap_needs(desk):
    next(_move_under_a_slow_reference(IMPEDANCE))  # still in flight, not stopped short


def _move_under_a_braked_reference(**driver_kwargs: Any) -> tuple[Iterator[pimm.Command], MockClock]:
    """A move of 0.5 rad on joint 1 under ``IMPEDANCE`` on a fresh connection, never arriving, whose reference takes
    20 s on the speed curve of the robot. At the flat speed cap of 1 rad/s it takes 0.5 s."""
    arm = FakeArm(PARK, polls_to_reach=10**9)
    arm.robot_curve_travel_s = 20.0
    driver = _driver(arm, **driver_kwargs)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    travel = _connected_arm(driver, clock, _safe_inputs(driver)).move_to(JOGGED, IMPEDANCE)
    next(travel)  # the first poll: the goal is in flight
    return travel, clock


def test_an_impedance_move_gets_the_time_its_reference_takes_on_the_speed_curve_of_the_robot(desk: FakeDesk):
    travel, clock = _move_under_a_braked_reference(max_gripper_point_speed=None)

    clock.advance(24.9)  # the 20 s of the reference and the 5 s of grace
    next(travel)  # still in flight, not stopped short
    clock.advance(0.2)
    with pytest.raises(TimeoutError, match='stopped short'):
        next(travel)


def test_an_impedance_move_adds_the_time_of_the_gripper_point_cap_to_the_travel_of_its_reference(desk: FakeDesk):
    # 1.15 m of reach times the 0.5 rad of the move, at 0.1 m/s of the gripper point: 5.75 s
    travel, clock = _move_under_a_braked_reference(max_gripper_point_speed=0.1)

    clock.advance(30.7)
    next(travel)  # still in flight, not stopped short
    clock.advance(0.1)
    with pytest.raises(TimeoutError, match='stopped short'):
        next(travel)


@pytest.mark.parametrize('mode', [None, command.PositionControl()], ids=['no mode', 'position control'])
def test_a_move_under_no_impedance_keeps_the_time_its_dynamics_factor_allows(desk, mode):
    with pytest.raises(TimeoutError, match='stopped short'):
        next(_move_under_a_slow_reference(mode))


def test_a_move_the_arm_reached_ends_the_refusal_streak(desk, caplog):
    """The count says the refusals ran in a row, so a goal the arm reached has to end it."""
    driver = _driver(FakeArm(PARK))
    clock = MockClock()
    watching = _arm(driver, clock)

    watching.note_refusals(REFUSED)
    watching.note_refusals(ARRIVED)  # the arm reaches a goal, inside the quiet time
    watching.command_target(PARK, None)
    watching.note_refusals(REFUSED)  # and refuses a later one, which starts its own streak
    clock.advance(franka._Arm._REFUSAL_QUIET_S)
    watching.note_refusals(ARRIVED)

    assert 'moves in a row' not in caplog.text
    assert len(_refusals(caplog)) == 2, 'the two refusals were counted as one streak'


def test_a_run_whose_move_the_arm_refuses_fails_the_asker_and_logs_the_refusal(desk, world, caplog):
    """End to end: the move fails the caller, and the refusal is logged as it fails."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    move = _mover(world, driver)
    loop = driver.run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.goal_status = franka.pf.GoalStatus.ABORTED
    answer = move(command.JointPosition(JOGGED))
    next(loop)  # into the move, which the arm refuses

    with pytest.raises(DeviceFault, match='stopped short') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)
    assert _refusals(caplog) == ['The arm refused a move: scripted']

    next(loop)  # and the loop carries on rather than raising
    assert arm.calls.count(Call.SET_TARGET_JOINTS) == 2, 'the refused move was made again'


def test_a_commands_mode_reaches_the_arm_with_the_gains_it_named(desk):
    """Skipping a mode already running is the vendor's, so the driver hands over every command's."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    stop = StopFlag()
    clock = MockClock()
    loop = driver.run(stop, clock)

    for _ in range(3):
        next(loop)  # init + the opening move
    feed.push(command.JointPosition(positions=JOGGED, mode=IMPEDANCE))
    for _ in range(2):
        next(loop)
    stop.stopped = True
    _drive(loop, clock)

    assert isinstance(arm.modes[0], franka.pf.InternalImpedance), 'the arm did not start in its native law'
    applied = [m for m in arm.modes if isinstance(m, franka.pf.SoftwareImpedance)]
    assert applied, 'the command named a mode the arm was never put under'
    assert applied[-1].kq == list(IMPEDANCE.kq), 'the gains the command named did not reach the arm'


# The grip point of the 2F-85, 155 mm along the flange approach axis.
FLANGE_TO_GRIPPER = geom.Transform3D(np.array([0.0, 0.0, 0.155]))
TURNED_IMPEDANCE = command.Impedance(
    kq=(40.0,) * 7, kqd=(4.0,) * 7, kx=(400.0,) * 6, kxd=(37.0,) * 6, frame=geom.Transform3D(rotation=TURN)
)


def _streamed_mode(mode: command.Impedance, **driver_kwargs) -> Any:
    """The pf mode the arm runs once a streamed joint command under ``mode`` lands."""
    arm = FakeArm(PARK)
    driver = _driver(arm, **driver_kwargs)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    loop = driver.run(StopFlag(), MockClock())
    for _ in range(3):
        next(loop)
    feed.push(command.JointPosition(positions=JOGGED, mode=mode))
    for _ in range(2):
        next(loop)
    return arm.modes[-1]


@pytest.mark.parametrize(
    'frame, point',
    [
        (geom.Transform3D.identity, [0.0, 0.0, 0.155]),
        (DROID_EE_FRAME, [0.0, 0.0, 0.0]),
        (geom.Transform3D(np.array([0.01, 0.0, -0.1])), [0.01, 0.0, 0.055]),
    ],
    ids=['gripper', 'flange', 'offset'],
)
def test_an_impedance_frame_reaches_the_arm_as_its_stiffness_point_on_the_flange(desk, frame, point):
    """``Impedance.frame`` is measured from ``gripper``, and the arm takes the point in flange axes."""
    mode = _streamed_mode(dataclasses.replace(IMPEDANCE, frame=frame))
    np.testing.assert_allclose(mode.stiffness_point, point, atol=1e-12)


def test_an_impedance_mode_caps_the_reference_at_1_rad_s_per_joint_and_0_7_m_s_at_the_gripper(desk):
    mode = _streamed_mode(IMPEDANCE)
    assert mode.max_reference_speed == [1.0] * 7
    assert mode.max_tool_point_speed == 0.7
    np.testing.assert_allclose(mode.tool_point, FLANGE_TO_GRIPPER.translation, atol=1e-12)


def test_the_reference_speed_caps_come_from_the_driver_configuration(desk):
    mode = _streamed_mode(IMPEDANCE, max_reference_speed=1.3, max_gripper_point_speed=None)
    assert mode.max_reference_speed == [1.3] * 7
    assert mode.max_tool_point_speed is None


def test_a_streamed_impedance_at_a_turned_frame_leaves_the_arm_alone(desk):
    """The arm takes a stiffness point and no orientation, so a mode naming a turned frame is refused."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    stop = StopFlag()
    clock = MockClock()
    loop = driver.run(stop, clock)

    for _ in range(3):
        next(loop)
    mark, targets = len(arm.modes), len(arm.targets)
    feed.push(command.JointPosition(positions=JOGGED, mode=TURNED_IMPEDANCE))
    for _ in range(2):
        next(loop)

    assert arm.modes[mark:] == [], 'the arm changed law for a mode it cannot run'
    assert len(arm.targets) == targets, 'the arm got a target under a mode it cannot run'


def test_a_sync_move_under_an_impedance_at_a_turned_frame_answers_a_refusal(world):
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False)
    loop = driver.run(StopFlag(), MockClock())

    for _ in range(2):
        next(loop)
    answer = _mover(world, driver)(command.JointPosition(JOGGED, mode=TURNED_IMPEDANCE))
    for _ in range(20):
        if answer.done():
            break
        next(loop)

    with pytest.raises(ValueError, match='turned stiffness frame'):
        answer.result()


def test_the_arm_state_carries_the_pose_of_the_gripper_site():
    """The arm reports its flange, and the driver publishes the grip point of the 2F-85 on it."""
    arm = FakeArm(PARK)
    flange = geom.Transform3D(np.array([0.4, -0.1, 0.3]), TURN)
    arm.flange_pose = flange.as_vector(QUAT)
    driver = _driver(arm, manage_desk=False)
    states = RecordingEmitter()
    driver.state._bind(states, clock=MockClock())
    loop = driver.run(StopFlag(), MockClock())

    for _ in range(2):
        next(loop)

    np.testing.assert_allclose(
        states.emitted[-1][1].ee_pose.as_matrix, (flange * FLANGE_TO_GRIPPER).as_matrix, atol=1e-6
    )


def test_a_cartesian_command_is_solved_for_the_flange_under_the_gripper_site(desk):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    loop = driver.run(StopFlag(), MockClock())
    target = geom.Transform3D(np.array([0.5, 0.1, 0.2]), TURN)

    for _ in range(3):
        next(loop)
    feed.push(command.CartesianPosition(pose=target))
    for _ in range(2):
        next(loop)

    solved = geom.Transform3D.from_vector(arm.ik_targets[-1], QUAT)
    np.testing.assert_allclose(solved.as_matrix, (target * FLANGE_TO_GRIPPER.inv).as_matrix, atol=1e-12)


# How far an arm at rest under impedance stands off the target it committed: above it, and off it in joint space.
REST_STANDOFF_M = np.array([0.0, 0.0, 0.0015])
REST_STANDOFF_RAD = np.array([0.0, 0.002, 0.0, -0.002, 0.0, 0.001, 0.0])
ONE_MM_DOWN = command.CartesianDelta(geom.Transform3D(np.array([0.0, 0.0, -0.001])))
SMALL_JOINT_STEP = np.array([0.0, -0.001, 0.0, 0.001, 0.0, 0.0, 0.0])


def _parked_off_its_target(arm: FakeArm, **kwargs) -> tuple[ManualCommandReceiver, Iterator[pimm.Command]]:
    """A run of ``arm`` past its opening move, with the arm at rest off the park target it committed."""
    driver = _driver(arm, **kwargs)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    loop = driver.run(StopFlag(), MockClock())
    for _ in range(3):  # init + the opening move
        next(loop)
    np.testing.assert_array_equal(arm.targets[-1], PARK)
    arm.committed_target = PARK  # pf commits a target that no box shortens as it is
    arm.q = PARK + REST_STANDOFF_RAD
    committed = _flange_at(PARK)
    arm.flange_pose = geom.Transform3D(committed.translation + REST_STANDOFF_M, committed.rotation).as_vector(QUAT)
    return feed, loop


def _solved_flange(arm: FakeArm) -> geom.Transform3D:
    return geom.Transform3D.from_vector(arm.ik_targets[-1], QUAT)


def test_a_cartesian_delta_moves_the_committed_pose_of_an_arm_that_rests_above_it(desk):
    """A 1 mm jog down from the measured pose of an arm that rests 1.5 mm above its target would move it up."""
    arm = FakeArm(PARK)
    feed, loop = _parked_off_its_target(arm)

    feed.push(ONE_MM_DOWN)
    for _ in range(2):
        next(loop)

    committed = _flange_at(PARK)
    one_mm_below = geom.Transform3D(committed.translation - [0.0, 0.0, 0.001], committed.rotation)
    np.testing.assert_allclose(_solved_flange(arm).as_matrix, one_mm_below.as_matrix, atol=1e-9)


def test_a_joint_delta_moves_the_committed_joints_of_an_arm_that_rests_off_them(desk):
    arm = FakeArm(PARK)
    feed, loop = _parked_off_its_target(arm)

    feed.push(command.JointDelta(velocities=SMALL_JOINT_STEP))
    for _ in range(2):
        next(loop)

    np.testing.assert_allclose(arm.targets[-1], PARK + SMALL_JOINT_STEP, atol=1e-12)


def test_a_cartesian_delta_after_a_recovery_moves_the_measured_pose(desk):
    """A recovery stops the arm where it stands, off the target committed before it, so a jog starts from the arm."""
    arm = FakeArm(PARK)
    feed, loop = _parked_off_its_target(arm)
    recoveries = arm.calls.count(Call.RECOVER_FROM_ERRORS)
    arm.error, arm.error_message, arm.recover_clears = 1, 'cartesian_reflex', True
    next(loop)
    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == recoveries + 1

    feed.push(ONE_MM_DOWN)
    for _ in range(2):
        next(loop)

    measured = geom.Transform3D.from_vector(arm.flange_pose, QUAT)
    np.testing.assert_allclose(_solved_flange(arm).translation, measured.translation - [0.0, 0.0, 0.001], atol=1e-6)


def test_a_joint_delta_after_the_brakes_closed_for_idle_time_moves_the_measured_joints(desk):
    """A stop moves the reference of the arm to the measured joints, so the arm no longer holds its committed target."""
    arm = FakeArm(PARK)
    driver = _driver(arm, brake_after_idle_s=30.0)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    clock = MockClock()
    loop = driver.run(StopFlag(), clock)
    for _ in range(3):  # init + the opening move
        next(loop)
    arm.committed_target = PARK
    arm.goal_status = franka.pf.GoalStatus.REACHED  # the fake arm then rests where it stands
    arm.q = PARK + REST_STANDOFF_RAD
    next(loop)  # the driver reads the arm at rest off its target
    clock.advance(30.0)
    next(loop)
    assert Call.CLOSE_BRAKES in desk.calls

    feed.push(command.JointDelta(velocities=SMALL_JOINT_STEP))
    for _ in range(2):
        next(loop)

    np.testing.assert_allclose(arm.targets[-1], PARK + REST_STANDOFF_RAD + SMALL_JOINT_STEP, atol=1e-6)


@pytest.mark.parametrize(
    'goal', [franka.pf.GoalStatus.IN_FLIGHT, franka.pf.GoalStatus.ABORTED], ids=['in-flight', 'refused']
)
def test_a_joint_delta_before_the_arm_settles_at_its_target_moves_the_measured_joints(desk, goal):
    """A streamed policy adds each delta to the arm as it is, so the targets cannot run ahead of an arm that lags."""
    arm = FakeArm(PARK)
    feed, loop = _parked_off_its_target(arm)
    arm.goal_status = goal
    next(loop)

    feed.push(command.JointDelta(velocities=SMALL_JOINT_STEP))
    for _ in range(2):
        next(loop)

    np.testing.assert_allclose(arm.targets[-1], PARK + REST_STANDOFF_RAD + SMALL_JOINT_STEP, atol=1e-6)


# The fastest joint at rest in a recorded Franka episode stays under 0.004 rad/s; pf calls a goal REACHED up to 0.05.
@pytest.mark.parametrize(
    'speed, start', [(0.004, PARK), (0.03, PARK + REST_STANDOFF_RAD)], ids=['at-rest', 'reached-and-moving']
)
def test_a_joint_delta_starts_from_the_committed_joints_only_while_the_arm_stands_still(desk, speed, start):
    """pf reports a goal REACHED while the arm still moves, and a streamed delta from its target would run ahead."""
    arm = FakeArm(PARK)
    feed, loop = _parked_off_its_target(arm)
    arm.goal_status = franka.pf.GoalStatus.REACHED
    arm.dq = np.where(np.arange(7) == 1, speed, 0.0)
    next(loop)

    feed.push(command.JointDelta(velocities=SMALL_JOINT_STEP))
    for _ in range(2):
        next(loop)

    np.testing.assert_allclose(arm.targets[-1], start + SMALL_JOINT_STEP, atol=1e-6)


def test_a_joint_delta_starts_from_the_committed_joints_under_the_at_rest_speed_of_the_driver(desk):
    """An arm whose joints read a higher speed at rest stands still under the speed that its driver sets."""
    arm = FakeArm(PARK)
    feed, loop = _parked_off_its_target(arm, at_rest_joint_speed=0.04)
    arm.goal_status = franka.pf.GoalStatus.REACHED
    arm.dq = np.where(np.arange(7) == 1, 0.03, 0.0)
    next(loop)

    feed.push(command.JointDelta(velocities=SMALL_JOINT_STEP))
    for _ in range(2):
        next(loop)

    np.testing.assert_allclose(arm.targets[-1], PARK + SMALL_JOINT_STEP, atol=1e-6)


def test_a_cartesian_delta_whose_kinematics_lose_the_arm_answers_with_an_arm_fault(desk, world):
    """The forward kinematics read the robot when no control loop runs, and that read can lose the connection."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    move = _mover(world, driver)
    loop = driver.run(StopFlag(), MockClock())
    for _ in range(3):  # init + the opening move
        next(loop)
    arm.committed_target = PARK
    arm.fk_raises = RuntimeError('libfranka: UDP receive: Timeout')

    answer = move(ONE_MM_DOWN)
    for _ in range(3):
        if answer.done():
            break
        next(loop)

    with pytest.raises(DeviceFault) as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert Call.STOP in arm.calls, 'the driver kept driving an arm it lost'


def test_a_command_pinning_no_mode_returns_the_arm_to_its_native_law(desk):
    """A mode is pinned per command, so one that names none does not inherit what the last one ran under."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    stop = StopFlag()
    clock = MockClock()
    loop = driver.run(stop, clock)

    for _ in range(3):
        next(loop)
    feed.push(command.JointPosition(positions=JOGGED, mode=IMPEDANCE))
    for _ in range(2):
        next(loop)
    mark = len(arm.modes)
    feed.push(command.JointPosition(positions=PARK))
    for _ in range(2):
        next(loop)
    stop.stopped = True
    _drive(loop, clock)

    assert isinstance(arm.modes[mark], franka.pf.InternalImpedance)


class _CountedReads(pimm.SignalReceiver):
    """An empty queue that counts its reads. Across processes, each read is one round trip to the pipe manager."""

    def __init__(self):
        self.reads = 0

    def read(self) -> None:
        self.reads += 1
        return None


def _step(loop: Iterator[pimm.Command], clock: MockClock) -> None:
    """Step ``loop`` one tick, and advance ``clock`` by the wait it asks for, as a world would."""
    wait = next(loop)
    if isinstance(wait, pimm.Sleep):
        clock.advance(wait.seconds)


def _run_for(loop: Iterator[pimm.Command], clock: MockClock, seconds: float) -> int:
    """Step ``loop`` until ``clock`` passes ``seconds``, and count the ticks."""
    ticks = 0
    while clock.now() < seconds:
        _step(loop, clock)
        ticks += 1
    return ticks


def test_the_loop_reads_the_control_calls_at_100_hz_and_the_moves_at_each_tick():
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False)
    reads = {name: _CountedReads() for name in ('ready', 'set_bounds', 'recover', 'sync_move', 'commands')}
    for name in ('ready', 'set_bounds', 'recover', 'sync_move'):
        getattr(driver, name).requests._bind(reads[name])
    driver.commands._bind(reads['commands'])
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)

    ticks = _run_for(driver.run(StopFlag(), clock), clock, 1.0)

    assert ticks > 0.95 * franka._Arm._LOOP_HZ
    control_reads = {name: reads[name].reads for name in ('ready', 'set_bounds', 'recover')}
    assert max(control_reads.values()) <= 100, control_reads
    assert min(reads['sync_move'].reads, reads['commands'].reads) > ticks - 10


@pytest.mark.parametrize('port', ['ready', 'recover'])
def test_a_control_call_that_comes_just_after_a_read_is_served_within_10_ms_and_one_tick(world, port):
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    caller = {'ready': _readier, 'recover': _recoverer}[port](world, driver)
    loop = driver.run(StopFlag(), clock)
    _run_for(loop, clock, 0.5)
    _step(loop, clock)  # the tick at 0.5 s reads the control calls

    asked_at = served_at = clock.now()
    answer = caller(None)
    for _ in range(100):
        if answer.done():
            break
        served_at = clock.now()
        _step(loop, clock)

    answer.result()
    period, tick = franka.Robot._CONTROL_CALL_PERIOD_S, 1 / franka._Arm._LOOP_HZ
    assert period - tick < served_at - asked_at <= period + tick / 2


def test_a_ready_call_on_an_arm_with_no_fault_is_answered_at_once(desk, world):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    loop = _paced(driver.run(StopFlag(), clock), clock)
    for _ in range(3):  # init + the opening move
        next(loop)
    before = arm.calls.count(Call.RECOVER_FROM_ERRORS)

    answer = _readier(world, driver)(None)
    next(loop)

    assert answer.result() is None
    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == before


def test_a_ready_call_clears_the_fault_a_latched_reflex_holds_before_it_answers(desk, world):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    loop = _paced(driver.run(StopFlag(), clock), clock)
    for _ in range(3):  # init + the opening move
        next(loop)
    arm.goal_status = franka.pf.GoalStatus.ABORTED  # a reflex latched: the arm rejects the goal it holds
    next(loop)
    before = arm.calls.count(Call.RECOVER_FROM_ERRORS)

    answer = _readier(world, driver)(None)
    next(loop)

    assert answer.result() is None
    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == before + 1


@pytest.mark.parametrize('fault', ['error', 'safe input'])
def test_a_ready_call_answers_the_fault_that_stays_and_the_run_serves_the_next_one(desk, world, fault):
    arm = FakeArm(PARK)
    desk.safe_inputs['x4'] = 'Active'  # a person holds the enabling device, and only they let it go
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    ready = _readier(world, driver)
    loop = _paced(driver.run(StopFlag(), clock), clock)
    for _ in range(3):  # init + the opening move
        next(loop)
    if fault == 'error':
        arm.error = 1  # recover_from_errors does not clear it
    else:
        arm.goal_status = franka.pf.GoalStatus.ABORTED
        next(loop)

    expected = 'recovery did not clear' if fault == 'error' else 'safe input'
    for _ in range(2):
        answer = ready(None)
        next(loop)
        with pytest.raises(DeviceFault, match=expected) as answered:
            answer.result()
        assert answered.value.kind is FaultKind.ARM
        assert isinstance(answered.value.__cause__, RuntimeError)
    assert desk.calls == [Call.PREPARE], 'a ready call prepared the arm through Desk again'


def test_a_ready_call_answers_the_release_instruction_while_the_emergency_stop_is_pressed(desk, world):
    """The ready call refuses before the arm moves, so the asker gets the release instruction."""
    arm = FakeArm(PARK)
    desk.safe_inputs[franka.EMERGENCY_STOP_INPUT] = STOPPED
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    ready = _readier(world, driver)
    loop = _paced(driver.run(StopFlag(), clock), clock)
    for _ in range(3):  # init + the opening move
        next(loop)
    before = arm.calls.count(Call.RECOVER_FROM_ERRORS)

    answer = ready(None)
    next(loop)

    with pytest.raises(DeviceFault, match=franka.EMERGENCY_STOP_PRESSED) as raised:
        answer.result()
    assert raised.value.kind is FaultKind.E_STOP
    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == before


def _started_with_error(
    arm: FakeArm, world: pimm.World, **driver_options: Any
) -> tuple[Iterator[pimm.Command], pimm.calls.Caller[None, None]]:
    """Run a driver on ``arm`` through init and the opening move, put ``arm`` in error, and return the run and a
    ready caller."""
    driver = _driver(arm, **driver_options)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    ready = _readier(world, driver)
    loop = _paced(driver.run(StopFlag(), clock), clock)
    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1
    return loop, ready


def test_a_ready_call_runs_no_recovery_on_an_error_while_the_emergency_stop_is_pressed(desk, world):
    arm = FakeArm(PARK)
    desk.safe_inputs[franka.EMERGENCY_STOP_INPUT] = STOPPED
    loop, ready = _started_with_error(arm, world)
    before = arm.calls.count(Call.RECOVER_FROM_ERRORS)

    answer = ready(None)
    next(loop)

    with pytest.raises(DeviceFault, match=franka.EMERGENCY_STOP_PRESSED) as raised:
        answer.result()
    assert raised.value.kind is FaultKind.E_STOP
    # The tick's own recovery of the error, which nobody asked for.
    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == before + 1, 'the ready call ran a recovery'


def _shipped(desk: FakeDesk, stop: str) -> list[Any]:
    """What the arm emits on three publishes, with the emergency stop at ``stop``."""
    driver = _driver(FakeArm(PARK))
    states = RecordingEmitter()
    clock = MockClock()
    driver.state._bind(states, clock=clock)
    desk.safe_inputs[franka.EMERGENCY_STOP_INPUT] = stop
    arm = _arm(driver, clock)
    for _ in range(3):
        arm.publish(arm.robot.state())
    return [data for _, data in states.emitted]


def _last_state(arm: FakeArm) -> franka.FrankaState:
    driver = _driver(arm, manage_desk=False)
    states = RecordingEmitter()
    driver.state._bind(states, clock=MockClock())
    loop = driver.run(StopFlag(), MockClock())
    for _ in range(2):
        next(loop)
    return states.emitted[-1][1]


def test_the_arm_state_carries_the_report_of_the_guard_while_the_arm_holds_a_box():
    arm = FakeArm(PARK)
    arm.workspace_bounds = DESK_AND_BACK
    arm.bindings = {'desk': 3, 'back': 1, 'self': 2}
    arm.deepest = {'desk': 0.004}
    arm.committed_target = JOGGED

    report = _last_state(arm).guard

    assert report is not None
    assert report.bindings == {BoxSide.DESK: 3, BoxSide.FRONT: 0, BoxSide.LEFT: 0, BoxSide.RIGHT: 0, BoxSide.BACK: 1}
    assert report.self_bindings == 2
    assert report.deepest == pytest.approx({side: 0.004 if side is BoxSide.DESK else 0.0 for side in BoxSide})
    assert report.committed_target is not None
    np.testing.assert_allclose(report.committed_target, JOGGED, atol=1e-6)


def test_the_arm_state_carries_binding_counts_past_the_integers_that_float32_holds():
    arm = FakeArm(PARK)
    arm.workspace_bounds = DESK_AND_BACK
    arm.bindings = {'desk': 2**24 + 1, 'self': 2**40 + 3}

    report = _last_state(arm).guard

    assert report is not None
    assert report.bindings[BoxSide.DESK] == 2**24 + 1
    assert report.self_bindings == 2**40 + 3


def test_the_arm_state_holds_no_committed_target_before_the_first_move_under_a_box():
    arm = FakeArm(PARK)
    arm.workspace_bounds = DESK_AND_BACK

    report = _last_state(arm).guard

    assert report == GuardReport(
        bindings=dict.fromkeys(BoxSide, 0), self_bindings=0, deepest=dict.fromkeys(BoxSide, 0.0), committed_target=None
    )


def test_the_arm_state_of_an_arm_with_no_box_carries_no_report_of_the_guard():
    arm = FakeArm(PARK)
    arm.bindings = {'self': 2}  # the self-collision clip counts with no box too
    arm.committed_target = JOGGED

    assert _last_state(arm).guard is None


def test_a_guard_report_of_a_side_that_is_no_box_side_is_refused():
    state = FakeArm(PARK).state()
    state.bounds_enabled, state.bindings = True, {'ceiling': 1}

    with pytest.raises(ValueError, match='ceiling'):
        franka.FrankaState().encode(
            state,
            RobotStatus.AVAILABLE,
            _driver(FakeArm(PARK), manage_desk=False)._joint_speed_limits,
            np.zeros(len(franka.FrankaFault)),
        )


def _published_state(fake: FakeArm) -> franka.FrankaState:
    """The state that the arm of a driver over ``fake`` publishes from one reading, with no move before it."""
    driver = _driver(fake, manage_desk=False)
    states = RecordingEmitter()
    clock = MockClock()
    driver.state._bind(states, clock=clock)
    arm = _arm(driver, clock)
    arm.publish(arm.robot.state())
    return states.emitted[-1][1]


# The upper ends of the joint 1 and joint 4 ranges of the FR3 joint speed curve.
FR3_J1_RANGE_UPPER = 2.7501
FR3_J4_RANGE_UPPER = -0.1458


def test_the_arm_state_carries_the_report_of_the_joint_range_brake():
    arm = FakeArm(_park_with_j4(FR3_J4_RANGE_UPPER - 0.002))
    arm.reference_braked_ticks = np.array([0, 0, 0, 120, 0, 0, 0])
    arm.reference_band_clamps = np.array([0, 0, 0, 1, 0, 0, 0])

    report = _published_state(arm).joint_brake

    np.testing.assert_array_equal(report.braked_ticks, [0, 0, 0, 120, 0, 0, 0])
    np.testing.assert_array_equal(report.clamps, [0, 0, 0, 1, 0, 0, 0])
    assert report.margin[3] == pytest.approx(0.002, abs=1e-6)
    assert report.margin[0] == pytest.approx(FR3_J1_RANGE_UPPER, abs=1e-6)


def _fault_counts(arm: FakeArm, readings: list[tuple[int, str]]) -> np.ndarray:
    """The fault counts in the state that the arm publishes after each reading of ``readings``: the error flag and the
    error text that the arm reports in it."""
    driver = _driver(arm, manage_desk=False)
    states = RecordingEmitter()
    clock = MockClock()
    driver.state._bind(states, clock=clock)
    published = _arm(driver, clock)
    for arm.error, arm.error_message in readings:
        published.publish(published.robot.state())
    return states.emitted[-1][1].fault_counts


def test_the_arm_state_counts_each_fault_once_per_reading_that_raises_it():
    counts = _fault_counts(
        FakeArm(PARK),
        [
            (1, '["cartesian_reflex"]'),
            (1, '["cartesian_reflex"]'),  # the same fault, held
            (0, ''),
            (1, '["cartesian_reflex", "joint_position_limits_violation", "tau_J_range_violation"]'),
        ],
    )

    assert counts[franka.FrankaFault.CARTESIAN_REFLEX] == 2
    assert counts[franka.FrankaFault.JOINT_POSITION_LIMITS_VIOLATION] == 1
    assert counts[franka.FrankaFault.TAU_J_RANGE_VIOLATION] == 1
    assert counts.sum() == 4


def test_the_arm_state_counts_a_fault_that_names_no_known_flag_as_invalid():
    counts = _fault_counts(
        FakeArm(PARK), [(1, '["base_acceleration_invalid_reading"]'), (0, ''), (1, 'no robot state')]
    )

    assert counts[franka.FrankaFault.INVALID] == 2
    assert counts.sum() == 2


def test_the_arm_state_counts_a_reflex_with_no_error_flag():
    arm = FakeArm(PARK)
    arm.robot_mode = franka.pf.RobotMode.Reflex

    counts = _fault_counts(arm, [(0, '')])

    assert counts[franka.FrankaFault.EMPTY_REFLEX] == 1


def test_the_arm_state_carries_braked_ticks_past_the_integers_that_float32_holds():
    arm = FakeArm(PARK)
    arm.reference_braked_ticks = np.array([0, 0, 0, 2**24 + 1, 0, 0, 0])

    assert _last_state(arm).joint_brake.braked_ticks[3] == 2**24 + 1


def test_the_arm_state_carries_the_release_instruction_once_while_the_emergency_stop_is_pressed(desk):
    """A reader keeps the last value, and the link queues each error, so one per press is enough."""
    [error] = _shipped(desk, STOPPED)

    assert isinstance(error, DeviceFault) and error.kind is FaultKind.E_STOP
    assert str(error) == franka.EMERGENCY_STOP_PRESSED


@pytest.mark.parametrize('stop', ['AcknowledgeRequired', 'Invalid'])
def test_an_emergency_stop_desk_does_not_read_as_pressed_leaves_the_arm_state_alone(desk, stop):
    """Those levels hold the arm too, and a release of the button does not clear them."""
    assert all(isinstance(data, franka.FrankaState) for data in _shipped(desk, stop))


def test_the_arm_state_comes_back_once_the_emergency_stop_is_released(desk):
    driver = _driver(FakeArm(PARK))
    states = RecordingEmitter()
    clock = MockClock()
    driver.state._bind(states, clock=clock)
    desk.safe_inputs[franka.EMERGENCY_STOP_INPUT] = STOPPED
    arm = _arm(driver, clock)
    arm.publish(arm.robot.state())
    desk.safe_inputs[franka.EMERGENCY_STOP_INPUT] = CLEAR
    arm.safe_inputs.sample()
    arm.publish(arm.robot.state())
    desk.safe_inputs[franka.EMERGENCY_STOP_INPUT] = STOPPED
    arm.safe_inputs.sample()
    arm.publish(arm.robot.state())

    kinds = [data.kind if isinstance(data, DeviceFault) else type(data) for _, data in states.emitted]
    assert kinds == [FaultKind.E_STOP, franka.FrankaState, FaultKind.E_STOP]


@pytest.mark.parametrize('error', [fault.value for fault in franka.ControlBoxFault])
def test_the_arm_state_carries_an_arm_fault_once_while_the_safety_controller_holds_it_for_a_control_box_fault(
    desk, error
):
    """A brake self-test deadline, a lost safety bus or a joint fault stops the arm mid-episode, and libfranka reports
    it in the words of an operator's stop. An ARM fault fails the attempt, so the episode runs again."""
    _hold_in_desk(desk, error)

    [fault] = _shipped(desk, CLEAR)

    assert isinstance(fault, DeviceFault) and fault.kind is FaultKind.ARM
    assert str(fault) == f'{franka.SAFETY_CONTROLLER_STOP}: {error}'


def test_a_recoverable_error_of_the_emergency_stop_input_leaves_the_arm_state_alone(desk):
    """A person's press leaves an error on the stop's own input, and her episode keeps its score."""
    desk.safe_input_error = True

    assert all(isinstance(data, franka.FrankaState) for data in _shipped(desk, CLEAR))


def test_an_arm_that_refuses_moves_with_no_control_box_fault_leaves_the_arm_state_alone(desk):
    """A policy's collision latches a reflex that refuses every move, and Desk holds no error: the episode scores."""
    driver = _driver(FakeArm(PARK))
    states = RecordingEmitter()
    clock = MockClock()
    driver.state._bind(states, clock=clock)
    arm = _arm(driver, clock)
    arm.note_refusals(REFUSED)
    for _ in range(3):
        arm.publish(arm.robot.state())

    assert arm.rejects_moves
    assert all(isinstance(data, franka.FrankaState) for _, data in states.emitted)


def test_a_control_box_desk_does_not_answer_leaves_the_arm_state_alone(desk):
    """An unread box names no fault, so the arm streams its state."""
    desk.td2_timeout = True
    desk.unreachable = True

    assert all(isinstance(data, franka.FrankaState) for data in _shipped(desk, CLEAR))


def test_the_arm_state_comes_back_once_desk_clears_the_control_box_fault(desk):
    driver = _driver(FakeArm(PARK))
    states = RecordingEmitter()
    clock = MockClock()
    driver.state._bind(states, clock=clock)
    desk.td2_timeout = True
    arm = _arm(driver, clock)
    arm.publish(arm.robot.state())
    desk.td2_timeout = False
    arm.safe_inputs.sample()
    arm.publish(arm.robot.state())

    kinds = [data.kind if isinstance(data, DeviceFault) else type(data) for _, data in states.emitted]
    assert kinds == [FaultKind.ARM, franka.FrankaState]


def test_a_console_recover_call_is_answered_that_the_fault_cleared(desk, world):
    """A console calls the arm to clear a latched fault: the driver runs the recovery and the answer to
    that call carries what it returned."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    loop = _paced(driver.run(StopFlag(), clock), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    before = arm.calls.count(Call.RECOVER_FROM_ERRORS)
    answer = _recoverer(world, driver)(None)
    next(loop)

    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == before + 1
    assert answer.result() is RecoveryOutcome.CLEARED


def _reconnect_to(monkeypatch, arm: FakeArm) -> None:
    """Hand ``arm`` to the next libfranka connection the driver opens."""
    monkeypatch.setattr(franka.pf, 'Robot', lambda *_args, **_kwargs: arm)


def test_a_console_recover_call_is_answered_that_the_fault_did_not_clear(desk, world, monkeypatch):
    """The recovery a console calls for, and the one after Desk prepares the arm again, reach a fault neither
    clears, and the answer says so."""
    arm = FakeArm(PARK)
    arm.error = 1  # a fault recover_from_errors does not clear
    reconnected = FakeArm(PARK)
    reconnected.error = 1  # and Desk.prepare() does not clear it either
    _reconnect_to(monkeypatch, reconnected)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    loop = _paced(driver.run(StopFlag(), clock), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    answer = _recoverer(world, driver)(None)
    next(loop)

    assert desk.calls.count(Call.PREPARE) == 2
    assert answer.result() is RecoveryOutcome.NOT_CLEARED


def test_a_fault_the_recovery_leaves_is_cleared_by_desk_prepare(desk, world, monkeypatch):
    """Desk prepares the arm with the brakes locked and FCI off, as a run starts. The run then goes on over a new
    connection, configured as at run start."""
    arm = FakeArm(PARK)
    desk.calls = arm.calls  # one log for both fakes, so the halt, the brakes, FCI and prepare are ordered
    reconnected = FakeArm(PARK)
    _reconnect_to(monkeypatch, reconnected)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    recover = _recoverer(world, driver)
    loop = _paced(driver.run(StopFlag(), clock), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1
    mark = len(arm.calls)
    answer = recover(None)
    next(loop)

    assert [c for c in arm.calls[mark:] if c not in (Call.STATE, Call.GOAL)] == [
        Call.RECOVER_FROM_ERRORS,
        Call.ENSURE_CONTROL,
        Call.STOP,
        Call.STOP,  # the brakes halt the control loop again before they lock
        Call.CLOSE_BRAKES,
        Call.DEACTIVATE_FCI,
        Call.PREPARE,
    ]
    assert reconnected.calls == [
        Call.SET_COLLISION_BEHAVIOR,
        Call.SET_CONTROL_MODE,
        Call.SET_LOAD,
        Call.RECOVER_FROM_ERRORS,
    ]
    assert answer.result() is RecoveryOutcome.CLEARED

    mark = len(arm.calls)
    next(loop)
    assert arm.calls[mark:] == [], 'the run still drives the connection FCI ended'
    assert Call.STATE in reconnected.calls


def test_a_desk_step_refused_while_another_login_holds_control_touches_nothing(desk, world, monkeypatch):
    """The refusal reaches the console, and a press after the other login releases control clears the fault."""
    arm = FakeArm(PARK)
    desk.calls = arm.calls  # one log for both fakes, so the refusal is ordered against the halt and the brakes
    reconnected = FakeArm(PARK)
    _reconnect_to(monkeypatch, reconnected)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    recover = _recoverer(world, driver)
    loop = _paced(driver.run(StopFlag(), clock), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1
    desk.raises[Call.ENSURE_CONTROL] = RuntimeError("Another session holds robot control: Desk login 'safe'")
    mark = len(arm.calls)
    refused = recover(None)
    next(loop)

    with pytest.raises(DeviceFault, match="Desk login 'safe'") as answered:
        refused.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)
    assert [c for c in arm.calls[mark:] if c not in (Call.STATE, Call.GOAL)] == [
        Call.RECOVER_FROM_ERRORS,
        Call.ENSURE_CONTROL,
    ]

    del desk.raises[Call.ENSURE_CONTROL]
    answer = recover(None)
    next(loop)

    assert answer.result() is RecoveryOutcome.CLEARED
    assert Call.RECOVER_FROM_ERRORS in reconnected.calls


def test_desk_prepare_leaves_alone_the_brakes_a_safety_stop_locked(desk, world, monkeypatch):
    arm = FakeArm(PARK)
    desk.calls = arm.calls  # one log for both fakes, so the halt, the brakes and FCI are ordered
    _reconnect_to(monkeypatch, FakeArm(PARK))
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    recover = _recoverer(world, driver)
    loop = _paced(driver.run(StopFlag(), clock), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1
    desk.brakes = [franka._BrakeState.LOCKED] * 7  # the safety controller engaged them
    mark = len(arm.calls)
    answer = recover(None)
    next(loop)

    assert [c for c in arm.calls[mark:] if c not in (Call.STATE, Call.GOAL)] == [
        Call.RECOVER_FROM_ERRORS,
        Call.ENSURE_CONTROL,
        Call.STOP,
        Call.DEACTIVATE_FCI,
        Call.PREPARE,
    ]
    assert answer.result() is RecoveryOutcome.CLEARED


def test_desk_prepare_waits_for_every_safe_input_to_read_clear(desk, world):
    """A person may hold the arm, and only they release it. The recovery step never says it connects."""
    arm = FakeArm(PARK)
    arm.error = 1
    desk.safe_inputs['x4'] = 'Active'  # a person holds the enabling device
    run = _start_run(world, _driver(arm), ticks=3)

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.NOT_CLEARED
    assert desk.calls == [Call.PREPARE]
    assert run.step_names == [RecoveryStep.IDLE, RecoveryStep.IDLE]


def test_a_driver_with_no_desk_session_answers_without_desk_prepare(world, monkeypatch):
    arm = FakeArm(PARK)
    arm.error = 1
    monkeypatch.setattr(franka.pf, 'Robot', lambda *_args, **_kwargs: pytest.fail('the driver connected again'))
    driver = _driver(arm, manage_desk=False)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    loop = _paced(driver.run(StopFlag(), clock), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    answer = _recoverer(world, driver)(None)
    next(loop)

    assert answer.result() is RecoveryOutcome.NOT_CLEARED


def test_a_failed_desk_prepare_answers_the_console_and_the_run_goes_on_with_no_connection(desk, world, monkeypatch):
    """FCI stays off, so the driver connects to the arm no more until a Desk step succeeds."""
    arm = FakeArm(PARK)
    arm.error = 1
    monkeypatch.setattr(franka.pf, 'Robot', lambda *_args, **_kwargs: pytest.fail('the driver connected again'))
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    recover = _recoverer(world, driver)
    loop = _paced(driver.run(StopFlag(), clock), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    desk.raises[Call.PREPARE] = RuntimeError('500 Server Error: OneClientError')
    answer = recover(None)
    next(loop)

    with pytest.raises(DeviceFault, match='OneClientError') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)
    arm.raises = ConnectionError('libfranka: TCP send bytes: Connection reset by peer')  # the connection FCI off ended
    mark = len(arm.calls)
    for _ in range(3):
        next(loop)
    assert arm.calls[mark:] == [], 'the run drives the connection FCI ended'


def test_a_desk_step_that_succeeds_connects_once_and_the_run_moves_the_arm_again(desk, world, monkeypatch):
    arm = FakeArm(PARK)
    arm.error = 1
    reconnected = FakeArm(PARK)
    connections = []

    def connect(*_args, **_kwargs) -> FakeArm:
        connections.append(reconnected)
        return reconnected

    monkeypatch.setattr(franka.pf, 'Robot', connect)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    recover = _recoverer(world, driver)
    loop = _paced(driver.run(StopFlag(), clock), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    answer = recover(None)
    next(loop)
    move = _mover(world, driver)(command.JointPosition(JOGGED))
    for _ in range(20):
        if move.done():
            break
        next(loop)

    assert answer.result() is RecoveryOutcome.CLEARED
    move.result()
    assert len(connections) == 1
    assert desk.calls.count(Call.DEACTIVATE_FCI) == 1
    np.testing.assert_allclose(reconnected.targets[-1], JOGGED)


def _run_with_no_connection(
    desk: FakeDesk, world: pimm.World, monkeypatch, driver: franka.Robot, arm: FakeArm
) -> tuple[Iterator[pimm.Command], StopFlag, pimm.calls.Caller[None, RecoveryOutcome]]:
    """Run ``driver`` on ``arm`` through init and the opening move, then fail ``Desk.prepare()`` in the step a console
    asks for, so the driver holds no connection. Every later call on ``arm`` raises, as on the connection FCI off ended.

    Returns the run, its stop and the recovery caller.
    """
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    recover = _recoverer(world, driver)
    stop = StopFlag()
    loop = _paced(driver.run(stop, clock), clock)
    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1
    monkeypatch.setattr(franka.pf, 'Robot', lambda *_args, **_kwargs: pytest.fail('the driver connected with FCI off'))
    desk.raises[Call.PREPARE] = RuntimeError('500 Server Error: OneClientError')
    recover(None)
    next(loop)
    del desk.raises[Call.PREPARE]
    arm.raises = ConnectionError('libfranka: TCP send bytes: Connection reset by peer')
    return loop, stop, recover


def test_a_console_recovery_with_no_connection_runs_the_desk_step_again_and_connects(desk, world, monkeypatch):
    """FCI is off already, so the step sends no second FCI off: a box in Recovery would refuse it."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    loop, _stop, recover = _run_with_no_connection(desk, world, monkeypatch, driver, arm)
    reconnected = FakeArm(PARK)
    _reconnect_to(monkeypatch, reconnected)

    answer = recover(None)
    next(loop)
    mark = len(reconnected.calls)
    next(loop)

    assert answer.result() is RecoveryOutcome.CLEARED
    assert desk.calls == [
        Call.PREPARE,
        Call.ENSURE_CONTROL,
        Call.CLOSE_BRAKES,
        Call.DEACTIVATE_FCI,
        Call.PREPARE,
        Call.ENSURE_CONTROL,
        Call.PREPARE,
    ]
    assert Call.STATE in reconnected.calls[mark:], 'the run does not read the new connection'


def test_a_move_with_no_connection_is_refused_and_reaches_no_arm(desk, world, monkeypatch):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    loop, _stop, _recover = _run_with_no_connection(desk, world, monkeypatch, driver, arm)
    mark = len(arm.calls)

    move = _mover(world, driver)(command.JointPosition(JOGGED))
    feed.push(command.JointPosition(positions=JOGGED))
    next(loop)

    with pytest.raises(DeviceFault, match='no connection to the arm: 500 Server Error: OneClientError') as answered:
        move.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)
    assert arm.calls[mark:] == []


def test_a_ready_call_with_no_connection_answers_the_error_and_runs_no_desk_step(desk, world, monkeypatch):
    """Only a recover call connects: the harness asks a device that streams an error to get ready again and again."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    ready = _readier(world, driver)
    loop, _stop, _recover = _run_with_no_connection(desk, world, monkeypatch, driver, arm)
    mark = len(desk.calls)

    answer = ready(None)
    next(loop)

    with pytest.raises(DeviceFault, match='no connection to the arm: 500 Server Error: OneClientError') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)
    assert desk.calls[mark:] == []


def test_a_run_with_no_connection_ends_without_a_park_or_a_brake_release(desk, world, monkeypatch):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    loop, stop, _recover = _run_with_no_connection(desk, world, monkeypatch, driver, arm)
    mark, desk_mark = len(arm.calls), len(desk.calls)

    stop.stopped = True
    _drive(loop)

    assert arm.calls[mark:] == [], 'the teardown reached the connection FCI ended'
    assert desk.calls[desk_mark:] == []
    assert desk.released


def test_a_new_connection_that_fails_its_configuration_never_drives_the_arm(desk, world, monkeypatch):
    arm = FakeArm(PARK)
    arm.error = 1
    reconnected = FakeArm(PARK)
    reconnected.raises_once = RuntimeError('libfranka: set_collision_behavior rejected')
    _reconnect_to(monkeypatch, reconnected)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    recover = _recoverer(world, driver)
    loop = _paced(driver.run(StopFlag(), clock), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    answer = recover(None)
    next(loop)

    with pytest.raises(DeviceFault, match='set_collision_behavior rejected') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)
    arm.raises = ConnectionError('FCI is off')  # the connection FCI off ended
    mark = len(arm.calls)
    for _ in range(3):
        next(loop)
    assert arm.calls[mark:] == []
    assert reconnected.calls == [Call.SET_COLLISION_BEHAVIOR, Call.STOP], 'the failed handle drives the arm'


def test_a_failed_reconnection_holds_its_own_error_and_stops_no_handle_that_fci_off_ended(desk, world, monkeypatch):
    """The old handle stopped before FCI went off. A second stop on it can raise, and must not hide the failure."""
    arm = FakeArm(PARK)
    arm.error = 1
    reconnected = FakeArm(PARK)
    reconnected.raises_once = RuntimeError('libfranka: set_collision_behavior rejected')
    _reconnect_to(monkeypatch, reconnected)
    fci_off = desk.deactivate_fci
    after_fci_off: list[int] = []

    def deactivate_fci() -> None:
        fci_off()
        after_fci_off.append(len(arm.calls))
        arm.stop_raises = RuntimeError('libfranka: TCP connection got interrupted')

    monkeypatch.setattr(desk, 'deactivate_fci', deactivate_fci)
    driver = _driver(arm)
    clock = MockClock()
    states = RecordingEmitter()
    driver.state._bind(states, clock=clock)
    recover = _recoverer(world, driver)
    loop = _paced(driver.run(StopFlag(), clock), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    answer = recover(None)
    next(loop)

    with pytest.raises(DeviceFault, match='set_collision_behavior rejected'):
        answer.result()
    held = states.emitted[-1][1]
    assert isinstance(held, DeviceFault) and held.kind is FaultKind.ARM
    assert str(held.__cause__) == 'libfranka: set_collision_behavior rejected'
    assert Call.STOP not in arm.calls[after_fci_off[0] :], 'the driver stopped the handle FCI off ended'


def test_the_next_command_opens_the_brakes_the_driver_locked_when_fci_stays_on(desk, world):
    """A failed FCI deactivation leaves the run on its connection, with the brakes locked."""
    arm = FakeArm(PARK)
    arm.error = 1
    desk.raises[Call.DEACTIVATE_FCI] = RuntimeError('FCI did not go down')
    driver = _driver(arm)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    loop = _paced(driver.run(StopFlag(), clock), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    answer = _recoverer(world, driver)(None)
    next(loop)
    with pytest.raises(DeviceFault, match='FCI did not go down') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)
    arm.error = 0
    feed.push(command.JointPosition(positions=JOGGED, mode=IMPEDANCE))
    for _ in range(2):
        next(loop)

    assert desk.calls[-2:] == [Call.DEACTIVATE_FCI, Call.OPEN_BRAKES]
    np.testing.assert_allclose(arm.targets[-1], JOGGED)


def test_the_idle_time_brakes_the_arm_over_the_connection_desk_prepare_opened(desk, world, monkeypatch):
    """The idle close halts the control loop on the new connection before it locks the brakes."""
    arm = FakeArm(PARK)
    arm.error = 1
    reconnected = FakeArm(PARK, goal_status=franka.pf.GoalStatus.REACHED)  # no move in flight on it
    _reconnect_to(monkeypatch, reconnected)
    driver = _driver(arm, brake_after_idle_s=30.0)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    loop = _paced(driver.run(StopFlag(), clock), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    _recoverer(world, driver)(None)
    next(loop)
    next(loop)
    desk.calls = reconnected.calls  # one log, so the halt and the brakes are ordered against each other
    mark = len(reconnected.calls)
    clock.advance(30.0)
    next(loop)

    braking = [c for c in reconnected.calls[mark:] if c in (Call.STOP, Call.CLOSE_BRAKES)]
    assert braking == [Call.STOP, Call.CLOSE_BRAKES], 'the brakes closed on an arm the control loop still drives'


def test_a_ready_call_clears_an_error_the_recovery_clears_without_desk_prepare(desk, world):
    arm = FakeArm(PARK)
    arm.recover_clears = True
    loop, ready = _started_with_error(arm, world)
    before = arm.calls.count(Call.RECOVER_FROM_ERRORS)

    answer = ready(None)
    next(loop)

    assert answer.result() is None
    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == before + 1
    assert desk.calls == [Call.PREPARE], 'a ready call prepared the arm through Desk again'


def test_a_ready_call_on_an_error_the_recovery_leaves_answers_it_and_takes_no_desk_control(desk, world, monkeypatch):
    """The harness asks again and again between episodes: a ready call takes no control and opens no brakes."""
    monkeypatch.setattr(franka.pf, 'Robot', lambda *_args, **_kwargs: pytest.fail('the driver connected again'))
    arm = FakeArm(PARK)
    arm.error_message = 'a fault the recovery leaves'
    loop, ready = _started_with_error(arm, world)
    desk.safety_error = True  # a box that a recover call would reboot
    mark = len(desk.calls)

    for _ in range(3):
        answer = ready(None)
        next(loop)
        with pytest.raises(DeviceFault, match='recovery did not clear: a fault the recovery leaves') as answered:
            answer.result()
        assert answered.value.kind is FaultKind.ARM
        assert isinstance(answered.value.__cause__, RuntimeError)

    assert desk.calls[mark:] == []


def test_a_ready_call_runs_the_td2_self_test_that_would_fall_due_during_the_episode(desk, world, monkeypatch):
    """A run outlives the time Desk gives to the next TD2 self-test. The ready call before an episode runs the test
    through ``Desk.prepare()``, with the brakes locked and FCI off, so the deadline cannot stop the arm mid-episode."""
    reconnected = FakeArm(PARK)
    _reconnect_to(monkeypatch, reconnected)
    arm = FakeArm(PARK)
    driver = _driver(arm)
    run = _start_run(world, driver, ticks=3)
    desk.time_to_td2 = franka.SELF_TEST_LEAD_SEC - 1
    mark = len(desk.calls)

    answer = run.ready(None)
    run.tick()

    assert answer.result() is None
    assert desk.calls[mark:] == [Call.ENSURE_CONTROL, Call.CLOSE_BRAKES, Call.DEACTIVATE_FCI, Call.PREPARE]
    assert Call.SET_CONTROL_MODE in reconnected.calls


def test_a_ready_call_takes_no_desk_step_while_the_td2_self_test_is_due_after_the_lead(desk, world, monkeypatch):
    monkeypatch.setattr(franka.pf, 'Robot', lambda *_args, **_kwargs: pytest.fail('the driver connected again'))
    arm = FakeArm(PARK)
    driver = _driver(arm)
    run = _start_run(world, driver, ticks=3)
    desk.time_to_td2 = franka.SELF_TEST_LEAD_SEC + 1
    mark = len(desk.calls)

    answer = run.ready(None)
    run.tick()

    assert answer.result() is None
    assert desk.calls[mark:] == []


def test_a_ready_call_runs_no_td2_self_test_while_a_safe_input_holds_the_arm(desk, world, monkeypatch):
    """A person may hold the arm, and the self-test locks and opens its brakes. The ready call takes no Desk step."""
    monkeypatch.setattr(franka.pf, 'Robot', lambda *_args, **_kwargs: pytest.fail('the driver connected again'))
    arm = FakeArm(PARK)
    desk.safe_inputs['x4'] = 'Active'  # a person holds the enabling device, and only they let it go
    driver = _driver(arm)
    run = _start_run(world, driver, ticks=3)
    desk.time_to_td2 = franka.SELF_TEST_LEAD_SEC - 1
    mark = len(desk.calls)

    answer = run.ready(None)
    run.tick()

    assert answer.result() is None
    assert desk.calls[mark:] == []


def test_a_run_that_desk_prepares_over_a_held_fault_streams_the_state_without_waiting_for_the_watch(
    desk, world, monkeypatch
):
    """Desk.prepare() acknowledges the fault as a run starts; a reading taken before it must not stand in for the
    first states until the watch reads again."""
    monkeypatch.setattr(franka._SafeInputs, '_POLL_S', 3600.0)  # the watch takes no second reading in this test
    desk.td2_timeout = True

    run = _start_run(world, _driver(FakeArm(PARK)), ticks=3)

    assert not desk.td2_timeout
    assert run.streamed and all(isinstance(data, franka.FrankaState) for data in run.streamed)


def test_a_ready_call_clears_a_control_box_fault_through_desk_before_the_episode(desk, world, monkeypatch):
    """Otherwise the episode that runs again fails on the same held fault at its first state."""
    monkeypatch.setattr(franka._SafeInputs, '_POLL_S', 0.01)
    reconnected = FakeArm(PARK)
    _reconnect_to(monkeypatch, reconnected)
    run = _start_run(world, _driver(FakeArm(PARK)), ticks=3)
    desk.generic_joint_error = True
    _until_the_watch_reads_again(desk)
    mark = len(desk.calls)

    answer = run.ready(None)
    run.tick()

    assert answer.result() is None
    assert Call.PREPARE in desk.calls[mark:]
    assert not desk.generic_joint_error


def test_a_ready_call_answers_a_control_box_fault_desk_cannot_clear_while_a_safe_input_holds_the_arm(
    desk, world, monkeypatch
):
    """A person may hold the arm, so Desk takes no step, and the fault answers the call."""
    monkeypatch.setattr(franka._SafeInputs, '_POLL_S', 0.01)
    monkeypatch.setattr(franka.pf, 'Robot', lambda *_args, **_kwargs: pytest.fail('the driver connected again'))
    run = _start_run(world, _driver(FakeArm(PARK)), ticks=3)
    desk.generic_joint_error = True
    desk.safe_inputs['x4'] = 'Active'
    _until_the_watch_reads_again(desk)
    mark = len(desk.calls)

    answer = run.ready(None)
    run.tick()

    with pytest.raises(DeviceFault, match=franka.SAFETY_CONTROLLER_STOP) as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert Call.PREPARE not in desk.calls[mark:]


def test_a_recover_call_on_an_error_the_recovery_leaves_runs_the_desk_step_and_clears_it(desk, world, monkeypatch):
    reconnected = FakeArm(PARK)
    _reconnect_to(monkeypatch, reconnected)
    arm = FakeArm(PARK)
    driver = _driver(arm)
    run = _start_run(world, driver, ticks=3)
    arm.error = 1  # a fault recover_from_errors does not clear
    mark = len(desk.calls)

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.CLEARED
    assert desk.calls[mark:] == [Call.ENSURE_CONTROL, Call.CLOSE_BRAKES, Call.DEACTIVATE_FCI, Call.PREPARE]
    assert Call.RECOVER_FROM_ERRORS in reconnected.calls


def test_a_ready_call_on_a_driver_with_no_desk_session_answers_the_error_without_desk(world, monkeypatch, caplog):
    arm = FakeArm(PARK)
    monkeypatch.setattr(franka.pf, 'Robot', lambda *_args, **_kwargs: pytest.fail('the driver connected again'))
    loop, ready = _started_with_error(arm, world, manage_desk=False)

    with caplog.at_level(logging.WARNING, logger=franka.__name__):
        answer = ready(None)
        next(loop)

    with pytest.raises(DeviceFault, match='recovery did not clear') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)
    named_desk = [r for r in caplog.records if r.levelno >= logging.WARNING and 'Desk' in r.getMessage()]
    assert not named_desk, 'a driver with no Desk session warned about Desk'


def test_a_recovery_the_vendor_fails_answers_the_console_rather_than_ending_the_run(desk, world):
    """libfranka throws mid-recovery on an arm the tick also reads in error. One recovery serves the
    console and the fault, so the throw reaches the caller and the run goes on."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    recover = _recoverer(world, driver)
    loop = _paced(driver.run(StopFlag(), clock), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1
    arm.recover_raises = RuntimeError('libfranka: control command rejected')
    answer = recover(None)
    before = arm.calls.count(Call.RECOVER_FROM_ERRORS)
    next(loop)

    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == before + 1, 'the tick ran the recovery twice'
    assert answer.done()
    with pytest.raises(DeviceFault, match='control command rejected') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)

    arm.recover_raises, arm.error = None, 0
    answer = recover(None)
    next(loop)
    assert answer.result() is RecoveryOutcome.CLEARED, 'the run ended on the failed recovery'


def test_a_recovery_that_clears_the_fault_leaves_the_tick_no_second_one(desk, world):
    """The console's recovery clears the fault this tick read, so nothing is left for the automatic retry:
    it would run on a reading one call out of date."""
    arm = FakeArm(PARK)
    arm.recover_clears = True
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    recover = _recoverer(world, driver)
    loop = _paced(driver.run(StopFlag(), clock), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1
    answer = recover(None)
    before = arm.calls.count(Call.RECOVER_FROM_ERRORS)
    next(loop)

    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == before + 1, 'the tick ran the recovery twice'
    assert answer.result() is RecoveryOutcome.CLEARED
    assert arm.error == 0


def test_an_arm_in_error_recovers_with_no_console_asking(desk, world):
    """The driver clears a fault it reads itself, whether or not a console asked."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    _recoverer(world, driver)
    loop = driver.run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1
    before = arm.calls.count(Call.RECOVER_FROM_ERRORS)
    next(loop)

    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == before + 1
    assert desk.calls == [Call.PREPARE], 'a recovery no console asked for prepared the arm through Desk again'


def _errors(states: RecordingEmitter) -> list[pimm.SignalError]:
    return [data for _, data in states.emitted if isinstance(data, pimm.SignalError)]


def test_a_recovery_no_console_asked_for_puts_the_vendor_throw_on_the_state(desk, world):
    """A throw from the recovery the driver runs for itself has no caller to hand it to, so the state carries it."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    states = RecordingEmitter()
    driver.state._bind(states, clock=clock)
    _recoverer(world, driver)
    loop = driver.run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1
    arm.recover_raises = RuntimeError('libfranka: control command rejected')
    for _ in range(3):
        next(loop)

    [error] = _errors(states)
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.ARM
    assert 'control command rejected' in str(error)


def _blocked_recovery(blocked_s: float, world) -> tuple[FakeArm, MockClock, Any, Any]:
    """A run whose arm errs, with a sync move asked while one recovery blocks the loop for ``blocked_s`` and then
    clears the fault. Returns the arm, the clock, the answer of the move and the paced loop."""
    arm = FakeArm(PARK)
    arm.recover_clears = True
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    move = _mover(world, driver)
    loop = _paced(driver.run(StopFlag(), clock), clock)
    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1

    def block() -> None:
        clock.advance(blocked_s)
        answer.append(move(command.JointPosition(JOGGED)))
        arm.during_recovery = None

    answer: list = []
    arm.during_recovery = block
    for _ in range(6):
        next(loop)
    return arm, clock, answer[0], loop


def test_a_move_asked_while_the_driver_loop_was_blocked_is_refused_and_never_made(desk, world):
    """A recovery that blocks the loop past the limit leaves the move asked meanwhile with an asker that may have
    given up on it. The driver refuses it, so the arm does not move late."""
    arm, _, answer, _ = _blocked_recovery(Moves.STALL_S + 1, world)

    np.testing.assert_allclose(arm.targets[-1], PARK)
    assert answer.done()
    with pytest.raises(DeviceFault, match='did not run for over') as refused:
        answer.result()
    assert refused.value.kind is FaultKind.ARM


def test_a_move_asked_while_the_driver_loop_was_briefly_blocked_is_made(desk, world):
    """Under the limit the asker still waits for the move, so the arm makes it."""
    arm, _, answer, _ = _blocked_recovery(Moves.STALL_S - 1, world)

    np.testing.assert_allclose(arm.targets[-1], JOGGED)
    assert answer.result() is MoveStatus.ARRIVED


def test_a_recovery_the_control_box_does_not_answer_ends_the_connection_at_its_deadline(desk, world, monkeypatch):
    """libfranka waits for the answer of the recovery with no deadline. The driver stops the wait at its own deadline,
    drops the handle that the recovery holds, and its loop goes on with no connection."""
    monkeypatch.setattr(franka._Arm, '_RECOVERY_DEADLINE_S', 0.05)
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    states = RecordingEmitter()
    driver.state._bind(states, clock=clock)
    _recoverer(world, driver)
    loop = driver.run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1
    arm.recover_waits_for = threading.Event()
    calls_before = len(arm.calls)
    started = time.monotonic()
    for _ in range(3):
        next(loop)
    waited = time.monotonic() - started
    arm.recover_waits_for.set()

    assert waited < RECOVERY_WAIT_LIMIT_S, f'the driver loop waited {waited:.2f} s for the recovery'
    [error] = _errors(states)
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.ARM
    assert 'did not answer the recovery in 0.05 s' in str(error)
    recovery = arm.calls.index(Call.RECOVER_FROM_ERRORS, calls_before)
    assert arm.calls[recovery:] == [Call.RECOVER_FROM_ERRORS], 'a call reached the handle that the recovery holds'


def test_an_arm_with_no_fault_nobody_called_runs_no_recovery(desk, world):
    """An arm carrying no fault gives the driver nothing to recover from, so only a call runs a recovery."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    _recoverer(world, driver)
    loop = driver.run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    before = arm.calls.count(Call.RECOVER_FROM_ERRORS)
    for _ in range(5):
        next(loop)

    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == before


def test_a_move_waiting_on_an_erroring_arm_is_refused_after_the_grace(desk, world):
    """A move that waits through a fault the recovery does not clear is held until the grace runs out, then
    refused."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    move = _mover(world, driver)
    loop = driver.run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error, arm.error_message = 1, '[cartesian_reflex]'
    answer = move(command.JointPosition(JOGGED))
    for _ in range(3):  # the error is entered and the call is held; the grace has not elapsed
        next(loop)

    assert not answer.done(), 'the move was refused before the grace elapsed'

    clock.advance(franka._Arm._RECOVERY_GRACE_S)
    next(loop)

    with pytest.raises(DeviceFault) as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    refused = answered.value.__cause__
    assert isinstance(refused, franka.MoveRefused)
    assert refused.error_message == '[cartesian_reflex]'
    assert refused.moved_rad == 0.0  # nothing commanded the arm, so it did not move


def test_a_refused_move_reports_the_largest_joint_motion_during_recovery(desk, world):
    """A joint that moves away and comes back during recovery is reported by the largest distance it moved."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    move = _mover(world, driver)
    loop = driver.run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1
    answer = move(command.JointPosition(JOGGED))
    next(loop)  # the error is entered and the call is held
    arm.q = PARK + np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # one reading; the goal poll puts it back
    next(loop)
    clock.advance(franka._Arm._RECOVERY_GRACE_S)
    next(loop)

    with pytest.raises(DeviceFault) as answered:
        answer.result()
    refused = answered.value.__cause__
    assert isinstance(refused, franka.MoveRefused)
    assert refused.moved_rad == pytest.approx(0.1)


def test_a_move_waiting_on_an_erroring_arm_is_served_once_recovery_clears(desk, world):
    """A fault the driver's own recovery clears inside the grace lets the waiting move run, with no retry."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    move = _mover(world, driver)
    loop = driver.run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error, arm.recover_clears = 1, True
    answer = move(command.JointPosition(JOGGED))
    for _ in range(20):
        if answer.done():
            break
        next(loop)

    answer.result()
    np.testing.assert_allclose(arm.targets[-1], JOGGED)


def test_a_jog_sent_while_a_move_waits_on_the_erroring_arm_is_dropped(desk, world):
    """A jog issued during an error reaches an arm that cannot move on it, so the driver drops it rather
    than applying it once the error clears."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    move = _mover(world, driver)
    loop = driver.run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1
    answer = move(command.JointPosition(PARK))
    next(loop)  # the call is held
    feed.push(command.JointPosition(positions=JOGGED, mode=IMPEDANCE))
    next(loop)
    arm.error = 0  # the fault clears
    mark = len(arm.targets)
    for _ in range(20):
        if answer.done():
            break
        next(loop)

    answer.result()
    assert not any(np.allclose(target, JOGGED) for target in arm.targets[mark:]), 'a dropped jog was applied'


def test_a_move_held_on_an_erroring_arm_is_answered_when_the_world_stops(desk, world):
    """A held move is out of the handler queue, so the driver answers it or its caller waits for good."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    move = _mover(world, driver)
    stop = StopFlag()
    loop = driver.run(stop, clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1
    answer = move(command.JointPosition(JOGGED))
    next(loop)  # the call is held
    assert not answer.done()

    stop.stopped = True
    _drive(loop, clock)

    with pytest.raises(MoveAbandoned):
        answer.result()


def test_a_move_held_on_an_erroring_arm_is_answered_when_the_driver_loses_control(desk, world):
    """A recovery that throws ends the driver's control with a move held, and the move's caller gets an answer."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    move = _mover(world, driver)
    loop = driver.run(StopFlag(), clock)

    for _ in range(3):  # init + the opening move
        next(loop)
    arm.error = 1
    answer = move(command.JointPosition(JOGGED))
    next(loop)  # the call is held
    arm.recover_raises = RuntimeError('libfranka: control command rejected')
    for _ in range(2):
        next(loop)

    with pytest.raises(DeviceFault, match='no connection to the arm: libfranka: control command rejected') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)


@dataclass
class _Run:
    """A driver run under the test's hand: its generator and stop, what it streams, and callers on its ports."""

    loop: Iterator[pimm.Command]
    stop: StopFlag
    states: RecordingEmitter
    steps: RecordingEmitter
    meta: RecordingEmitter
    arm_meta: RecordingEmitter
    recover: pimm.calls.Caller[None, RecoveryOutcome]
    ready: pimm.calls.Caller[None, None]

    def tick(self) -> None:
        next(self.loop)

    @property
    def streamed(self) -> list[Any]:
        return [data for _, data in self.states.emitted]

    @property
    def step_names(self) -> list[RecoveryStep]:
        return [data for _, data in self.steps.emitted]


def _start_run(world: pimm.World, driver: franka.Robot, ticks: int = 2) -> _Run:
    """Run ``driver`` for ``ticks`` steps of its generator, with every port it streams on recorded."""
    clock = MockClock()
    states, steps, meta, arm_meta = RecordingEmitter(), RecordingEmitter(), RecordingEmitter(), RecordingEmitter()
    driver.state._bind(states, clock=clock)
    driver.recovery_step._bind(steps, clock=clock)
    driver.robot_meta._bind(meta, clock=clock)
    driver.arm_meta._bind(arm_meta, clock=clock)
    stop = StopFlag()
    run = _Run(
        _paced(driver.run(stop, clock), clock),
        stop,
        states,
        steps,
        meta,
        arm_meta,
        _recoverer(world, driver),
        _readier(world, driver),
    )
    for _ in range(ticks):
        run.tick()
    return run


class StartFailure(StrEnum):
    """Each way Desk or libfranka refuses a start. ``reason`` is the text the streamed error carries."""

    SAFETY_ERROR = 'safety error'
    STRANDED_TOKEN = 'stranded token'
    ANOTHER_LOGIN = 'another login'
    JOINT_RECOVERY = 'joint recovery'
    BRAKES = 'brakes'
    FCI = 'fci'
    FSOE = 'fsoe'
    PROGRAMMING_MODE = 'programming mode'
    CONNECT = 'connect'
    CONFIGURATION = 'configuration'

    @property
    def reason(self) -> str:
        return _START_FAILURE_REASONS[self]

    def script(self, desk: FakeDesk, driver: franka.Robot, arm: FakeArm, monkeypatch) -> None:
        """Script this failure into the next start of ``driver`` on ``arm``."""
        match self:
            case StartFailure.SAFETY_ERROR:
                desk.safety_error = True
            case StartFailure.STRANDED_TOKEN:
                desk.holder = 'user'  # the Desk login the fixture gives the driver
            case StartFailure.ANOTHER_LOGIN:
                desk.holder = 'safe'
            case StartFailure.JOINT_RECOVERY:
                desk.raises[Call.PREPARE] = franka.JointRecoveryRequired({'jointPositionError': (4,)})
            case StartFailure.BRAKES | StartFailure.FCI:
                desk.raises[Call.PREPARE] = RuntimeError(self.reason)
            case StartFailure.FSOE:
                desk.fsoe_error = True
            case StartFailure.PROGRAMMING_MODE:
                desk.programming_mode = True
            case StartFailure.CONNECT:
                del driver._robot

                def refuse(*_args, **_kwargs):
                    raise RuntimeError(self.reason)

                monkeypatch.setattr(franka.pf, 'Robot', refuse)
            case StartFailure.CONFIGURATION:
                arm.raises_once = RuntimeError(self.reason)


_START_FAILURE_REASONS = {
    StartFailure.SAFETY_ERROR: 'scripted',
    StartFailure.STRANDED_TOKEN: 'user',
    StartFailure.ANOTHER_LOGIN: 'safe',
    StartFailure.JOINT_RECOVERY: 'Desk demands a recovery at the robot',
    StartFailure.BRAKES: "Brakes did not reach 'Unlocked' within 20.0s",
    StartFailure.FCI: 'FCI did not activate within 15.0s',
    StartFailure.FSOE: 'Failed Dependency',
    StartFailure.PROGRAMMING_MODE: 'Programming mode',
    StartFailure.CONNECT: 'libfranka: Connection timeout',
    StartFailure.CONFIGURATION: 'libfranka: set_collision_behavior rejected',
}


@pytest.mark.parametrize('failure', StartFailure)
def test_a_start_that_desk_or_libfranka_refuses_comes_up_with_no_connection_and_streams_why(
    desk, world, monkeypatch, failure
):
    arm = FakeArm(JOGGED)
    driver = _driver(arm)
    failure.script(desk, driver, arm, monkeypatch)

    run = _start_run(world, driver)
    for _ in range(3):
        run.tick()

    [error] = run.streamed
    assert isinstance(error, pimm.SignalError)
    assert str(error).startswith(franka.NO_CONNECTION) and failure.reason in str(error)
    assert arm.targets == [], 'the arm parked with no connection'
    assert not run.meta.emitted, 'a run with no connection sent a robot model'


def test_a_clean_start_connects_once_parks_and_streams_the_arm_state(desk, world):
    arm = FakeArm(JOGGED)
    run = _start_run(world, _driver(arm), ticks=3)

    np.testing.assert_allclose(arm.targets, [PARK])
    assert arm.calls.count(Call.SET_COLLISION_BEHAVIOR) == 1
    assert run.streamed and all(isinstance(data, franka.FrankaState) for data in run.streamed)
    assert desk.calls == [Call.PREPARE]
    assert run.step_names == [RecoveryStep.IDLE]
    assert len(run.meta.emitted) == 1, 'a clean start sends the robot model once'


def test_the_robot_model_a_run_sends_names_no_robot(desk, world):
    """The embodiment that pairs the arm with a gripper names the robot, so a plain Franka run names none."""
    run = _start_run(world, _driver(FakeArm(JOGGED)), ticks=3)

    [meta] = [data for _, data in run.meta.emitted]
    assert roboarm_keys.ROBOT not in meta


def test_the_run_streams_the_release_instruction_over_the_missing_connection_while_the_stop_is_pressed(
    desk, world, monkeypatch
):
    monkeypatch.setattr(franka._SafeInputs, '_POLL_S', 0.01)
    desk.safety_error = True
    desk.safe_inputs[franka.EMERGENCY_STOP_INPUT] = STOPPED
    run = _start_run(world, _driver(FakeArm(PARK)))
    desk.safe_inputs[franka.EMERGENCY_STOP_INPUT] = CLEAR
    deadline = time.monotonic() + 5.0
    while len(run.streamed) < 2 and time.monotonic() < deadline:  # until the watch thread reads the release
        run.tick()
        time.sleep(0.001)

    first, second = run.streamed
    assert str(first) == franka.EMERGENCY_STOP_PRESSED
    assert str(second).startswith(franka.NO_CONNECTION)


def test_ready_calls_on_an_arm_with_no_connection_answer_the_error_and_run_no_desk_step(desk, world):
    """The harness asks a device that streams an error to get ready again and again, with nobody at the rig."""
    desk.safety_error = True
    run = _start_run(world, _driver(FakeArm(PARK)))
    mark = len(desk.calls)

    for _ in range(3):
        answer = run.ready(None)
        run.tick()
        with pytest.raises(DeviceFault, match=franka.NO_CONNECTION) as answered:
            answer.result()
        assert answered.value.kind is FaultKind.ARM
        assert isinstance(answered.value.__cause__, RuntimeError)

    assert desk.calls[mark:] == []
    assert run.step_names == [RecoveryStep.IDLE]


@pytest.mark.parametrize(
    'failure',
    [StartFailure.SAFETY_ERROR, StartFailure.STRANDED_TOKEN, StartFailure.FSOE, StartFailure.PROGRAMMING_MODE],
)
def test_a_recover_call_on_a_box_only_a_reboot_clears_reboots_it_once_and_connects(desk, world, monkeypatch, failure):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    failure.script(desk, driver, arm, monkeypatch)
    run = _start_run(world, driver)
    reconnected = FakeArm(PARK)
    _reconnect_to(monkeypatch, reconnected)
    mark, entered = len(desk.calls), desk.entries

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.CLEARED
    assert desk.calls[mark:].count(Call.REBOOT) == 1
    assert desk.calls[-2:] == [Call.REBOOT, Call.PREPARE]
    assert desk.entries == entered + 1, 'the step prepared the arm over the session the reboot ended'
    assert run.step_names == [
        RecoveryStep.IDLE,
        RecoveryStep.CONNECTING,
        RecoveryStep.REBOOTING,
        RecoveryStep.CONNECTING,
        RecoveryStep.IDLE,
    ]
    mark = len(reconnected.calls)
    run.tick()
    assert Call.STATE in reconnected.calls[mark:], 'the run does not read the new connection'
    assert isinstance(run.streamed[-1], franka.FrankaState)


def _until_the_watch_reads_again(desk: FakeDesk) -> None:
    """Wait until the watch thread has taken a whole reading after this call."""
    mark = desk.status_reads
    deadline = time.monotonic() + 5.0
    while desk.status_reads < mark + 2 and time.monotonic() < deadline:
        time.sleep(0.001)
    assert desk.status_reads >= mark + 2, 'the watch thread took no reading'


def _hold_in_desk(desk: FakeDesk, error: str) -> None:
    if error == franka.FSOE_CONNECTION_ERROR:
        desk.fsoe_error = True
    elif error == franka.ControlBoxFault.TD2_TIMEOUT:
        desk.td2_timeout = True
    else:
        desk.generic_joint_error = True


@pytest.mark.parametrize('error', [franka.ControlBoxFault.GENERIC_JOINT_ERROR, franka.FSOE_CONNECTION_ERROR])
def test_a_recover_call_that_libfranka_clears_runs_the_desk_step_while_desk_holds_an_error(
    desk, world, monkeypatch, error
):
    """libfranka reports no error on an arm that Desk holds in a recoverable safety error, so its recovery
    returns CLEARED and the arm still refuses every move until Desk clears the error."""
    monkeypatch.setattr(franka._SafeInputs, '_POLL_S', 0.01)
    run = _start_run(world, _driver(FakeArm(PARK)))
    reconnected = FakeArm(PARK)
    _reconnect_to(monkeypatch, reconnected)
    _hold_in_desk(desk, error)
    _until_the_watch_reads_again(desk)
    mark = len(desk.calls)

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.CLEARED
    assert Call.PREPARE in desk.calls[mark:]
    assert (Call.REBOOT in desk.calls[mark:]) == (error == franka.FSOE_CONNECTION_ERROR)
    assert not desk.generic_joint_error and not desk.fsoe_error


_ONLY_A_REBOOT_CLEARS = [
    StartFailure.SAFETY_ERROR,
    StartFailure.STRANDED_TOKEN,
    StartFailure.FSOE,
    StartFailure.PROGRAMMING_MODE,
]


def _run_with_a_control_box_fault_desk_refuses(desk, world, monkeypatch, failure: StartFailure) -> _Run:
    """A run whose arm the safety controller holds for a control box fault, where the Desk step meets ``failure``."""
    monkeypatch.setattr(franka._SafeInputs, '_POLL_S', 0.01)
    arm = FakeArm(PARK)
    driver = _driver(arm)
    run = _start_run(world, driver, ticks=3)
    _reconnect_to(monkeypatch, FakeArm(PARK))
    desk.generic_joint_error = True
    failure.script(desk, driver, arm, monkeypatch)
    _until_the_watch_reads_again(desk)
    return run


@pytest.mark.parametrize('failure', _ONLY_A_REBOOT_CLEARS)
def test_a_ready_call_on_a_control_box_fault_only_a_reboot_clears_reboots_nothing_and_answers_why(
    desk, world, monkeypatch, failure
):
    """A ready call comes with nobody at the rig asking, so the start stays refused until a recover call."""
    run = _run_with_a_control_box_fault_desk_refuses(desk, world, monkeypatch, failure)
    mark = len(desk.calls)

    answer = run.ready(None)
    run.tick()

    with pytest.raises(DeviceFault, match='only a control box reboot clears') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert Call.REBOOT not in desk.calls[mark:]
    assert RecoveryStep.REBOOTING not in run.step_names


@pytest.mark.parametrize('failure', _ONLY_A_REBOOT_CLEARS)
def test_a_recover_call_on_a_control_box_fault_only_a_reboot_clears_reboots_once_and_clears_it(
    desk, world, monkeypatch, failure
):
    run = _run_with_a_control_box_fault_desk_refuses(desk, world, monkeypatch, failure)
    mark = len(desk.calls)

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.CLEARED
    assert desk.calls[mark:].count(Call.REBOOT) == 1
    assert not desk.generic_joint_error


def test_a_recover_call_that_libfranka_clears_runs_no_desk_step_while_desk_holds_no_error(desk, world, monkeypatch):
    monkeypatch.setattr(franka._SafeInputs, '_POLL_S', 0.01)
    run = _start_run(world, _driver(FakeArm(PARK)))
    _until_the_watch_reads_again(desk)
    mark = len(desk.calls)

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.CLEARED
    assert desk.calls[mark:] == []
    assert RecoveryStep.CONNECTING not in run.step_names


def test_a_recovery_no_console_asked_for_runs_no_desk_step_while_desk_holds_an_error(desk, world, monkeypatch):
    """The driver recovers after every robot error, many times a day, with nobody at the rig."""
    monkeypatch.setattr(franka._SafeInputs, '_POLL_S', 0.01)
    arm = FakeArm(PARK)
    run = _start_run(world, _driver(arm))
    desk.generic_joint_error = True
    _until_the_watch_reads_again(desk)
    mark, recoveries = len(desk.calls), arm.calls.count(Call.RECOVER_FROM_ERRORS)
    arm.error = 1

    run.tick()

    assert arm.calls.count(Call.RECOVER_FROM_ERRORS) == recoveries + 1
    assert desk.calls[mark:] == []


@pytest.mark.parametrize('safe_inputs', [MOVING, IN_SAFETY_ERROR], ids=['clear', 'every one Active'])
def test_a_reboot_that_does_not_clear_the_box_answers_the_error_and_each_press_reboots_once(
    desk, world, monkeypatch, safe_inputs
):
    desk.safety_error = True
    desk.safe_inputs.update(safe_inputs)
    desk.reboot_clears = False
    monkeypatch.setattr(franka.pf, 'Robot', lambda *_args, **_kwargs: pytest.fail('the driver connected'))
    run = _start_run(world, _driver(FakeArm(PARK)))

    for presses in (1, 2):
        answer = run.recover(None)
        run.tick()
        with pytest.raises(DeviceFault) as answered:
            answer.result()
        assert answered.value.kind is FaultKind.ARM
        assert isinstance(answered.value.__cause__, franka.SafetyControllerError)
        assert desk.calls.count(Call.REBOOT) == presses
    assert isinstance(run.streamed[-1], pimm.SignalError)


def test_a_recover_call_that_a_held_safe_input_stops_names_that_input_as_the_reason(desk, world, monkeypatch):
    """The start failure clears meanwhile, so only the safe input stops the reconnect. The boundary is the reboot
    path below, which names the input the same way."""
    monkeypatch.setattr(franka._SafeInputs, '_POLL_S', 0.01)
    desk.safety_error = True
    desk.safe_inputs['x4'] = 'Active'  # a person holds the enabling device
    monkeypatch.setattr(franka.pf, 'Robot', lambda *_args, **_kwargs: pytest.fail('the driver connected'))
    run = _start_run(world, _driver(FakeArm(PARK)))
    desk.safety_error = False
    _until_the_watch_reads_again(desk)
    mark = len(desk.calls)

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.NOT_CLEARED
    assert Call.PREPARE not in desk.calls[mark:] and Call.REBOOT not in desk.calls[mark:]
    reason = str(run.streamed[-1])
    assert reason.startswith(franka.NO_CONNECTION) and "safe inputs ['x4'] are triggered" in reason, reason


def test_the_safe_inputs_are_read_again_after_a_reboot_before_the_brakes_open(desk, world, monkeypatch):
    desk.safety_error = True
    desk.on_reboot = lambda: desk.safe_inputs.update(x4='Active')  # a person takes the enabling device meanwhile
    monkeypatch.setattr(franka.pf, 'Robot', lambda *_args, **_kwargs: pytest.fail('the driver connected'))
    run = _start_run(world, _driver(FakeArm(PARK)))

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.NOT_CLEARED
    assert desk.calls[-1] == Call.REBOOT, 'Desk prepared the arm while a person held the enabling device'
    assert run.step_names[-1] is RecoveryStep.IDLE
    reason = str(run.streamed[-1])
    assert reason.startswith(franka.NO_CONNECTION) and "safe inputs ['x4'] are triggered" in reason, reason


def test_a_recover_call_reboots_a_box_in_safety_error_though_desk_reports_the_enabling_device_pressed(
    desk, world, monkeypatch
):
    desk.safety_error = True
    desk.safe_inputs.update(IN_SAFETY_ERROR)
    desk.on_reboot = lambda: desk.safe_inputs.update(MOVING)
    run = _start_run(world, _driver(FakeArm(PARK)))
    _reconnect_to(monkeypatch, FakeArm(PARK))
    mark = len(desk.calls)

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.CLEARED
    assert desk.calls[mark:] == [Call.REBOOT, Call.PREPARE]
    assert run.step_names == [RecoveryStep.IDLE, RecoveryStep.REBOOTING, RecoveryStep.CONNECTING, RecoveryStep.IDLE]


def test_a_recover_call_reboots_no_box_in_safety_error_while_the_emergency_stop_reads_pressed(desk, world, monkeypatch):
    desk.safety_error = True
    desk.safe_inputs.update(IN_SAFETY_ERROR)
    desk.safe_inputs[franka.EMERGENCY_STOP_INPUT] = STOPPED
    monkeypatch.setattr(franka.pf, 'Robot', lambda *_args, **_kwargs: pytest.fail('the driver connected'))
    run = _start_run(world, _driver(FakeArm(PARK)))
    mark = len(desk.calls)

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.NOT_CLEARED
    assert desk.calls[mark:] == []
    assert str(run.streamed[-1]) == franka.EMERGENCY_STOP_PRESSED


@pytest.mark.parametrize('failure', [StartFailure.ANOTHER_LOGIN, StartFailure.JOINT_RECOVERY, StartFailure.BRAKES])
def test_a_recover_call_on_a_failure_a_reboot_does_not_clear_answers_it_and_reboots_nothing(
    desk, world, monkeypatch, failure
):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    failure.script(desk, driver, arm, monkeypatch)
    run = _start_run(world, driver)

    answer = run.recover(None)
    run.tick()

    with pytest.raises(Exception, match=failure.reason):
        answer.result()
    assert Call.REBOOT not in desk.calls
    assert RecoveryStep.REBOOTING not in run.step_names


def test_a_run_sends_the_model_the_arm_reports_when_a_recover_call_connects_it(desk, world, monkeypatch):
    desk.holder = 'safe'
    arm = FakeArm(PARK)
    fr3 = arm.get_robot_model()
    longer_tool = fr3.replace('xyz="0 0 0.1033999994"', 'xyz="0 0 0.2"')
    assert longer_tool != fr3
    arm.get_robot_model = lambda: longer_tool  # an arm whose end-effector frame in Desk is not the bundled one
    run = _start_run(world, _driver(arm))
    assert not run.meta.emitted, 'a run with no connection sent a robot model'
    desk.holder = None

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.CLEARED
    [meta] = [data for _, data in run.meta.emitted]
    assert 'xyz="0 0 0.2"' in meta[roboarm_keys.URDF]
    assert meta[roboarm_keys.JOINT_NAMES] == [f'joint{i}' for i in range(1, 8)]


DESK_AND_BACK = _Bounds(
    sides=[
        _Side('back', _SideKind.VIRTUAL, np.array([1.0, 0.0, 0.0]), 0.1, -0.02, -0.02),
        _Side('desk', _SideKind.SURFACE, np.array([0.0, 0.0, 1.0]), -0.015, 0.004, -0.01),
    ],
    base_pose=np.array([[1.0, 0.0, 0.0, 0.2], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
    hash='deadbeefdeadbeef',
    touch_speed=0.02,
    press_cap=6.0,
)


@pytest.mark.parametrize(
    ('held_by', 'cmd', 'desk', 'self_pairs'),
    [
        ({'desk'}, BELOW_THE_DESK, 10, 0),
        ({'self'}, BELOW_THE_DESK, 0, 10),
        (set(), BELOW_THE_DESK, 0, 0),
        ({'desk', 'self'}, command.JointPosition(JOGGED), 0, 0),  # a joint command runs no IK
    ],
)
def test_each_streamed_pose_that_the_ik_holds_counts_once_in_the_report(
    held_by: set[str], cmd: command.CommandType, desk: int, self_pairs: int
):
    arm = FakeArm(PARK, polls_to_reach=1)
    arm.ik_held_by = held_by
    arm.workspace_bounds = DESK_AND_BACK
    driver = _driver(arm, manage_desk=False)
    feed, states, clock = ManualCommandReceiver(), RecordingEmitter(), MockClock()
    driver.commands._bind(feed)
    driver.state._bind(states, clock=clock)
    loop = driver.run(StopFlag(), clock)
    for _ in range(3):  # through the opening move
        next(loop)
    for _ in range(10):
        feed.push(cmd)
        next(loop)
    next(loop)
    report = states.emitted[-1][1].guard
    assert report is not None
    assert report.bindings == {**dict.fromkeys(BoxSide, 0), BoxSide.DESK: desk}
    assert report.self_bindings == self_pairs


def test_a_run_sends_the_box_the_arm_holds_on_the_arm_meta_and_not_in_the_model(desk, world):
    arm = FakeArm(PARK)
    arm.workspace_bounds = DESK_AND_BACK
    run = _start_run(world, _driver(arm))

    [model] = [data for _, data in run.meta.emitted]
    assert roboarm_keys.WORKSPACE_BOUNDS not in model
    [meta] = [data for _, data in run.arm_meta.emitted]
    assert meta[roboarm_keys.WORKSPACE_BOUNDS] == {
        roboarm_keys.BOUNDS_HASH: 'deadbeefdeadbeef',
        roboarm_keys.BOUNDS_BASE_POSE: DESK_AND_BACK.base_pose.tolist(),
        roboarm_keys.BOUNDS_TOUCH_SPEED: 0.02,
        roboarm_keys.BOUNDS_PRESS_CAP: 6.0,
        roboarm_keys.BOUNDS_SIDES: [
            {
                roboarm_keys.SIDE_NAME: 'back',
                roboarm_keys.SIDE_KIND: 'virtual',
                roboarm_keys.SIDE_NORMAL: [1.0, 0.0, 0.0],
                roboarm_keys.SIDE_OFFSET: 0.1,
                roboarm_keys.SIDE_PAD_ALLOWANCE: -0.02,
                roboarm_keys.SIDE_RIGID_ALLOWANCE: -0.02,
            },
            {
                roboarm_keys.SIDE_NAME: 'desk',
                roboarm_keys.SIDE_KIND: 'surface',
                roboarm_keys.SIDE_NORMAL: [0.0, 0.0, 1.0],
                roboarm_keys.SIDE_OFFSET: -0.015,
                roboarm_keys.SIDE_PAD_ALLOWANCE: 0.004,
                roboarm_keys.SIDE_RIGID_ALLOWANCE: -0.01,
            },
        ],
    }


def test_a_run_of_an_arm_with_no_box_sends_no_box_on_the_arm_meta_and_the_model_with_no_box(desk, world):
    run = _start_run(world, _driver(FakeArm(PARK)))

    [model] = [data for _, data in run.meta.emitted]
    assert roboarm_keys.WORKSPACE_BOUNDS not in model
    assert [roboarm_keys.WORKSPACE_BOUNDS in data for _, data in run.arm_meta.emitted] == [False]


# A payload at the flange, as a config gives it, and a part fixed to link7.
PAYLOAD = (0.9, [0.0, 0.0, 0.057], [0.002768, 0.0, 0.0, 0.0, 0.003149, 0.0, 0.0, 0.0, 0.000564])
CAMERA = Attachment(name='camera', mount_type='box', link='link7', a=(0.0, 0.0, 0.1), b=(0.0, 0.0, 0.2), radius=0.02)


def test_an_episode_keeps_the_settings_that_the_arm_runs_with_from_the_arm_meta(desk, world, tmp_path):
    arm = FakeArm(PARK)
    driver = _driver(
        arm,
        relative_dynamics_factor=0.3,
        load=PAYLOAD,
        collision_coeff=3.0,
        max_reference_speed=0.5,
        max_gripper_point_speed=None,
        guard=Guard(attachments=(CAMERA,), gripper_hulls=True),
    )
    [meta] = [data for _, data in _start_run(world, driver).arm_meta.emitted]

    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as episode:
        for name, value in meta.items():
            episode.set_static(name, value)
    [recorded] = LocalDataset(tmp_path)

    static = recorded.static
    assert static[roboarm_keys.RELATIVE_DYNAMICS_FACTOR] == 0.3
    assert static[roboarm_keys.LOAD] == {
        'mass': 0.9,
        'center_of_mass': [0.0, 0.0, 0.057],
        'inertia': [0.002768, 0.0, 0.0, 0.0, 0.003149, 0.0, 0.0, 0.0, 0.000564],
    }
    assert arm.load == PAYLOAD
    assert static[roboarm_keys.COLLISION_THRESHOLDS] == arm.collision_thresholds
    assert static[roboarm_keys.COLLISION_THRESHOLDS]['upper_torque_threshold_nominal'] == [60.0] * 7
    assert static[roboarm_keys.COLLISION_THRESHOLDS]['lower_force_threshold_acceleration'] == [30.0] * 6
    assert (static[roboarm_keys.MAX_REFERENCE_SPEED], static[roboarm_keys.MAX_GRIPPER_POINT_SPEED]) == (0.5, None)
    assert static[roboarm_keys.CLIP_SELF_COLLISION] is True
    assert static[roboarm_keys.GRIPPER_HULLS] is True
    assert static[roboarm_keys.ATTACHMENTS] == [
        {
            'name': 'camera',
            'mount_type': 'box',
            'link': 'link7',
            'a': [0.0, 0.0, 0.1],
            'b': [0.0, 0.0, 0.2],
            'radius': 0.02,
            'self_clearance': None,
            'pairs_with': None,
        }
    ]


def test_an_arm_with_no_load_and_no_guard_sends_the_zero_load_that_it_runs_with_and_no_clip(desk, world):
    arm = FakeArm(PARK)
    [meta] = [data for _, data in _start_run(world, _driver(arm)).arm_meta.emitted]

    assert meta[roboarm_keys.LOAD]['mass'] == 0.0
    assert franka.Load(**meta[roboarm_keys.LOAD]) == arm.load
    assert meta[roboarm_keys.COLLISION_THRESHOLDS]['upper_torque_threshold_nominal'] == [40.0] * 7
    assert (meta[roboarm_keys.CLIP_SELF_COLLISION], meta[roboarm_keys.ATTACHMENTS]) == (False, [])
    assert meta[roboarm_keys.GRIPPER_HULLS] is False


def test_the_meta_of_a_guard_that_does_not_name_the_gripper_shape_states_the_capsules(
    desk: FakeDesk, world: pimm.World
):
    [meta] = [data for _, data in _start_run(world, _driver(FakeArm(PARK), guard=Guard())).arm_meta.emitted]

    assert meta[roboarm_keys.GRIPPER_HULLS] is False


class _BuiltArm:
    """A ``pf.Robot`` that keeps the arguments it was built with."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


def _built_arm(monkeypatch, **kwargs) -> _BuiltArm:
    """The ``pf.Robot`` that a driver built with ``kwargs`` opens at its first connection."""
    monkeypatch.setattr(franka.pf, 'Robot', _BuiltArm)
    return franka.Robot('192.0.2.1', manage_desk=False, **kwargs)._robot


@needs_arm_model
def test_a_driver_with_no_guard_builds_the_arm_with_no_guard_arguments(monkeypatch):
    built = _built_arm(monkeypatch)

    assert built.args == ('192.0.2.1',)
    assert built.kwargs.keys() == {'realtime_config', 'relative_dynamics_factor', 'joint_speed_limits'}
    assert built.kwargs['realtime_config'] is franka.pf.RealtimeConfig.Ignore
    assert built.kwargs['relative_dynamics_factor'] == 0.2


@needs_arm_model
@pytest.mark.parametrize('guard', [None, Guard()], ids=['no guard', 'guard'])
def test_the_driver_gives_the_arm_the_fr3_joint_speed_curve_for_the_brake_of_its_torque_loop(
    monkeypatch: pytest.MonkeyPatch, guard: Guard | None
):
    import shared_kinematics as sk  # noqa: PLC0415

    limits = _built_arm(monkeypatch, guard=guard).kwargs['joint_speed_limits']

    fr3 = sk.arm_table('fr3').joint_speed
    assert fr3 is not None
    expected = fr3.limits()
    np.testing.assert_array_equal(limits.max_speed, expected.max_speed)
    np.testing.assert_array_equal(limits.lower, expected.lower)
    np.testing.assert_array_equal(limits.upper, expected.upper)
    np.testing.assert_array_equal(limits.brake.accel, expected.brake.accel)
    np.testing.assert_array_equal(limits.brake.offset, expected.brake.offset)
    assert limits.tolerance == expected.tolerance


@needs_arm_model
def test_a_guard_gives_the_arm_its_sides_allowances_and_base_pose(monkeypatch):
    base_pose = geom.Transform3D(np.array([0.2, 0.0, 0.0]))
    guard = Guard(
        WorkspaceBox(
            sides={
                BoxSide.DESK: Side('surface', (0.0, 0.0, 1.0), -0.015),
                BoxSide.BACK: Side('virtual', (1.0, 0.0, 0.0), 0.1),
            },
            finger_bend_travel=0.004,
            margin=0.01,
            touch_speed=0.02,
            press_cap=6.0,
            base_pose=base_pose,
        )
    )

    built = _built_arm(monkeypatch, guard=guard)

    bounds = built.kwargs['workspace_bounds']
    sides = {s.name: (s.kind, list(s.n), s.d, s.pad_allowance, s.rigid_allowance) for s in bounds.sides}
    assert sides == {
        'desk': (franka.pf.SideKind.SURFACE, [0.0, 0.0, 1.0], -0.015, 0.004, -0.01),
        'back': (franka.pf.SideKind.VIRTUAL, [1.0, 0.0, 0.0], 0.1, 0.0, -0.01),
    }
    np.testing.assert_array_equal(bounds.base_pose, base_pose.as_matrix)
    assert (bounds.touch_speed, bounds.press_cap) == (0.02, 6.0)
    assert built.kwargs['clip_joint_targets_self_collision'] is True


@needs_arm_model
def test_a_slide_of_the_guard_keeps_each_joint_in_the_range_that_the_driver_clamps_targets_to(
    monkeypatch: pytest.MonkeyPatch,
):
    built = _built_arm(monkeypatch, guard=Guard())
    margin = built.kwargs['joint_limit_margin']
    joints = [link for link in built.kwargs['arm_model'].chain.links if link.joint >= 0]
    arm = _arm(_driver(FakeArm(PARK), manage_desk=False), MockClock())
    highest, lowest = (arm.to_joints(command.JointPosition(np.full(len(PARK), q))).q for q in (10.0, -10.0))

    np.testing.assert_array_equal([joint.upper - margin for joint in joints], highest)
    np.testing.assert_array_equal([joint.lower + margin for joint in joints], lowest)


def test_a_box_takes_a_side_by_its_string_and_refuses_a_side_that_the_state_cannot_report():
    assert list(WorkspaceBox(sides={'desk': Side('surface', (0.0, 0.0, 1.0), 0.0)}).sides) == [BoxSide.DESK]  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match='top'):
        WorkspaceBox(sides={'top': Side('virtual', (0.0, 0.0, -1.0), 0.9)})  # pyright: ignore[reportArgumentType]


def test_a_box_with_no_side_is_refused():
    with pytest.raises(ValueError, match='no side'):
        WorkspaceBox(sides={})


@needs_arm_model
def test_a_guard_with_no_box_gives_the_arm_no_box(monkeypatch):

    built = _built_arm(monkeypatch, guard=Guard(clip_self_collision=False))

    assert built.kwargs['workspace_bounds'] is None
    assert built.kwargs['clip_joint_targets_self_collision'] is False
    assert built.kwargs['arm_model'] is not None


@needs_arm_model
def test_a_side_meets_the_gripper_at_its_capsules_unless_the_guard_turns_the_hulls_on(monkeypatch: pytest.MonkeyPatch):
    import shared_kinematics as sk  # noqa: PLC0415

    desk = shared_box(WorkspaceBox({BoxSide.DESK: Side('surface', (0.0, 0.0, 1.0), 0.0)}))
    hand_down = np.array([0.0, 0.4, 0.0, -2.2, 0.0, 2.6, 0.0])  # the gripper is the lowest part

    def lowest(guard: Guard) -> float:
        model = _built_arm(monkeypatch, guard=guard).kwargs['arm_model']
        return min(row.distance for row in sk.guard(model, desk).distances(hand_down, opening=1.0).planes)

    assert lowest(Guard(gripper_hulls=True)) - lowest(Guard()) == pytest.approx(0.019, abs=0.001)


@needs_arm_model
def test_the_guard_model_keeps_the_gripper_clear_of_each_arm_link_two_joints_from_the_flange(monkeypatch):

    model = _built_arm(monkeypatch, guard=Guard()).kwargs['arm_model']

    gripper_pairs = [pair.name for pair in model.self_collision.pairs if pair.gripper]
    assert gripper_pairs == [f'link{link}-gripper' for link in range(6)]


@needs_arm_model
def test_the_droid_guard_checks_the_wrist_camera_against_the_box_and_at_its_own_clearance_against_the_arm(monkeypatch):
    import shared_kinematics as sk  # noqa: PLC0415

    model = _built_arm(monkeypatch, guard=roboarm_cfg.droid_guard.instantiate()).kwargs['arm_model']

    [camera] = [body for body in model.bodies if body.capsule.name == DROID_WRIST_CAMERA.name]
    assert camera.in_planes and camera.role == sk.Role.RIGID
    assert camera.capsule.link == model.chain.find(DROID_WRIST_CAMERA.link)
    guard = sk.guard(model)
    pairs = model.self_collision.pairs
    camera_limits = [guard.self_pair_limit(i) for i, p in enumerate(pairs) if DROID_WRIST_CAMERA.name in p.name]
    arm_limits = [
        guard.self_pair_limit(i) for i, p in enumerate(pairs) if not p.gripper and DROID_WRIST_CAMERA.name not in p.name
    ]
    assert camera_limits and set(camera_limits) == {DROID_WRIST_CAMERA.self_clearance}
    assert set(arm_limits) == {model.self_collision.clearance}


@needs_arm_model
def test_the_droid_wrist_camera_clears_link5_at_a_folded_wrist_and_each_arm_link_at_the_nominal_pose():
    kinematics = _built_guard(roboarm_cfg.droid_guard.instantiate())
    # A folded wrist at which link7 +x faces the forearm
    folded = np.array([2.2, -1.0, 0.8, -1.9, 0.9, 0.9, -2.2])
    nominal = np.array(roboarm_cfg.FRANKA_NOMINAL_JOINTS)

    def camera_clearances(q: np.ndarray) -> dict[str, float]:
        return {row.pair: row.clearance for row in kinematics.distances(q).pairs if DROID_WRIST_CAMERA.name in row.pair}

    assert camera_clearances(folded)[f'link5-{DROID_WRIST_CAMERA.name}'] > 0.05
    assert all(clearance > _floor(kinematics, pair) + 0.01 for pair, clearance in camera_clearances(nominal).items())


@needs_arm_model
def test_a_guard_with_no_attachment_gives_the_arm_model_no_attachment(monkeypatch):

    model = _built_arm(monkeypatch, guard=Guard()).kwargs['arm_model']

    assert DROID_WRIST_CAMERA.name not in {body.capsule.name for body in model.bodies}
    assert not [pair.name for pair in model.self_collision.pairs if DROID_WRIST_CAMERA.name in pair.name]


def _distance_to_segment(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    along = np.clip(np.dot(point - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0)
    return float(np.linalg.norm(point - (a + along * (b - a))))


@needs_arm_model
def test_the_fingers_of_the_guard_model_meet_at_the_gripper_point(monkeypatch):
    import shared_kinematics as sk  # noqa: PLC0415

    model = _built_arm(monkeypatch, guard=Guard()).kwargs['arm_model']
    flange_to_gripper = franka._flange_to_gripper().as_matrix

    flange, frames = model.chain.find(FLANGE_LINK), model.chain.frames(PARK)
    gripper = frames[model.chain.find(GRIPPER_SITE)]
    np.testing.assert_allclose(np.linalg.inv(frames[flange]) @ gripper, flange_to_gripper, atol=1e-12)

    pads = {body.capsule.name: body.capsule for body in model.bodies if body.role == sk.Role.PAD}
    assert set(pads) == {'left_linkage', 'left_finger', 'right_linkage', 'right_finger'}
    assert all(pad.link == flange for pad in pads.values())
    point = flange_to_gripper[:3, 3]
    for finger in (pads['left_finger'], pads['right_finger']):
        assert _distance_to_segment(point, finger.a, finger.b) <= finger.radius
    # The pads close along y of the gripper point, so each left pad is the mirror image of its right pad across x-z
    to_gripper = np.linalg.inv(flange_to_gripper)
    for part in ('linkage', 'finger'):
        left, right = (
            [(to_gripper @ np.append(end, 1.0))[:3] for end in (pads[f'{side}_{part}'].a, pads[f'{side}_{part}'].b)]
            for side in ('left', 'right')
        )
        np.testing.assert_allclose(np.array(left) * [1.0, -1.0, 1.0], np.array(right), atol=1e-3)


# The box that a set_bounds call gives the arm: a desk under the arm base and a virtual side in front of it.
DESK_AND_FRONT = WorkspaceBox(
    sides={
        BoxSide.DESK: Side('surface', (0.0, 0.0, 1.0), -0.02),
        BoxSide.FRONT: Side('virtual', (-1.0, 0.0, 0.0), 0.8),
    },
    finger_bend_travel=0.003,
    margin=0.01,
    base_pose=geom.Transform3D(np.array([0.1, 0.0, 0.0])),
)
GUARD = Guard(DESK_AND_FRONT)


def _bounder(world: pimm.World, driver: franka.Robot) -> pimm.calls.Caller[WorkspaceBox | None, str | None]:
    """A caller on ``driver.set_bounds``, for a test that pumps its generator rather than running a World."""
    caller = pimm.calls.ControlSystemCaller[WorkspaceBox | None, str | None](driver)
    wire_call(world, caller, driver.set_bounds)
    return caller


def _answer(run: _Run, answer: pimm.calls.Answer) -> Any:
    for _ in range(20):
        if answer.done():
            break
        run.tick()
    return answer.result()


@needs_arm_model
def test_a_set_bounds_call_at_rest_gives_the_arm_the_box_and_answers_its_hash(desk, world):
    arm = FakeArm(PARK)
    driver = _driver(arm, guard=Guard())
    run = _start_run(world, driver)

    answer = _answer(run, _bounder(world, driver)(DESK_AND_FRONT))

    assert arm.workspace_bounds is not None
    sides = {
        s.name: (s.kind, s.n.tolist(), s.d, s.pad_allowance, s.rigid_allowance) for s in arm.workspace_bounds.sides
    }
    assert sides == {
        'desk': (_SideKind.SURFACE, [0.0, 0.0, 1.0], -0.02, 0.003, -0.01),
        'front': (_SideKind.VIRTUAL, [-1.0, 0.0, 0.0], 0.8, 0.0, -0.01),
    }
    np.testing.assert_array_equal(arm.workspace_bounds.base_pose, DESK_AND_FRONT.base_pose.as_matrix)
    assert answer == arm.workspace_bounds.hash


@needs_arm_model
def test_a_new_box_goes_out_on_the_arm_meta(desk, world):
    arm = FakeArm(PARK)
    arm.workspace_bounds = DESK_AND_BACK
    driver = _driver(arm, guard=GUARD)
    run = _start_run(world, driver)

    answer = _answer(run, _bounder(world, driver)(DESK_AND_FRONT))

    [at_connection, after_call] = [data for _, data in run.arm_meta.emitted]
    assert at_connection[roboarm_keys.WORKSPACE_BOUNDS][roboarm_keys.BOUNDS_HASH] == DESK_AND_BACK.hash
    box = after_call[roboarm_keys.WORKSPACE_BOUNDS]
    assert box[roboarm_keys.BOUNDS_HASH] == answer
    assert [side[roboarm_keys.SIDE_NAME] for side in box[roboarm_keys.BOUNDS_SIDES]] == ['desk', 'front']


@needs_arm_model
def test_a_set_bounds_call_while_the_arm_moves_is_refused_and_changes_nothing(desk, world):
    arm = FakeArm(PARK)
    arm.workspace_bounds = DESK_AND_BACK
    driver = _driver(arm, guard=GUARD)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    run = _start_run(world, driver, ticks=3)
    arm.polls_to_reach = 1000  # the streamed move is in flight when the call comes
    feed.push(command.JointPosition(JOGGED))
    run.tick()

    with pytest.raises(RuntimeError, match='only at rest'):
        _answer(run, _bounder(world, driver)(DESK_AND_FRONT))

    assert arm.workspace_bounds is DESK_AND_BACK
    assert len(run.arm_meta.emitted) == 1


def test_a_set_bounds_call_with_no_box_turns_the_guard_off_and_answers_none(desk, world):
    arm = FakeArm(PARK)
    arm.workspace_bounds = DESK_AND_BACK
    driver = _driver(arm, guard=GUARD)
    run = _start_run(world, driver)

    answer = _answer(run, _bounder(world, driver)(None))

    assert answer is None
    assert arm.workspace_bounds is None
    assert roboarm_keys.WORKSPACE_BOUNDS not in [data for _, data in run.arm_meta.emitted][-1]


def test_a_set_bounds_call_with_a_box_on_an_arm_with_no_guard_is_refused(desk, world):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    run = _start_run(world, driver)

    with pytest.raises(ValueError, match='guard'):
        _answer(run, _bounder(world, driver)(DESK_AND_FRONT))

    assert Call.SET_WORKSPACE_BOUNDS not in arm.calls
    assert len(run.arm_meta.emitted) == 1


def test_a_set_bounds_call_with_no_connection_answers_the_error(desk, world):
    desk.holder = 'safe'
    arm = FakeArm(PARK)
    driver = _driver(arm, guard=GUARD)
    run = _start_run(world, driver)

    with pytest.raises(DeviceFault, match=franka.NO_CONNECTION):
        _answer(run, _bounder(world, driver)(None))

    assert Call.SET_WORKSPACE_BOUNDS not in arm.calls


@needs_arm_model
@pytest.mark.parametrize('box', [DESK_AND_FRONT, None])
def test_a_reconnection_gives_the_arm_the_box_of_the_last_set_bounds_call(desk, world, monkeypatch, box):
    reconnected = FakeArm(PARK)

    def connect(*_args, workspace_bounds=None, **_kwargs) -> FakeArm:
        reconnected.workspace_bounds = None if workspace_bounds is None else _held_bounds(workspace_bounds)
        return reconnected

    monkeypatch.setattr(franka.pf, 'Robot', connect)
    arm = FakeArm(PARK)
    driver = _driver(arm, guard=Guard(WorkspaceBox(sides={BoxSide.DESK: Side('surface', (0.0, 0.0, 1.0), 0.0)})))
    run = _start_run(world, driver, ticks=3)
    applied = _answer(run, _bounder(world, driver)(box))
    arm.error = 1  # a fault that only the Desk step clears, so the recovery opens a new connection

    recovered = run.recover(None)
    run.tick()

    assert recovered.result() is RecoveryOutcome.CLEARED
    [_, _, at_reconnection] = [data for _, data in run.arm_meta.emitted]
    if box is None:
        assert reconnected.workspace_bounds is None
        assert roboarm_keys.WORKSPACE_BOUNDS not in at_reconnection
    else:
        assert reconnected.workspace_bounds is not None
        assert reconnected.workspace_bounds.hash == applied
        assert at_reconnection[roboarm_keys.WORKSPACE_BOUNDS][roboarm_keys.BOUNDS_HASH] == applied


def test_a_recover_call_after_another_login_releases_control_connects_with_no_reboot(desk, world, monkeypatch):
    desk.holder = 'safe'
    arm = FakeArm(PARK)
    run = _start_run(world, _driver(arm))
    desk.holder = None  # the operator releases control in the Desk tab

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.CLEARED
    assert Call.REBOOT not in desk.calls and desk.calls[-1] == Call.PREPARE
    assert Call.SET_COLLISION_BEHAVIOR in arm.calls


def test_a_recover_call_that_meets_a_demanded_recovery_releases_control_and_the_next_one_takes_it_again(
    desk, world, monkeypatch
):
    """A person does the demanded recovery in the Desk tab, and the tab needs robot control for it."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    StartFailure.JOINT_RECOVERY.script(desk, driver, arm, monkeypatch)
    run = _start_run(world, driver)
    entered = desk.entries

    answer = run.recover(None)
    run.tick()

    with pytest.raises(DeviceFault) as answered:
        answer.result()
    assert isinstance(answered.value.__cause__, franka.JointRecoveryRequired)
    assert desk.released, 'the run holds the control that the Desk tab needs for the recovery'

    del desk.raises[Call.PREPARE]  # the person does the recovery, and releases control in the Desk tab
    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.CLEARED
    assert desk.entries == entered + 1 and not desk.released
    assert Call.REBOOT not in desk.calls


def test_a_release_that_desk_does_not_answer_still_answers_the_demanded_recovery_and_the_run_goes_on(
    desk, world, monkeypatch
):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    StartFailure.JOINT_RECOVERY.script(desk, driver, arm, monkeypatch)
    run = _start_run(world, driver)
    desk.release_refused = ConnectionError('the control box is not answering')

    answer = run.recover(None)
    run.tick()
    run.tick()

    with pytest.raises(DeviceFault) as answered:
        answer.result()
    assert isinstance(answered.value.__cause__, franka.JointRecoveryRequired)


@pytest.mark.parametrize('error', [franka.ControlBoxFault.GENERIC_JOINT_ERROR, franka.ControlBoxFault.TD2_TIMEOUT])
def test_a_recover_call_on_an_error_desk_acknowledges_keeps_control(desk, world, monkeypatch, error):
    monkeypatch.setattr(franka._SafeInputs, '_POLL_S', 0.01)
    run = _start_run(world, _driver(FakeArm(PARK)))
    _reconnect_to(monkeypatch, FakeArm(PARK))
    _hold_in_desk(desk, error)
    _until_the_watch_reads_again(desk)
    mark, entered = len(desk.calls), desk.entries

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.CLEARED
    assert Call.PREPARE in desk.calls[mark:]
    assert desk.entries == entered and not desk.released


def test_a_recover_call_on_a_desk_step_failure_that_demands_no_recovery_keeps_control(desk, world, monkeypatch):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    StartFailure.BRAKES.script(desk, driver, arm, monkeypatch)
    run = _start_run(world, driver)
    entered = desk.entries

    answer = run.recover(None)
    run.tick()

    with pytest.raises(DeviceFault, match=StartFailure.BRAKES.reason):
        answer.result()
    assert desk.entries == entered and not desk.released


def test_a_recover_call_on_a_connected_arm_that_meets_a_safety_error_reboots_and_connects(desk, world, monkeypatch):
    arm = FakeArm(PARK)
    desk.calls = arm.calls  # one log for both fakes, so the halt, FCI and the reboot are ordered
    run = _start_run(world, _driver(arm), ticks=3)
    reconnected = FakeArm(PARK)
    _reconnect_to(monkeypatch, reconnected)
    arm.error = 1  # a fault recover_from_errors does not clear
    desk.safety_error = True
    mark = len(arm.calls)

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.CLEARED
    assert [c for c in arm.calls[mark:] if c not in (Call.STATE, Call.GOAL)] == [
        Call.RECOVER_FROM_ERRORS,
        Call.ENSURE_CONTROL,
        Call.STOP,
        Call.STOP,  # the brakes halt the control loop again before they lock
        Call.CLOSE_BRAKES,
        Call.DEACTIVATE_FCI,
        Call.PREPARE,
        Call.REBOOT,
        Call.PREPARE,
    ]
    assert Call.RECOVER_FROM_ERRORS in reconnected.calls


def test_a_driver_that_does_not_manage_desk_ends_the_run_on_a_failed_connection(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise RuntimeError('libfranka: Connection timeout')

    monkeypatch.setattr(franka.pf, 'Robot', refuse)
    loop = franka.Robot('192.0.2.1', manage_desk=False).run(StopFlag(), MockClock())

    with pytest.raises(RuntimeError, match='Connection timeout'):
        next(loop)


def test_a_recover_call_after_a_failed_configuration_connects_over_a_new_handle(desk, world, monkeypatch):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    StartFailure.CONFIGURATION.script(desk, driver, arm, monkeypatch)
    run = _start_run(world, driver)
    reconnected = FakeArm(PARK)
    _reconnect_to(monkeypatch, reconnected)

    answer = run.recover(None)
    run.tick()

    assert answer.result() is RecoveryOutcome.CLEARED
    assert arm.calls.count(Call.SET_COLLISION_BEHAVIOR) == 1, 'the driver configured the handle that failed again'
    assert Call.SET_COLLISION_BEHAVIOR in reconnected.calls


@pytest.mark.parametrize('failure', [StartFailure.CONNECT, StartFailure.CONFIGURATION])
def test_a_start_that_fails_after_desk_opened_the_brakes_locks_them(desk, world, monkeypatch, failure):
    """Nothing drives the arm with no connection, so no brake stays open for it."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    failure.script(desk, driver, arm, monkeypatch)

    _start_run(world, driver)

    assert desk.calls == [Call.PREPARE, Call.CLOSE_BRAKES]
    assert set(desk.brakes) == {franka._BrakeState.LOCKED}


def test_a_start_that_another_login_refuses_leaves_its_brakes_alone(desk, world, monkeypatch):
    """The brakes belong to the session that holds control."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    StartFailure.ANOTHER_LOGIN.script(desk, driver, arm, monkeypatch)

    _start_run(world, driver)

    assert Call.CLOSE_BRAKES not in desk.calls


def test_a_recover_call_whose_connection_fails_after_desk_prepare_locks_the_brakes(desk, world, monkeypatch):
    desk.safety_error = True
    driver = _driver(FakeArm(PARK))
    run = _start_run(world, driver)
    desk.safety_error = False

    def refuse(*_args, **_kwargs):
        raise RuntimeError('libfranka: Connection timeout')

    monkeypatch.setattr(franka.pf, 'Robot', refuse)
    del driver._robot
    answer = run.recover(None)
    run.tick()

    with pytest.raises(DeviceFault, match='Connection timeout') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)
    assert desk.calls[-2:] == [Call.PREPARE, Call.CLOSE_BRAKES]


@pytest.mark.parametrize('failure', [StartFailure.SAFETY_ERROR, StartFailure.CONNECT])
def test_a_start_failure_logs_one_line_with_its_type_and_reason_and_no_traceback(
    desk, world, monkeypatch, caplog, failure
):
    """A run log reads a traceback as a crash, and this run goes on."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    failure.script(desk, driver, arm, monkeypatch)
    desk.raises[Call.CLOSE_BRAKES] = ConnectionError('the control box is not answering')  # the brake lock fails too

    with caplog.at_level(logging.INFO, logger=franka.__name__):
        _start_run(world, driver)

    [line] = [r for r in caplog.records if 'did not come up' in r.getMessage()]
    assert line.levelno == logging.ERROR
    assert failure.reason in line.getMessage()
    assert 'Error' in line.getMessage(), 'the line does not name the exception type'
    assert all(r.exc_info is None for r in caplog.records), 'a record carries a traceback'


def test_a_handle_that_fails_its_configuration_stops_its_control_loop_before_the_brakes_lock(desk, world, monkeypatch):
    arm = FakeArm(PARK)
    desk.calls = arm.calls  # one log for both fakes, so the halt and the brakes are ordered

    def refuse_load(*_load) -> None:
        arm.calls.append(Call.SET_LOAD)
        raise RuntimeError('libfranka: set_load rejected')

    monkeypatch.setattr(arm, 'set_load', refuse_load)

    _start_run(world, _driver(arm))

    tail = [c for c in arm.calls if c in (Call.SET_CONTROL_MODE, Call.SET_LOAD, Call.STOP, Call.CLOSE_BRAKES)]
    assert tail == [Call.SET_CONTROL_MODE, Call.SET_LOAD, Call.STOP, Call.CLOSE_BRAKES]


def test_a_handle_whose_robot_model_read_fails_stops_its_control_loop_and_is_dropped(desk, world, monkeypatch):
    arm = FakeArm(PARK)
    desk.calls = arm.calls  # one log for both fakes, so the halt and the brakes are ordered

    def refuse_model() -> str:
        raise RuntimeError('libfranka: robot model unavailable')

    monkeypatch.setattr(arm, 'get_robot_model', refuse_model)
    driver = _driver(arm)
    run = _start_run(world, driver)

    tail = [c for c in arm.calls if c in (Call.SET_CONTROL_MODE, Call.STOP, Call.CLOSE_BRAKES)]
    assert tail == [Call.SET_CONTROL_MODE, Call.STOP, Call.CLOSE_BRAKES]
    reconnected = FakeArm(PARK)
    _reconnect_to(monkeypatch, reconnected)
    answer = run.recover(None)
    run.tick()
    assert answer.result() is RecoveryOutcome.CLEARED
    assert Call.SET_COLLISION_BEHAVIOR in reconnected.calls, 'the recover call reused the failed handle'


def _one_error_line(caplog, text: str) -> logging.LogRecord:
    """The one record whose message carries ``text``, after checking that no record carries a traceback."""
    assert all(r.exc_info is None for r in caplog.records), 'a record carries a traceback'
    [line] = [r for r in caplog.records if text in r.getMessage()]
    assert line.levelno == logging.ERROR
    return line


@pytest.mark.parametrize('safety_error', [False, True], ids=['the recovery clears', 'Desk prepares the arm'])
def test_a_recover_call_is_answered_before_the_driver_reports_idle(desk, world, safety_error):
    """A console reads IDLE as the end of the clear, and then reads the outcome."""
    desk.safety_error = safety_error
    run = _start_run(world, _driver(FakeArm(PARK)))
    desk.safety_error = False
    answer = run.recover(None)
    answered_at_idle: list[bool] = []
    record = run.steps._emit

    def watch(data, time):
        if data is RecoveryStep.IDLE:
            answered_at_idle.append(answer.done())
        record(data, time)

    run.steps._emit = watch
    run.tick()

    assert answered_at_idle == [True]


def test_a_recover_call_that_fails_logs_one_line_with_its_type_and_reason_and_no_traceback(desk, world, caplog):
    """A run log reads a traceback as a crash, and the run goes on after a failed recover call."""
    desk.safety_error = True
    desk.reboot_clears = False
    run = _start_run(world, _driver(FakeArm(PARK)))
    caplog.clear()

    with caplog.at_level(logging.INFO, logger=franka.__name__):
        answer = run.recover(None)
        run.tick()

    with pytest.raises(DeviceFault) as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, franka.SafetyControllerError)
    line = _one_error_line(caplog, 'The recovery a console asked for failed')
    assert 'SafetyControllerError' in line.getMessage() and 'scripted' in line.getMessage()


def test_a_park_that_fails_at_start_logs_one_line_with_its_type_and_reason_and_no_traceback(desk, world, caplog):
    arm = FakeArm(JOGGED, goal_status=franka.pf.GoalStatus.ABORTED)  # the arm refuses the move to the park pose

    with caplog.at_level(logging.INFO, logger=franka.__name__):
        _start_run(world, _driver(arm), ticks=3)

    line = _one_error_line(caplog, 'did not reach the park pose')
    assert 'RuntimeError' in line.getMessage() and 'stopped short' in line.getMessage()


def _running(
    desk: FakeDesk, world: pimm.World, driver: franka.Robot
) -> tuple[Iterator[pimm.Command], RecordingEmitter]:
    """Run ``driver`` through init and the opening move. Returns the run and what its state emits."""
    clock = MockClock()
    states = RecordingEmitter()
    driver.state._bind(states, clock=clock)
    loop = _paced(driver.run(StopFlag(), clock), clock)
    for _ in range(3):  # init + the opening move
        next(loop)
    return loop, states


@pytest.mark.parametrize('call', [Call.STATE, Call.GOAL])
def test_a_libfranka_failure_puts_an_error_on_the_state_and_the_run_goes_on(desk, world, monkeypatch, call):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    loop, states = _running(desk, world, driver)
    calls = len(arm.calls)

    def fail(*_args):
        raise RuntimeError('libfranka: UDP receive: Timeout')

    monkeypatch.setattr(arm, call.value, fail)
    for _ in range(5):
        next(loop)

    [error] = _errors(states)
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.ARM
    assert str(error) == 'The driver has no connection to the arm: libfranka: UDP receive: Timeout'
    assert arm.calls[calls:].count(Call.STOP) == 1
    assert Call.SET_TARGET_JOINTS not in arm.calls[calls:]


def test_a_libfranka_failure_whose_stop_also_fails_still_holds_the_fault(desk, world, monkeypatch):
    """A dead connection can refuse the stop too, and the driver still drives the arm no more."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    loop, states = _running(desk, world, driver)
    arm.raises = RuntimeError('libfranka: UDP receive: Timeout')
    arm.stop_raises = RuntimeError('libfranka: TCP connection got interrupted')
    for _ in range(3):
        next(loop)

    [error] = _errors(states)
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.ARM
    assert str(error.__cause__) == 'libfranka: UDP receive: Timeout'


def test_a_move_on_an_arm_the_driver_lost_is_refused(desk, world):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    loop, _states = _running(desk, world, driver)
    arm.raises = RuntimeError('libfranka: UDP receive: Timeout')
    next(loop)

    move = _mover(world, driver)(command.JointPosition(JOGGED))
    next(loop)

    with pytest.raises(DeviceFault, match='no connection to the arm: libfranka: UDP receive: Timeout') as answered:
        move.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)


def test_an_arm_that_fails_during_a_move_answers_the_move_and_the_run_goes_on(desk, world):
    arm = FakeArm(PARK, polls_to_reach=10**9)
    driver = _driver(arm)
    loop, states = _running(desk, world, driver)

    move = _mover(world, driver)(command.JointPosition(JOGGED))
    next(loop)  # the move goes out and polls once
    arm.raises = RuntimeError('libfranka: TCP receive: Connection reset by peer')
    next(loop)

    with pytest.raises(DeviceFault, match='Connection reset by peer') as answered:
        move.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)
    [error] = _errors(states)
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.ARM
    assert 'Connection reset by peer' in str(error)


def test_a_libfranka_failure_in_a_move_that_the_next_read_does_not_repeat_still_loses_the_arm(desk, world, monkeypatch):
    arm = FakeArm(PARK, polls_to_reach=10**9)
    driver = _driver(arm)
    loop, states = _running(desk, world, driver)
    poll = arm.goal
    failures = [RuntimeError('libfranka: UDP receive: Timeout')]

    def goal_once_failing():
        if failures:
            raise failures.pop()
        return poll()

    mover = _mover(world, driver)
    move = mover(command.JointPosition(JOGGED))
    next(loop)  # the move goes out and polls once
    monkeypatch.setattr(arm, 'goal', goal_once_failing)
    next(loop)

    with pytest.raises(DeviceFault, match='UDP receive: Timeout') as answered:
        move.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)
    [error] = _errors(states)
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.ARM
    refused = mover(command.JointPosition(PARK))
    next(loop)
    with pytest.raises(DeviceFault, match='no connection to the arm') as answered:
        refused.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)


@pytest.mark.parametrize('send', ['set_control_mode', 'set_target_joints'])
def test_a_libfranka_failure_sending_a_move_loses_the_arm(desk, world, monkeypatch, send):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    loop, states = _running(desk, world, driver)
    sent = getattr(arm, send)
    failures = [RuntimeError('libfranka: TCP send: Broken pipe')]

    def send_once_failing(*args: Any, **kwargs: Any):
        if failures:
            raise failures.pop()
        return sent(*args, **kwargs)

    monkeypatch.setattr(arm, send, send_once_failing)
    mover = _mover(world, driver)
    move = mover(command.JointPosition(JOGGED))
    next(loop)

    with pytest.raises(DeviceFault, match='Broken pipe') as answered:
        move.result()
    assert isinstance(answered.value.__cause__, RuntimeError)
    [error] = _errors(states)
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.ARM
    refused = mover(command.JointPosition(PARK))
    next(loop)
    with pytest.raises(DeviceFault, match='no connection to the arm'):
        refused.result()


def test_a_libfranka_failure_sending_a_streamed_target_loses_the_arm(desk, world, monkeypatch):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    loop, states = _running(desk, world, driver)
    sent = arm.set_target_joints
    failures = [RuntimeError('libfranka: TCP send: Broken pipe')]

    def send_once_failing(*args: Any, **kwargs: Any):
        if failures:
            raise failures.pop()
        return sent(*args, **kwargs)

    monkeypatch.setattr(arm, 'set_target_joints', send_once_failing)
    feed.push(command.JointPosition(JOGGED))
    next(loop)

    [error] = _errors(states)
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.ARM
    assert isinstance(error.__cause__, RuntimeError)


def test_a_move_the_arm_refuses_puts_no_error_on_the_state(desk, world):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    loop, states = _running(desk, world, driver)
    arm.goal_status = franka.pf.GoalStatus.ABORTED

    move = _mover(world, driver)(command.JointPosition(JOGGED))
    for _ in range(5):
        next(loop)

    with pytest.raises(DeviceFault, match='stopped short') as answered:
        move.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)
    assert _errors(states) == []


def test_a_recover_call_after_a_libfranka_failure_turns_fci_off_prepares_and_connects_again(desk, world, monkeypatch):
    """A libfranka failure leaves FCI on, so the Desk step turns it off before it prepares the arm."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    recover = _recoverer(world, driver)
    loop, states = _running(desk, world, driver)
    arm.raises = RuntimeError('libfranka: UDP receive: Timeout')
    next(loop)
    reconnected = FakeArm(PARK, goal_status=franka.pf.GoalStatus.REACHED)
    _reconnect_to(monkeypatch, reconnected)
    mark = len(desk.calls)

    answer = recover(None)
    next(loop)
    next(loop)

    assert answer.result() is RecoveryOutcome.CLEARED
    assert Call.DEACTIVATE_FCI in desk.calls[mark:]
    assert desk.calls[mark:].index(Call.DEACTIVATE_FCI) < desk.calls[mark:].index(Call.PREPARE)
    assert Call.STATE in reconnected.calls
    assert isinstance(states.emitted[-1][1], franka.FrankaState), 'the state did not come back'


def test_a_recover_call_whose_desk_step_fails_answers_its_error_and_the_next_one_skips_the_second_fci_off(
    desk, world, monkeypatch
):
    """The step that failed turned FCI off, so the next step sends no second FCI off."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    recover = _recoverer(world, driver)
    loop, states = _running(desk, world, driver)
    arm.raises = RuntimeError('libfranka: UDP receive: Timeout')
    next(loop)
    desk.raises[Call.PREPARE] = RuntimeError('TD2 self-test did not complete')
    mark = len(desk.calls)

    first = recover(None)
    next(loop)
    with pytest.raises(DeviceFault, match='TD2 self-test') as answered:
        first.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)
    assert isinstance(states.emitted[-1][1], DeviceFault)

    del desk.raises[Call.PREPARE]
    _reconnect_to(monkeypatch, FakeArm(PARK, goal_status=franka.pf.GoalStatus.REACHED))
    second = recover(None)
    next(loop)

    assert second.result() is RecoveryOutcome.CLEARED
    assert desk.calls[mark:].count(Call.DEACTIVATE_FCI) == 1


def test_a_driver_with_no_desk_session_holds_a_libfranka_failure(world):
    """With no Desk session, a ready call answers the missing connection, and nothing connects again."""
    arm = FakeArm(PARK)
    driver = _driver(arm, manage_desk=False)
    ready = _readier(world, driver)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    loop = _paced(driver.run(StopFlag(), clock), clock)
    for _ in range(3):  # init + the opening move
        next(loop)
    arm.raises = RuntimeError('libfranka: UDP receive: Timeout')
    next(loop)

    answer = ready(None)
    next(loop)

    with pytest.raises(DeviceFault, match='no connection to the arm: libfranka: UDP receive: Timeout') as answered:
        answer.result()
    assert answered.value.kind is FaultKind.ARM
    assert isinstance(answered.value.__cause__, RuntimeError)


def test_an_arm_error_the_recovery_clears_puts_no_error_on_the_state(desk, world):
    """The driver recovers an error that the arm reports over a connection that answers."""
    arm = FakeArm(PARK)
    arm.recover_clears = True
    driver = _driver(arm)
    loop, states = _running(desk, world, driver)

    arm.error, arm.error_message = 1, '[cartesian_reflex]'
    for _ in range(5):
        next(loop)

    assert _errors(states) == []
    assert arm.error == 0


def test_a_failure_that_is_not_libfranka_ends_the_run(desk, world):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    loop, _states = _running(desk, world, driver)

    arm.raises = ValueError('a bug in the driver')

    with pytest.raises(ValueError, match='a bug in the driver'):
        next(loop)


def test_each_command_the_arm_takes_is_timed_and_a_refused_one_is_not(desk, world, tmp_path):
    """A streamed setpoint and a sync move each record one span in the driver's file. A NaN target never reaches
    the arm, so it records none."""
    arm = FakeArm(PARK)
    driver = _driver(arm)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    move = _mover(world, driver)
    loop = driver.run(StopFlag(), MockClock())

    with telemetry.bind(tmp_path, 'arm', 'run'):
        for _ in range(3):
            next(loop)  # init + the opening move, which nobody asked for
        feed.push(command.JointPosition(positions=np.full(7, np.nan), mode=IMPEDANCE))
        feed.push(command.JointPosition(positions=JOGGED, mode=IMPEDANCE))
        for _ in range(3):
            next(loop)
        answer = move(command.JointPosition(positions=PARK))
        for _ in range(20):
            if answer.done():
                break
            next(loop)

    spans = [s for s in telemetry.read_spans(telemetry.spans_path(tmp_path, 'arm')) if s.name == SPAN_DRIVER_COMMAND]
    assert [s.attrs[ATTR_COMMAND_SYNC] for s in spans] == [False, True]


def test_a_move_held_through_an_arm_error_is_timed_from_its_first_read_and_a_jog_dropped_meanwhile_is_not(
    desk, world, tmp_path
):
    arm = FakeArm(PARK)
    driver = _driver(arm)
    clock = MockClock()
    driver.state._bind(RecordingEmitter(), clock=clock)
    feed = ManualCommandReceiver()
    driver.commands._bind(feed)
    move = _mover(world, driver)
    loop = driver.run(StopFlag(), clock)

    with telemetry.bind(tmp_path, 'arm', 'run'):
        for _ in range(3):  # init + the opening move
            next(loop)
        arm.error = 1
        answer = move(command.JointPosition(PARK))
        next(loop)  # the call is held
        feed.push(command.JointPosition(positions=JOGGED, mode=IMPEDANCE))
        next(loop)
        cleared_ns = time.time_ns()
        arm.error = 0
        for _ in range(20):
            if answer.done():
                break
            next(loop)
        answer.result()

    spans = [s for s in telemetry.read_spans(telemetry.spans_path(tmp_path, 'arm')) if s.name == SPAN_DRIVER_COMMAND]
    assert [s.attrs[ATTR_COMMAND_SYNC] for s in spans] == [True]
    assert spans[0].start_ns < cleared_ns <= spans[0].end_ns


@needs_arm_model
def test_the_driver_reports_each_gripper_reading_to_the_guard_once():
    arm = FakeArm(PARK)
    driver, clock, readings = _driver(arm, manage_desk=False), MockClock(), ManualCommandReceiver()
    driver.gripper_move._bind(readings)
    loop = driver.run(StopFlag(), clock)
    _run_for(loop, clock, 0.1)
    assert arm.gripper_openings == []
    readings.push(GripperMove(1.0, 0.0), clock.now_ns())
    _run_for(loop, clock, 0.2)
    readings.push(GripperMove(0.4, 0.0), clock.now_ns())
    _run_for(loop, clock, 0.3)
    assert arm.gripper_openings == [(1.0, 0.0), (0.4, 0.0)]


@needs_arm_model
def test_the_driver_reports_the_gripper_during_a_blocking_move(world: pimm.World):
    arm = FakeArm(PARK)
    driver, clock, readings = _driver(arm, manage_desk=False), MockClock(), ManualCommandReceiver()
    driver.gripper_move._bind(readings)
    move = _mover(world, driver)
    loop = driver.run(StopFlag(), clock)
    _run_for(loop, clock, 0.1)
    arm.goal_status = franka.pf.GoalStatus.IN_FLIGHT
    answer = move(command.JointPosition(PARK + 0.1))
    _run_for(loop, clock, 0.2)
    readings.push(GripperMove(1.0, 0.0), clock.now_ns())
    _run_for(loop, clock, 0.3)
    assert not answer.done()
    assert arm.gripper_openings == [(1.0, 0.0)]


@needs_arm_model
def test_a_gripper_reading_that_waited_while_the_loop_stood_still_does_not_reach_the_guard():
    import shared_kinematics as sk  # noqa: PLC0415

    arm = FakeArm(PARK)
    driver, clock, readings = _driver(arm, manage_desk=False), MockClock(), ManualCommandReceiver()
    driver.gripper_move._bind(readings)
    loop = driver.run(StopFlag(), clock)
    _run_for(loop, clock, 0.1)
    readings.push(GripperMove(1.0, 1.0), clock.now_ns())
    clock.advance(sk.GripperReport.FRESH_S)
    _run_for(loop, clock, clock.now() + 0.1)
    assert arm.gripper_openings == []
    readings.push(GripperMove(0.4, 0.0), clock.now_ns())
    _run_for(loop, clock, clock.now() + 0.1)
    assert arm.gripper_openings == [(0.4, 0.0)]
