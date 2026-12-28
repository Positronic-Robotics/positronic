import contextlib
import dataclasses
import functools
import logging
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence, Set
from concurrent.futures import Future, wait
from enum import IntEnum, StrEnum, unique
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np

import pimm
from pimm.time import EMITTED_WORLD
from positronic import geom
from positronic.drivers import vendor_import
from positronic.drivers.faults import DeviceFault, FaultKind, device_fault, raise_as_device_fault
from positronic.drivers.gripper.aperture import GripperMove
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.utils import (
    CommandReceipt,
    DriverRun,
    MoveAbandoned,
    MoveRefused,
    MoveStatus,
    RecoveryOutcome,
    RecoveryStep,
    StallRefusal,
    log_failure,
)

from . import (
    BoxSide,
    GuardReport,
    JointBrakeReport,
    JointTargetCommands,
    MoveHold,
    RobotStatus,
    SelfPairDistance,
    State,
    command,
)
from .guard import (
    Guard,
    GuardSlots,
    JointBrakeSlots,
    WorkspaceBox,
    range_margin,
    refuse_box_without_guard,
    shared_attachments,
    shared_box,
    shared_gripper,
    workspace_bounds_meta,
)
from .idle_park import IdleTimer
from .ik import frame_transform
from .models import FLANGE_LINK, GRIPPER_SITE, attach_robotiq_2f85, bundled_franka_model

if TYPE_CHECKING:
    import shared_kinematics as sk

with vendor_import(
    'positronic_franka',
    'Franka support',
    hint='Re-run with the franka extra:\n  uv run --locked --extra franka ...\n',
    platforms=('linux',),
):
    import positronic_franka._franka as pf
    from positronic_franka.desk import (
        SELF_TEST_LEAD_SEC,
        ControlHeldElsewhere,
        Desk,
        JointRecoveryRequired,
        ProgrammingModeError,
        SafetyControllerError,
    )

logger = logging.getLogger(__name__)

_QUAT = geom.Rotation.Representation.QUAT
# The key of the self-collision check in ``pf.State.bindings``.
_SELF_COLLISION_BINDINGS = 'self'


@functools.cache
def _flange_to_gripper() -> geom.Transform3D:
    """``GRIPPER_SITE`` measured from the flange, on the FR3 model with the 2F-85 that the driver publishes."""
    return frame_transform(bundled_franka_model()[roboarm_keys.URDF], FLANGE_LINK, GRIPPER_SITE)


def _gripper_pose(flange: np.ndarray) -> geom.Transform3D:
    """The pose of ``GRIPPER_SITE`` on ``flange``, a flange pose as pf gives one: (tx, ty, tz, qw, qx, qy, qz)."""
    return geom.Transform3D.from_vector(np.asarray(flange), _QUAT) * _flange_to_gripper()


DESK_USER_ENV = 'FRANKA_DESK_USER'
DESK_PASSWORD_ENV = 'FRANKA_DESK_PASSWORD'


def _read_desk_credentials() -> tuple[str, str]:
    """Franka Desk login and password from the environment. Credentials stay out of the config so they never reach
    the command line, which is recorded verbatim in every run's metadata."""
    login, password = os.environ.get(DESK_USER_ENV), os.environ.get(DESK_PASSWORD_ENV)
    if not (login and password):
        missing = ' and '.join(
            name for name, value in ((DESK_USER_ENV, login), (DESK_PASSWORD_ENV, password)) if not value
        )
        raise RuntimeError(
            f'{missing} not set in the environment. The driver needs Desk credentials to open the brakes and '
            f'activate FCI. Export them, or pass manage_desk=False to open the brakes and activate FCI yourself '
            f'in Desk before starting.'
        )
    return login, password


@unique
class FrankaFault(IntEnum):
    """A fault that a Franka arm holds: an error flag of libfranka by its name, or a reflex with no flag."""

    # A fault that names no flag of this enum. The driver log keeps its text.
    INVALID = 0
    EMPTY_REFLEX = 1
    JOINT_REFLEX = 2
    CARTESIAN_REFLEX = 3
    JOINT_POSITION_LIMITS_VIOLATION = 4
    JOINT_VELOCITY_VIOLATION = 5
    SELF_COLLISION_AVOIDANCE_VIOLATION = 6
    POWER_LIMIT_VIOLATION = 7
    TAU_J_RANGE_VIOLATION = 8
    COMMUNICATION_CONSTRAINTS_VIOLATION = 9


class FrankaState(State, pimm.shared_memory.NumpySMAdapter):
    Q_OFFSET = 0
    DQ_OFFSET = Q_OFFSET + 7
    EE_POSE_OFFSET = DQ_OFFSET + 7
    EE_WRENCH_OFFSET = EE_POSE_OFFSET + 7
    STATUS_OFFSET = EE_WRENCH_OFFSET + 6
    GUARD = GuardSlots(STATUS_OFFSET + 1, 7)
    JOINT_BRAKE = JointBrakeSlots(GUARD.end, 7)
    # One slot per ``FrankaFault``: float32 holds each count below 2**24.
    FAULT_COUNTS_OFFSET = JOINT_BRAKE.end
    TOTAL = FAULT_COUNTS_OFFSET + len(FrankaFault)

    def __init__(self):
        super().__init__(shape=(FrankaState.TOTAL,), dtype=np.float32)

    def instantiation_params(self) -> tuple[Any, ...]:
        return ()

    @property
    def q(self) -> np.ndarray:
        return self.array[FrankaState.Q_OFFSET : FrankaState.Q_OFFSET + 7].copy()

    @property
    def dq(self) -> np.ndarray:
        return self.array[FrankaState.DQ_OFFSET : FrankaState.DQ_OFFSET + 7].copy()

    @property
    def ee_pose(self) -> geom.Transform3D:
        ee_pose = self.array[FrankaState.EE_POSE_OFFSET : FrankaState.EE_POSE_OFFSET + 7].copy()
        return geom.Transform3D(ee_pose[:3], geom.Rotation.from_quat(ee_pose[3:7]))

    @property
    def ee_wrench(self) -> np.ndarray | None:
        return self.array[FrankaState.EE_WRENCH_OFFSET : FrankaState.EE_WRENCH_OFFSET + 6].copy()

    @property
    def status(self) -> RobotStatus:
        return RobotStatus(int(self.array[FrankaState.STATUS_OFFSET]))

    @property
    def guard(self) -> GuardReport | None:
        return FrankaState.GUARD.read(self.array)

    @property
    def joint_brake(self) -> JointBrakeReport:
        return FrankaState.JOINT_BRAKE.read(self.array)

    @property
    def fault_counts(self) -> np.ndarray:
        """Per ``FrankaFault``, by its value, how many readings raised it since the connection to the arm."""
        return self.array[FrankaState.FAULT_COUNTS_OFFSET : FrankaState.TOTAL].astype(np.int64)

    def encode(
        self, state: pf.State, status: RobotStatus, joint_range: 'sk.JointSpeedLimits', fault_counts: np.ndarray
    ):
        """Write ``state`` with ``status`` and ``fault_counts``. The margin of each joint is to the nearer limit of
        ``joint_range``."""
        self.array[FrankaState.Q_OFFSET : FrankaState.Q_OFFSET + 7] = state.q
        self.array[FrankaState.DQ_OFFSET : FrankaState.DQ_OFFSET + 7] = state.dq
        gripper = _gripper_pose(state.flange_pose)
        self.array[FrankaState.EE_POSE_OFFSET : FrankaState.EE_POSE_OFFSET + 7] = gripper.as_vector(_QUAT)
        self.array[FrankaState.EE_WRENCH_OFFSET : FrankaState.EE_WRENCH_OFFSET + 6] = state.ee_wrench
        self.array[FrankaState.STATUS_OFFSET] = status.value
        self._encode_guard(state)
        margin = range_margin(np.asarray(state.q), np.asarray(joint_range.lower), np.asarray(joint_range.upper))
        brake = JointBrakeReport(state.reference_braked_ticks, state.reference_band_clamps, margin)
        FrankaState.JOINT_BRAKE.write(self.array, brake)
        self.array[FrankaState.FAULT_COUNTS_OFFSET : FrankaState.TOTAL] = fault_counts

    def _encode_guard(self, state: pf.State) -> None:
        """Write the report of the guard, or zeros with no box. A side that is not a ``BoxSide`` raises ValueError."""
        if not state.bounds_enabled:
            FrankaState.GUARD.write(self.array, None)
            return
        bindings = dict(state.bindings)
        self_bindings = bindings.pop(_SELF_COLLISION_BINDINGS, 0)
        target = state.committed_target
        report = GuardReport(
            bindings={**dict.fromkeys(BoxSide, 0), **{BoxSide(name): count for name, count in bindings.items()}},
            self_bindings=self_bindings,
            deepest={**dict.fromkeys(BoxSide, 0.0), **{BoxSide(name): depth for name, depth in state.deepest.items()}},
            committed_target=None if target is None else np.asarray(target),
        )
        FrankaState.GUARD.write(self.array, report)


def _revolute_joint_names(urdf_xml):
    root = ET.fromstring(urdf_xml)
    return [j.get('name') for j in root.findall('joint') if j.get('type') == 'revolute']


_MESH_DIR = Path(__file__).resolve().parent.parent.parent / 'assets/fr3_collision'
# Where the driver leaves the arm: taking control it travels here, and handing it back it returns here.
_PARK_JOINTS = np.array([0.0, -0.31, 0.0, -1.65, 0.0, 1.522, 0.0])

# The field Desk answers the safe inputs in.
SAFE_INPUT_STATE = 'safeInputState'
# The field Desk answers the recoverable safety errors in, each by name.
RECOVERABLE_ERRORS = 'recoverableErrors'
# The field Desk answers the safety controller's state in, and the state that only a control box reboot clears.
SAFETY_CONTROLLER_STATUS = 'safetyControllerStatus'
SAFETY_ERROR = 'SafetyError'
# The field Desk answers the reasons for that state in, each by name, with one flag or one flag for each joint.
SAFETY_CONTROLLER_STATUS_REASON = 'safetyControllerStatusReason'
# The safe input the emergency stop is wired to.
EMERGENCY_STOP_INPUT = 'x31'
# The error the arm's state carries, and a ready call answers, while the emergency stop is pressed.
EMERGENCY_STOP_PRESSED = 'Release the emergency stop button'
# How the error the arm's state carries starts, and a ready call answers, while the driver has no connection to the
# arm. The error adds the reason after this text. Only a recover call connects again.
NO_CONNECTION = 'The driver has no connection to the arm'
# The recoverable error that Desk reports for a lost safety bus. Desk refuses to open the brakes until a reboot.
FSOE_CONNECTION_ERROR = 'fsoeConnectionError'
# The field Desk answers the seconds until its next TD2 self-test is due in.
TIME_TO_TD2 = 'timeToTd2'
# How the error starts that the arm's state carries while the safety controller holds the arm for one of those faults.
# The error adds the faults after this text.
SAFETY_CONTROLLER_STOP = "The arm's safety controller stopped it for a fault of the control box"


class ControlBoxFault(StrEnum):
    """A recoverable error of the control box's own fault, by the name Desk reports it under. A person's stop and a
    policy's collision raise none of them."""

    # The TD2 self-test deadline passed, and the safety controller stopped the arm.
    TD2_TIMEOUT = 'td2Timeout'
    FSOE_CONNECTION_ERROR = FSOE_CONNECTION_ERROR
    # A fault of a joint.
    GENERIC_JOINT_ERROR = 'genericJointError'


class _SafeInputLevel(StrEnum):
    """The signal level Desk reports for one safe input."""

    ACTIVE = 'Active'
    INACTIVE = 'Inactive'
    ACKNOWLEDGE_REQUIRED = 'AcknowledgeRequired'
    INVALID = 'Invalid'


class _Reading(NamedTuple):
    """One reading of the safe inputs and the recoverable safety errors, published in one assignment so a reader
    never sees half of it."""

    sampled: bool
    triggered: frozenset[str]
    levels: Mapping[str, _SafeInputLevel | None] = {}
    recoverable_errors: frozenset[str] = frozenset()
    # The reasons Desk names while the safety controller is in SafetyError; None in every other state.
    safety_error: tuple[str, ...] | None = None


class _SafeInputs:
    """The control box's safe inputs and its recoverable safety errors, which libfranka does not report and Desk does.

    A thread reads them every ``_POLL_S``, over a Desk client this owns: the read needs no control
    token, and the session that drives the arm must stay on one thread.
    """

    # ACTIVE releases the emergency stop (x31) and presses an enabling device (x4, guidingEnableButton);
    # x32 and x33 carry no fixed meaning. A level or an input not listed here counts as triggered.
    _CLEAR_STATES: Mapping[str, frozenset[_SafeInputLevel]] = {
        EMERGENCY_STOP_INPUT: frozenset({_SafeInputLevel.ACTIVE}),
        'x4': frozenset({_SafeInputLevel.INACTIVE}),
        'guidingEnableButton': frozenset({_SafeInputLevel.INACTIVE}),
        'x32': frozenset({_SafeInputLevel.ACTIVE, _SafeInputLevel.INACTIVE}),
        'x33': frozenset({_SafeInputLevel.ACTIVE, _SafeInputLevel.INACTIVE}),
    }
    # How often the watch thread reads the safe inputs.
    _POLL_S = 0.5

    def __init__(self, ip: str, credentials: tuple[str, str] | None):
        self._ip = ip
        self._credentials = credentials
        self._desk: Desk | None = None
        self._reading = _Reading(False, frozenset())
        self._unreadable = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # `renew` swaps the client while the watch thread may read over the old one: unguarded, that thread's failure
        # handler wipes the fresh reading, or the two threads open two Desk logins.
        self._reading_lock = threading.Lock()

    @property
    def triggered(self) -> list[str]:
        """The safe inputs the last reading found triggered; empty where no reading is in hand."""
        reading = self._reading
        return sorted(reading.triggered) if reading.sampled else []

    @property
    def confirmed_clear(self) -> bool:
        """Whether a reading IS in hand and found every safe input clear.

        An unread box answers False, and so does one whose last sample failed: `triggered` flattens
        both to an empty list, and a caller that may not act on an unknown state cannot use it.
        """
        reading = self._reading
        return reading.sampled and not reading.triggered

    @property
    def why_not_clear(self) -> str:
        """Why no reading shows every safe input clear: the inputs it found triggered, or no reading in hand."""
        triggered = self.triggered
        return f'safe inputs {triggered} are triggered' if triggered else 'no reading shows every safe input clear'

    def level(self, name: str) -> _SafeInputLevel | None:
        """The level the last reading found for the safe input ``name``; None where no reading is in hand."""
        reading = self._reading
        return reading.levels.get(name) if reading.sampled else None

    @property
    def recoverable_errors(self) -> list[str]:
        """The recoverable safety errors the last reading found active; empty where no reading is in hand."""
        reading = self._reading
        return sorted(reading.recoverable_errors) if reading.sampled else []

    @property
    def safety_error(self) -> tuple[str, ...] | None:
        """The reasons of the SafetyError the last reading found; None where it found none, or no reading is in hand."""
        reading = self._reading
        return reading.safety_error if reading.sampled else None

    @staticmethod
    def _level(reading: object) -> _SafeInputLevel | None:
        """The level Desk sent, or None where Desk sent a value that names no level."""
        try:
            return _SafeInputLevel(reading)
        except ValueError:
            return None

    @staticmethod
    def _triggered(name: str, level: _SafeInputLevel | None) -> bool:
        """Whether the safe input ``name`` is at a level that holds the driver back.

        An input or a level this does not recognise counts as triggered: the driver cannot read it as clear.
        """
        return level not in _SafeInputs._CLEAR_STATES.get(name, frozenset())

    def sample(self) -> None:
        """Take one reading, and log a safe input that changed."""
        with self._reading_lock:
            self._sample()

    def renew(self) -> None:
        """Take a reading over a new Desk client, as after a control box reboot ended the login of the old one."""
        with self._reading_lock:
            self._desk = None
            self._reading = self._reading._replace(sampled=False)
            self._sample()

    def _sample(self) -> None:
        credentials = self._credentials
        if credentials is None:
            return
        try:
            desk = self._desk
            if desk is None:
                desk = Desk(self._ip, *credentials)
                desk._authenticate()  # Desk publishes the read; the login behind it stays underscored
                self._desk = desk
            self._note(desk.safety_status())
        # rules-allow: swallowed-error — a control box that stops answering must not end the run; the
        # reading goes stale instead, and a stale reading names no input.
        except Exception as exc:
            if not self._unreadable:
                logger.error(f'Cannot read the safe inputs: {exc}')
            self._desk, self._unreadable = None, True
            self._reading = self._reading._replace(sampled=False)

    def _note(self, status: Mapping[str, Any]) -> None:
        """Record a reading of Desk's safety status, and log a safe input whose state changed."""
        state: Mapping[str, object] = status[SAFE_INPUT_STATE]
        sampled, was_triggered, *_ = self._reading
        if not sampled:
            logger.info(f'The control box reports its safe inputs as {dict(state)}')
        self._unreadable = False
        levels = {name: self._level(reading) for name, reading in state.items()}
        triggered = frozenset(name for name, level in levels.items() if self._triggered(name, level))
        if triggered != was_triggered:
            if triggered:
                logger.warning(f'The control box prohibits motion: safe inputs {sorted(triggered)} are triggered')
            else:
                logger.info('The control box permits motion: every safe input is clear')
        recoverable = frozenset(name for name, active in status[RECOVERABLE_ERRORS].items() if active)
        safety_error = None
        if status[SAFETY_CONTROLLER_STATUS] == SAFETY_ERROR:
            reasons: Mapping[str, bool | list[bool]] = status[SAFETY_CONTROLLER_STATUS_REASON]
            safety_error = tuple(name for name, flags in reasons.items() if np.any(flags))
        self._reading = _Reading(True, triggered, levels, recoverable, safety_error)

    def __enter__(self) -> '_SafeInputs':
        """Take the first reading, then keep it fresh on a thread until the block ends."""
        if self._credentials is not None:
            self.sample()
            self._thread = threading.Thread(target=self._sample_until_stopped, name='franka-safe-inputs', daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._POLL_S * 4)
            self._thread = None

    def _sample_until_stopped(self) -> None:
        while not self._stop.wait(self._POLL_S):
            self.sample()


# The fault of an arm that a reflex holds in Reflex with no error flag.
EMPTY_REFLEX = 'The arm is in Reflex mode with an empty reflex list'


def _arm_fault(st: pf.State) -> str | None:
    """The fault that the arm holds in ``st``, or None where it holds none.

    A reflex can stop the arm with an empty reflex list. libfranka then holds the arm in Reflex mode with ``error`` 0,
    and the arm refuses every move until a recovery, as after a reflex that sets the error flag.
    """
    if st.error != 0:
        return st.error_message
    if st.robot_mode == pf.RobotMode.Reflex:
        return EMPTY_REFLEX
    return None


class _JointTarget(NamedTuple):
    """The joints that a command asks for, and what holds them short of its pose: the sides of the box, and
    ``_SELF_COLLISION_BINDINGS``."""

    q: np.ndarray
    held_by: Set[str]


class _Arm(DriverRun[command.CommandType]):
    """The arm the driver drives: the robot handle while the driver has a connection, and the state and moves that
    go with it."""

    # A move needs a deadline at all because the robot reports a goal it abandons, but a goal it never
    # converges on stays in flight for as long as the arm is pushed off course.
    # On top of the travel itself: the robot's controller ramps in and out of its speed cap, and settles late
    _MOVE_GRACE_S = 5.0
    # At least the length of the chain from joint 2, which sits on the joint 1 axis, to the 2F-85 grip point (1.141 m
    # in the bundled model), so no joint axis is farther from the grip point.
    _GRIP_POINT_REACH_M = 1.15
    # How long the arm must accept moves again before the count of the moves it refused is logged.
    _REFUSAL_QUIET_S = 2.0
    # How long an error the recovery does not clear holds a waiting sync move before it is refused.
    _RECOVERY_GRACE_S = 2.0
    # How long a recovery may run before the driver counts the connection as lost. libfranka waits for the answer of
    # the control box with no deadline, and pf first stops a stuck control loop, which takes up to 10 s. The wait ends
    # at the deadline only where pf releases the GIL in `recover_from_errors`.
    _RECOVERY_DEADLINE_S = 15.0
    # The control thread of the arm gives a new state each 1 ms, so a faster loop reads each state twice.
    _LOOP_HZ = 1000
    # The gripper sends at 200 Hz, and a read from another process takes a round trip to the pipe manager.
    _GRIPPER_READ_PERIOD_S = 0.01
    _TARGET_MARGIN_INSIDE_SOFT_LIMITS_RAD = 0.05
    # The goal statuses that end a move, and the answer each gives
    _SETTLED = {pf.GoalStatus.REACHED: MoveStatus.ARRIVED, pf.GoalStatus.BOUNDED: MoveStatus.BOUNDED}
    # The FR3 model the joint names and the soft limits come from, with or without a connection to the arm.
    _FR3_URDF = (Path(__file__).resolve().parent / 'fr3.urdf').read_text()

    def __init__(
        self,
        sync_move: pimm.calls.ControlSystemHandler[command.CommandType, MoveStatus],
        async_move: pimm.SignalReceiver[command.CommandType],
        gripper_move: pimm.SignalReceiver[GripperMove],
        out: pimm.SignalEmitter[FrankaState],
        dynamics_factor: float,
        should_stop: pimm.SignalReceiver,
        clock: pimm.Clock,
        safe_inputs: _SafeInputs,
        max_reference_speed: float,
        max_gripper_point_speed: float | None,
        joint_speed_limits: 'sk.JointSpeedLimits',
        holds: pimm.SignalEmitter[MoveHold],
        kinematics_guard: 'Callable[[], sk.Guard] | None',
        at_rest_joint_speed: float,
    ):
        super().__init__(sync_move, async_move, should_stop, clock, hz=self._LOOP_HZ)
        self._gripper_move = gripper_move
        self._gripper_read_due_at = 0.0
        self.holds = holds
        self._at_rest_joint_speed = at_rest_joint_speed
        # Builds the guard of the arm model, which gives the distance of each self pair; None with no guard. Called at
        # the first self-collision hold only, so that a run with no such hold builds no arm model.
        self._kinematics_guard = kinematics_guard
        self._robot: pf.Robot | None = None
        # Why the driver has no connection to the arm; None while ``robot`` drives the arm.
        self.disconnect_cause: Exception | None = RuntimeError('the driver has not connected yet')
        # Whether FCI is on. A libfranka failure leaves it on, and a Desk step that fails after FCI off leaves it off.
        self.fci_active = False
        # Whether the arm holds the target that pf committed last, so that a delta starts from it.
        self._holds_committed_target = False
        # The committed target of the last published reading, and whether the last goal read had settled.
        self._read_committed_target: np.ndarray | None = None
        self._goal_settled = False
        self.out = out
        self.state = FrankaState()
        self._dynamics_factor = dynamics_factor
        self.safe_inputs = safe_inputs
        self._max_reference_speed = max_reference_speed
        self._max_gripper_point_speed = max_gripper_point_speed
        # The FR3 joint speed curve: the joint range, and the speed limits, rad/s, that the dynamics factor scales
        self._joint_speed_limits = joint_speed_limits
        self._max_joint_speed = np.asarray(joint_speed_limits.max_speed, dtype=np.float64)
        self._refusals = 0
        self._refused = False
        self._quiet_at = 0.0
        # The error last emitted in place of the state, so that each one goes out once.
        self._emitted_error: str | None = None
        # A sync move that arrived while the arm errors, with its receipt, held until the error clears or the grace
        # runs out.
        self._held: tuple[pimm.calls.Call[command.CommandType, MoveStatus], CommandReceipt | None] | None = None
        # Whether the last reading of the driver loop had an error.
        self.last_reading_errored = False
        self._error_started = 0.0
        self._q_at_error = np.zeros(len(_PARK_JOINTS))
        self._moved_in_error = 0.0
        model = ET.fromstring(self._FR3_URDF)
        self._joint_names = _revolute_joint_names(self._FR3_URDF)
        soft_limits = model.findall("joint[@type='revolute']/safety_controller")
        margin = self._TARGET_MARGIN_INSIDE_SOFT_LIMITS_RAD
        self._lowest_target = np.array([float(c.attrib['soft_lower_limit']) for c in soft_limits]) + margin
        self._highest_target = np.array([float(c.attrib['soft_upper_limit']) for c in soft_limits]) - margin
        self._clamps = 0
        # Per ``FrankaFault``, the readings that raised it since the connection, and the faults of the last reading.
        self._fault_counts = np.zeros(len(FrankaFault), dtype=np.int64)
        self._held_faults: frozenset[FrankaFault] = frozenset()

    def __enter__(self) -> '_Arm':
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Answer a move still held, then halt the control thread."""
        if self._held is not None:
            self._held[0].set_exception(MoveAbandoned())
            self._held = None
        # Before the Desk session deactivates FCI, or the thread dies mid-control with
        # "TCP connection got interrupted".
        self.halt()

    @property
    def robot(self) -> pf.Robot:
        """The configured handle that drives the arm."""
        assert self._robot is not None, f'{NO_CONNECTION}: {self.disconnect_cause}'
        return self._robot

    @property
    def connected(self) -> bool:
        return self._robot is not None

    def connect(self, robot: pf.Robot) -> None:
        """Drive the arm over ``robot``, a handle already configured."""
        self._robot, self.disconnect_cause = robot, None
        self._holds_committed_target = False
        self._fault_counts[:] = 0
        self._held_faults = frozenset()

    def disconnect(self, cause: Exception) -> None:
        """Drive the arm no more, for ``cause``, and stream the error that says so."""
        self._robot, self.disconnect_cause = None, cause
        self.emit_state()

    def halt(self) -> None:
        """Stop the control loop, where there is a connection that runs one."""
        self._holds_committed_target = False  # a stop moves the reference of the arm to the measured joints
        if self._robot is not None:
            self._robot.stop()

    # The libfranka name of each error flag in ``FrankaFault``, in lower case:
    # libfranka writes ``tau_J_range_violation``.
    _FAULT_BY_FLAG = {
        fault.name.lower(): fault
        for fault in FrankaFault
        if fault not in (FrankaFault.INVALID, FrankaFault.EMPTY_REFLEX)
    }

    @staticmethod
    def _faults(st: pf.State) -> frozenset[FrankaFault]:
        """The faults that the arm holds in ``st``. libfranka lists its error flags in brackets, as
        ``["cartesian_reflex", "joint_reflex"]``; a fault with no flag of ``FrankaFault`` is ``INVALID``."""
        if (fault := _arm_fault(st)) is None:
            return frozenset()
        if fault == EMPTY_REFLEX:
            return frozenset({FrankaFault.EMPTY_REFLEX})
        flags = re.findall(r'[A-Za-z][A-Za-z0-9_]*', ' '.join(re.findall(r'\[[^\]]*\]', fault)))
        faults = frozenset(_Arm._FAULT_BY_FLAG.get(flag.lower(), FrankaFault.INVALID) for flag in flags)
        return faults or frozenset({FrankaFault.INVALID})

    def publish(self, st: pf.State, status: RobotStatus | None = None) -> None:
        """Publish a reading with an explicit status, or derive AVAILABLE/ERROR from robot and move faults."""
        self._report_gripper_move()
        if status is None:
            faulted = self.moves.errored or _arm_fault(st) is not None
            status = RobotStatus.ERROR if faulted else RobotStatus.AVAILABLE
        faults = self._faults(st)
        for fault in faults - self._held_faults:
            self._fault_counts[fault] += 1
        self._held_faults = faults
        self.state.encode(st, status, self._joint_speed_limits, self._fault_counts)
        self._read_committed_target = None if st.committed_target is None else np.asarray(st.committed_target)
        self.emit_state()

    def _report_gripper_move(self) -> None:
        """Give each new gripper reading to pf, whose guard holds the fingers at every opening once they stop. A
        reading that waited while this loop stood still is no news of the fingers."""
        if self.clock.now() < self._gripper_read_due_at:
            return
        self._gripper_read_due_at = self.clock.now() + self._GRIPPER_READ_PERIOD_S
        message = self._gripper_move.read()
        if message is None or not message.updated:
            return
        import shared_kinematics as sk  # noqa: PLC0415

        if self.clock.now() - message.time[EMITTED_WORLD] / 1e9 < sk.GripperReport.FRESH_S:
            self.robot.set_gripper_opening(*message.data)

    @property
    def rejects_moves(self) -> bool:
        """Whether the arm refused the goal the last reading found, with no goal sent since."""
        return self._refused

    @property
    def stop_pressed(self) -> bool:
        """Whether the last reading found the emergency stop pressed."""
        return self.safe_inputs.level(EMERGENCY_STOP_INPUT) is _SafeInputLevel.INACTIVE

    @property
    def no_connection(self) -> str:
        """The error that says the driver has no connection to the arm, and why."""
        return f'{NO_CONNECTION}: {self.disconnect_cause}'

    @property
    def control_box_fault(self) -> str | None:
        """The error that names the faults of the control box the last reading found; None where it found none."""
        held = self.safe_inputs.recoverable_errors
        faults = sorted(fault.value for fault in ControlBoxFault if fault in held)
        return f'{SAFETY_CONTROLLER_STOP}: {", ".join(faults)}' if faults else None

    def emit_state(self) -> None:
        """Emit ``self.state``, or an error once in its place: the emergency stop's while the stop is pressed, the
        missing connection's while the driver has none, and an ARM fault while the safety controller holds the arm for
        a fault of the control box.

        Once, because a reader keeps the last value and the link queues every error it carries.
        """
        fault = self._fault_in_place_of_state()
        if fault is None:
            self._emitted_error = None
            self.out.emit(self.state)
        elif str(fault) != self._emitted_error:
            # The Message types do not name the SignalError that any message can carry.
            self.out.emit(cast(FrankaState, fault))
            self._emitted_error = str(fault)

    def _fault_in_place_of_state(self) -> DeviceFault | None:
        """The typed fault ``emit_state`` puts in place of the state, or None where the state goes out."""
        if self.stop_pressed:
            return DeviceFault(EMERGENCY_STOP_PRESSED, FaultKind.E_STOP)
        if not self.connected:
            return self.no_connection_fault()
        if (stopped := self.control_box_fault) is not None:
            return DeviceFault(stopped, FaultKind.ARM)
        return None

    def no_connection_fault(self) -> DeviceFault:
        """The ARM fault that says the driver has no connection to the arm, with the reason as its cause."""
        cause = self.disconnect_cause or RuntimeError('the driver has no connection')
        return device_fault(cause, FaultKind.ARM, self.no_connection)

    def _refuse_late_moves(self) -> None:
        """Refuse each move that waited through a stall of the loop, the move held through an error too."""
        stalled = DeviceFault(
            f'the driver loop did not run for over {self.moves.STALL_S:g} s, so the arm makes no move asked before',
            FaultKind.ARM,
        )
        refusal = self.moves.refuse_after_stall(self.clock.now(), stalled)
        if refusal is StallRefusal.REFUSED and self._held is not None:
            self._held[0].set_exception(stalled)
            self._held = None
            logger.warning(f'Refused the move held through an error: {stalled}')

    def hold_through_error(self, st: pf.State, fault: str, entered: bool, outcome: 'RecoveryOutcome') -> None:
        """Take one tick of the arm error ``fault`` for the sync move that waits on it.

        It drops a jog the arm cannot move on and holds one waiting sync move. ``next_request`` serves the
        held move once the error clears. ``MoveRefused`` answers it once the error outlasts the grace.
        """
        now = self.clock.now()
        if entered:
            self._error_started, self._q_at_error, self._moved_in_error = now, st.q, 0.0
        self._moved_in_error = max(self._moved_in_error, float(np.max(np.abs(st.q - self._q_at_error))))
        self.moves.drain_async()
        self._refuse_late_moves()
        if self._held is None:
            asked = self.moves.next_request()
            self._held = (asked, self.moves.take()) if isinstance(asked, pimm.calls.Call) else None
        if outcome is RecoveryOutcome.CLEARED:
            logger.info(f'The arm error cleared after {now - self._error_started:.1f}s')
        elif self._held is not None and now - self._error_started >= self._RECOVERY_GRACE_S:
            logger.warning(
                f'The arm error persists after {self._RECOVERY_GRACE_S}s; refusing the waiting move: '
                f'{fault}, moved {self._moved_in_error:.3f} rad'
            )
            self._held[0].set_exception(device_fault(MoveRefused(fault, self._moved_in_error), FaultKind.ARM))
            self._held = None

    def next_request(
        self,
    ) -> tuple[pimm.calls.Call[command.CommandType, MoveStatus] | command.CommandType | None, CommandReceipt | None]:
        """The sync move held through an error, before anything ``moves`` is asked for, with its receipt."""
        self._refuse_late_moves()
        if self._held is not None:
            held, self._held = self._held, None
            return held
        return self.moves.next_request(), self.moves.take()

    def read(self) -> tuple[pf.State, pf.Goal] | None:
        """The state and the goal of the arm. None where the read fails, which ends the connection."""
        try:
            return self.robot.state(), self.robot.goal()
        except RuntimeError as exc:  # pybind11 raises every libfranka failure as a RuntimeError
            self.lose_control(exc)
            return None

    def lose_control(self, cause: Exception) -> None:
        """Stop the control loop, and drive the arm no more, for ``cause``, until a recover call connects again."""
        logger.error(f'The driver lost control of the arm: {cause}')
        try:
            self.halt()
        # rules-allow: swallowed-error — the connection is lost already, and the state holds that fault
        except RuntimeError as stop_failed:
            logger.error(f'Cannot stop the control loop of the lost connection: {stop_failed}')
        self.disconnect(cause)

    @contextlib.contextmanager
    def lose_control_on_failure(self) -> Iterator[None]:
        """End the driver's control of the arm when a libfranka read or send in the block fails, and raise the
        failure again.

        Not once the world stops: the teardown stops the arm itself.
        """
        try:
            yield
        except RuntimeError as exc:  # pybind11 raises every libfranka failure as a RuntimeError
            if self.connected and not self.should_stop.value:
                self.lose_control(exc)
            raise

    def refuse_moves(self) -> None:
        """Answer every waiting sync move with the failure that ended the connection, and drop a streamed one."""
        while isinstance(asked := self.next_request()[0], pimm.calls.Call):
            asked.set_exception(self.no_connection_fault())

    def _to_pf_mode(self, mode: command.ControlModeType | None) -> pf.InternalImpedance | pf.SoftwareImpedance:
        """The pf mode carrying ``mode``'s gains; ``None`` — no pin — and a bare ``PositionControl`` take pf's own."""
        match mode:
            case None:
                return pf.InternalImpedance()
            case command.PositionControl(stiffness=stiffness):
                return pf.InternalImpedance() if stiffness is None else pf.InternalImpedance(k_theta=list(stiffness))
            case command.Impedance(kq=kq, kqd=kqd, kx=kx, kxd=kxd, frame=frame):
                if frame.rotation != geom.Rotation.identity:
                    raise ValueError(f'this arm takes a stiffness point, not a turned stiffness frame: {frame}')
                point = (_flange_to_gripper() * frame).translation
                return pf.SoftwareImpedance(
                    kq=list(kq),
                    kqd=list(kqd),
                    kx=list(kx),
                    kxd=list(kxd),
                    stiffness_point=point.tolist(),
                    max_reference_speed=[self._max_reference_speed] * len(self._joint_names),
                    max_tool_point_speed=self._max_gripper_point_speed,
                    tool_point=_flange_to_gripper().translation.tolist(),
                )

    def command_target(
        self,
        target: np.ndarray,
        mode: command.ControlModeType | None,
        *,
        held_by: Set[str] = frozenset(),
        receipt: CommandReceipt | None = None,
    ) -> None:
        """Put the arm under ``mode`` and publish ``target`` to it, in that order with nothing in between.

        ``held_by`` is that of the ``_JointTarget`` that gave ``target``: the guard counts the command there.
        ``receipt`` is of the command that asked for ``target``; it is applied once the arm takes the target.
        """
        with self.lose_control_on_failure():
            self.robot.set_control_mode(self._to_pf_mode(mode))  # the robot no-ops a mode already running
            self.robot.set_target_joints(target, held_by=set(held_by))
        self._holds_committed_target = True
        if receipt is not None:
            receipt.applied()
        self._refused = False  # the goal just dispatched is not the one the last reading found refused

    def await_goal(
        self, should_stop: Callable[[], bool], pace: Callable[[], pimm.Command]
    ) -> Generator[pimm.Command, None, MoveStatus]:
        """Poll the goal until the arm settles, one poll per resume: ARRIVED, BOUNDED, or GAVE_UP on ``should_stop``.

        ``pace`` is what to wait between polls, and so how often the goal is asked about.
        """
        while not should_stop():
            with self.lose_control_on_failure():
                goal = self.robot.goal()
            if (settled := self._SETTLED.get(goal.status)) is not None:
                return settled
            if goal.status != pf.GoalStatus.IN_FLIGHT:
                self.note_refusals(goal)
                raise RuntimeError(f'the arm stopped short of its target: {goal.reason or goal.status}')
            yield pace()
        return MoveStatus.GAVE_UP

    def _travel_s(self, q: np.ndarray, target: np.ndarray, mode: command.ControlModeType | None) -> float:
        """How long the arm may take to reach ``target``, from the speed its dynamics factor allows, and under an
        ``Impedance`` mode from the travel of the reference too, where it is slower."""
        step = np.abs(target - q)
        travel = float(np.max(step / (self._max_joint_speed * self._dynamics_factor)))
        if isinstance(mode, command.Impedance):
            # The speed cap and the joint range brake of the reference, and not the gripper point cap
            reference = self.robot.reference_travel_s(q, target, self._to_pf_mode(mode))
            if self._max_gripper_point_speed is not None:
                # The grip point travels at most its reach times the joint path, so the point cap holds it that long.
                reference += self._GRIP_POINT_REACH_M * float(np.sum(step)) / self._max_gripper_point_speed
            travel = max(travel, reference)
        return self._MOVE_GRACE_S + travel

    def note_goal(self, goal: pf.Goal) -> None:
        """Note the goal of the arm as the control loop reads it: whether it settled, and whether the arm refused it."""
        self._goal_settled = goal.status in self._SETTLED
        self.note_refusals(goal)

    def note_refusals(self, goal: pf.Goal) -> None:
        """Log the moves the arm refuses: the first one as it happens, the rest as a count once they stop.

        libfranka prints the same rejection from the control thread, unstamped and outside Python.
        """
        refused = goal.status == pf.GoalStatus.ABORTED
        if refused and not self._refused:
            self._refusals += 1
            self._quiet_at = self.clock.now() + self._REFUSAL_QUIET_S
            if self._refusals == 1:
                triggered = self.safe_inputs.triggered
                cause = f'; safe inputs {triggered} are triggered' if triggered else ''
                logger.warning(f'The arm refused a move: {goal.reason or goal.status}{cause}')
        self._refused = refused
        # A goal the arm settled breaks the streak outright; any other unrefused one has to hold for the quiet time.
        settled = goal.status in self._SETTLED
        if self._refusals and (settled or (not refused and self.clock.now() >= self._quiet_at)):
            if self._refusals > 1:  # the line above already reported a single one, with its reason
                logger.warning(f'The arm refused {self._refusals} moves in a row; it accepts them again')
            self._refusals = 0

    def recover(self) -> RecoveryOutcome:
        """Run the vendor's error recovery. NOT_CLEARED with no connection: only the Desk step reaches the arm then.

        A recovery that does not return within ``_RECOVERY_DEADLINE_S`` ends the connection and raises. The call goes on
        in a thread of its own, on the handle that the driver drops, and the driver loop goes on.
        """
        if not self.connected:
            return RecoveryOutcome.NOT_CLEARED
        self._holds_committed_target = False  # the recovery leaves the arm where it stopped
        robot = self.robot
        cleared: Future[bool] = Future()

        def recover() -> None:
            try:
                cleared.set_result(robot.recover_from_errors())
            except BaseException as failure:
                cleared.set_exception(failure)

        threading.Thread(target=recover, name='franka-recovery', daemon=True).start()
        if not wait([cleared], timeout=self._RECOVERY_DEADLINE_S).done:
            lost = RuntimeError(f'the control box did not answer the recovery in {self._RECOVERY_DEADLINE_S:g} s')
            logger.error(f'{lost}; the driver drops its connection to the arm')
            self.disconnect(lost)  # no call may reach the handle that the recovery still holds
            raise lost
        return RecoveryOutcome.CLEARED if cleared.result() else RecoveryOutcome.NOT_CLEARED

    def forget_missed_target(self) -> None:
        """Read AVAILABLE again after a move that missed: a cleared fault leaves the arm holding where it is."""
        self.moves.errored = False

    def clear_held_fault(self) -> None:
        """Clear a fault the arm holds, so the move about to go out is not rejected before it starts.

        A reflex latches libfranka into ``Reflex`` mode, where the arm rejects every move, and the latch
        outlives the error flags ``state().error`` reads. This clear reads the latch from a refused goal.
        Recovery clears the latch and commands no motion; it runs only on a reading that found every safe
        input clear, because a person may hold the arm and only they release it. An unread control box is
        left alone too: a stale or missing reading names no input, which is not the same as a clear one.
        """
        if not self._refused or not self.safe_inputs.confirmed_clear:
            return
        logger.info('The arm is rejecting moves; clearing the fault it holds before it takes another')
        if self.recover() is RecoveryOutcome.NOT_CLEARED:
            raise RuntimeError(
                'the arm holds a fault that rejects every move, and the recovery did not clear it: '
                'clear the error in Desk, then start the run again'
            )

    def move_to(
        self,
        target: np.ndarray,
        mode: command.ControlModeType | None,
        *,
        held_by: Set[str] = frozenset(),
        at_teardown: bool = False,
        receipt: CommandReceipt | None = None,
    ) -> Generator[pimm.Command, None, MoveStatus]:
        """Travel to ``target`` under ``mode``, yielding until it arrives. ``receipt`` is of the call that asked for it,
        and ``held_by`` is that of ``command_target``.

        ``at_teardown`` is for the move the driver makes on its way out. The stop is already set by then, so
        heeding it would abandon the move before it began, and recovering from a fault cancels the goal.
        """
        # The first emit must not ship an unfilled state.
        with self.lose_control_on_failure():
            first = self.robot.state()
        self.publish(first, RobotStatus.BUSY)
        start = np.array(first.q, dtype=np.float64)

        def expired() -> bool:
            return self.clock.now() >= deadline

        def abandoned() -> bool:
            return self.should_stop.value and not at_teardown

        def should_stop() -> bool:
            return abandoned() or expired()

        def pace() -> pimm.Command:
            with self.lose_control_on_failure():
                st = self.robot.state()
            self.publish(st, RobotStatus.BUSY)
            if _arm_fault(st) is not None and not at_teardown:
                self.recover()
            return self.limiter.wait()

        try:
            self.clear_held_fault()
            self.command_target(target, mode, held_by=held_by, receipt=receipt)
            # The first torque loop of a connection reads the joint speed curve of the robot, which the travel takes
            deadline = self.clock.now() + self._travel_s(start, target, mode)
            settled = yield from self.await_goal(should_stop, pace)
            # The loop exits before it polls again, so a goal that landed as the deadline passed is unseen.
            if settled is MoveStatus.GAVE_UP and expired():
                settled = self._hold_a_missed_goal(target)
        except Exception:
            self.moves.errored = True
            self._holds_committed_target = False
            raise

        if abandoned():
            return MoveStatus.GAVE_UP
        self.moves.errored = False
        # The poll that reports arrival ends the loop, so the sample before it was taken mid-travel
        with self.lose_control_on_failure():
            arrived = self.robot.state()
        self.publish(arrived)
        if settled is MoveStatus.BOUNDED:
            hold = self._hold(target, first, arrived)
            logger.info(
                f'The arm stopped short of its target, held by {hold.held_by}: '
                f'target {self._joints(hold.target)} rad, reached {self._joints(hold.reached)} rad'
            )
            self.holds.emit(hold)
        return settled

    @staticmethod
    def _joints(q: np.ndarray) -> str:
        return '[' + ', '.join(f'{v:.3f}' for v in q) + ']'

    def _hold(self, target: np.ndarray, before: 'pf.State', after: 'pf.State') -> MoveHold:
        """What held the move to ``target``: each key that the guard counted from ``before`` to ``after``."""
        held = {key for key, count in after.bindings.items() if count > before.bindings.get(key, 0)}
        sides = tuple(side for side in BoxSide if side.value in held)
        reached = np.asarray(after.q, dtype=np.float64)
        self_pair = self._nearest_self_pair(reached) if _SELF_COLLISION_BINDINGS in held else None
        return MoveHold(np.asarray(target, dtype=np.float64), reached, sides, self_pair)

    def _nearest_self_pair(self, q: np.ndarray) -> SelfPairDistance:
        """The self pair nearest to its least distance at ``q``."""
        if self._kinematics_guard is None:
            raise RuntimeError('the arm counted a self-collision hold with no guard')
        kinematics = self._kinematics_guard()
        floors = {
            pair.name: kinematics.self_pair_limit(i) for i, pair in enumerate(kinematics.model.self_collision.pairs)
        }
        nearest = min(kinematics.distances(q).pairs, key=lambda row: row.clearance - floors[row.pair])
        # shared_kinematics names a self pair ``<part>-<part>``, and no part name holds a ``-``
        first, second = nearest.pair.split('-', 1)
        return SelfPairDistance((first, second), float(nearest.clearance))

    def _hold_a_missed_goal(self, target: np.ndarray) -> MoveStatus:
        """How the goal ``target`` settled; hold the arm where it stands and raise ``TimeoutError`` if it did not."""
        with self.lose_control_on_failure():
            missed = self.robot.goal()
        if (settled := self._SETTLED.get(missed.status)) is not None:
            return settled
        self.note_refusals(missed)  # the hold target below replaces it, and any refusal it carries
        # The robot still tracks the goal it missed, and would resume the move once the arm comes free.
        with self.lose_control_on_failure():
            q = self.robot.state().q
            self.robot.set_target_joints(q)
        raise TimeoutError(f'the arm stopped short of {target}')

    def _clamp(self, target: np.ndarray) -> np.ndarray:
        """``target`` a margin inside the soft limits; logs the first of a run of clamped commands, and its length."""
        clamped = np.clip(target, self._lowest_target, self._highest_target)
        past = np.flatnonzero(clamped != target)
        if past.size:
            if not self._clamps:
                asked = ', '.join(f'{self._joint_names[i]} {target[i]:.4f} to {clamped[i]:.4f}' for i in past)
                margin = self._TARGET_MARGIN_INSIDE_SOFT_LIMITS_RAD
                logger.warning(
                    f'A command asks for joints less than {margin} rad inside their soft limits; clamping {asked}'
                )
            self._clamps += 1
        elif self._clamps:
            if self._clamps > 1:  # the first line already reported a single one
                logger.warning(f'Clamped {self._clamps} commands in a row; the next command needed no clamp')
            self._clamps = 0
        return clamped

    def _committed_target(self) -> np.ndarray | None:
        """The target that pf committed last, once the arm stands still at it; None while it moves or holds none."""
        if not (self._holds_committed_target and self._goal_settled) or self._read_committed_target is None:
            return None
        if np.max(np.abs(self.state.dq)) >= self._at_rest_joint_speed:
            return None
        return self._read_committed_target.astype(np.float64)

    def _delta_start_joints(self) -> np.ndarray:
        """The joints a ``JointDelta`` starts from: the committed target, or the measured joints where none holds."""
        committed = self._committed_target()
        return self.state.q if committed is None else committed

    def _delta_start_pose(self) -> geom.Transform3D:
        """The pose a ``CartesianDelta`` starts from: the committed target's, or the measured pose where none holds."""
        committed = self._committed_target()
        if committed is None:
            return self.state.ee_pose
        with self.lose_control_on_failure():  # pf reads the robot for it while no control loop runs
            return _gripper_pose(self.robot.forward_kinematics(committed))

    def to_joints(self, cmd: command.CommandType) -> _JointTarget:
        """The joints ``cmd`` asks for, a margin inside the soft limits, not applied yet.

        Solved here so that a malformed command raises before anything changes; ``command_target``
        applies the result.
        """
        self._to_pf_mode(cmd.mode)  # refuses a mode the arm cannot run
        # The robot raises on a bad target too late to name the command; the joints of the model set the width.
        joints = len(self._joint_names)
        held_by: Set[str] = frozenset()

        def ik(pose: geom.Transform3D) -> np.ndarray:
            """The joints that put ``GRIPPER_SITE`` at ``pose``, within the arm's limits."""
            nonlocal held_by
            answer = self.robot.solve_pose((pose * _flange_to_gripper().inv).as_vector(_QUAT))
            held_by = answer.held_by
            return answer.q

        target = command.joint_target(cmd, joints, self._delta_start_joints, self._delta_start_pose, ik)
        return _JointTarget(self._clamp(target), held_by)

    def sync_move(
        self, call: pimm.calls.Call[command.CommandType, MoveStatus], receipt: CommandReceipt | None = None
    ) -> Iterator[pimm.Command]:
        """Put the arm where ``call`` asks and answer it once the state saying so is out. ``receipt`` is of ``call``.

        Answer with the release instruction, and send no target, while the emergency stop is pressed. Answer a move
        that fails with an ARM ``DeviceFault``, and a malformed command with its own error.
        """
        if self.stop_pressed:
            call.set_exception(DeviceFault(EMERGENCY_STOP_PRESSED, FaultKind.E_STOP))
            return
        cmd = call.request
        try:
            target = self.to_joints(cmd)
        except Exception as exc:  # a malformed command, which the arm never sees, or a read that lost the arm
            call.set_exception(exc if self.connected else device_fault(exc, FaultKind.ARM))
            return
        try:
            move = self.move_to(target.q, cmd.mode, held_by=target.held_by, receipt=receipt)
            if (settled := (yield from move)) is MoveStatus.GAVE_UP:
                call.set_exception(MoveAbandoned())
            else:
                call.set_result(settled)
        except Exception as exc:
            try:
                if self.connected:
                    self.publish(self.robot.state())
            except RuntimeError as lost:  # pybind11 raises every libfranka failure as a RuntimeError
                self.lose_control(lost)
            finally:  # an arm the driver cannot read still leaves nobody waiting
                call.set_exception(device_fault(exc, FaultKind.ARM))

    def park(self, *, at_teardown: bool = False) -> Iterator[pimm.Command]:
        """Move the arm to ``_PARK_JOINTS``, logging a failure rather than raising it."""
        try:
            logger.info('Moving the arm to the park pose')
            self.recover()
            # The park pose is a long way off, and only the native law shapes the reference on the way there.
            yield from self.move_to(_PARK_JOINTS, None, at_teardown=at_teardown)
        # rules-allow: swallowed-error — a failed park reads ERROR on the arm and ends neither run nor shutdown
        except Exception as exc:
            logger.error(f'The arm did not reach the park pose ({type(exc).__name__}: {exc}); it stays where it stands')


class _DeskSession:
    """The Desk session that holds robot control for the run, opened at first use.

    A control box reboot ends the session, and the next use opens a new one. On exit the open session turns FCI off,
    locks the brakes and releases control.
    """

    def __init__(self, ip: str, credentials: tuple[str, str] | None):
        self._ip = ip
        self._credentials = credentials
        self._stack = contextlib.ExitStack()
        self.desk: Desk | None = None

    @property
    def managed(self) -> bool:
        """Whether the driver runs the Desk session, rather than the operator."""
        return self._credentials is not None

    @property
    def login(self) -> str | None:
        return self._credentials[0] if self._credentials is not None else None

    def take_control(self) -> Desk:
        """The open session, with robot control. Raises ``ControlHeldElsewhere`` while another session holds it."""
        assert self._credentials is not None, 'the driver runs no Desk session'
        if self.desk is None:
            self.desk = self._stack.enter_context(Desk(self._ip, *self._credentials))
        else:
            self.desk.ensure_control()
        return self.desk

    def reboot(self) -> None:
        """Reboot the control box, wait until it settles, and end the session.

        The reboot resets FCI, the brakes and every control token, so it needs no control of its own.
        """
        assert self._credentials is not None, 'the driver runs no Desk session'
        desk = self.desk or Desk(self._ip, *self._credentials)
        try:
            desk.reboot(wait=True)
        finally:
            self.close()

    def close(self) -> None:
        self.desk = None
        self._stack.close()

    def __enter__(self) -> '_DeskSession':
        if self._credentials is None:
            logger.info('Desk is not managed by the driver; brakes must be open and FCI active before the run')
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class _Brakes:
    """The arm's joint brakes, and the idle time the driver holds them open for.

    Both a Desk session and an idle time are needed to close them; without either the driver holds them
    open for the whole run.
    """

    def __init__(self, session: _DeskSession, arm: _Arm, clock: pimm.Clock, after_idle_s: float | None):
        self._session = session
        self._arm = arm
        self._clock = clock
        self._after_idle_s = after_idle_s
        self._closed = False
        self._idle = IdleTimer(clock.now())

    def close(self) -> None:
        """Halt the control loop and lock the brakes."""
        desk = self._session.desk
        assert desk is not None, 'only a Desk session closes the brakes'
        self._arm.halt()  # the brakes cannot engage on an arm the control loop still drives
        desk.close_brakes()
        self._closed = True

    def record_opened(self) -> None:
        """Record brakes that ``Desk.prepare()`` opened, and count the idle time from now."""
        self._closed = False
        self._idle.commanded(self._clock.now())

    @contextlib.contextmanager
    def opened(self) -> Iterator[None]:
        """Open the brakes for the block, and count the idle time from the moment the block ends."""
        if self._closed:
            desk = self._session.desk
            assert desk is not None, 'only a Desk session closes the brakes'
            logger.info('A command arrived, opening the brakes')
            desk.open_brakes()
            self._closed = False
        try:
            yield
        finally:
            self._idle.commanded(self._clock.now())

    def close_if_idle(self, goal: pf.Goal) -> None:
        """Close the brakes once the idle time passes with the arm at rest. A close that fails ends the driver's control
        of the arm.

        A streamed setpoint is published and done with, so ``goal`` is the only thing that says the arm is
        still travelling towards it.
        """
        if self._closed or self._session.desk is None or self._after_idle_s is None:
            return
        if goal.status == pf.GoalStatus.IN_FLIGHT:
            self._idle.commanded(self._clock.now())
            return
        if not self._idle.due(self._clock.now(), self._after_idle_s):
            return
        logger.info(f'No command and no move for {self._after_idle_s}s, closing the brakes')
        try:
            self.close()
        # rules-allow: swallowed-error — the arm streams the failure, and a recover call connects again
        except Exception as exc:
            self._arm.lose_control(exc)


# The field Desk answers the state of each joint brake in.
BRAKE_STATE = 'brakeState'


class _BrakeState(StrEnum):
    """The state Desk reports for one joint brake."""

    LOCKED = 'Locked'
    UNLOCKED = 'Unlocked'


class Load(NamedTuple):
    """The payload at the flange that the arm adds to its model: the mass in kg, the center of mass in m in the flange
    frame, and the 3x3 inertia in kg m^2, row by row."""

    mass: float
    center_of_mass: Sequence[float]
    inertia: Sequence[float]


NO_LOAD = Load(0.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))


class Robot(pimm.ControlSystem):
    # The loop ticks at `_Arm._LOOP_HZ` for the arm, and reads the ready, set_bounds and recover calls once in this
    # period: across processes, each read is a round trip to the pipe manager.
    _CONTROL_CALL_PERIOD_S = 0.01

    def __init__(
        self,
        ip: str,
        *,
        relative_dynamics_factor=0.2,
        load: tuple | None = None,
        collision_coeff: float = 2.0,
        manage_desk: bool = True,
        brake_after_idle_s: float | None = None,
        max_reference_speed: float = 1.0,
        max_gripper_point_speed: float | None = 0.7,
        guard: Guard | None = None,
        at_rest_joint_speed: float = 0.01,
    ) -> None:
        """
        A run sends the model the arm reports each time it connects, and no model before its first connection. At each
        connection, and after each ``set_bounds`` call that the arm applies, it also sends on ``arm_meta`` the settings
        that the arm runs with, and the workspace box that the arm holds, if it holds one.

        :param ip: IP address of the robot.
        :param relative_dynamics_factor: Relative dynamics factor in (0, 1]. Smaller values are more conservative.
        :param load: The ``Load`` at the flange, as a tuple. None gives the arm ``NO_LOAD``.
        :param collision_coeff: Multiplier for collision thresholds. Higher = more tolerant.
        :param manage_desk: Run the Desk session from the driver: open the brakes and activate FCI on start, close
            them on stop. Requires ``FRANKA_DESK_USER`` and ``FRANKA_DESK_PASSWORD`` in the environment. A start that
            Desk or libfranka refuses leaves the driver running with no connection to the arm, and a recover call
            connects it. Set to False to leave brakes and FCI to the operator; the driver then never contacts Desk,
            expects FCI to be up already, and a failed connection ends the run.
        :param brake_after_idle_s: How long the arm may sit with no command and no move in flight before the driver
            closes the brakes; the next command opens them again. None holds the brakes open for the whole run.
            Needs ``manage_desk``.
        :param max_reference_speed: Under an ``Impedance`` mode, the speed in rad/s at which the reference moves each
            joint to a new target.
        :param max_gripper_point_speed: Under an ``Impedance`` mode, the most speed in m/s at which the reference
            moves the gripper point. None caps nothing.
        :param guard: The workspace box at the start and the self-collision clip of the arm. None guards nothing, and
            a ``set_bounds`` call with a box answers with an error.
        :param at_rest_joint_speed: The joint speed in rad/s under which the arm stands still at its target, so that a
            delta starts from that target and not from the measured state. Keep it under 0.05 rad/s, where pf settles a
            goal, and over the speed that the joints of the arm read at rest (under 0.004 rad/s on an FR3).
        """
        assert 0 < relative_dynamics_factor <= 1, relative_dynamics_factor
        assert max_reference_speed > 0, max_reference_speed
        assert at_rest_joint_speed > 0, at_rest_joint_speed
        assert max_gripper_point_speed is None or max_gripper_point_speed > 0, max_gripper_point_speed
        assert brake_after_idle_s is None or brake_after_idle_s > 0, brake_after_idle_s
        if brake_after_idle_s is not None and not manage_desk:
            raise ValueError(
                'brake_after_idle_s needs manage_desk=True: without a Desk session the driver cannot close the brakes'
            )
        self._ip = ip
        self._relative_dynamics_factor = relative_dynamics_factor
        self.commands = JointTargetCommands(self)
        # Where the fingers of the gripper on the arm are and go, as `move` of `Robotiq2F` sends it: the box guard holds
        # them at those openings. Whoever builds the world connects the two. With no link, or no reading for 0.25 s, the
        # guard holds them at every opening. It matters only with `Guard.gripper_hulls`, which is off by default.
        self.gripper_move = pimm.ControlSystemReceiver[GripperMove](self)
        self.sync_move = pimm.calls.ControlSystemHandler[command.CommandType, MoveStatus](self)
        # Answers once the arm takes moves. A failed libfranka call holds an ARM fault on ``state``; a ready call
        # answers with it, and only a recover call reconnects, through Desk.
        self.ready = pimm.calls.ControlSystemHandler[None, None](self)
        self.state = pimm.ControlSystemEmitter[FrankaState](self)
        self.robot_meta = pimm.ControlSystemEmitter(self)
        self.arm_meta = pimm.ControlSystemEmitter[dict[str, Any]](self)
        # Gives the arm a box, or no box for None, at rest only, and answers the hash of the box that the arm holds.
        self.set_bounds = pimm.calls.ControlSystemHandler[WorkspaceBox | None, str | None](self)
        # FOOTGUN: recovers whatever ``state().error`` reads, since a latched Reflex reads 0.
        self.recover = pimm.calls.ControlSystemHandler[None, RecoveryOutcome](self)
        # The step a recover call is at. A control box reboot holds one for minutes.
        self.recovery_step = pimm.ControlSystemEmitter[RecoveryStep](self)
        # What held each sync move that ended short of its target, sent before the move answers BOUNDED.
        self.move_holds = pimm.ControlSystemEmitter[MoveHold](self)
        self._load = NO_LOAD if load is None else Load(*load)
        self._collision_coeff = collision_coeff
        self._desk_credentials = _read_desk_credentials() if manage_desk else None
        self._brake_after_idle_s = brake_after_idle_s
        self._max_reference_speed = max_reference_speed
        self._max_gripper_point_speed = max_gripper_point_speed
        self._guard = guard
        self._at_rest_joint_speed = at_rest_joint_speed
        # The box that the next connection gives the arm: the box of the guard, then the box of each set_bounds call.
        self._box = None if guard is None else guard.box

    @staticmethod
    def _build_robot_meta(robot) -> dict:
        urdf_xml = robot.get_robot_model()
        meshes = {f.name: f.read_bytes() for f in _MESH_DIR.iterdir() if f.suffix == '.stl'}
        root = ET.fromstring(urdf_xml)
        # Rewrite mesh references to bare filenames matching the bundled STL meshes.
        # The libfranka URDF uses package:// URIs (e.g. package://franka_description/.../link0.dae)
        # and references .dae visual meshes we don't bundle. Strip unresolvable elements and
        # normalise remaining refs so the URDF is self-contained — matching the style of
        # fr3.urdf used by cfg.ds.internal for offline dataset transforms.
        for link in root.findall('link'):
            for tag in ('visual', 'collision'):
                for vc_el in list(link.findall(tag)):
                    mesh_el = vc_el.find('.//mesh')
                    if mesh_el is None:
                        continue
                    basename = Path(mesh_el.get('filename', '')).name
                    if basename in meshes:
                        mesh_el.set('filename', basename)
                    else:
                        link.remove(vc_el)
            stl = link.get('name', '') + '.stl'
            if stl in meshes and link.find('visual') is None:
                ET.SubElement(ET.SubElement(link, 'visual'), 'geometry').append(ET.Element('mesh', filename=stl))
        # TODO: The arm driver should not own the gripper. Move the 2F-85 model to the gripper driver
        # (drivers/gripper) and compose the arm and gripper together at the embodiment level.
        gripper = attach_robotiq_2f85(root, meshes)
        return {
            roboarm_keys.URDF: ET.tostring(root, encoding='unicode'),
            roboarm_keys.JOINT_NAMES: _revolute_joint_names(urdf_xml),
            roboarm_keys.MESHES: meshes,
            roboarm_keys.GRIPPER: gripper,
        }

    @functools.cached_property
    def _collision_thresholds(self) -> dict[str, list[float]]:
        """The arguments of ``set_collision_behavior``, by name: each threshold times ``collision_coeff``."""
        coeff = self._collision_coeff
        torque_threshold_acceleration = np.array([20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0])
        torque_threshold_nominal = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        force_threshold_acceleration = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        force_threshold_nominal = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        return {
            'lower_torque_threshold_acceleration': (coeff * torque_threshold_acceleration).tolist(),
            'upper_torque_threshold_acceleration': (coeff * torque_threshold_acceleration).tolist(),
            'lower_torque_threshold_nominal': (coeff * torque_threshold_nominal).tolist(),
            'upper_torque_threshold_nominal': (coeff * torque_threshold_nominal * 2).tolist(),
            'lower_force_threshold_acceleration': (coeff * force_threshold_acceleration).tolist(),
            'upper_force_threshold_acceleration': (coeff * force_threshold_acceleration).tolist(),
            'lower_force_threshold_nominal': (coeff * force_threshold_nominal).tolist(),
            'upper_force_threshold_nominal': (coeff * force_threshold_nominal * 2).tolist(),
        }

    def _init_robot(self, robot):
        robot.set_collision_behavior(**self._collision_thresholds)
        robot.set_control_mode(pf.InternalImpedance())
        logger.info(f'Setting load to {self._load}')
        robot.set_load(*self._load)

    @staticmethod
    def _workspace_bounds(box: WorkspaceBox) -> 'pf.WorkspaceBounds':
        """``box`` as the ``pf.WorkspaceBounds`` of the FR3 with the 2F-85, with the allowances of each side."""
        planes = shared_box(box).planes()
        sides = [
            pf.Side(
                plane.name,
                pf.SideKind.__members__[plane.kind.name],
                plane.n,
                plane.d,
                pad_allowance=plane.pad_allowance,
                rigid_allowance=plane.rigid_allowance,
            )
            for plane in planes
        ]
        return pf.WorkspaceBounds(sides, box.base_pose.as_matrix, touch_speed=box.touch_speed, press_cap=box.press_cap)

    @staticmethod
    def _arm_model(guard: Guard) -> 'sk.ArmModel':
        """The FR3 with the 2F-85 and the attachments of ``guard``, as the guard checks it."""
        import shared_kinematics as sk  # noqa: PLC0415

        # pf.Robot places the model at the base pose of the bounds, so the model holds no base pose of its own
        return sk.load_arm(
            bundled_franka_model()[roboarm_keys.URDF],
            sk.arm_table('fr3'),
            shared_gripper('robotiq_2f85', guard),
            shared_attachments(guard.attachments),
            gripper_self_pairs=True,
        )

    @staticmethod
    def _guard_arguments(guard: Guard, box: WorkspaceBox | None) -> dict[str, Any]:
        """The ``pf.Robot`` arguments that hold ``guard`` with ``box`` on the FR3 with the 2F-85."""
        return {
            'workspace_bounds': None if box is None else Robot._workspace_bounds(box),
            'clip_joint_targets_self_collision': guard.clip_self_collision,
            'arm_model': Robot._arm_model(guard),
            # The guard can move a clamped target along a side, and that slide keeps the margin of the clamp
            'joint_limit_margin': _Arm._TARGET_MARGIN_INSIDE_SOFT_LIMITS_RAD,
        }

    @functools.cached_property
    def _joint_speed_limits(self) -> 'sk.JointSpeedLimits':
        """The FR3 joint speed curve: the speed limit of each joint, and how it falls near the joint range."""
        import shared_kinematics as sk  # noqa: PLC0415

        joint_speed = sk.arm_table('fr3').joint_speed
        assert joint_speed is not None, 'the FR3 table of shared-kinematics has no joint speed curve'
        return joint_speed.limits()

    @functools.cached_property
    def _robot(self) -> pf.Robot:
        """The libfranka handle, connected on first use."""
        return pf.Robot(
            self._ip,
            realtime_config=pf.RealtimeConfig.Ignore,
            relative_dynamics_factor=self._relative_dynamics_factor,
            # The joint range brake of the torque loop reference, at pf's share of the FR3 speed curve near a limit
            joint_speed_limits=self._joint_speed_limits,
            **({} if self._guard is None else self._guard_arguments(self._guard, self._box)),
        )

    def _forget_connection(self) -> None:
        """Drop the libfranka handle, so that the next connection opens a new one."""
        with contextlib.suppress(AttributeError):  # no handle is cached until the first connection
            del self._robot

    def _arm(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock, safe_inputs: _SafeInputs) -> _Arm:
        """The arm this run drives, built from the driver's configuration, with no connection yet."""
        return _Arm(
            self.sync_move,
            self.commands,
            self.gripper_move,
            self.state,
            self._relative_dynamics_factor,
            should_stop,
            clock,
            safe_inputs,
            self._max_reference_speed,
            self._max_gripper_point_speed,
            self._joint_speed_limits,
            self.move_holds,
            None if self._guard is None else functools.cache(functools.partial(self._kinematics_guard, self._guard)),
            self._at_rest_joint_speed,
        )

    @staticmethod
    def _kinematics_guard(guard: Guard) -> 'sk.Guard':
        """The shared kinematics guard of the arm model of ``guard``, which gives the distance of each self pair."""
        import shared_kinematics as sk  # noqa: PLC0415

        return sk.guard(Robot._arm_model(guard))

    def _connect(self, arm: _Arm) -> None:
        """Configure the libfranka handle, publish the model and the box it reports with the settings of the arm, and
        drive the arm over it.

        A handle that fails its configuration or its model read is dropped, so the next connection opens a new one.
        """
        robot = self._robot
        try:
            self._init_robot(robot)
            self.robot_meta.emit(self._build_robot_meta(robot))
            self._emit_arm_meta(robot.workspace_bounds)
        except Exception:
            try:
                robot.stop()  # the control loop that `set_control_mode` started
            finally:
                self._forget_connection()
            raise
        # A Desk.prepare() before the connection acknowledges the faults Desk held; a reading older than it would put
        # a cleared fault in place of the first states.
        arm.safe_inputs.sample()
        arm.connect(robot)

    def _emit_arm_meta(self, bounds: 'pf.WorkspaceBounds | None') -> None:
        """Send on ``arm_meta`` the settings that the arm runs with, and ``bounds`` as the box, if the arm holds one."""
        guard = self._guard
        meta = {
            roboarm_keys.RELATIVE_DYNAMICS_FACTOR: self._relative_dynamics_factor,
            roboarm_keys.LOAD: self._load._asdict(),
            roboarm_keys.COLLISION_THRESHOLDS: self._collision_thresholds,
            roboarm_keys.MAX_REFERENCE_SPEED: self._max_reference_speed,
            roboarm_keys.MAX_GRIPPER_POINT_SPEED: self._max_gripper_point_speed,
            roboarm_keys.CLIP_SELF_COLLISION: guard is not None and guard.clip_self_collision,
            roboarm_keys.GRIPPER_HULLS: guard is not None and guard.gripper_hulls,
            roboarm_keys.ATTACHMENTS: [] if guard is None else [dataclasses.asdict(a) for a in guard.attachments],
        }
        if bounds is not None:
            meta[roboarm_keys.WORKSPACE_BOUNDS] = workspace_bounds_meta(
                bounds.sides, bounds.base_pose, bounds.touch_speed, bounds.press_cap, bounds.hash
            )
        self.arm_meta.emit(meta)

    def _set_bounds(self, arm: _Arm, call: pimm.calls.Call[WorkspaceBox | None, str | None]) -> None:
        """Give the arm the box of ``call``, send the box on ``arm_meta``, and answer its hash, or None for no box."""
        box = call.request
        with pimm.calls.raise_to(call):
            refuse_box_without_guard(box, self._guard)
            if not arm.connected:
                raise arm.no_connection_fault()
            arm.robot.set_workspace_bounds(None if box is None else self._workspace_bounds(box))
            self._box = box
            bounds = arm.robot.workspace_bounds
            self._emit_arm_meta(bounds)
            call.set_result(None if bounds is None else bounds.hash)

    def _start(self, session: _DeskSession, arm: _Arm, brakes: _Brakes) -> None:
        """Prepare the arm through Desk and connect to it, as a run starts.

        Where the driver runs the Desk session, a failure leaves the run with no connection. Without one, the
        failure ends the run.
        """
        if not session.managed:
            self._connect(arm)
            return
        try:
            session.take_control().prepare()
            arm.fci_active = True
            brakes.record_opened()
            self._connect(arm)
        # rules-allow: swallowed-error — the arm streams the failure, and a recover call connects again
        except Exception as exc:
            # One line: a run log reads a traceback as a crash, and this run goes on.
            logger.error(
                f'The arm did not come up ({type(exc).__name__}: {exc}); '
                'the run goes on with no connection until a recover call'
            )
            arm.disconnect(exc)
            self._lock_open_brakes(session, brakes)

    @staticmethod
    def _lock_open_brakes(session: _DeskSession, brakes: _Brakes) -> None:
        """Lock the brakes a failed Desk step left open: with no connection nothing drives the arm."""
        if session.desk is None:
            return  # the brakes belong to the session that holds control
        try:
            if _BrakeState.UNLOCKED in session.desk.safety_status()[BRAKE_STATE]:
                brakes.close()
        # rules-allow: swallowed-error — the caller gets the step's own failure, and the session teardown locks them
        except Exception as exc:
            logger.error(f'Cannot lock the brakes that the failed Desk step left open ({type(exc).__name__}: {exc})')

    def _prepare_and_connect(self, session: _DeskSession, arm: _Arm, brakes: _Brakes) -> RecoveryOutcome:
        """Take Desk control again, lock the brakes and turn FCI off, run ``Desk.prepare()`` as a run starts, connect
        to the arm again, and run the recovery on the new connection.

        A failure once FCI is off leaves the driver with no connection to the arm.
        """
        desk = session.take_control()
        arm.halt()  # no control loop may drive the arm when FCI goes down
        # A self-test that Desk.prepare() runs needs locked brakes. A safety stop can lock them before the driver does.
        if _BrakeState.UNLOCKED in desk.safety_status()[BRAKE_STATE]:
            brakes.close()
        # A box in Recovery refuses requests until prepare() acknowledges the error, so FCI goes off once.
        if arm.fci_active:
            desk.deactivate_fci()
            arm.fci_active = False
            self._forget_connection()  # FCI off ended the connection this handle holds
        try:
            desk.prepare()
            arm.fci_active = True
            brakes.record_opened()
            self._connect(arm)
        except Exception as exc:
            arm.disconnect(exc)
            self._lock_open_brakes(session, brakes)
            raise
        outcome = arm.recover()
        logger.info(f'After Desk prepared the arm, the recovery returned {outcome.name}')
        return outcome

    @staticmethod
    def _safe_to_prepare(arm: _Arm) -> bool:
        """Whether a reading found every safe input clear: a person may hold the arm, and only they release it."""
        if not arm.safe_inputs.confirmed_clear:
            logger.warning('No reading shows every safe input clear, so Desk does not prepare the arm again')
        return arm.safe_inputs.confirmed_clear

    @staticmethod
    def _safety_error_behind_the_safe_inputs(arm: _Arm) -> tuple[str, ...] | None:
        """The reasons of a SafetyError where the safe inputs read triggered and the emergency stop reads released;
        None otherwise.

        In SafetyError, Desk reports every safe input Active, so the enabling device reads as pressed. Only a reboot
        clears the state, and a reboot opens no brake.
        """
        inputs = arm.safe_inputs
        if inputs.confirmed_clear or inputs.level(EMERGENCY_STOP_INPUT) is not _SafeInputLevel.ACTIVE:
            return None
        return inputs.safety_error

    @staticmethod
    def _held_by_the_safe_inputs(arm: _Arm) -> RecoveryOutcome:
        """NOT_CLEARED. An arm with no connection streams the safe inputs as the reason, not an earlier failure."""
        if not arm.connected:
            arm.disconnect(RuntimeError(f'the safe inputs stop the reconnect: {arm.safe_inputs.why_not_clear}'))
        return RecoveryOutcome.NOT_CLEARED

    @staticmethod
    def _why_only_a_reboot_clears(session: _DeskSession, exc: Exception) -> str | None:
        """Why only a control box reboot clears ``exc``, the failure of a Desk step; None where a reboot does not.

        A control token of the driver's own Desk login that the session cannot take is stranded. Every actor that
        shares the login reads as that name, so the reboot also stops a run that one of them started by hand.
        """
        if isinstance(exc, SafetyControllerError):
            return 'the safety controller is in SafetyError'
        if isinstance(exc, ProgrammingModeError):
            return 'Desk is in Programming mode'
        if isinstance(exc, ControlHeldElsewhere):
            # The checker runs without the Franka package, so it cannot narrow `exc` to its error.
            holder = exc.holder  # pyright: ignore[reportAttributeAccessIssue]
            return 'a control token of this Desk login is stranded' if holder == session.login else None
        if session.desk is not None and Robot._reports_fsoe_error(session.desk):
            return f'Desk reports {FSOE_CONNECTION_ERROR}'
        return None

    @staticmethod
    def _reports_fsoe_error(desk: Desk) -> bool:
        try:
            return bool(desk.safety_status()[RECOVERABLE_ERRORS].get(FSOE_CONNECTION_ERROR))
        # rules-allow: swallowed-error — an unread status names no error, and the caller raises the step's own failure
        except Exception:
            return False

    def _clear_with_desk_prepare(self, session: _DeskSession, arm: _Arm, brakes: _Brakes) -> RecoveryOutcome:
        """Run ``_prepare_and_connect`` where the driver runs the Desk session and every safe input reads clear. Raise
        ``SafetyControllerError`` where ``_safety_error_behind_the_safe_inputs`` finds one."""
        if not session.managed:
            return RecoveryOutcome.NOT_CLEARED
        if (reasons := self._safety_error_behind_the_safe_inputs(arm)) is not None:
            logger.warning(
                f'The safety controller is in SafetyError and the emergency stop reads released; '
                f'safe inputs {arm.safe_inputs.triggered} do not hold back the reboot'
            )
            raise SafetyControllerError(list(reasons))
        if not self._safe_to_prepare(arm):
            return self._held_by_the_safe_inputs(arm)
        logger.warning('The recovery did not clear the fault; preparing the arm through Desk as a run starts')
        self.recovery_step.emit(RecoveryStep.CONNECTING)
        return self._prepare_and_connect(session, arm, brakes)

    def _clear_with_desk_prepare_or_reboot(self, session: _DeskSession, arm: _Arm, brakes: _Brakes) -> RecoveryOutcome:
        """Run ``_clear_with_desk_prepare``. A failure that only a reboot clears reboots the control box once, and
        ``recovery_step`` says so. The step then reads the safe inputs again and runs once more."""
        try:
            return self._clear_with_desk_prepare(session, arm, brakes)
        except Exception as exc:
            if (why := self._why_only_a_reboot_clears(session, exc)) is None:
                raise
            refused = exc
        logger.warning(f'Desk refused the step: {why}. Rebooting the control box, then preparing the arm again')
        self.recovery_step.emit(RecoveryStep.REBOOTING)
        arm.halt()
        arm.disconnect(refused)
        self._forget_connection()  # the reboot ends every connection
        session.reboot()
        arm.fci_active = False
        arm.safe_inputs.renew()
        return self._clear_with_desk_prepare(session, arm, brakes)

    @staticmethod
    def _release_control(session: _DeskSession) -> None:
        """End the Desk session, which releases robot control, so that the Desk tab takes control with no Enforce."""
        logger.warning('The run releases robot control, so that the Desk tab can take it with no Enforce')
        try:
            session.close()
        # rules-allow: swallowed-error — the callers still get the demanded recovery, which tells the person what to do
        except Exception as exc:
            logger.error(f'Cannot release robot control ({type(exc).__name__}: {exc})')

    def _recover(
        self, session: _DeskSession, arm: _Arm, brakes: _Brakes, asked: list[pimm.calls.Call[None, RecoveryOutcome]]
    ) -> RecoveryOutcome:
        """Run the arm's error recovery once, answer every caller that asked for it on this tick, and return
        what it did.

        When a caller asked and the recovery leaves the fault, ``_clear_with_desk_prepare_or_reboot`` runs. A throw
        reaches the callers that asked and counts as NOT_CLEARED. One nobody asked for ends the driver's control of the
        arm. Where Desk demands a recovery at the robot, the run releases robot control before it answers the callers.
        The next recover call takes control again.
        """
        try:
            outcome = arm.recover()
            if asked:
                logger.info(f'A console asked to clear a fault; the recovery returned {outcome.name}')
            if asked and outcome is RecoveryOutcome.CLEARED and (held := arm.safe_inputs.recoverable_errors):
                # libfranka sees no error here while Desk holds the arm, so only the Desk step clears it.
                logger.warning(f'The recovery returned CLEARED, and Desk still reports {held}')
                outcome = RecoveryOutcome.NOT_CLEARED
            if asked and outcome is RecoveryOutcome.NOT_CLEARED:
                outcome = self._clear_with_desk_prepare_or_reboot(session, arm, brakes)
            if asked and outcome is RecoveryOutcome.CLEARED:
                arm.forget_missed_target()
        # rules-allow: swallowed-error — the throw is handed to every caller that asked, or held on the state
        except Exception as exc:
            if not asked:
                arm.lose_control(exc)
                return RecoveryOutcome.NOT_CLEARED
            logger.error(f'The recovery a console asked for failed ({type(exc).__name__}: {exc})')
            if isinstance(exc, JointRecoveryRequired):
                self._release_control(session)
            for call in asked:
                call.set_exception(device_fault(exc, FaultKind.ARM))
            return RecoveryOutcome.NOT_CLEARED
        else:
            for call in asked:
                call.set_result(outcome)
            return outcome
        finally:
            # Every call that asked holds its answer before IDLE goes out.
            if asked:
                self.recovery_step.emit(RecoveryStep.IDLE)

    @staticmethod
    def _self_test_due(session: _DeskSession) -> bool:
        """Whether Desk's next TD2 self-test is due within ``SELF_TEST_LEAD_SEC``. False with no Desk session, and
        where Desk does not answer."""
        if session.desk is None:
            return False
        try:
            return session.desk.safety_status()[TIME_TO_TD2] <= SELF_TEST_LEAD_SEC
        # rules-allow: swallowed-error — an unread deadline runs no self-test; the ready call answers on the arm's state
        except Exception as exc:
            logger.error(f'Cannot read when the TD2 self-test is due ({type(exc).__name__}: {exc})')
            return False

    def _ready(self, session: _DeskSession, arm: _Arm, brakes: _Brakes, call: pimm.calls.Call[None, None]) -> None:
        """Answer ``call`` once the arm takes moves, clearing an error or a fault it holds first.

        Answer with the error where the recovery leaves it, and with the missing connection where there is none. A
        pressed emergency stop gets the release instruction, and no recovery. ``Desk.prepare()`` runs the TD2
        self-test first where it is due within ``SELF_TEST_LEAD_SEC`` and every safe input reads clear, so its deadline
        cannot pass during the episode. A fault of the control box that Desk holds gets the Desk step too, but never a
        reboot: a refusal that only a reboot clears answers the call, and a recover call reboots. Otherwise a ready
        call takes no Desk control and opens no brakes: the harness asks again and again between episodes, with nobody
        at the rig.
        """
        with pimm.calls.raise_to(call), raise_as_device_fault(FaultKind.ARM):
            if arm.stop_pressed:
                raise DeviceFault(EMERGENCY_STOP_PRESSED, FaultKind.E_STOP)
            if not arm.connected:
                raise arm.no_connection_fault()
            if self._self_test_due(session) and self._safe_to_prepare(arm):
                logger.info(f'The TD2 self-test is due within {SELF_TEST_LEAD_SEC}s; Desk runs it before the episode')
                self._prepare_and_connect(session, arm, brakes)
            if (held := arm.control_box_fault) is not None:
                logger.warning(f'{held}; Desk clears it before the episode')
                try:
                    self._clear_with_desk_prepare(session, arm, brakes)
                except Exception as exc:
                    if (why := self._why_only_a_reboot_clears(session, exc)) is None:
                        raise
                    raise RuntimeError(
                        f'{why}; only a control box reboot clears it, and a recover call runs one'
                    ) from exc
                if (still := arm.control_box_fault) is not None:
                    raise RuntimeError(still)
            with arm.lose_control_on_failure():
                faulted = _arm_fault(arm.robot.state()) is not None
            if faulted and arm.recover() is RecoveryOutcome.NOT_CLEARED:
                with arm.lose_control_on_failure():
                    remaining = arm.robot.state().error_message
                raise RuntimeError(f'the arm holds an error that the recovery did not clear: {remaining}')
            arm.clear_held_fault()
            if arm.rejects_moves and not arm.safe_inputs.confirmed_clear:
                raise RuntimeError(f'the arm rejects every move, and its fault stays: {arm.safe_inputs.why_not_clear}')
            call.set_result(None)

    @staticmethod
    def _park_if_connected(arm: _Arm, brakes: _Brakes, *, at_teardown: bool = False) -> Iterator[pimm.Command]:
        if arm.connected:
            with brakes.opened():
                yield from arm.park(at_teardown=at_teardown)

    def _answer_ready_and_bounds(self, session: _DeskSession, arm: _Arm, brakes: _Brakes) -> None:
        for call in self.ready.incoming():
            self._ready(session, arm, brakes, call)
        for call in self.set_bounds.incoming():
            self._set_bounds(arm, call)

    def _serve_without_connection(
        self, session: _DeskSession, arm: _Arm, brakes: _Brakes, control_calls_due: bool
    ) -> None:
        arm.emit_state()  # the emergency stop's error comes and goes over the missing connection's
        arm.refuse_moves()
        if control_calls_due and (asked_to_recover := list(self.recover.incoming())):
            self._recover(session, arm, brakes, asked_to_recover)

    def _serve_next_request(self, arm: _Arm, brakes: _Brakes, goal: pf.Goal) -> Iterator[pimm.Command]:
        """Make the move that the next request asks for. With no request, close the brakes once the arm is idle."""
        asked, receipt = arm.next_request()
        if isinstance(asked, pimm.calls.Call):
            with brakes.opened():
                yield from arm.sync_move(asked, receipt)
        elif asked is not None:
            with brakes.opened(), log_failure(asked):
                target = arm.to_joints(asked)
                arm.command_target(target.q, asked.mode, held_by=target.held_by, receipt=receipt)
                self.commands.report(target.q, receipt)
        else:
            brakes.close_if_idle(goal)

    def _serve_connected_arm(
        self, session: _DeskSession, arm: _Arm, brakes: _Brakes, control_calls_due: bool, st: pf.State, goal: pf.Goal
    ) -> Iterator[pimm.Command]:
        arm.publish(st)
        arm.note_goal(goal)

        fault = _arm_fault(st)
        in_error = fault is not None
        entered_error = in_error and not arm.last_reading_errored
        arm.last_reading_errored = in_error
        if entered_error:
            logger.warning(f'Robot error: {fault}')

        asked_to_recover = list(self.recover.incoming()) if control_calls_due else []
        if asked_to_recover or in_error:
            # This tick commands nothing; the next one reads the arm the recovery left behind.
            outcome = self._recover(session, arm, brakes, asked_to_recover)
            if fault is not None:
                arm.hold_through_error(st, fault, entered_error, outcome)
        else:
            yield from self._serve_next_request(arm, brakes, goal)

    def _tick(
        self, session: _DeskSession, arm: _Arm, brakes: _Brakes, control_calls_due: bool
    ) -> Iterator[pimm.Command]:
        if control_calls_due:
            self._answer_ready_and_bounds(session, arm, brakes)
        if not arm.connected:
            self._serve_without_connection(session, arm, brakes, control_calls_due)
        elif (reading := arm.read()) is None:
            return
        else:
            yield from self._serve_connected_arm(session, arm, brakes, control_calls_due, *reading)
        yield arm.limiter.wait()

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Command]:
        safe_inputs = _SafeInputs(self._ip, self._desk_credentials)
        session = _DeskSession(self._ip, self._desk_credentials)
        with session, safe_inputs, self._arm(should_stop, clock, safe_inputs) as arm:
            self.recovery_step.emit(RecoveryStep.IDLE)
            brakes = _Brakes(session, arm, clock, self._brake_after_idle_s)
            self._start(session, arm, brakes)
            yield from self._park_if_connected(arm, brakes)
            control_calls_due_at = clock.now()
            arm.moves.resumed(clock.now())
            while not should_stop.value:
                control_calls_due = clock.now() >= control_calls_due_at
                if control_calls_due:
                    control_calls_due_at = clock.now() + self._CONTROL_CALL_PERIOD_S
                for command in self._tick(session, arm, brakes, control_calls_due):
                    arm.moves.yielded(clock.now())
                    yield command
                    arm.moves.resumed(clock.now())
            yield from self._park_if_connected(arm, brakes, at_teardown=True)


if __name__ == '__main__':
    with pimm.World() as world:
        robot = Robot('172.168.0.2', relative_dynamics_factor=0.2)
        commands = world.pair(robot.commands)
        state = world.pair(robot.state)
        world.start([], background=robot)

        trajectory = [
            ([0.03, 0.03, 0.03], 0.0),
            ([-0.03, 0.03, 0.03], 2.0),
            ([-0.03, -0.03, 0.03], 4.0),
            ([-0.03, -0.03, -0.03], 6.0),
            ([0.03, -0.03, -0.03], 8.0),
            ([0.03, 0.03, -0.03], 10.0),
            ([0.03, 0.03, 0.03], 12.0),
        ]

        while not world.should_stop and (state.read() is None or state.value.status == RobotStatus.BUSY):
            time.sleep(0.01)

        origin = state.value.ee_pose
        print(f'Origin: {origin}')

        alpha = 3.0
        start, i = time.monotonic(), 0
        while i < len(trajectory) and not world.should_stop:
            pos, duration = trajectory[i]
            pos = np.asarray(pos) * alpha
            if time.monotonic() > start + duration:
                print(f'Moving to {pos + origin.translation}')
                target = command.CartesianPosition(geom.Transform3D(pos + origin.translation, origin.rotation))
                commands.emit(target)
                i += 1
            else:
                time.sleep(0.01)

        print('Finishing')
