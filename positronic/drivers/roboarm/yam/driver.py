"""Driver for the real i2rt YAM arm: one CAN chain with six joints and the gripper.

The driver solves FK/IK with ``kinematics.YamKinematics`` on the vendored MJCF at ``GRIPPER_SITE``.
The chain reads the gripper as 0=closed/1=open, the inverse of positronic's grip.

Check on the rig after bring-up: the CAN interface (``ip link set can0 up type can bitrate 1000000``), motor
zero calibration, kp/kd gains, the gravity and friction compensation each joint needs (``Compensation``), gripper
polarity, joint ranges, the mount pose (``base_pose``), teleop latency, the arm going limp on close
(``zero_torque_mode``), and a cut of the motor power that makes the motors stop answering (``ChainStopped``).
"""

import contextlib
import functools
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, cast, runtime_checkable

import numpy as np

import pimm
from positronic import geom
from positronic.drivers import vendor_import
from positronic.drivers.faults import DeviceFault, FaultKind, device_fault
from positronic.drivers.gripper import aperture
from positronic.drivers.utils import (
    CommandReceipt,
    DriverRun,
    MoveAbandoned,
    Moves,
    MoveStatus,
    RecoveryAsReady,
    RecoveryOutcome,
    grip_setpoint,
    log_failure,
)
from positronic.utils import check_finite_nonnegative, check_finite_positive

from .. import MotorTemperatures, RobotStatus, Setpoint, command, joint_limit_margin
from .. import keys as roboarm_keys
from ..arm_state import SixJointState
from ..guard import BOUNDS_AT_REST_S, Attachment, SetpointRest
from ..heat import (
    Hold,
    MissedPark,
    Overheat,
    PoweredOff,
    Stop,
    StopRule,
    StopWords,
    hold_off,
    open_between_holds,
    overheat_fault,
)
from ..idle_park import IdleTimer, ParkingArm, serve_then_park
from ..mjcf_kinematics import CHECK_STEPS, FOLLOW_ROT_WEIGHT, FOLLOW_STEPS
from ..models import YAM_JOINT_NAMES, bundled_yam_model
from ..motion import Motion
from ..obstacles import NO_OBSTACLES, Obstacles
from ..servo import Servo
from . import chain_log
from .arm_to_arm import Claim
from .compensation import I2RT_COMPENSATION, Compensation, FrictionFade
from .grasp import Grasp, GraspTuning, capped_target
from .guard import ArmToArmGuard, SharedSpace, YamGuard, yam_box
from .heat import DEFAULT_HEAT_LIMITS, HeatLimits
from .kinematics import YamKinematics
from .servo_model import yam_servo_model
from .settle import MOVE_SETTLE, PARK_SETTLE, SettleTuning
from .stream import DEFAULT_STREAM, StreamTuning

if TYPE_CHECKING:
    import shared_kinematics as sk  # pyright: ignore[reportMissingImports]

logger = logging.getLogger(__name__)

# Joints 2 and 3 rest on their lower mechanical stops at zero.
_PARK_JOINTS = np.zeros(6)
# The menagerie "home" keyframe, folded up and back.
_START_JOINTS = np.array([0.0, 1.047, 1.047, 0.0, 0.0, 0.0])
_OPEN_GRIP = 0.0  # positronic grip convention: 0 is open
_CONTROL_HZ = 100
# The vendor's observation contract
_JOINT_POS, _JOINT_VEL, _GRIPPER_POS = 'joint_pos', 'joint_vel', 'gripper_pos'
_TEMP_MOS, _TEMP_ROTOR = 'temp_mos', 'temp_rotor'  # in C per motor, from a hardware chain with its temp_record_flag
# rules-allow: stranded-definition — the vendor's observation contract keeps each i2rt key in this block
_GRIPPER_EFF = 'gripper_eff'  # the torque in Nm that the gripper motor reads, from i2rt's hardware and sim chains
_JOINT_LIMITS = 'joint_limits'  # the arm's (lower, upper) per joint in the vendor's get_robot_info()
_GRAVITY_COMP_FACTOR = 'gravity_comp_factor'  # the factor per motor that the chain runs, in get_robot_info()
# The Coulomb friction per motor that the chain adds, and whether it adds it, in get_robot_info()
_COULOMB_FRICTION, _USE_COULOMB_FRICTION = 'coulomb_friction', 'use_coulomb_friction'
_COULOMB_FRICTION_FADE = 'coulomb_friction_fade'  # the FrictionFade that _fade_coulomb_friction adds to that report
_LIMIT_GRIPPER_EFFORT = 'limit_gripper_effort'  # the force limit of i2rt's gripper force limiter, in get_robot_info()
_YAM_EXTRA_HINT = 'Re-run with the yam extra:\n  uv run --locked --extra yam ...\n'
_LOOP_STOPPED = 'the control loop of the chain stopped, so its motors take no commands'
_MOTORS_SILENT = 'the motors stopped answering, so the control loop of the chain stopped'
_SILENT_MOTOR_ERROR = 'fail to communicate with the motor'  # i2rt/motor_drivers/can_interface.py:71
_RELEASED_UNPARKED = f'Releasing the arm with no park and no hold: {_LOOP_STOPPED}'
_POWERED_OFF = 'the YAM arm is parked with its motors off while its power_off input is on'
_WORDS = StopWords('The YAM arm', 'powers off', _POWERED_OFF)


class ChainFault(RuntimeError):
    """A call into the i2rt chain that raised, or a reading that ends the run of the chain: its control loop stopped,
    or a motor is too hot."""


class ChainStopped(ChainFault):
    """A reading from a chain whose control loop stopped because its motors stopped answering. ``link`` names the CAN
    link of the chain, such as ``can_follower_l``: a reset of the CAN board of the arm takes it. ``kind`` tells why,
    once the driver read the link after the stop; None before.

    The arguments are ``(message, link, kind)``: the error crosses a process boundary, and pickle builds it again from
    them.
    """

    def __init__(self, message: str, link: str, kind: chain_log.ChainStopKind | None = None):
        super().__init__(message, link, kind)
        self.link = link
        self.kind = kind

    def __str__(self) -> str:
        return self.args[0]


class MotorsHot(ChainFault, Overheat):
    """A reading with a motor at a stop level of the ``HeatLimits``, or at the resume level at an open of the chain or
    at a ready or a recover call."""


# What the fault of a ``ChainStopped`` asks for, by its kind
_STOP_ADVICE = {
    None: 'In a few seconds, the driver reads its CAN link and tells the cause',
    chain_log.ChainStopKind.NO_ACK: 'Its CAN bus works again (NO_ACK), so the motors have power. Start the run again',
    chain_log.ChainStopKind.SILENT_BOARD: (
        'Its CAN board sends nothing and holds frames: the motors have no power, or the board hangs. Make sure that '
        'the power of the arm is on. If it is, re-plug the USB cable of its CAN board. Then start the run again'
    ),
    chain_log.ChainStopKind.UNEXPLAINED: (
        'Its CAN link tells no cause. Make sure that the power of the arm is on. Then start the run again'
    ),
}


def _chain_fault(exc: Exception) -> DeviceFault:
    """The ``DeviceFault`` for ``exc``: E_STOP for a ``ChainStopped``, OVERHEAT for a ``MotorsHot``, else ARM."""
    if isinstance(exc, ChainStopped):
        # A YAM arm has no e-stop. E_STOP is the kind for an arm that fell: the episode ends at once, no command
        # follows, and its record stays.
        message = f'The YAM arm stopped: {exc}. {_STOP_ADVICE[exc.kind]}'
        return device_fault(exc, FaultKind.E_STOP, message)
    if isinstance(exc, MotorsHot):
        return overheat_fault(_WORDS, exc)
    return device_fault(exc, FaultKind.ARM, f'The YAM arm is lost: {exc}' if isinstance(exc, ChainFault) else '')


@contextlib.contextmanager
def _chain_call() -> Iterator[None]:
    """Raise what the block raises as a ``ChainFault``: i2rt names no exception of its own."""
    try:
        yield
    except Exception as exc:
        raise ChainFault(f'the chain failed: {exc}') from exc


class _JointSpeeds(Protocol):
    vel: np.ndarray  # rad/s per motor


@runtime_checkable
class _FrictionLoop(Protocol):
    """What the friction fade reads, writes and wraps on i2rt's hardware chain, ``MotorChainRobot``: each ``update``
    runs one cycle of its control loop and adds ``_coulomb_friction * sign(_joint_state.vel)``.

    HACK: these members are private to i2rt, which has no setting for a fade.
    """

    _coulomb_friction: np.ndarray
    _joint_state: _JointSpeeds
    update: Callable[[], None]
    get_robot_info: Callable[[], dict[str, Any]]


def _fade_coulomb_friction(chain: object, fade: FrictionFade) -> None:
    """Scale the Coulomb friction of the hardware ``chain`` by ``fade.share`` of the speed of each joint, before each
    ``update``. ``get_robot_info`` reports the full friction and the fade. Only the thread that runs ``update`` writes
    the speed, so i2rt reads the speed that the scale used.

    The scaled friction also goes in before the wrapper: i2rt's control thread can be in an ``update`` that started
    before the wrapper and reads the flag after the caller turns it on. A chain that lacks a member of
    ``_FrictionLoop`` or its speed reading raises before anything changes, so it fails the connect and not that thread.
    """
    if not isinstance(chain, _FrictionLoop):
        raise TypeError(f'{type(chain).__name__} lacks a member of _FrictionLoop, which the friction fade needs')
    friction = np.array(chain._coulomb_friction, np.float64)
    update, robot_info = chain.update, chain.get_robot_info

    def faded_friction() -> np.ndarray:
        return friction * fade.share(chain._joint_state.vel)

    chain._coulomb_friction = faded_friction()

    def faded_update() -> None:
        chain._coulomb_friction = faded_friction()
        update()

    chain.update = faded_update
    chain.get_robot_info = lambda: {**robot_info(), _COULOMB_FRICTION: friction.copy(), _COULOMB_FRICTION_FADE: fade}


def _set_coulomb_friction(chain: Any, compensation: Compensation, sim: bool) -> None:
    """Set the Coulomb friction of ``compensation`` on ``chain``, which i2rt opened with the flag off. The values and
    the fade go in before the flag, so the control loop of the chain never runs the values of i2rt's arm config or a
    friction without the fade. i2rt's sim chain adds no friction, so it gets no fade.

    HACK: i2rt's get_yam_robot takes the flag but reads the values only from its arm config.
    """
    if compensation.coulomb_friction is not None:
        # The gripper motor gets no friction
        chain._coulomb_friction = np.append(np.asarray(compensation.coulomb_friction, np.float64), 0.0)
    fade = compensation.coulomb_friction_fade
    if compensation.use_coulomb_friction and fade is not None and not sim:
        _fade_coulomb_friction(chain, fade)
    chain.use_coulomb_friction = compensation.use_coulomb_friction


class _JointReadings(_JointSpeeds, Protocol):
    pos: np.ndarray  # per motor; the gripper reads 0 closed and 1 open
    eff: np.ndarray  # Nm per motor


class _JointTargets(Protocol):
    pos: np.ndarray  # per motor, in motor radians


class _MotorSpace(Protocol):
    """i2rt's ``JointMapper``: it turns the readings of the gripper into motor radians."""

    def to_robot_joint_pos_space(self, command_joint_pos: np.ndarray) -> np.ndarray: ...

    def to_robot_joint_vel_space(self, command_joint_vel: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class _GripperLoop(Protocol):
    """What the gripper force cap and the grasp read and wrap on i2rt's hardware chain, ``MotorChainRobot``: each
    ``update`` ends in ``_update_joint_state(motor_torques, joint_commands)``, which sends each motor its torque and its
    P-D command. The gripper force limiter of i2rt sets the gripper target and ``_last_gripper_command_qpos`` before
    that call. ``_commands`` holds the targets of the last command, under ``_command_lock``.

    HACK: these members are private to i2rt, which takes a gripper force limit only when it opens the chain.
    """

    _joint_state: _JointReadings
    _last_gripper_command_qpos: float
    _commands: _JointTargets
    _command_lock: threading.Lock
    remapper: _MotorSpace
    _update_joint_state: Callable[..., None]


# The gripper of i2rt's hardware chain in get_robot_info(): its motor, its (closed, open) motor positions, and the
# gripper and arm types that select the settings of its gripper force limiter
_GRIPPER_INDEX, _GRIPPER_LIMITS = 'gripper_index', 'gripper_limits'
_GRIPPER_TYPE, _ARM_TYPE = 'gripper_type', 'arm_type'
# The torque that i2rt's gripper force limiter adds against the friction of a stalled gripper (i2rt robots/utils.py:648)
_GRIPPER_FRICTION_NM = 0.3


def _limit_gripper(
    chain: Any,
    grasp_tuning: GraspTuning | None,
    cap_n: Callable[[], float | None],
    now: Callable[[], float] = time.monotonic,
) -> None:
    """Limit the closing torque that the P-D loop of the gripper motor asks for, in each ``update`` of i2rt's hardware
    ``chain``, after its gripper force limiter. The force cap is the torque at which that limiter holds a stalled
    gripper with ``cap_n()`` newtons; None sets no cap. With no ``grasp_tuning``, the cap acts at all times. With one,
    a ``Grasp`` on the clock ``now`` sets the gripper target while the commanded grip closes the gripper: it limits the
    close rate, and caps the torque as ``Grasp.target`` states. It holds with the force cap, or with the force limit of
    i2rt's limiter where that is lower or there is no cap. The arm motors and an opening gripper keep the commands of
    i2rt.

    The control thread of i2rt calls ``cap_n`` and ``now`` once per update. A chain that reports no gripper force
    limit, such as i2rt's sim chain, has no limiter and keeps the commands of i2rt. A chain that lacks a member of
    ``_GripperLoop`` raises before anything changes.
    """
    with _chain_call():
        info = chain.get_robot_info()
    if _LIMIT_GRIPPER_EFFORT not in info:
        return
    if not isinstance(chain, _GripperLoop):
        raise TypeError(
            f'{type(chain).__name__} lacks a member of _GripperLoop, which the gripper force cap and the grasp need'
        )
    gripper, (closed, opened) = info[_GRIPPER_INDEX], info[_GRIPPER_LIMITS]
    closing = np.sign(closed - opened)  # the sign of a closing move in motor radians
    grasp = None if grasp_tuning is None else Grasp(grasp_tuning, closing, abs(opened - closed))
    *_, force_to_torque = info[_GRIPPER_TYPE].get_gripper_limiter_params(info[_ARM_TYPE])
    stall_limit_n = info[_LIMIT_GRIPPER_EFFORT] if info[_LIMIT_GRIPPER_EFFORT] > 0 else None  # None: the limiter is off
    send = chain._update_joint_state

    def stall_torque_nm(newtons: float | None, q: float) -> float | None:
        """The torque at which i2rt's limiter holds a stalled gripper at ``q`` with ``newtons``; None for None."""
        if newtons is None:
            return None
        return force_to_torque(gripper_force=newtons, current_angle=q) + _GRIPPER_FRICTION_NM

    def capped_send(motor_torques: np.ndarray, joint_commands: Any, *args: Any) -> None:
        readings, request, kp = chain._joint_state, joint_commands.pos[gripper], joint_commands.kp[gripper]
        q = float(chain.remapper.to_robot_joint_pos_space(readings.pos)[gripper])
        dq = float(chain.remapper.to_robot_joint_vel_space(readings.vel)[gripper])
        newtons = cap_n()
        feedforward_and_damping = motor_torques[gripper] + joint_commands.kd[gripper] * (
            joint_commands.vel[gripper] - dq
        )
        if grasp is None:
            target = capped_target(closing, q, request, kp, feedforward_and_damping, stall_torque_nm(newtons, q))
        else:
            # The stall limiter of i2rt can send a target behind the fingers, so the grasp reads the commanded grip.
            # Atomic: i2rt writes the pos of a command whole under this lock. Held for one read of one float.
            with chain._command_lock:
                commanded = float(chain._commands.pos[gripper])
            forces = [n for n in (newtons, stall_limit_n) if n is not None]
            hold_nm = stall_torque_nm(min(forces), q) if forces else None
            effort = float(readings.eff[gripper])
            target = grasp.target(now(), q, dq, commanded, effort, kp, feedforward_and_damping, hold_nm)
            target = request if target is None else target
        if target != request:
            joint_commands.pos[gripper] = target
            chain._last_gripper_command_qpos = joint_commands.pos[gripper]  # the limiter reads the target sent
        send(motor_torques, joint_commands, *args)

    chain._update_joint_state = capped_send


def _connect(channel: str, sim: bool, compensation: Compensation):
    """Open the i2rt chain in position-PD mode; ``sim=True`` runs i2rt's own MuJoCo sim instead of hardware. A hardware
    chain logs the status of each motor at the open, a snapshot at its fault, its CAN error frames and the temperatures
    of its motors (see ``chain_log``). Each of its readings gives the temperatures of its motors."""
    # i2rt lives in the `yam` extra. Importing it here keeps the module loadable without it.
    with vendor_import('i2rt', 'YAM support', hint=_YAM_EXTRA_HINT):
        from i2rt.motor_drivers.dm_driver import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
            DMChainCanInterface,
        )
        from i2rt.robots.get_robot import get_yam_robot  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
        from i2rt.robots.utils import GripperType  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    chain_log.log_status_at_open(DMChainCanInterface)
    factor = compensation.gravity_comp_factor
    chain = get_yam_robot(
        channel,
        gripper_type=GripperType.LINEAR_4310,
        zero_gravity_mode=False,
        sim=sim,
        gravity_comp_factor=None if factor is None else np.asarray(factor, np.float64),
        ee_mass=compensation.ee_mass,
        use_coulomb_friction=False,  # _set_coulomb_friction turns it on once the values are in
    )
    motor_chain = getattr(chain, 'motor_chain', None)  # i2rt's sim chain has none
    if motor_chain is not None:
        chain_log.record_faults(motor_chain)
        chain.temp_record_flag = True  # HACK: get_yam_robot takes no temp_record_flag
    return chain


@runtime_checkable
class _ControlLoop(Protocol):
    """The CAN motor chain of i2rt, ``DMChainCanInterface``: when a call to a motor fails, its control loop sets
    ``running`` false and ends. Each cycle of the loop sends the commands with ``_set_commands``."""

    running: bool
    _set_commands: Callable[[list[Any]], list[Any]]


def _watch_for_silent_motors(loop: _ControlLoop) -> threading.Event:
    """Set the returned event when a cycle of ``loop`` raises because a motor stopped answering.

    HACK: the control loop of i2rt drops the error that stopped it, and ``_set_commands`` is private to i2rt.
    A CAN fault, a CAN board that hangs and a cut of the motor power each make the motors stop answering. The rig gives
    the driver no other sign of them.
    """
    if not isinstance(loop, _ControlLoop):
        raise TypeError(
            f'{type(loop).__name__} lacks a member of _ControlLoop, which the report of silent motors needs'
        )
    silent = threading.Event()
    set_commands = loop._set_commands

    def watched(commands: list[Any]) -> list[Any]:
        try:
            return set_commands(commands)
        except AssertionError as exc:
            if _SILENT_MOTOR_ERROR in str(exc):
                silent.set()
            raise

    loop._set_commands = watched
    return silent


@runtime_checkable
class _HardwareChain(Protocol):
    """The hardware chain of i2rt, ``MotorChainRobot``; the sim chain of i2rt has no ``motor_chain``. After the control
    loop ends, ``get_observations`` gives the last reading and ``command_joint_pos`` keeps a command that nothing
    sends. Neither one raises."""

    motor_chain: _ControlLoop


class _Search(NamedTuple):
    """A search of the postures that runs over ticks, and the arm-base target it searches for."""

    steps: Generator[int, None, np.ndarray | None]  # yields the LM steps of work of each piece; returns the answer
    target: geom.Transform3D


class _Leg(Enum):
    """The path of a turn to another posture."""

    STRAIGHT = auto()  # straight to the IK answer
    FOLDED = auto()  # back, fold, turn joint 1, unfold
    BACK = auto()  # straight back to the joints where the turn started, after the folded path stalled


@dataclass
class _Turn:
    """A turn of the arm to another posture of the followed target."""

    to: np.ndarray  # the joints of the IK answer that the arm moves to
    start: np.ndarray  # the joints sent when the turn started
    target: geom.Transform3D  # the arm-base target that ``to`` is for
    checked_at: float  # when ``to`` was last solved
    # When the turn was last checked, the joints sent then, and the joints it moved to then
    moved: tuple[float, np.ndarray, np.ndarray]
    via: list[np.ndarray] = field(default_factory=list)  # the joints that the turn passes before ``to``
    leg: _Leg = _Leg.STRAIGHT  # the path that the turn takes


@dataclass
class _Follow:
    """The state of a stream of world poses from tick to tick. Joints sent by any other command end it."""

    target: geom.Transform3D | None = None  # the arm-base target of the last step
    missing_since: float | None = None  # when the followed pose started to miss its target
    out_of_reach: bool = False  # whether `YamKinematics.reach` last found the followed target out of reach
    still_near: geom.Transform3D | None = None  # the arm-base target that the stream stays near
    still_since: float = 0.0  # since when the stream stays near ``still_near``
    commanded_at: float = -np.inf  # when the stream last sent a command
    stepped: np.ndarray = field(default_factory=lambda: np.zeros(6))  # the last joint step that the follow took
    # The move of the target in the last command: its shift and its turn from the target before. It holds over ticks
    # with no command, so that a stream slower than the control loop still moves on
    moving: np.ndarray = field(default_factory=lambda: np.zeros(6))
    stepped_with: np.ndarray = field(default_factory=lambda: np.zeros(6))  # ``moving`` in the tick of ``stepped``
    turn: _Turn | None = None
    failed: tuple[np.ndarray, geom.Transform3D] | None = None  # the goal and the arm-base target of a turn that stalled
    # The search of the postures that runs, and the arm-base target it searches for: the followed target, or the goal of
    # the turn
    search: _Search | None = None
    cut_counted: bool = False  # whether the guard counted a cut of the followed joints since the last command


class _Hold(Enum):
    """How the driver holds a YAM arm after a fall."""

    FREE = auto()  # no hold: each command moves the arm, and the shutdown parks it
    HELD = auto()  # the arm holds where it lies: only a ready or a recover call moves it, and the shutdown releases it
    LIFTING = auto()  # a ready or a recover call moves the held arm to the start pose


class _ArmHold:
    """The hold of one arm across each open of its chain. Its methods are the only changes of ``state``."""

    def __init__(self) -> None:
        self.state = _Hold.FREE

    def holds(self) -> None:
        """The open holds the arm where it lies."""
        self.state = _Hold.HELD

    def lift_starts(self) -> None:
        if self.state is _Hold.HELD:
            self.state = _Hold.LIFTING

    def lift_ends(self, *, arrived: bool) -> None:
        """A lift that arrives at the start pose frees the arm. A lift that stops short holds it where it stopped."""
        if self.state is _Hold.LIFTING:
            self.state = _Hold.FREE if arrived else _Hold.HELD

    def let_go(self) -> None:
        """The shutdown released the arm with no park: it fell, and the next open holds it whatever its pose."""
        self.state = _Hold.HELD


class _SettleReading(NamedTuple):
    """One reading of the chain after the ramp of a settle pass."""

    elapsed: float  # seconds since the pass started
    joints: np.ndarray
    on_goal: bool


class _Arm(DriverRun[command.CommandType]):
    """Control and report one YAM arm and its gripper for a driver run."""

    # A followed step that brings the tool nearer by less than this per radian of joint turn is not taken
    _MIN_PROGRESS_M_PER_RAD = 0.02
    # A followed pose this far from its target, for `StreamTuning.turn_after_s`, is checked by `YamKinematics.reach`
    _MISS_M, _MISS_RAD = 0.01, np.radians(5.0)
    # A target that stays this near one pose for _STILL_S is still: the noise of a sensor, not a move
    _STILL_M, _STILL_RAD, _STILL_S = 0.005, np.radians(2.0), 0.3
    # The nearest pose of a stream is found by this many follows at most, to keep a tick short
    _STREAM_REACH_FOLLOWS = 8
    # A turn that comes no nearer than this to its next joints in `turn_after_s` stalls. The same turn, to within
    # _FAILED_TURN_RAD, does not start again for a target within _FAILED_TURN_M and _MISS_RAD of the one it stalled for.
    _STALLED_RAD = 0.01
    # A goal of a turn solved again within this of the last one is the same goal, for the stall check
    _SAME_GOAL_RAD = 0.1
    _FAILED_TURN_RAD, _FAILED_TURN_M = 0.2, 0.05
    # A posture whose arm goes this far into the clearance of an obstacle is blocked
    _BLOCKED_M = 0.001
    # A turn to another posture ends this near its joints
    _TURNED_RAD = 1e-6
    # A turn that an obstacle stops this near its goal ends there: its fold goes back to where the turn started
    _FOLD_AFTER_RAD = 0.2
    # A target out of reach, and a hold of a blocked shutdown that keeps failing, are logged at most this often
    _LOG_EVERY_S = 5.0
    # i2rt halts the chain once a joint reads 0.1 rad past its limits (i2rt/robots/motor_chain_robot.py:254).
    _CHAIN_LIMIT_MARGIN_RAD = 0.15
    # The float error of a joint step that the guard passes whole
    _GUARD_ROUNDING_RAD = 1e-9
    # A step of a blocking move covers the real time since the last joints sent, up to this, so that a late tick keeps
    # the speed of the move. A streamed step and a servo step after a longer gap start from rest
    _MAX_CATCH_UP_S = 0.04
    # A streamed step and a servo step cover the time since the last joints sent up to this: a late tick does not catch
    # up. A tick sends at the end of its work, so a step that caught up would land just after the send of a slow tick
    _MAX_STEP_S = 1 / _CONTROL_HZ
    # The float error of a streamed step that lands on its target
    _LANDING_ROUNDING_RAD = 1e-9

    def __init__(
        self,
        vendor: Any,
        link: str,
        sync_move: pimm.calls.ControlSystemHandler[command.CommandType, MoveStatus],
        async_move: pimm.SignalReceiver[command.CommandType],
        out: pimm.SignalEmitter[SixJointState],
        grip_out: pimm.SignalEmitter[float],
        setpoint_out: pimm.SignalEmitter[Setpoint],
        base_pose: geom.Transform3D,
        should_stop: pimm.SignalReceiver,
        clock: pimm.Clock,
        park_tuning: SettleTuning,
        move_tuning: SettleTuning,
        kinematics: YamKinematics,
        state: SixJointState,
        meta_out: pimm.SignalEmitter[dict[str, Any]],
        ee_mass: float | None,
        gripper_force_cap_n: float | None,
        take_gripper_force_cap: Callable[[], float | None],
        grasp_tuning: GraspTuning | None,
        stream: StreamTuning,
        motion: Motion,
        obstacles: Obstacles,
        attachments: Sequence[Attachment],
        guard: YamGuard | None,
        arm_to_arm: ArmToArmGuard | None,
        stops: StopRule,
        hold: _ArmHold,
    ):
        super().__init__(sync_move, async_move, should_stop, clock, hz=_CONTROL_HZ)
        self.vendor = vendor
        self._link = link
        # The runtime Protocol check reads the members by name, so it runs once here and not on each tick
        self._hardware: _HardwareChain | None = vendor if isinstance(vendor, _HardwareChain) else None
        self._silent_motors = (
            threading.Event() if self._hardware is None else _watch_for_silent_motors(self._hardware.motor_chain)
        )
        self.park_tuning = park_tuning
        self.move_tuning = move_tuning
        self.out = out
        self.grip_out = grip_out
        self.setpoint_out = setpoint_out
        self.state = state
        self._base_pose = base_pose
        self._kin = kinematics
        self._shutting_down = False
        self.hold = hold
        self._refusal_logged = False  # whether the hold logged a streamed command that it drops
        self._readings_withheld = False
        self._publish_failure_logged = False
        self._setpoint: Setpoint | None = None  # None until the chain receives its first command
        self._rest = SetpointRest()
        self._measured_joints: np.ndarray | None = None  # the joints of the last reading, None until the first
        self._sent_at = 0.0
        self._stream = stream
        self.posture_turns_on = True  # whether a stream may turn the arm to another posture
        self._motion = motion
        self._obstacles = obstacles
        self._attachments = attachments
        self._obstacle_check = kinematics.obstacle_check(obstacles, base_pose, attachments) if obstacles.boxes else None
        self._follow: _Follow | None = None  # None while no stream of world poses runs
        self.servo_on = False  # whether a stream of world poses that starts runs on the servo
        self._servo_cut_counted = False  # whether the guard cut of the servo since the last command is counted
        self._warned_at = -np.inf  # when a target out of reach was last logged
        # The stream of the steps since the last send outside it: a move, a hold and a park end it at rest
        self._joint_stream: sk.GuardedStream | None = None
        self.meta_out = meta_out
        self._ee_mass = ee_mass
        self._force_cap_n = gripper_force_cap_n  # the gripper force cap in force
        self._take_gripper_force_cap = take_gripper_force_cap
        self._grasp_tuning = grasp_tuning
        self._reported_force_cap_n: float | None = None  # the gripper force cap in the last arm meta
        self._guard = guard
        self._arm_to_arm = arm_to_arm
        self._stops = stops

    @functools.cached_property
    @_chain_call()
    def _robot_info(self) -> dict[str, Any]:
        return self.vendor.get_robot_info()

    @functools.cached_property
    def _joint_range(self) -> tuple[np.ndarray, np.ndarray]:
        """The limits the chain reports, less ``_CHAIN_LIMIT_MARGIN_RAD``."""
        limits = np.asarray(self._robot_info[_JOINT_LIMITS], dtype=np.float64)
        margin = self._CHAIN_LIMIT_MARGIN_RAD
        return limits[:, 0] + margin, limits[:, 1] - margin

    def emit_meta(self) -> None:
        """Emit the settings that the chain reports it runs this arm with, and the ``ee_mass`` it was opened with, which
        it does not report. A chain with a gripper force limit runs the gripper force cap of this moment and the grasp
        tuning, and its limiter holds a stalled gripper with the force of that limit. i2rt's sim chain runs no friction
        and no gripper force limit, and reports neither. The meta names the attachments that the checks keep clear and
        the heat limits that the arm stops at, and a guard with a box adds the box."""
        self._reported_force_cap_n = self._force_cap_n
        info = self._robot_info
        meta = {
            roboarm_keys.GRAVITY_COMP_FACTOR: np.asarray(info[_GRAVITY_COMP_FACTOR], np.float64).tolist(),
            roboarm_keys.EE_MASS: self._ee_mass,
            roboarm_keys.ATTACHMENTS: [asdict(part) for part in self._attachments],
            roboarm_keys.HEAT_LIMITS: asdict(self._stops.limits),
        }
        if _LIMIT_GRIPPER_EFFORT in info:
            meta[roboarm_keys.GRIPPER_FORCE_CAP] = self._reported_force_cap_n
            meta[roboarm_keys.GRIPPER_STALL_FORCE_LIMIT] = float(info[_LIMIT_GRIPPER_EFFORT])
            tuning = self._grasp_tuning
            meta[roboarm_keys.GRIPPER_GRASP_TUNING] = None if tuning is None else asdict(tuning)
        if _USE_COULOMB_FRICTION in info:
            meta[roboarm_keys.USE_COULOMB_FRICTION] = bool(info[_USE_COULOMB_FRICTION])
            meta[roboarm_keys.COULOMB_FRICTION] = np.asarray(info[_COULOMB_FRICTION], np.float64).tolist()
            fade = info.get(_COULOMB_FRICTION_FADE)
            meta[roboarm_keys.COULOMB_FRICTION_FADE] = None if fade is None else asdict(fade)
        if self._guard is not None and (box := self._guard.bounds_meta) is not None:
            meta[roboarm_keys.WORKSPACE_BOUNDS] = box
        self.meta_out.emit(meta)

    @staticmethod
    def _temperatures(obs: dict[str, np.ndarray]) -> MotorTemperatures | None:
        """The motor temperatures of ``obs``; None for a chain that reads none, such as i2rt's sim chain."""
        return MotorTemperatures(obs[_TEMP_MOS], obs[_TEMP_ROTOR]) if _TEMP_MOS in obs else None

    def _check_stop(self, obs: dict[str, np.ndarray]) -> None:
        """Raise ``MotorsHot`` at a stop level, except in the shutdown: its park lets the motors cool."""
        if not self._shutting_down:
            self._stops.check(self._temperatures(obs))

    def observations(self) -> dict[str, np.ndarray]:
        with _chain_call():
            obs = self.vendor.get_observations()
        if self._loop_stopped():
            if self._silent_motors.is_set():
                raise ChainStopped(_MOTORS_SILENT, self._link)
            raise ChainFault(_LOOP_STOPPED)
        self._measured_joints = np.array(obs[_JOINT_POS], dtype=np.float64)  # the vendor can reuse its buffer
        self._check_stop(obs)
        return obs

    def refuse_while_hot(self) -> None:
        """Raise ``MotorsHot`` where a motor reads at or above the resume level."""
        self._stops.check_open(self._temperatures(self.observations()))

    def _loop_stopped(self) -> bool:
        return self._hardware is not None and not self._hardware.motor_chain.running

    @staticmethod
    def read_grip(obs: dict[str, np.ndarray]) -> float:
        """Convert measured open width to the closed-fraction grip convention."""
        return aperture.flip_grip(obs[_GRIPPER_POS][0])

    def publish(self, obs: dict[str, np.ndarray], status: RobotStatus | None = None) -> None:
        """Publish the measured state: ERROR after a failed move, else AVAILABLE, the setpoint once the chain received
        a command, and the arm meta when the gripper force cap changed. Each control step of each move publishes. In
        shutdown a failed publish is logged, not raised. A shutdown that withholds readings publishes nothing."""
        if self._readings_withheld:
            return
        if status is None:
            status = RobotStatus.ERROR if self.moves.errored else RobotStatus.AVAILABLE
        q = obs[_JOINT_POS]
        if self._guard is not None:
            self._guard.record_depth(q, obs[_GRIPPER_POS][0])
        report = None if self._guard is None else self._guard.report
        temperatures = self._temperatures(obs)
        effort = float(obs[_GRIPPER_EFF][0]) if _GRIPPER_EFF in obs else None
        margin = joint_limit_margin(q, *self._joint_range)
        ee_pose = self._base_pose * self._kin.fk(q)
        self.state.encode(q, obs[_JOINT_VEL], ee_pose, status, report, temperatures, effort, margin)
        # rules-allow: swallowed-error — in shutdown a failed report must not stop the park
        try:
            self.out.emit(self.state)
            self.grip_out.emit(self.read_grip(obs))
            if self._setpoint is not None:
                self.setpoint_out.emit(self._setpoint)
            if self._force_cap_n != self._reported_force_cap_n:
                self.emit_meta()
        except Exception:
            if not self._shutting_down:
                raise
            if not self._publish_failure_logged:
                self._publish_failure_logged = True
                logger.exception('Publishing the arm state failed during shutdown; the park goes on without it')

    def _send(self, joints: np.ndarray, open_width: float, goal: np.ndarray, from_servo: bool = False) -> None:
        # The control thread of the chain can take a command at once, so the newest cap goes in force first. The park on
        # shutdown keeps the cap in force.
        if not self._shutting_down:
            self._force_cap_n = self._take_gripper_force_cap()
        if self._guard is not None:
            import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

            obs = self.observations()
            read = obs[_JOINT_POS]
            sent = None if self._setpoint is None else self._setpoint.q
            if sent is not None:
                # The park presses joints 2 and 3 past the range onto their stops once the guard passes the move inside
                inside = np.clip(joints, *self._joint_range)
                opening = sk.Opening(obs[_GRIPPER_POS][0], open_width)
                guarded = self._guard.step(np.clip(sent, *self._joint_range), read, inside, 1 / _CONTROL_HZ, opening)
                joints = joints if np.allclose(guarded, inside, rtol=0.0, atol=self._GUARD_ROUNDING_RAD) else guarded
            if self._arm_to_arm is not None:
                joints = self._arm_to_arm.admit(read if sent is None else sent, read, joints, goal)
        # The time of the send is read before the chain takes the command, as each step reads the time it covers
        sent_at = self.clock.now()
        with _chain_call():
            self.vendor.command_joint_pos(np.append(joints, open_width))
        self._setpoint = Setpoint(np.array(joints, dtype=np.float64), aperture.flip_grip(open_width), from_servo)
        self._rest.sent(self._setpoint.q, sent_at)
        self._sent_at = sent_at
        self._follow = None
        # A move, a hold and a park end at rest
        self._joint_stream = None

    def rest_s(self) -> float:
        """How long the joints sent rest; 0 before the first send."""
        return self._rest.seconds(self.clock.now())

    def take_guard(self, guard: YamGuard | None) -> None:
        """Guard each command with ``guard`` from now on, and emit the arm meta with its box."""
        self._guard = guard
        self.emit_meta()

    def _since_sent(self) -> float:
        """The time since the joints sent, within one tick and ``_MAX_CATCH_UP_S``: the time the next step covers."""
        return min(max(self.clock.now() - self._sent_at, 1 / _CONTROL_HZ), self._MAX_CATCH_UP_S)

    def _command(
        self,
        joints: np.ndarray,
        grip: float,
        receipt: CommandReceipt | None,
        goal: np.ndarray | None,
        from_servo: bool = False,
    ) -> None:
        """Command the joints and the grip as ``command_target`` does, for joints that a stream or the servo already
        kept clear of the obstacles. ``from_servo`` says whether the servo sent ``joints``, as
        ``Setpoint.from_servo``."""
        self._send(joints, aperture.flip_grip(grip), joints if goal is None else goal, from_servo)
        if receipt is not None:
            receipt.applied()

    def command_target(
        self, joints: np.ndarray, grip: float, receipt: CommandReceipt | None = None, goal: np.ndarray | None = None
    ) -> None:
        """Command the joints and the grip; the vendor takes the grip as open width.

        ``receipt`` is of the command that the joints serve; it is applied once the chain takes them. The step from
        the joints sent keeps the arm clear of the obstacles, at the joints sent and at the joints read. ``goal`` is
        where the arm moves on to after ``joints``, or ``joints`` where it is None.
        """
        sent = None if self._setpoint is None else self._setpoint.q
        if self._obstacle_check is not None and sent is not None:
            joints = sent + self._kept_clear(sent, np.asarray(joints, dtype=np.float64) - sent)
        self._command(joints, grip, receipt, goal)

    def _read_joints(self) -> np.ndarray:
        """The joints of the last reading, at which the obstacle check keeps the arm clear too."""
        if self._measured_joints is None:
            raise RuntimeError('the arm keeps clear of the obstacles at the joints it reads; read them first')
        return self._measured_joints

    def _kept_clear(self, sent: np.ndarray, step: np.ndarray) -> np.ndarray:
        """The joint step nearest to ``step`` from ``sent`` that keeps each point of the arm clear of the obstacles: it
        moves toward an obstacle no faster than ``approach_rate_per_s`` times its gap. It turns no joint farther than
        ``step`` turns its farthest one, and it leaves the joint range only as far as ``step`` does."""
        if self._obstacle_check is None:
            return step
        lower, upper = self._joint_range
        low = np.minimum(lower, sent + np.minimum(step, 0.0)) - sent
        high = np.maximum(upper, sent + np.maximum(step, 0.0)) - sent
        rate = self._obstacles.approach_rate_per_s * self._since_sent()
        return self._obstacle_check.clear_step(sent, self._read_joints(), step, rate, low, high, True)

    def _rate_limits(self, speed: np.ndarray, accel: np.ndarray | float, max_dt: float) -> 'sk.RateLimits':
        """The ``speed`` and ``accel`` cap of each joint inside the joint range, for ``max_dt`` s of a step at most."""
        import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        lower, upper = self._joint_range
        each = np.ones(len(YAM_JOINT_NAMES))
        return sk.RateLimits(max_speed=speed * each, max_accel=accel * each, lower=lower, upper=upper, max_dt=max_dt)

    def _stream_limits(self, top: float | None) -> 'sk.RateLimits':
        """The caps of a streamed step: the speed and the acceleration limit of each joint, and the speed cap ``top``
        where it is given, for ``_MAX_STEP_S`` at most."""
        speed = self._motion.speed if top is None else np.minimum(self._motion.speed, top)
        return self._rate_limits(speed, self._motion.accel, self._MAX_STEP_S)

    @functools.cached_property
    def _guarded_stream(self) -> 'sk.GuardedStream':
        """The joint stream of the arm, which keeps each step clear of the obstacles. A tick later than
        ``_MAX_CATCH_UP_S`` counts as a hold, so the step after it starts from rest. The arm keeps one stream, as the
        stream takes a slow copy of the obstacle check."""
        with vendor_import('shared_kinematics', 'the YAM joint stream', hint=_YAM_EXTRA_HINT):
            import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
        check = self._obstacle_check
        obstacles = None if check is None else sk.StreamObstacles(check, self._obstacles.approach_rate_per_s)
        stream = sk.JointStream(self._stream_limits(None), rest_after=self._MAX_CATCH_UP_S)
        return sk.GuardedStream(stream, None, obstacles)

    def _stream_from(self, q: np.ndarray, at: float, speeds: np.ndarray) -> 'sk.GuardedStream':
        """The joint stream at the joints ``q`` sent at ``at`` s, at the joint ``speeds``."""
        stream = self._guarded_stream
        stream.reset(q, at, speeds)
        return stream

    @property
    def _stream_speeds(self) -> np.ndarray:
        """The joint speeds of the last streamed step: zero after a move, a hold or a park."""
        stream = self._joint_stream
        return np.zeros(len(YAM_JOINT_NAMES)) if stream is None else np.asarray(stream.speeds)

    def _blocked(self, q: np.ndarray) -> bool:
        """Whether the arm at joints ``q`` is inside the clearance of an obstacle."""
        return self._obstacle_check is not None and self._obstacle_check.least_gap(q) < -self._BLOCKED_M

    def command_step_toward(
        self, target: np.ndarray, grip: float, receipt: CommandReceipt | None = None, top: float | None = None
    ) -> None:
        """Command the grip, and the joints toward ``target`` within the speed and the acceleration limit of each joint,
        and the speed cap ``top`` where it is given, over the time since the last joints sent: ``_MAX_STEP_S`` at most,
        so a late tick does not catch up. A tick later than ``_MAX_CATCH_UP_S`` counts as a hold: the chain kept the
        joints, so the stream starts again from rest. ``receipt`` is of the command that asked for ``target``."""
        if self._setpoint is None:
            raise RuntimeError('the chain has received no joints to step from')
        now = self.clock.now()
        sent, stream = self._setpoint.q, self._joint_stream
        if stream is None:
            stream = self._stream_from(sent, self._sent_at, np.zeros(len(YAM_JOINT_NAMES)))
        moved = now > self._sent_at  # the stream takes a step only once time has passed
        joints, cut = sent, False
        if moved:
            stream.set_limits(self._stream_limits(top))
            tick = stream.tick(target, sent if self._obstacle_check is None else self._read_joints(), now)
            joints, cut = np.asarray(tick.step.q), tick.obstacle_cut
        if not cut and np.allclose(joints, target, rtol=0.0, atol=self._LANDING_ROUNDING_RAD):
            joints = target
        self._command(joints, grip, receipt, target)
        self._sent_at = now  # the next step covers the time from this one, also when this one took long to compute
        if moved:
            stream.commit(cast(Setpoint, self._setpoint).q)
        self._joint_stream = stream

    @property
    def _servo_streaming(self) -> bool:
        """Whether the servo sent the last joints."""
        return self._setpoint is not None and self._setpoint.from_servo

    @functools.cached_property
    def _servo(self) -> Servo:
        model = yam_servo_model(*self._joint_range, self._motion, self._MAX_STEP_S, self._MAX_CATCH_UP_S)
        return Servo(model, self._stream.servo)

    def _servo_kept(self, sent: np.ndarray, step: np.ndarray, speeds: np.ndarray, elapsed: float) -> np.ndarray:
        """The servo ``step`` from ``sent`` at the joint ``speeds``, of ``elapsed`` s, within the speed and the
        acceleration limit of each joint for ``_MAX_STEP_S`` at most, kept clear of the obstacles as a stream step
        is. The plan keeps the acceleration cap at each instant, but a mean speed over a short tick after a long one can
        change by more than the cap allows."""
        import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        limiter = sk.RateLimiter(self._rate_limits(self._motion.speed, self._motion.accel, self._MAX_STEP_S))
        bounds = limiter.step_bounds(sent, speeds, elapsed)
        step = np.clip(step, bounds.least, bounds.most)
        if self._obstacle_check is None:
            return step
        rate = self._obstacles.approach_rate_per_s * elapsed
        return self._obstacle_check.clear_step(sent, self._read_joints(), step, rate, bounds.least, bounds.most, False)

    def _servo_step(self, goal: geom.Transform3D, grip: float, receipt: CommandReceipt | None) -> None:
        """One tick of the servo toward the arm-base pose ``goal``. The guard cuts the joint goal of the servo, and the
        obstacle check cuts the joints sent within the acceleration cap; the servo plans on from the joints sent."""
        servo, now = self._servo, self.clock.now()
        sent = cast(Setpoint, self._setpoint).q
        if not self._servo_streaming:
            servo.start(sent, self._sent_at, self._stream_speeds)
        if receipt is not None:
            servo.aim(goal, now)
            self._servo_cut_counted = False

        def guard(start: np.ndarray, joints: np.ndarray) -> np.ndarray:
            asked = np.clip(joints, *self._joint_range)
            guarded = self._guarded(start, asked, grip, count=not self._servo_cut_counted)
            self._servo_cut_counted |= not np.array_equal(guarded, asked)
            return guarded

        out = servo.step(now, guard)
        speeds = np.zeros(len(YAM_JOINT_NAMES)) if out.stalled else self._stream_speeds
        step = self._servo_kept(sent, out.q - sent, speeds, out.elapsed) if out.elapsed > 0 else np.zeros_like(sent)
        self._command(sent + step, grip, receipt, out.goal, from_servo=True)
        taken = cast(Setpoint, self._setpoint).q
        servo.record_sent(taken, out, now)
        speeds = (taken - sent) / out.elapsed if out.elapsed > 0 else speeds
        self._joint_stream = self._stream_from(taken, now, speeds)
        self._sent_at = now

    def step_toward(
        self, goal: np.ndarray | geom.Transform3D, grip: float, receipt: CommandReceipt | None = None
    ) -> None:
        """Command the grip, and the joints toward ``goal``: joints, or an arm-base pose followed from the joints sent,
        or moved toward by the servo where ``servo_on`` was on as the stream of world poses started. ``receipt`` is of
        the command that asked for ``goal``, or None in a tick with no new command. A turn to another posture, and a
        followed pose whose target the search of the postures found out of reach, move only while commands come: they
        hold after ``StreamTuning.turn_after_s`` with no command."""
        sent = None if self._setpoint is None else self._setpoint.q
        if sent is None:
            raise RuntimeError('the chain has received no joints to step from')
        if not isinstance(goal, geom.Transform3D):
            self.command_step_toward(goal, grip, receipt)
            return
        if self._servo_streaming or (self._follow is None and self.servo_on):
            self._servo_step(goal, grip, receipt)
            return
        follow = self._follow or _Follow()
        if receipt is not None:
            follow.commanded_at = self.clock.now()
            follow.cut_counted = False
            last = follow.target or goal
            follow.moving = np.concatenate([
                goal.translation - last.translation,
                (last.rotation.inv * goal.rotation).as_rotvec,
            ])
        turn = follow.turn
        now = self.clock.now()
        # A stream that stops holds a turn and a reach toward a target out of reach: its last target is no reason to
        # swing the arm around unseen, or to move it toward a pose that it never gets to
        stopped = now - follow.commanded_at > self._stream.turn_after_s
        if turn is not None:
            if stopped:
                turn.moved = (now, sent, turn.via[0] if turn.via else turn.to)  # a held turn does not stall
            elif (to := self._turn_on(follow, turn, goal, sent)) is None:
                follow.turn = follow.search = turn = None
            else:
                turn.to = to
        if turn is None:
            joints = self._followed_joints(follow, goal, sent)  # can start a turn
            if stopped and (follow.out_of_reach or follow.turn is not None):
                joints = sent
        elif stopped:
            joints = sent
        else:
            joints = turn.via[0] if turn.via else turn.to
        follow.target = goal
        # The guard cuts the followed joints as it cuts a joint target. The follow can reach the cut ticks after the
        # command, so the first cut since each command counts
        asked = np.clip(joints, *self._joint_range)
        joints = self._guarded(sent, asked, grip, count=not follow.cut_counted)
        follow.cut_counted |= not np.array_equal(joints, asked)
        top = None if follow.turn is None else self._stream.turn_speed_rad_s
        self.command_step_toward(joints, grip, receipt, top)
        self._follow = follow

    def _followed_joints(self, follow: _Follow, target: geom.Transform3D, sent: np.ndarray) -> np.ndarray:
        joints = self._kin.follow(target, sent, *self._joint_range, self._stream.follow_iterations)
        # Near the nearest pose to a target out of reach, the steps turn the joints and bring the tool almost no
        # nearer, so the arm would keep moving after the target stops, and at full stretch a step can undo the last
        # one. Such a step is not taken once the target has stayed within the noise of a sensor for ``_STILL_S``, or
        # where it turns the joints back against the last step taken while the target moves on the same way.
        now = self.clock.now()
        if follow.still_near is None or not self._near(follow.still_near, target, self._STILL_M, self._STILL_RAD):
            follow.still_near, follow.still_since = target, now
        step = joints - sent
        undoes = float(step @ follow.stepped) < 0.0 and float(follow.moving @ follow.stepped_with) > 0.0
        if (
            follow.out_of_reach
            and self._kin.progress_per_rad(target, sent, joints) < self._MIN_PROGRESS_M_PER_RAD
            and (now - follow.still_since >= self._STILL_S or undoes)
        ):
            joints = sent
        elif np.any(step != 0.0):
            follow.stepped, follow.stepped_with = step, follow.moving
        return self._checked_reach(follow, target, sent, joints)

    def _checked_reach(
        self, follow: _Follow, target: geom.Transform3D, sent: np.ndarray, joints: np.ndarray
    ) -> np.ndarray:
        """``joints``, followed toward the arm-base ``target``, or the IK answer in another posture that the
        arm turns to. A followed pose that misses its target for ``turn_after_s`` starts a search of the postures."""
        pos, rot = self._kin.miss(target, joints)
        now = self.clock.now()
        if pos <= self._MISS_M and rot <= self._MISS_RAD:
            follow.missing_since, follow.out_of_reach, follow.search = None, False, None
            return joints
        if follow.missing_since is None:
            follow.missing_since = now
        if follow.search is not None and not self._same_target(follow.search.target, target):
            follow.search = None  # its answer turns the arm to a pose of a target gone by
        if follow.search is None and now - follow.missing_since >= self._stream.turn_after_s:
            follow.missing_since = now
            follow.search = _Search(self._posture_search(follow, target, sent, joints), target)
        answer = self._searched(follow)
        return joints if answer is None else answer

    def _searched(self, follow: _Follow) -> np.ndarray | None:
        """Run the search of the postures of ``follow`` for ``StreamTuning.search_steps_per_tick``, and return its
        answer if it ends. The budget keeps a tick from running a whole reach or IK."""
        spent = 0
        budget = self._stream.search_steps_per_tick
        # A piece of work starts only where the largest piece still fits
        while follow.search is not None and spent + FOLLOW_STEPS <= budget:
            try:
                spent += next(follow.search.steps)
            except StopIteration as done:
                follow.search = None
                return done.value
        return None

    def _same_target(self, one: geom.Transform3D, other: geom.Transform3D) -> bool:
        """Whether the arm-base targets ``one`` and ``other`` are the same to within the miss of a followed pose, so
        that an answer for one of them serves the other."""
        return self._near(one, other, self._MISS_M, self._MISS_RAD)

    @staticmethod
    def _near(one: geom.Transform3D, other: geom.Transform3D, shift_m: float, turn_rad: float) -> bool:
        """Whether the arm-base poses ``one`` and ``other`` are within ``shift_m`` and ``turn_rad`` of each other."""
        shift = float(np.linalg.norm(one.translation - other.translation))
        return shift <= shift_m and (one.rotation.inv * other.rotation).angle <= turn_rad

    def _posture_search(
        self, follow: _Follow, target: geom.Transform3D, sent: np.ndarray, joints: np.ndarray
    ) -> Generator[int, None, np.ndarray | None]:
        """Find the nearest pose to ``target`` in the posture of the followed ``joints``, and where that misses and
        posture turns are on, the IK answer in another posture. Start a turn to that answer where it costs less, and
        return it."""
        joint_range = self._joint_range
        nearest = yield from self._kin.reach_steps(target, joints, *joint_range, self._STREAM_REACH_FOLLOWS)
        if self._blocked(nearest):  # an obstacle stops the arm on its way there
            nearest = sent
        yield CHECK_STEPS
        pos, rot = self._kin.miss(target, nearest)
        follow.out_of_reach = pos > self._MISS_M or rot > self._MISS_RAD
        if not follow.out_of_reach:  # the followed joints lag the target, and catch up
            return None
        answer = None
        if self.posture_turns_on:
            answer = yield from self._kin.ik_steps(target, sent, *joint_range, accept=self._unblocked)
        turns_on = self.posture_turns_on  # the switch can go off while the search runs
        failed = follow.failed
        if (
            answer is not None
            and failed is not None
            and np.max(np.abs(answer - failed[0])) < self._FAILED_TURN_RAD
            and np.linalg.norm(target.translation - failed[1].translation) < self._FAILED_TURN_M
            and (target.rotation.inv * failed[1].rotation).angle <= self._MISS_RAD
        ):
            answer = None  # the same turn stalled for about the same target
        now = self.clock.now()
        sent = cast(Setpoint, self._setpoint).q  # the arm followed on while the search ran
        if turns_on and answer is not None and self._cost(target, answer, sent) < self._cost(target, nearest, sent):
            logger.warning(
                f'{target} is {pos * 1000:.0f} mm and {np.degrees(rot):.0f}° from the nearest pose of this posture; '
                f'turning the joints to {np.round(answer, 3)}, at most '
                f'{np.degrees(np.max(np.abs(answer - sent))):.0f}° a joint'
            )
            follow.turn = _Turn(answer, sent, target, now, (now, sent, answer))
            follow.missing_since, follow.out_of_reach = None, False
            return answer
        if now - self._warned_at >= self._LOG_EVERY_S:
            if not turns_on:
                where = 'out of reach of this posture, and posture turns are off'
            elif answer is None:
                where = 'out of reach'
            else:
                where = 'reached only in a posture that costs more to turn to'
            logger.warning(
                f'{target} is {where}; the arm reaches toward it, {pos * 1000:.0f} mm and {np.degrees(rot):.0f}° off'
            )
            self._warned_at = now
        return None

    def _turn_on(self, follow: _Follow, turn: _Turn, target: geom.Transform3D, sent: np.ndarray) -> np.ndarray | None:
        """The joints that the turn ends at, or None where it ends: it arrives, or it comes no nearer to its next joints
        for ``turn_after_s`` on its straight path, then on its folded path, then on its way back to where it started, as
        where an obstacle stops it. A goal solved again elsewhere leaves the folded path."""
        if turn.via and np.max(np.abs(sent - turn.via[0])) <= self._TURNED_RAD:
            turn.via.pop(0)
        now = self.clock.now()
        turning_to = turn.to
        ahead = turn.via[0] if turn.via else turning_to
        checked_at, checked, checked_ahead = turn.moved
        if np.max(np.abs(ahead - checked_ahead)) > self._SAME_GOAL_RAD:  # a new leg, or a goal that moved
            turn.moved = (now, sent, ahead)
        elif now - checked_at >= self._stream.turn_after_s:
            if np.max(np.abs(ahead - sent)) > np.max(np.abs(ahead - checked)) - self._STALLED_RAD:
                pos, rot = self._kin.miss(target, sent)
                if pos <= self._MISS_M and rot <= self._MISS_RAD:  # an obstacle holds it just short of its goal
                    return None
                near = np.max(np.abs(turning_to - sent)) <= self._FOLD_AFTER_RAD  # a fold costs more than it can gain
                turned_from = turn.start
                if turn.leg is _Leg.STRAIGHT and not near:  # the straight path is blocked: back, fold, turn, unfold
                    turn.via, turn.leg = self._folded_path(turned_from, turning_to), _Leg.FOLDED
                    return turning_to
                if turn.leg is _Leg.FOLDED and not near:  # the arm goes back to where it reached from before the turn
                    logger.warning(
                        f'The turn to {np.round(turning_to, 3)} stalls at {np.round(sent, 3)}; going back to '
                        f'{np.round(turned_from, 3)}'
                    )
                    follow.failed, turn.via, turn.leg = (turning_to, target), [], _Leg.BACK
                    return turned_from
                way = 'way back' if turn.leg is _Leg.BACK else 'turn'
                logger.warning(f'The {way} to {np.round(turning_to, 3)} stops at {np.round(sent, 3)}; following')
                return None
            turn.moved = (now, sent, ahead)
        if not turn.via and np.max(np.abs(sent - turning_to)) <= self._TURNED_RAD:
            return None
        if turn.leg is _Leg.BACK:  # a goal solved again can be the turn that stalled
            return turning_to
        solved = self._turn_goal(follow, turn, target)
        if turn.via and np.max(np.abs(solved - turning_to)) > self._SAME_GOAL_RAD:
            turn.via = []  # the turn goes elsewhere, as back to the posture it started from
        return solved

    # A folded turn folds the arm to joints 2 to 6 of _TUCK, which keep every point of the arm within 0.21 m of the
    # axis of joint 1
    _TUCK = np.array([1.4, 2.4, 0.0, 0.0, 0.0])

    @classmethod
    def _folded_path(cls, start: np.ndarray, answer: np.ndarray) -> list[np.ndarray]:
        """The joints that a folded turn passes: the arm goes back to the joints ``start`` where the turn started, then
        the elbow and the wrist fold, then joint 2, then joint 1 turns, and the arm unfolds, so that it sweeps near the
        base. The way back opens the gap that the straight turn closed: an arm that rests against an obstacle can come
        nearer to it as it folds. Folding the elbow first takes the arm nearer to the base."""
        return [
            start,
            np.concatenate([start[:2], cls._TUCK[1:]]),
            np.concatenate([[start[0]], cls._TUCK]),
            np.concatenate([[answer[0]], cls._TUCK]),
        ]

    def _turn_goal(self, follow: _Follow, turn: _Turn, target: geom.Transform3D) -> np.ndarray:
        """The joints that ``turn``, of ``follow``, moves to: the answer of the last search that ended, also where the
        target moved on while the search ran. A search starts for ``target`` every ``turn_after_s``, and at once
        where ``target`` left the target of that answer. Thus the turn does not wait for a moving target to stop."""
        now = self.clock.now()
        if follow.search is None and (
            now - turn.checked_at >= self._stream.turn_after_s or not self._same_target(turn.target, target)
        ):
            turn.checked_at = now
            follow.search = _Search(self._goal_search(turn, target), target)
        search = follow.search
        if search is None or (solved := self._searched(follow)) is None:
            return turn.to
        turn.target = search.target
        return solved

    def _goal_search(self, turn: _Turn, target: geom.Transform3D) -> Generator[int, None, np.ndarray]:
        """Of the IK answer for the arm-base ``target`` from the joints sent and the nearest pose of the posture that
        ``turn`` started from, the one of least cost."""
        sent = cast(Setpoint, self._setpoint).q
        joint_range = self._joint_range
        back = yield from self._kin.reach_steps(target, turn.start, *joint_range, self._STREAM_REACH_FOLLOWS)
        blocked = self._blocked(back)
        yield CHECK_STEPS
        answer = yield from self._kin.ik_steps(target, sent, *joint_range, accept=self._unblocked)
        if answer is None:  # the IK from the joints part way through the turn can miss the answer the turn goes to
            answer = turn.to
        sent = cast(Setpoint, self._setpoint).q  # the turn went on while the search ran
        if blocked:  # an obstacle stops the arm on its way back
            back = sent
        return back if self._cost(target, back, sent) <= self._cost(target, answer, sent) else answer

    def _unblocked(self, q: np.ndarray) -> bool:
        return not self._blocked(q)

    def _cost(self, target: geom.Transform3D, q: np.ndarray, sent: np.ndarray) -> float:
        """The cost of the posture ``q`` for the arm-base ``target`` from the joints ``sent``."""
        pos, rot = self._kin.miss(target, q)
        travel = float(np.max(np.abs(q - sent)))
        return pos + FOLLOW_ROT_WEIGHT * rot + self._stream.travel_cost_m_per_rad * travel

    def hold_where_it_stopped(self) -> tuple[np.ndarray, float]:
        """Hold the measured position, publish it, and return it as the target."""
        obs = self.observations()
        self._send(obs[_JOINT_POS], obs[_GRIPPER_POS][0], obs[_JOINT_POS])
        self.publish(obs)
        return np.asarray(obs[_JOINT_POS], dtype=np.float64), self.read_grip(obs)

    def holds_at_open(self, parked_within_rad: float) -> str | None:
        """Put the hold of an open in force before anything can refuse the open, and return why the arm holds: a lost
        chain let it go, or it lies away from the parking pose. None for a free arm whose joints each read within
        ``parked_within_rad`` of the parking pose. The read has no heat guard. A read that fails holds the arm, and its
        fault is raised."""
        if self.hold.state is not _Hold.FREE:
            return 'the YAM arm fell when its chain was lost, and may lie anywhere'
        try:
            with _chain_call():
                joints = self.vendor.get_observations()[_JOINT_POS]
        except ChainFault:
            self.hold.holds()
            raise
        if np.all(np.abs(joints - _PARK_JOINTS) <= parked_within_rad):
            return None
        self.hold.holds()
        return 'the YAM arm lies away from its parking pose, as after a fall'

    def hold_where_it_lies(self, why: str) -> tuple[np.ndarray, float, Exception]:
        """Hold the measured position with ERROR on the state, and return the joints and the grip to hold, with the
        reason ``why`` that the arm did not move to the start pose."""
        self.moves.errored = True
        self._refusal_logged = False
        reason = f'{why}, so it holds where it lies. A ready or a recover call moves it to the start pose'
        logger.warning(f'Holding the arm where it lies: {reason}')
        return *self.hold_where_it_stopped(), RuntimeError(reason)

    def refuse_while_it_holds(self, asked: pimm.calls.Call | command.CommandType) -> None:
        """Answer the call ``asked`` with a fault, or drop the streamed command ``asked``: an arm that holds where it
        fell moves only on a ready or a recover call. Log the first streamed command that each hold drops."""
        reason = 'the YAM arm holds where it fell, and moves only on a ready or a recover call'
        if isinstance(asked, pimm.calls.Call):
            asked.set_exception(_chain_fault(RuntimeError(reason)))
        elif not self._refusal_logged:
            self._refusal_logged = True
            logger.warning(f'{asked} not applied: {reason}')

    # A pose target with a coordinate past this in the arm-base frame is refused: the kinematics cannot take it
    _MAX_TARGET_M = 10.0

    def _check_reach(self, target: geom.Transform3D) -> None:
        """Raise ValueError where a coordinate of the finite arm-base ``target`` is past ``_MAX_TARGET_M``."""
        if np.any(np.abs(target.translation) > self._MAX_TARGET_M):
            raise ValueError(f'pose target {target} is not a finite 3D pose within {self._MAX_TARGET_M} m of the arm')

    def _ik(self, target: geom.Transform3D, q: np.ndarray) -> np.ndarray:
        """IK for the arm-base ``target``; raise ValueError where each IK answer puts the arm in an obstacle, and with
        the miss of the nearest pose in the posture of ``q`` where the IK finds no answer."""
        self._check_reach(target)
        solution = self._kin.ik(target, q, *self._joint_range, accept=self._unblocked)
        if solution is not None:
            return solution
        if self._obstacles.boxes and self._kin.ik(target, q, *self._joint_range) is not None:
            raise ValueError(f'{target} is refused: each IK answer puts the arm in an obstacle')
        pos, rot = self._kin.miss(target, self._kin.reach(target, q, *self._joint_range))
        raise ValueError(
            f'{target} has no IK answer; the nearest pose of this posture is {pos * 1000:.0f} mm and '
            f'{np.degrees(rot):.0f}° off'
        )

    def to_joints(self, cmd: command.CommandType, q: np.ndarray) -> np.ndarray:
        """The joint target of the arm-base ``cmd`` from the joints ``q``; reject an unsupported mode, a pose with no
        IK answer, and a target that is not a finite joint position."""
        # TODO: accept the modes the arm can run instead of leaving them to what a command omits. Its
        # joints are position-servoed, so `PositionControl` names the rule already running.
        command.require_native_mode(cmd, 'YAM')
        return command.joint_target(
            cmd,
            len(YAM_JOINT_NAMES),
            start_q=lambda: q,
            start_pose=lambda: self._kin.fk(q),
            ik=lambda pose: self._ik(pose, q),
        )

    def _guarded(self, q: np.ndarray, target: np.ndarray, grip: float, *, count: bool = True) -> np.ndarray:
        """``target`` inside the joint range, cut where the guard stops the straight move to it from the joints sent
        last, or from ``q`` before the first command, while the gripper moves from the measured opening to ``grip``.
        The report of the guard keeps it, and with ``count`` counts the cut."""
        target = np.clip(target, *self._joint_range)
        if self._guard is None:
            return target
        import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        start = q if self._setpoint is None else self._setpoint.q
        others = [] if self._arm_to_arm is None else self._arm_to_arm.take_other_claim()
        opening = sk.Opening(self.observations()[_GRIPPER_POS][0], aperture.flip_grip(grip))
        return self._guard.commit(start, target, others, count=count, opening=opening)

    def streamed_goal(self, cmd: command.CommandType, q: np.ndarray, grip: float) -> np.ndarray | geom.Transform3D:
        """The goal of a streamed command: joints, guarded for the gripper move to ``grip``, or an arm-base pose that
        ``step_toward`` follows. Reject one that is not a finite joint position or a finite pose."""
        command.require_native_mode(cmd, 'YAM')
        cmd = command.in_base_frame(cmd, self._base_pose)
        pose = command.pose_target(cmd, lambda: self._kin.fk(q))
        if pose is not None:
            self._check_reach(pose)
            return pose.copy()  # the driver keeps the pose it checked, whatever the sender does with its own
        asked = np.clip(self.to_joints(cmd, q), *self._joint_range)
        return self._guarded(q, asked, grip)

    def _arrived(self, obs: dict[str, np.ndarray], target: np.ndarray, grip: float, tuning: SettleTuning) -> bool:
        if not np.all(np.abs(obs[_JOINT_POS] - target) < tuning.tolerance_rad):
            return False
        return abs(self.read_grip(obs) - grip) < tuning.grip_tolerance

    def _end_at_timeout(
        self,
        obs: dict[str, np.ndarray],
        goal: np.ndarray,
        grip: float,
        window: deque[_SettleReading],
        elapsed: float,
        tuning: SettleTuning,
    ) -> MoveStatus:
        """ARRIVED, with a warning, where ``tuning.arrive_on_goal_at_timeout`` holds and the chain stayed on ``goal``
        for ``still_time_s``; else raise the ``TimeoutError``. Both name the joint that moved most in ``window``."""
        spread = np.ptp(np.stack([reading.joints for reading in window]), axis=0)
        joint = int(np.argmax(spread))
        span_s = window[-1].elapsed - window[0].elapsed
        speed = spread[joint] / span_s if span_s > 0 else 0.0
        moved = (
            f'{YAM_JOINT_NAMES[joint]} moved {spread[joint]:.4f} rad in {span_s:.3f}s ({speed:.4f} rad/s), and a still '
            f'joint moves at most {tuning.still_position_rad:.4f} rad in {tuning.still_time_s:g}s'
        )
        joint_error = np.max(np.abs(obs[_JOINT_POS] - goal))
        full_window = window[0].elapsed <= elapsed - tuning.still_time_s
        if not (tuning.arrive_on_goal_at_timeout and full_window and all(reading.on_goal for reading in window)):
            raise TimeoutError(
                f'joint error {joint_error:.4f} rad (tolerance {tuning.tolerance_rad:.4f}) after {elapsed:g}s; '
                f'target={goal}, measured={obs[_JOINT_POS]}, '
                f'max joint speed={np.max(np.abs(obs[_JOINT_VEL])):.4f} rad/s; {moved}; '
                f'grip target={grip:.3f}, measured={self.read_grip(obs):.3f}'
            )
        logger.warning(
            f'The arm is on its goal but not still after {elapsed:g}s, and the move ends: {moved}; joint error '
            f'{joint_error:.4f} rad (tolerance {tuning.tolerance_rad:.4f}), goal={goal}, measured={obs[_JOINT_POS]}'
        )
        return MoveStatus.ARRIVED

    def _ramp(
        self,
        start: np.ndarray,
        target: np.ndarray,
        grip: float,
        fraction: float,
        obs: dict[str, np.ndarray],
        receipt: CommandReceipt | None,
        speed_rad_s: float,
    ) -> None:
        """Command the point at ``fraction`` of the joint line from ``start`` to ``target``, as far as ``speed_rad_s``
        allows from the joints sent: where an obstacle held the arm back, it catches up at the speed of the ramp. A late
        tick catches up for ``_MAX_CATCH_UP_S`` at most, so that the clearance check sees a short step."""
        fraction = min(fraction, 1.0)
        point = (1 - fraction) * start + fraction * target
        sent = None if self._setpoint is None else self._setpoint.q
        if sent is not None:
            elapsed = self._since_sent()
            step, most = point - sent, speed_rad_s * elapsed * (1 + 1e-9)
            point = sent + step * min(1.0, most / max(float(np.max(np.abs(step))), 1e-12))
        self.command_target(point, grip, receipt, goal=target)
        self.publish(obs, RobotStatus.BUSY)

    def _come_to_rest(
        self,
        reference: np.ndarray,
        goal: np.ndarray,
        grip: float,
        tuning: SettleTuning,
        *,
        interrupt_on_stop: bool,
        receipt: CommandReceipt | None,
    ) -> Generator[pimm.Command, None, tuple[dict[str, np.ndarray], MoveStatus] | None]:
        """Ramp to ``reference``, wait until the chain is still, and return the reading and how the pass ended:
        ARRIVED on ``goal``, or GAVE_UP still and short of it. The ramp starts at the joints sent, which a stream
        before it brought to rest, so that no command moves the arm back to where it reads. With
        ``tuning.arrive_on_goal_at_timeout``, a chain on ``goal`` for ``still_time_s`` at the timeout arrives, still or
        not.

        The chain is still when each joint's position spans at most ``still_position_rad`` over ``still_time_s``.
        The velocity readings are not used: a real chain reports speed spikes at rest. Return None on a stop.
        """
        sent = None if self._setpoint is None else self._setpoint.q
        start = np.asarray(self.observations()[_JOINT_POS] if sent is None else sent, dtype=np.float64)
        travel_s = max(tuning.min_ramp_s, float(np.max(np.abs(reference - start))) / tuning.max_speed_rad_s)
        # When the joints sent reach ``reference``: later than ``travel_s`` where an obstacle held them back
        ramp_end_s = None
        window: deque[_SettleReading] = deque()  # the readings since the ramp ended
        started = self.clock.now()
        while True:
            if self.should_stop.value and interrupt_on_stop:
                return None
            elapsed = self.clock.now() - started
            obs = self.observations()
            sent = None if self._setpoint is None else self._setpoint.q
            behind = sent is not None and np.max(np.abs(sent - reference)) > 1e-9
            if ramp_end_s is None and elapsed >= travel_s and not behind:
                ramp_end_s = elapsed
            # An obstacle can hold the ramp back to twice its travel time
            ramp_end = min(2 * travel_s, elapsed if ramp_end_s is None else ramp_end_s)

            if elapsed >= travel_s:
                window.append(
                    _SettleReading(
                        elapsed, np.asarray(obs[_JOINT_POS], dtype=np.float64), self._arrived(obs, goal, grip, tuning)
                    )
                )
                while len(window) > 1 and window[1].elapsed <= elapsed - tuning.still_time_s:
                    window.popleft()
                if self._still(window, elapsed, tuning):
                    if all(reading.on_goal for reading in window):
                        return obs, MoveStatus.ARRIVED
                    if not window[-1].on_goal:
                        return obs, MoveStatus.GAVE_UP
            if elapsed > ramp_end + tuning.settle_timeout_s:
                return obs, self._end_at_timeout(obs, goal, grip, window, elapsed, tuning)

            self._ramp(start, reference, grip, elapsed / travel_s, obs, receipt, tuning.max_speed_rad_s)
            yield self.limiter.wait()

    @staticmethod
    def _still(window: deque[_SettleReading], elapsed: float, tuning: SettleTuning) -> bool:
        """Whether the window spans ``still_time_s`` and each joint's spread is within ``still_position_rad``."""
        if window[0].elapsed > elapsed - tuning.still_time_s:
            return False
        joints = np.stack([reading.joints for reading in window])
        return bool(np.all(np.ptp(joints, axis=0) <= tuning.still_position_rad))

    def _brake_to_rest(self, grip: float, receipt: CommandReceipt | None) -> Generator[pimm.Command, None, None]:
        """Bring a stream under the acceleration cap to rest at the joints sent, within the cap. A blocking move after
        it starts from joints the arm no longer moves away from. The first command applies ``receipt``, of that move."""
        while np.any(self._stream_speeds != 0.0):
            self.command_step_toward(cast(Setpoint, self._setpoint).q, grip, receipt)
            self.publish(self.observations(), RobotStatus.BUSY)
            yield self.limiter.wait()

    def _settle_onto(
        self,
        goal: np.ndarray,
        grip: float,
        tuning: SettleTuning,
        *,
        interrupt_on_stop: bool,
        within_joint_limits: bool,
        receipt: CommandReceipt | None = None,
    ) -> Generator[pimm.Command, None, np.ndarray | None]:
        """Settle onto ``goal`` and return the reference that holds the chain there, or None on a stop. The first
        command that reaches the chain applies ``receipt``, of the call that asked for ``goal``.

        Each pass subtracts the measured gap from the current reference. The chain gives back only part of each
        correction, so the corrections accumulate. Raise ``TimeoutError`` when the passes or the bounds run out, and
        after the first pass that rests farther from ``goal`` than a correction can close: something blocks the arm.
        A ``goal`` past the joint range counts from where the range clips it.
        """
        try:
            yield from self._brake_to_rest(grip, receipt)
            reachable = np.clip(goal, *self._joint_range) if within_joint_limits else goal.copy()
            reference = reachable
            for _ in range(tuning.attempts):
                rest = yield from self._come_to_rest(
                    reference, goal, grip, tuning, interrupt_on_stop=interrupt_on_stop, receipt=receipt
                )
                if rest is None:
                    return None
                obs, ended = rest
                if ended is MoveStatus.ARRIVED:
                    self.command_target(reference, grip, receipt)
                    self.moves.errored = False
                    return reference
                bound = tuning.max_correction_rad
                if np.any(np.abs(obs[_JOINT_POS] - reachable) >= bound + tuning.tolerance_rad):
                    raise TimeoutError(
                        f'the arm rests {np.max(np.abs(obs[_JOINT_POS] - reachable)):.4f} rad from {reachable}, '
                        f'farther than a correction of {bound:.4f} rad can close: something blocks it; '
                        f'measured={obs[_JOINT_POS]}'
                    )
                corrected = np.clip(reference - (obs[_JOINT_POS] - goal), goal - bound, goal + bound)
                if within_joint_limits:
                    corrected = np.clip(corrected, *self._joint_range)
                if np.array_equal(corrected, reference):
                    break
                reference = corrected
            obs = self.observations()
            raise TimeoutError(
                f'the arm rests {np.max(np.abs(obs[_JOINT_POS] - goal)):.4f} rad from {goal} '
                f'(tolerance {tuning.tolerance_rad:.4f}); reference={reference}, measured={obs[_JOINT_POS]}, '
                f'grip target={grip:.3f}, measured={self.read_grip(obs):.3f}'
            )
        except Exception:
            self.moves.errored = True
            raise

    def park(
        self, grip: float, *, interrupt_on_stop: bool = True
    ) -> Generator[pimm.Command, None, tuple[np.ndarray, float, Exception | None]]:
        """Settle onto the parking pose, and return the joints and grip to hold, with the failure that stopped the
        settle or None. On a failure or a stop, hold where the arm stopped. A ``ChainFault`` or a ``Stop`` is raised."""
        logger.info('Moving the arm to the parking pose')
        try:
            reference = yield from self._settle_onto(
                _PARK_JOINTS, grip, self.park_tuning, interrupt_on_stop=interrupt_on_stop, within_joint_limits=False
            )
        except (ChainFault, Stop):
            raise
        # rules-allow: swallowed-error — an arm that will not park reads ERROR; the run goes on
        except Exception as exc:
            self.moves.errored = True
            logger.error(f'The arm did not reach the parking pose: {exc}')
            return *self.hold_where_it_stopped(), exc
        if reference is None:
            return *self.hold_where_it_stopped(), None
        logger.info('Arm parked')
        self._report_parked()
        return reference, grip, None

    def _until_power_off(
        self, travel: Generator[pimm.Command, None, np.ndarray | None]
    ) -> Generator[pimm.Command, None, np.ndarray | None]:
        """Run ``travel``, and raise the ``power_off`` refusal at its first step with ``power_off`` on."""
        with contextlib.closing(travel):
            while True:
                try:
                    step = next(travel)
                except StopIteration as end:
                    return end.value
                self._stops.check_power_off()
                yield step

    def go_to_start(self) -> Generator[pimm.Command, None, tuple[np.ndarray, float, Exception | None]]:
        """Settle onto the start pose with the gripper open, and return the joints and grip to hold, with the failure
        or the stop that ended the settle, or None once the arm arrives. On a failure or a stop, hold where the arm
        stopped. A ``ChainFault`` or a ``Stop`` is raised."""
        logger.info('Moving the arm to the start pose')
        self.hold.lift_starts()
        reference = None
        # rules-allow: swallowed-error — an arm that will not reach its start pose reads ERROR; the run goes on
        try:
            travel = self._settle_onto(
                _START_JOINTS, _OPEN_GRIP, self.move_tuning, interrupt_on_stop=True, within_joint_limits=True
            )
            reference = yield from (self._until_power_off(travel) if self.hold.state is _Hold.FREE else travel)
        except (ChainFault, Stop):
            raise
        except Exception as exc:
            logger.error(f'The arm did not reach the start pose: {exc}')
            return *self.hold_where_it_stopped(), exc
        finally:
            self.hold.lift_ends(arrived=reference is not None)
        if reference is None:
            return *self.hold_where_it_stopped(), InterruptedError(
                'The driver stopped before the arm reached the start pose'
            )
        return reference, _OPEN_GRIP, None

    def _report_parked(self) -> None:
        """Publish the parked state; a failure is logged, because the park is verified already."""
        # rules-allow: swallowed-error — the park is verified; a failed report is logged
        try:
            self.publish(self.observations())
        except Exception:
            logger.exception('The arm is parked, but its state could not be published')

    def _let_go_unparked(self) -> None:
        logger.error(_RELEASED_UNPARKED)
        self.hold.let_go()

    def _block_shutdown(self, hold_target: tuple[np.ndarray, float] | None) -> Generator[pimm.Command, None, None]:
        """Hold the unparked arm at ``hold_target``, or where it stopped, until the control loop of the chain stops."""
        logger.critical('Parking failed; arm still powered. Shutdown blocked: operator assistance required.')
        failures, logged_at = 0, -np.inf
        while True:
            try:
                if hold_target is None:
                    hold_target = self.hold_where_it_stopped()
                q, grip = hold_target
                self.command_target(q, grip)
                self.publish(self.observations())
            # rules-allow: swallowed-error — a failed hold keeps the shutdown blocked, unless the loop stopped
            except Exception as exc:
                if self._loop_stopped():
                    self._let_go_unparked()
                    return
                failures += 1
                if failures == 1:
                    logger.exception('Could not hold the arm; shutdown remains blocked')
                    logged_at = self.clock.now()
                elif self.clock.now() - logged_at >= self._LOG_EVERY_S:
                    logger.error(
                        f'Could not hold the arm; shutdown remains blocked. {failures} holds failed, the last: {exc!r}'
                    )
                    logged_at = self.clock.now()
            yield self.limiter.wait()

    def shutdown(self, *, withhold_readings: bool) -> Generator[pimm.Command, None, None]:
        """Park and release a free arm. Release it with no park where the control loop of the chain stopped, or where a
        hold or a lift runs. ``withhold_readings`` keeps a fault already on the state and the grip there."""
        if self.hold.state is not _Hold.FREE:
            logger.warning('Releasing the arm with no park: it holds where it fell, and only a lift call moves it')
            self.hold.let_go()
            return
        self._shutting_down = True
        self._readings_withheld = withhold_readings

        def park() -> Generator[pimm.Command, None, Hold | None]:
            # rules-allow: swallowed-error — a failure before a verified park keeps the torque on, unless the loop stops
            try:
                grip = self.read_grip(self.observations())
                joints, grip, failure = yield from self.park(grip, interrupt_on_stop=False)
            except Exception:
                if self._loop_stopped():
                    self._let_go_unparked()
                    return None
                self.moves.errored = True
                logger.exception('Could not verify parking; keeping the arm powered')
                return lambda: self._block_shutdown(None)
            if failure is not None:
                return lambda: self._block_shutdown((joints, grip))
            if self._arm_to_arm is not None:
                self._arm_to_arm.finish()
            return None

        yield from self._stops.park_then_let_go(park)

    def _reserved(
        self, q: np.ndarray, asked: np.ndarray, target: np.ndarray
    ) -> Generator[pimm.Command, None, np.ndarray]:
        """The guarded target of a blocking move, first ``target``. With a shared space, hold still until the claim of
        the arm holds the move to it: the guard cuts a target where the claim of the other arm stops the move."""
        if self._arm_to_arm is None:
            return target
        started, timeout_s = self.clock.now(), self._arm_to_arm.shared.grant_timeout_s
        while not self.should_stop.value:
            obs = self.observations()
            sent = q if self._setpoint is None else self._setpoint.q
            self._arm_to_arm.claim_move(sent, obs[_JOINT_POS], target)
            if self._arm_to_arm.holds_move(sent, target):
                return target
            if self.clock.now() - started > timeout_s:
                raise TimeoutError(f'the other arm granted no claim of the move to {target} in {timeout_s:g}s')
            if self._setpoint is not None:
                self.command_target(self._setpoint.q, self.read_grip(obs), goal=target)
            yield self.limiter.wait()
            target = self._guarded(q, asked, _OPEN_GRIP, count=False)  # the first target of the move counted the cut
        return target

    def sync_move(
        self,
        call: pimm.calls.Call[command.CommandType, MoveStatus],
        q: np.ndarray,
        receipt: CommandReceipt | None = None,
    ) -> Generator[pimm.Command, None, tuple[np.ndarray, float]]:
        """Settle onto the call's target with the gripper open, then answer the call. On a failure or a stop, hold
        where the arm stopped. A ``ChainFault`` answers the call and is raised. A blocking move is the episode reset, so
        each episode starts with the gripper open. A target past the joint range settles at the limit, and a target
        that the guard shortens settles where the guard stops it; both answer BOUNDED. A move that fails answers with
        the ``DeviceFault`` of ``_chain_fault``, and a malformed command or a target in an obstacle with its own error.
        ``receipt`` is of ``call``."""
        target: np.ndarray | None = None  # stays None for a command that the arm never sees
        try:
            asked = self.to_joints(command.in_base_frame(call.request, self._base_pose), q)
            if self._blocked(np.clip(asked, *self._joint_range)):
                raise ValueError(f'joint target {asked} is refused: it puts the arm in an obstacle')
            # The stream comes to rest first: the guard checks the move from the joints the ramp starts at, and a hold
            # for the claim does not stop the stream at once
            yield from self._brake_to_rest(_OPEN_GRIP, receipt)
            target = self._guarded(q, asked, _OPEN_GRIP)
            target = yield from self._reserved(q, asked, target)
            reference = yield from self._settle_onto(
                target, _OPEN_GRIP, self.move_tuning, interrupt_on_stop=True, within_joint_limits=True, receipt=receipt
            )
            if reference is not None:
                self.publish(self.observations())
                call.set_result(MoveStatus.ARRIVED if np.array_equal(target, asked) else MoveStatus.BOUNDED)
                return reference, _OPEN_GRIP
        except ChainFault as exc:
            call.set_exception(_chain_fault(exc))
            raise
        except Exception as exc:
            if target is None and self._setpoint is not None:
                # The arm never saw the command: a stream at speed brakes within the cap, as before a move
                call.set_exception(exc)
                grip = self.read_grip(self.observations())
                yield from self._brake_to_rest(grip, None)
                return cast(Setpoint, self._setpoint).q, grip
            try:
                held = self.hold_where_it_stopped()
            finally:  # Answer even if reading the hold position fails.
                call.set_exception(exc if target is None else _chain_fault(exc))
            return held
        held = self.hold_where_it_stopped()
        call.set_exception(MoveAbandoned())
        return held


@contextlib.contextmanager
def _opened(vendor: Any) -> Iterator[Any]:
    """Hold the open chain. Release torque only on a normal exit, which follows a verified park or a stopped control
    loop."""
    try:
        yield vendor
    except BaseException:
        logger.critical('Driver interrupted before verified parking; leaving the motor connection open')
        raise
    else:
        try:
            vendor.zero_torque_mode()
        finally:
            try:
                vendor.close()
            finally:
                # Only after `close()`: it joins i2rt's control thread, which fails on a motor disabled under it.
                _power_off(vendor)


_POWER_OFF_ATTEMPTS = 3  # per motor; a motor can miss the first disable it is sent


def _disable_motors(interface: Any, motor_ids: list[int]) -> list[int]:
    """Disable each motor, with retries; return the motors that refused."""
    refused = []
    for motor_id in motor_ids:
        for _ in range(_POWER_OFF_ATTEMPTS):
            # rules-allow: swallowed-error — one silent motor must not leave the others enabled
            try:
                interface.motor_off(motor_id)
                break
            except Exception:
                pass
        else:
            refused.append(motor_id)
    return refused


def _power_off(vendor: Any) -> None:
    """Disable the chain's motors after ``close()``.

    A limp chain keeps its motors enabled, and each one latches an error at its command timeout. i2rt's chain
    offers no disable, so this opens its own CAN interface.
    """
    chain: Any = getattr(vendor, 'motor_chain', None)
    if chain is None or not getattr(chain, 'motor_list', None):
        return  # i2rt's own sim chain and the fakes carry no motors
    motor_ids = [motor_id for motor_id, _ in chain.motor_list]
    # Imported here for the reason `_connect` gives.
    with vendor_import('i2rt', 'YAM support', hint=_YAM_EXTRA_HINT):
        from i2rt.motor_drivers.dm_driver import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
            DMSingleMotorCanInterface,
        )
    # rules-allow: swallowed-error — the run is over; a silent chain must not hide what ended it
    try:
        interface = DMSingleMotorCanInterface(
            channel=chain.channel, control_mode=chain.motor_interface.control_mode, name='power-off'
        )
        chain_log.log_error_frames(interface, chain.channel)
        try:
            refused = _disable_motors(interface, motor_ids)
        finally:
            interface.close()
        chain_log.drain()  # the process can exit next, and the error frames of the power-off log at most 1 s later
        if refused:
            logger.warning(f'Motors {refused} stayed enabled, so they will latch their own command timeout')
    except Exception as exc:
        logger.warning(f'The chain kept its motors enabled: {exc}')


@dataclass
class _Serving:
    """What the command loop carries from one tick to the next."""

    # Joints to step toward, or an arm-base pose to follow
    goal: np.ndarray | geom.Transform3D
    grip_target: float
    # Why a start or a park did not arrive, or why the open holds the arm where it lies; None once the arm reaches the
    # start pose. While set, no idle park and no park for ``power_off`` moves the arm.
    failed_move: Exception | None
    # Counts nothing for an arm held where it lies, until a command
    idle: IdleTimer = field(default_factory=lambda: IdleTimer(None))
    parking: Generator[pimm.Command, None, tuple[np.ndarray, float, Exception | None]] | None = None


class _Lost(NamedTuple):
    """How a run of the chain ended with a fault."""

    error: DeviceFault
    diagnosis: chain_log.StopDiagnosis | None  # for a chain whose motors stopped answering


# The joint motion limits of a YAM arm on each streamed target, where the user sets none: no acceleration cap
DEFAULT_MOTION = Motion(speed=np.full(6, np.pi), accel=np.full(6, np.inf), jerk=np.full(6, 1000.0))


class Robot(ParkingArm):
    """Drives one YAM chain: FK/IK in the driver, joint-space position-PD on the arm.

    ``base_pose`` places the arm base in the world frame (identity = arm-base frame): IK targets are pulled
    back through it and the emitted ``ee_pose`` is pushed forward, so a bimanual embodiment can mount both
    arms in the training world frame. The gripper shares the CAN chain, so the arm driver carries the
    ``grip``/``target_grip``/``sync_grip`` ports (SO-101 precedent).
    """

    def __init__(
        self,
        channel: str = 'can0',
        *,
        base_pose: geom.Transform3D | None = None,
        sim: bool = False,
        compensation: Compensation = I2RT_COMPENSATION,
        park_after_idle_s: float | None = 60.0,
        park_tuning: SettleTuning = PARK_SETTLE,
        parked_within_rad: float = 0.1,
        move_tuning: SettleTuning = MOVE_SETTLE,
        grasp_tuning: GraspTuning | None = None,
        gripper_force_cap_n: float | None = None,
        stream: StreamTuning = DEFAULT_STREAM,
        motion: Motion = DEFAULT_MOTION,
        obstacles: Obstacles = NO_OBSTACLES,
        attachments: Sequence[Attachment] = (),
        box: 'sk.Box | None' = None,
        shared_space: SharedSpace | None = None,
        heat_limits: HeatLimits = DEFAULT_HEAT_LIMITS,
        connect: Callable = _connect,
    ) -> None:
        """
        :param channel: SocketCAN interface of the arm (e.g. ``can0``). Ignored in sim mode.
        :param base_pose: Arm-base mount pose in the world frame; None keeps everything in the arm-base frame.
        :param sim: Run against i2rt's own MuJoCo sim instead of hardware.
        :param compensation: The gravity model and the Coulomb friction that i2rt adds to the PD of the chain.
        :param park_after_idle_s: Park after this many seconds with no arm or gripper command while ``idle_park_on``
            is on, counted from the end of a blocking move, of the start, or of the moment ``idle_park_on`` turns on.
            None disables idle parking; the driver still parks on shutdown. An arm whose start or park did not arrive,
            or that the open holds where it lies, gets no idle park until a ready or a recover call moves it.
        :param park_tuning: How the park settles on this arm.
        :param parked_within_rad: An open of the chain moves the arm to the start pose when each joint reads within
            this of the parking pose. An arm farther off holds where it lies until a ready or a recover call.
        :param move_tuning: How a blocking ``sync_move`` settles on this arm. Streamed commands are not settled.
        :param grasp_tuning: How the gripper closes on an object on this arm. None finds no touch. With None and no
            force cap, the gripper closes at the rate of i2rt. i2rt's sim chain does not run a grasp tuning.
        :param gripper_force_cap_n: The cap in newtons on the force that the gripper closes with, until the
            ``gripper_force_cap_n`` input carries another cap. Without a ``grasp_tuning`` it acts at all times. With
            one, it acts in the launch of a close, after a touch, and while the target rests before a touch. The arm
            meta names that tuning. The cap acts at the state of the last reply, and the motor runs ahead of that
            state. So without a ``grasp_tuning``, a capped close is slower than an uncapped close, and a lower cap
            above 0 closes slower. None or 0 sets no force cap, but a ``grasp_tuning`` still caps the launch at its
            ``touch_effort_nm``. i2rt's own limiter still holds a stalled gripper with its force limit, which the arm
            meta names. With a ``grasp_tuning``, the grasp holds with that force limit where it is lower than the cap
            or there is no cap. i2rt's sim chain runs no cap.
        :param stream: How a streamed target moves this arm.
        :param motion: The speed, acceleration and jerk limit of each joint. Each step of a streamed target keeps the
            speed and the acceleration limit: a joint target, a followed pose, a turn to another posture and the servo.
            The servo keeps the jerk limit too. A blocking move and a park move at the speed of their settle tuning.
        :param obstacles: The fixed obstacles that each command to the chain keeps the arm clear of, in any move.
        :param attachments: The rigid parts fixed to the arm that its model does not hold, such as a wrist camera. The
            obstacles, the box, the self-collision clip and the claims of a shared space keep them clear, as they keep
            the arm.
        :param box: The sides of the work space in the world frame at the start; a ``set_bounds`` call gives another.
            The guard keeps each command inside them, and the links clear of each other. The arm meta carries the box.
            None runs no guard. A box needs ``shared_kinematics``; ``guard.yam_box`` sets the YAM clearances. A
            ``set_bounds`` call with no box turns the box off until the next box, or until a fault or ``power_off``
            closes the chain: the open after it guards the arm with the last box again.
        :param shared_space: How the arm shares its work space with one other arm, which ``claim`` and
            ``other_claim`` connect to. None runs no arm-to-arm guard. It needs ``shared_kinematics``, as a box does.
        :param heat_limits: The motor temperatures at which the driver parks the arm and powers it off, and opens it
            again. The state gives the temperatures of each motor. A chain that reads no temperatures, such as i2rt's
            sim chain, runs no heat guard and gives none.
        :param connect: ``(channel, sim, compensation) -> i2rt Robot`` factory; the fake-mode smoke
            injects ``_FakeYam``.
        """
        super().__init__(park_after_idle_s)
        # The cap that the control thread of the chain reads. The driver loop writes it from ``gripper_force_cap_n``.
        self._gripper_force_cap_n = self._checked_gripper_force_cap(gripper_force_cap_n)
        # The setter writes the friction on an open chain, past the length and sign checks of i2rt. So the conversion
        # it does, those checks and a check that each value is finite run here first.
        friction = compensation.coulomb_friction
        if friction is not None:
            values = np.asarray(friction, np.float64)
            if values.shape != (len(YAM_JOINT_NAMES),) or not np.all(np.isfinite(values) & (values >= 0)):
                raise ValueError(f'coulomb_friction needs one finite, non-negative value per arm joint, not {friction}')
        self._park_tuning = park_tuning
        check_finite_positive(parked_within_rad, 'parked_within_rad')
        self._parked_within_rad = parked_within_rad
        self._arm_hold = _ArmHold()  # kept across each open of the chain, as a lost chain can let the arm fall
        self._move_tuning = move_tuning
        self._grasp_tuning = grasp_tuning
        self._channel = channel
        self._base_pose = base_pose if base_pose is not None else geom.Transform3D.identity
        self._sim = sim
        self._compensation = compensation
        self._connect = connect
        if len(motion.speed) != len(YAM_JOINT_NAMES):
            raise ValueError(f'the joint motion limits need one value per arm joint, not {motion}')
        self._stream = stream
        self._motion = motion
        self._obstacles = obstacles
        self._attachments = tuple(attachments)
        self._shared_space = shared_space
        guarded = box is not None or shared_space is not None
        # The box at the start, then of each set_bounds call with a box. The run builds the guard: `World.start`
        # pickles a background control system, and a guard does not pickle
        self._guard_box = (box or yam_box([])) if guarded else None
        if self._guard_box is not None:  # refuses a bad box or attachment here, not in the background process
            YamGuard(self._guard_box, self._base_pose, self._attachments)
        self._guard: YamGuard | None = None  # the guard of the run, which `run` builds and set_bounds calls change
        self._bounds_off = False  # a set_bounds call with no box turned `_guard_box` off, until a box or a `_hold`

        self.commands = pimm.ControlSystemReceiver[command.CommandType](self)
        self.sync_move = pimm.calls.ControlSystemHandler[command.CommandType, MoveStatus](self)
        self.target_grip = pimm.ControlSystemReceiver[float](self)
        self.sync_grip = pimm.calls.ControlSystemHandler[float, MoveStatus](self)
        self.state = pimm.ControlSystemEmitter[SixJointState](self)
        self.grip = pimm.ControlSystemEmitter[float](self)
        # The joints and the grip that the driver sent to the chain last, with each state it publishes: the joints
        # after IK, and the grip before the gripper force cap of the chain
        self.setpoint = pimm.ControlSystemEmitter[Setpoint](self)
        self.robot_meta = pimm.ControlSystemEmitter[dict[str, Any]](self)
        self.arm_meta = pimm.ControlSystemEmitter[dict[str, Any]](self)
        # Gives the guard a box in the world frame at rest, and answers the hash that the arm meta carries.
        # Not subscripted: a background process cannot pickle the forward reference to `sk` in a subscript.
        self.set_bounds: pimm.calls.ControlSystemHandler[sk.Box | None, str | None] = pimm.calls.ControlSystemHandler(
            self
        )
        # The claim of this arm to the other arm of ``shared_space``, and the claim of that arm
        self.claim = pimm.ControlSystemEmitter[Claim](self)
        self.other_claim = pimm.ControlSystemReceiver[Claim](self)
        # Answers once the arm is at the start pose, and opens a lost chain first. An open that holds the arm where it
        # lies answers why. After a miss or such a hold, each call moves the arm to that pose, and fails until it is
        # there.
        self.ready = pimm.calls.ControlSystemHandler[None, None](self)
        # Answers CLEARED once the arm is at the start pose; an arm with no fault answers at once and does not move.
        self.recover = pimm.calls.ControlSystemHandler[None, RecoveryOutcome](self)
        # While True, the driver parks the arm, then closes the chain and powers off its motors, as for an overheat but
        # with no error on the state. It sends no state, refuses each move and keeps each ready or recover call. Once
        # False, it opens the chain, moves the arm to the start pose and answers those calls. An arm that does not reach
        # the parking pose stays powered where it stopped and reads ERROR.
        self.power_off = pimm.DefaultingReceiver[bool](self, default=False)
        self._stops = StopRule(_WORDS, heat_limits, self.power_off, MotorsHot, MissedPark.BLOCK)
        # Off until a message says otherwise; a stream of world poses runs on the servo where it was on as the stream
        # started (``yam/README.md``).
        self.servo_on = pimm.DefaultingReceiver[bool](self, default=False)
        # On until a message says otherwise; off, a stream keeps the arm in its posture (``yam/README.md``).
        self.posture_turns_on = pimm.DefaultingReceiver[bool](self, default=True)
        # The driver puts a new cap in force before its next command to the chain, also in a move. None or 0 sets no
        # cap. The park on shutdown does not read it.
        self.gripper_force_cap_n = pimm.DefaultingReceiver[float | None](self, default=self._gripper_force_cap_n)

    @property
    def base_pose(self) -> geom.Transform3D:
        """The arm-base mount pose in the world frame."""
        return self._base_pose

    @staticmethod
    def _checked_gripper_force_cap(cap_n: float | None) -> float | None:
        """``cap_n`` as the cap that the chain runs: None for no cap. Raises ValueError where it is no finite force."""
        if cap_n is not None:
            check_finite_nonnegative(cap_n, 'gripper_force_cap_n')
        return float(cap_n) if cap_n else None

    def _take_gripper_force_cap(self) -> float | None:
        """Read ``gripper_force_cap_n``, put its cap in force for the chain, and return the cap."""
        # One reference write: the control thread of the chain reads the old cap or the new one
        self._gripper_force_cap_n = self._checked_gripper_force_cap(self.gripper_force_cap_n.value)
        return self._gripper_force_cap_n

    @staticmethod
    @contextlib.contextmanager
    def _answer_failed_setup(asked: pimm.calls.Call | command.CommandType | None) -> Iterator[None]:
        try:
            yield
        except Exception as exc:
            if isinstance(asked, pimm.calls.Call):
                asked.set_exception(exc if isinstance(exc, PoweredOff) else _chain_fault(exc))
            raise
        except BaseException as exc:
            if isinstance(asked, pimm.calls.Call):
                asked.set_exception(exc)
            raise

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Generator[pimm.Command, None, None]:
        # Built before the chain opens, so nothing can raise between enabling the motors and the protected region.
        kinematics, state = YamKinematics(), SixJointState()
        self._guard = None if self._guard_box is None else YamGuard(self._guard_box, self._base_pose, self._attachments)
        meta = bundled_yam_model()
        yield from open_between_holds(
            lambda asked: self._drive_chain(kinematics, state, self._guard, meta, asked, should_stop, clock),
            lambda lost, asked, cool_until: self._hold(lost, asked, should_stop, clock, cool_until),
            lambda lost: lost.error,
            recheck_s=self._stops.limits.recheck_s,
            power_off=self.power_off,
            should_stop=should_stop,
            clock=clock,
        )

    def _arm_to_arm(self, guard: YamGuard | None, clock: pimm.Clock) -> ArmToArmGuard | None:
        """The arm-to-arm guard of a run of the chain; each run counts from a later time."""
        if self._shared_space is None or guard is None:
            return None
        return ArmToArmGuard(guard, self._shared_space, clock.now_ns(), self.claim, self.other_claim, clock)

    def _refuse_bounds_calls(self) -> None:
        """Answer each waiting set_bounds call with an error: it came while a blocking move ran."""
        for call in self.set_bounds.incoming():
            call.set_exception(RuntimeError('the arm takes a box only at rest, and a blocking move ran'))

    @staticmethod
    def _start_or_hold(arm: _Arm, clock: pimm.Clock, held: str | None) -> Generator[pimm.Command, None, _Serving]:
        """Move a free, parked arm to the start pose. Hold the arm where it lies until a ready or a recover call, for
        the reason ``held`` that ``_Arm.holds_at_open`` gave."""
        if held is not None:
            return _Serving(*arm.hold_where_it_lies(held))
        joints, grip, missed = yield from arm.go_to_start()
        return _Serving(joints, grip, missed, IdleTimer(clock.now()))

    def _drive_chain(
        self,
        kinematics: YamKinematics,
        state: SixJointState,
        guard: YamGuard | None,
        meta: dict[str, Any],
        asked: list[pimm.calls.Call[None, None]],
        should_stop: pimm.SignalReceiver,
        clock: pimm.Clock,
    ) -> Generator[pimm.Command, None, _Lost | None]:
        """Open the chain, set its friction, refuse it while a motor is hot, move a parked arm to the start pose or hold
        the arm where it lies (``_start_or_hold``), answer ``asked``, and serve the arm until ``should_stop``, or until
        it parks for ``power_off``. Park and release it after. ``power_off`` in the travel of a free arm to the start
        pose ends the travel: it answers ``asked``, and the arm parks.

        A ``ChainFault`` goes on the state and the grip once, before a park that publishes no readings. It answers
        ``asked`` if the start move has not ended, and comes back in the return value once the arm is parked, or
        released where the control loop of the chain stopped. For a ``ChainStopped``, the return value also carries
        the diagnosis of the stop, begun with a read of its CAN link. Any other fault is raised again.
        """
        try:
            with _chain_call():
                vendor = self._connect(self._channel, self._sim, self._compensation)
        except ChainFault as exc:
            error = self._report_lost(exc)
            for call in asked:
                call.set_exception(error)
            return _Lost(error, None)
        with _opened(vendor):
            arm = _Arm(
                vendor,
                self._channel,
                self.sync_move,
                self.commands,
                self.state,
                self.grip,
                self.setpoint,
                self._base_pose,
                should_stop,
                clock,
                self._park_tuning,
                self._move_tuning,
                kinematics,
                state,
                self.arm_meta,
                self._compensation.ee_mass,
                self._gripper_force_cap_n,
                self._take_gripper_force_cap,
                self._grasp_tuning,
                self._stream,
                self._motion,
                self._obstacles,
                self._attachments,
                guard,
                self._arm_to_arm(guard, clock),
                self._stops,
                self._arm_hold,
            )
            waiting = list(asked)  # until the start move ends
            end = yield from serve_then_park(
                self._open_and_serve(arm, vendor, meta, waiting, should_stop, clock),
                lambda kept: arm.shutdown(withhold_readings=isinstance(kept, _Lost)),
                lambda exc: self._keep_chain_fault(exc, waiting, clock),
                arm='The arm driver',
            )
        end.raise_fault()  # after `_opened` releases the parked arm
        return end.kept if isinstance(end.kept, _Lost) else None

    def _open_and_serve(
        self,
        arm: _Arm,
        vendor: Any,
        meta: dict[str, Any],
        waiting: list[pimm.calls.Call[None, None]],
        should_stop: pimm.SignalReceiver,
        clock: pimm.Clock,
    ) -> Generator[pimm.Command, None, None]:
        """Set up the open chain, move a parked arm to the start pose or hold the arm where it lies, answer ``waiting``
        and empty it, then serve the arm."""
        held = arm.holds_at_open(self._parked_within_rad)  # first: each refusal below leaves a held arm held
        _set_coulomb_friction(vendor, self._compensation, self._sim)
        _limit_gripper(vendor, self._grasp_tuning, lambda: self._gripper_force_cap_n)
        self.robot_meta.emit(meta)
        arm.emit_meta()
        arm.refuse_while_hot()
        serving = yield from self._start_or_hold(arm, clock, held)
        self._answer_start_calls(waiting, serving.failed_move)
        waiting.clear()
        self._refuse_bounds_calls()
        yield from self._serve(arm, serving, should_stop, clock)

    def _keep_chain_fault(
        self, exc: Exception, waiting: list[pimm.calls.Call[None, None]], clock: pimm.Clock
    ) -> _Lost | PoweredOff | None:
        """Keep a ``ChainFault``: put it on the state and the grip, answer ``waiting`` with it, and return its
        ``_Lost``. Keep the ``power_off`` refusal, and answer ``waiting`` with it. Answer ``waiting`` with any other
        fault and keep nothing of it, so that the run raises it again."""
        if isinstance(exc, PoweredOff):
            for call in waiting:
                call.set_exception(exc)
            return exc
        if not isinstance(exc, ChainFault):
            for call in waiting:
                call.set_exception(_chain_fault(exc))
            return None
        if not isinstance(exc, MotorsHot):  # its reason names the hot motor and its reading
            logger.exception('The chain failed during the run; parking the arm before it lets go')
        error = self._report_lost(exc)
        stopped = isinstance(exc, ChainStopped)
        lost = _Lost(error, chain_log.StopDiagnosis.begin(self._channel, clock.now()) if stopped else None)
        for call in waiting:
            call.set_exception(error)
        return lost

    @staticmethod
    def _answer_start_calls(asked: list[pimm.calls.Call[None, None]], missed: Exception | None) -> None:
        for call in asked:
            if missed is None:
                call.set_result(None)
            else:
                call.set_exception(_chain_fault(missed))

    def _report_lost(self, lost: ChainFault) -> DeviceFault:
        """Put an error for ``lost`` on the state and the grip, and return it."""
        error = _chain_fault(lost)
        logger.error(f'{error}; it holds the error until a ready or a recover call opens the chain again')
        self._emit_error(error)
        return error

    def _emit_error(self, error: DeviceFault) -> None:
        # The Message types do not name the SignalError that any message can carry.
        self.state.emit(cast(SixJointState, error))
        self.grip.emit(cast(float, error))

    def _recoveries(self) -> list[pimm.calls.Call[None, None]]:
        """The recover calls that wait, each to be answered as a ready call."""
        return [RecoveryAsReady(call) for call in self.recover.incoming()]

    def _hold(
        self,
        lost: _Lost | None,
        asked: list[pimm.calls.Call[None, None]],
        should_stop: pimm.SignalReceiver,
        clock: pimm.Clock,
        cool_until: float | None,
    ) -> Generator[pimm.Command, None, list[pimm.calls.Call[None, None]]]:
        """Keep the chain closed. Answer every move with the error of ``lost``, which is on the state and the grip
        already, or with ``_POWERED_OFF`` where there is no error. Keep ``asked`` and each ready or recover call. Once
        the diagnosis of a stop of the motors gives its kind, put an error with that kind in place of the error.

        Return those calls once ``power_off`` is off and ``cool_until`` has passed, so that hot motors stay off while
        they cool. After an error, wait for a call too. Where the world stops first, answer them with the refusal and
        return none.
        """
        if self._bounds_off:  # the open after the hold moves the arm, and no set_bounds call can reach it first
            self._take_box(self._guard_box)
            self._bounds_off = False
        error, diagnosis = (None, None) if lost is None else lost
        refusal = error if error is not None else self._stops.refusal()

        def diagnosed() -> DeviceFault | None:
            nonlocal diagnosis
            if diagnosis is None or (kind := diagnosis.poll(clock.now())) is None:
                return None
            diagnosis = None
            stopped = _chain_fault(ChainStopped(_MOTORS_SILENT, self._channel, kind))
            self._emit_error(stopped)
            return stopped

        return (
            yield from hold_off(
                refusal,
                asked,
                moves=(
                    Moves[command.CommandType](self.sync_move, self.commands),
                    Moves[float](self.sync_grip, self.target_grip),
                ),
                set_bounds=self.set_bounds,
                calls=lambda: [*self.ready.incoming(), *self._recoveries()],
                power_off=self.power_off,
                should_stop=should_stop,
                clock=clock,
                limiter=pimm.RateLimiter(clock, hz=_CONTROL_HZ),
                cool_until=cool_until,
                wait_for_call=error is not None,
                tick=diagnosed,
            )
        )

    def _take_box(self, box: 'sk.Box | None') -> None:
        """Guard the run with ``box``. None runs no guard, or a guard with no side where the arm shares its space."""
        if box is None and self._shared_space is None:
            self._guard = None
            return
        box = yam_box([]) if box is None else box
        if self._guard is None:
            self._guard = YamGuard(box, self._base_pose, self._attachments)
        else:
            self._guard.set_box(box)

    def _set_bounds(self, arm: _Arm, serving: _Serving, call: pimm.calls.Call['sk.Box | None', str | None]) -> None:
        """Give the guard the box of ``call``, emit it on ``arm_meta``, and answer its hash, or None for no side. A call
        before the joints sent rest ``BOUNDS_AT_REST_S``, in an idle park, or that the guard refuses, answers with an
        error and changes nothing. A call that comes during a blocking move gets an error when the move ends."""
        with pimm.calls.raise_to(call):
            if serving.parking is not None or arm.rest_s() < BOUNDS_AT_REST_S:
                raise RuntimeError(f'the arm takes a box only after {BOUNDS_AT_REST_S} s at rest, and it moves')
            self._take_box(call.request)
            if call.request is not None:
                self._guard_box = call.request
            self._bounds_off = call.request is None
            arm.take_guard(self._guard)
            meta = None if self._guard is None else self._guard.bounds_meta
            call.set_result(None if meta is None else meta[roboarm_keys.BOUNDS_HASH])

    def _serve(
        self, arm: _Arm, serving: _Serving, should_stop: pimm.SignalReceiver, clock: pimm.Clock
    ) -> Generator[pimm.Command, None, None]:
        """Hold the targets of ``serving``, then answer calls and commands and park when idle until ``should_stop``, or
        until the arm parks for ``power_off``."""
        try:
            with Moves[float](self.sync_grip, self.target_grip) as fingers, self._answer_failed_grip_move(fingers):
                while not should_stop.value:
                    if self.power_off.value and arm.hold.state is _Hold.FREE and serving.failed_move is None:
                        yield from self._park_for_power_off(arm, serving)
                        if serving.failed_move is None:
                            return
                    if ready := list(self.ready.incoming()):
                        yield from self._serve_start_calls(
                            arm, serving, ready, clock, move=serving.failed_move is not None
                        )
                    if recoveries := self._recoveries():
                        yield from self._serve_start_calls(arm, serving, recoveries, clock, move=arm.moves.errored)
                    for call in self.set_bounds.incoming():
                        self._set_bounds(arm, serving, call)
                    asked, receipt, q = self._take_request(arm, fingers, serving, clock)
                    taken = yield from self._dispatch(arm, serving, asked, receipt, q, clock)
                    if (step := self._advance_parking(serving)) is None:
                        arm.step_toward(serving.goal, serving.grip_target, taken)
                        # Synchronous moves can take seconds; publish a fresh observation.
                        arm.publish(arm.observations())
                        step = arm.limiter.wait()
                    fingers.answer()  # the width a settled finger move is answered with is published
                    yield step
        finally:
            if serving.parking is not None:
                serving.parking.close()

    @staticmethod
    def _park_for_power_off(arm: _Arm, serving: _Serving) -> Generator[pimm.Command, None, None]:
        """Stop an idle park and park the arm. A park that does not arrive sets ``failed_move``, and the arm holds where
        it stopped and reads ERROR."""
        if serving.parking is not None:
            serving.parking.close()
            serving.parking = None
        serving.goal, serving.grip_target, serving.failed_move = yield from arm.park(arm.read_grip(arm.observations()))
        serving.idle.parked()

    @staticmethod
    @contextlib.contextmanager
    def _answer_failed_grip_move(fingers: Moves[float]) -> Iterator[None]:
        try:
            yield
        except Exception as exc:
            fingers.fail(_chain_fault(exc))
            raise

    def _serve_start_calls(
        self, arm: _Arm, serving: _Serving, asked: list[pimm.calls.Call[None, None]], clock: pimm.Clock, *, move: bool
    ) -> Generator[pimm.Command, None, None]:
        """Answer ``asked``. Where ``move`` says so, move the arm to the start pose first, and answer with its miss.

        While a motor reads at or above the resume level, raise ``MotorsHot`` as the open of the chain does, and answer
        ``asked`` with its fault.
        """
        missed = None
        with contextlib.ExitStack() as answers:
            for call in asked:
                answers.enter_context(self._answer_failed_setup(call))
            arm.refuse_while_hot()
            if move:
                if serving.parking is not None:
                    serving.parking.close()
                    serving.parking = None
                serving.goal, serving.grip_target, serving.failed_move = yield from arm.go_to_start()
                self._refuse_bounds_calls()
                serving.idle.commanded(clock.now())
                missed = serving.failed_move
        self._answer_start_calls(asked, missed)

    def _take_request(
        self, arm: _Arm, fingers: Moves[float], serving: _Serving, clock: pimm.Clock
    ) -> tuple[pimm.calls.Call | command.CommandType | None, CommandReceipt | None, np.ndarray]:
        """Read the grip, the next request, ``idle_park_on``, ``servo_on`` and ``posture_turns_on``, and return the
        request with its receipt and the joints. A grip, a request or ``idle_park_on`` off stops an idle park."""
        asked = arm.moves.next_request()
        receipt = arm.moves.take()
        with self._answer_failed_setup(asked):
            grip = grip_setpoint(fingers, arm.read_grip(arm.observations()), clock.now())
            idle_park_off = not self.idle_park_on.value
            arm.servo_on = self.servo_on.value
            arm.posture_turns_on = self.posture_turns_on.value
            if serving.parking is not None and (grip is not None or asked is not None or idle_park_off):
                serving.parking.close()
                serving.parking = None
                serving.goal, serving.grip_target = arm.hold_where_it_stopped()
                serving.idle.commanded(clock.now())
            if grip is not None:
                serving.grip_target = grip
                serving.idle.commanded(clock.now())
            if idle_park_off:
                serving.idle.switched_off(clock.now())
            return asked, receipt, arm.observations()[_JOINT_POS]

    def _dispatch(
        self,
        arm: _Arm,
        serving: _Serving,
        asked: pimm.calls.Call | command.CommandType | None,
        receipt: CommandReceipt | None,
        q: np.ndarray,
        clock: pimm.Clock,
    ) -> Generator[pimm.Command, None, CommandReceipt | None]:
        """Run a blocking move, take a streamed target, or start an idle park where no move failed. While a hold runs,
        refuse ``asked`` and start no idle park. ``receipt`` is of ``asked``.

        Return the receipt of the streamed target taken, for the command that steps toward it; None otherwise.
        """
        taken = None
        if arm.hold.state is not _Hold.FREE:
            if asked is not None:
                arm.refuse_while_it_holds(asked)
        elif isinstance(asked, pimm.calls.Call):
            serving.goal, serving.grip_target = yield from arm.sync_move(asked, q, receipt)
            self._refuse_bounds_calls()
            serving.idle.commanded(clock.now())
        elif asked is not None:
            with log_failure(asked):
                serving.goal = arm.streamed_goal(asked, q, serving.grip_target)
                taken = receipt
            serving.idle.commanded(clock.now())
        elif serving.failed_move is None and serving.idle.due(clock.now(), self._park_after_idle_s):
            serving.parking = arm.park(arm.read_grip(arm.observations()))
            serving.idle.parked()
        return taken

    @staticmethod
    def _advance_parking(serving: _Serving) -> pimm.Command | None:
        """Step an idle park and return its command; None when no park runs."""
        if serving.parking is None:
            return None
        try:
            return next(serving.parking)
        except StopIteration as done:
            serving.goal, serving.grip_target, failure = done.value
            if failure is not None:
                serving.failed_move = failure
            serving.parking = None
            return None


class _FakeYam:
    """First-order-lag echo of the 7-DOF chain (6 joints + normalized gripper, 0=closed/1=open).

    Duck-types the slice of the runtime-checkable ``i2rt.robots.robot.Robot`` protocol the driver uses, so
    the ``--fake`` smoke runs without hardware.
    """

    def __init__(self, alpha: float = 0.3):
        self._alpha = alpha
        self._pos = np.append(np.zeros(6), 1.0)  # the arm boots with the gripper open
        self._vel = np.zeros(7)
        self.last_command: np.ndarray | None = None
        self.joint_limits = np.array([[-np.inf, np.inf]] * 6)  # the limits it reports; the echo has none
        # The compensation it reports, under i2rt's names; the echo models no gravity and no friction
        self.gravity_comp_factor = np.ones(7)
        self.use_coulomb_friction = False
        self._coulomb_friction = np.zeros(7)

    def num_dofs(self) -> int:
        return 7

    def get_robot_info(self) -> dict[str, Any]:
        return {
            _JOINT_LIMITS: self.joint_limits.copy(),
            _GRAVITY_COMP_FACTOR: self.gravity_comp_factor.copy(),
            _USE_COULOMB_FRICTION: self.use_coulomb_friction,
            _COULOMB_FRICTION: self._coulomb_friction.copy(),
        }

    def get_observations(self) -> dict[str, np.ndarray]:
        return {
            _JOINT_POS: self._pos[:6].copy(),
            _JOINT_VEL: self._vel[:6].copy(),
            _GRIPPER_POS: self._pos[6:7].copy(),
            'gripper_vel': self._vel[6:7].copy(),
        }

    def command_joint_pos(self, joint_pos: np.ndarray) -> None:
        self.last_command = np.asarray(joint_pos, dtype=np.float64).copy()
        step = self._alpha * (self.last_command - self._pos)
        self._vel = step * _CONTROL_HZ
        self._pos = self._pos + step

    def zero_torque_mode(self) -> None:
        self._vel = np.zeros(7)

    def close(self) -> None:
        pass


if __name__ == '__main__':
    import argparse
    import time

    parser = argparse.ArgumentParser(description='YAM driver smoke: drives a Cartesian square and checks round-trips.')
    parser.add_argument('--channel', default='can0')
    parser.add_argument('--fake', action='store_true', help='in-process first-order-lag echo; needs no hardware')
    parser.add_argument('--sim', action='store_true', help="i2rt's own MuJoCo sim instead of the CAN chain")
    args = parser.parse_args()

    fake = _FakeYam() if args.fake else None
    fake_connect = (lambda channel, sim, compensation: fake) if args.fake else _connect
    robot = Robot(args.channel, sim=args.sim, connect=fake_connect)

    with pimm.World() as world:
        commands = world.pair(robot.commands)
        sync_move = world.pair(robot.sync_move)
        target_grip = world.pair(robot.target_grip)
        state = world.pair(robot.state)
        grip = world.pair(robot.grip)

        loop = world.start([robot])

        def pump(seconds: float):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                if world.should_stop:
                    raise SystemExit('The World stopped before the smoke finished')
                cmd = next(loop)
                time.sleep(cmd.seconds if isinstance(cmd, pimm.Sleep) else 0)

        pump(0.1)
        while state.read() is None or state.value.status == RobotStatus.BUSY:
            pump(0.1)  # the opening move ramps the arm to the start pose over a few seconds
        assert state.value.status == RobotStatus.AVAILABLE, state.value.status

        kin = YamKinematics()

        if fake is not None:
            # State round-trip: the chain at its start pose comes back through the driver's FK.
            assert np.allclose(state.value.q, _START_JOINTS, atol=MOVE_SETTLE.tolerance_rad), state.value.q
            start_err = np.linalg.norm(state.value.ee_pose.translation - kin.fk(_START_JOINTS).translation)
            assert start_err < 0.02, start_err

            # Grip round-trip: polarity inverted on the way out (command) and on the way back (observation).
            target_grip.emit(0.8)
            pump(0.5)
            assert fake.last_command is not None
            assert abs(fake.last_command[6] - 0.2) < 1e-6, fake.last_command  # positronic 0.8 closed -> chain 0.2
            assert abs(grip.value - 0.8) < 0.02, grip.value
            target_grip.emit(0.0)
            pump(0.5)
            assert abs(fake.last_command[6] - 1.0) < 1e-6, fake.last_command
            assert abs(grip.value) < 0.02, grip.value

        reach_q = np.array([0.0, 1.2, 1.2, 0.0, 0.6, 0.0])
        answer = sync_move(command.JointPosition(reach_q))
        for _ in range(100):
            if answer.done():
                break
            pump(0.1)
        answer.result()
        if fake is not None:
            assert np.allclose(state.value.q, reach_q, atol=MOVE_SETTLE.tolerance_rad), state.value.q

        # Then a Cartesian square through the driver's IK, commanded rather than asked for. The square sits
        # well inside the reach envelope, at the unfolded posture's wrist orientation.

        center = geom.Transform3D(np.array([0.30, 0.05, 0.20]), state.value.ee_pose.rotation)
        print(f'Square center: {center}')
        square = [(0.0, 0.05, 0.0), (0.0, 0.05, 0.05), (0.0, -0.05, 0.05), (0.0, -0.05, 0.0), (0.0, 0.0, 0.0)]
        for offset in square:
            target = geom.Transform3D(center.translation + np.asarray(offset), center.rotation)
            solution = kin.ik(target, state.value.q, kin.lower, kin.upper)
            assert solution is not None, f'IK failed for {target}'
            ik_err = np.linalg.norm(kin.fk(solution).translation - target.translation)
            assert ik_err < 5e-3, ik_err  # FK↔IK consistency
            commands.emit(command.CartesianPosition(target))
            pump(0.7)
            reached = np.linalg.norm(state.value.ee_pose.translation - target.translation)
            print(f'Moved to {target.translation}, error {reached * 1000:.2f} mm')
            if fake is not None:
                assert reached < 5e-3, reached

        print('YAM driver smoke passed')
