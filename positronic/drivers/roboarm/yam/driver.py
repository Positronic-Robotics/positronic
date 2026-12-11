"""Driver for the real i2rt YAM arm: one CAN chain with six joints and the gripper.

The driver solves FK/IK with ``kinematics.YamKinematics`` on the vendored MJCF at ``GRIPPER_SITE``.
The chain reads the gripper as 0=closed/1=open, the inverse of positronic's grip.

Check on the rig after bring-up: the CAN interface (``ip link set can0 up type can bitrate 1000000``), motor
zero calibration, kp/kd gains, the gravity and friction compensation each joint needs (``Compensation``), gripper
polarity, joint ranges, the mount pose (``base_pose``), teleop latency, the arm going limp on close
(``zero_torque_mode``), and an e-stop press that makes the motors stop answering (``ChainStopped``).
"""

import contextlib
import functools
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Iterator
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
    RecoveryOutcome,
    grip_setpoint,
    log_failure,
)
from positronic.utils import check_finite_nonnegative, check_finite_positive

from .. import MotorTemperatures, RobotStatus, Setpoint, command
from .. import keys as roboarm_keys
from ..models import YAM_JOINT_NAMES, bundled_yam_model
from ..obstacles import NO_OBSTACLES, Obstacles, bounded_step, box_distances
from . import chain_log
from .arm_to_arm import Claim
from .compensation import I2RT_COMPENSATION, Compensation, FrictionFade
from .grasp import Grasp, GraspTuning, capped_target
from .guard import ArmToArmGuard, SharedSpace, YamGuard, yam_box
from .heat import DEFAULT_HEAT_LIMITS, HeatLimits
from .kinematics import CHECK_STEPS, FOLLOW_ROT_WEIGHT, FOLLOW_STEPS, YamKinematics
from .settle import MOVE_SETTLE, PARK_SETTLE, SettleTuning
from .state import YamState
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
_JOINT_LIMITS = 'joint_limits'  # the arm's (lower, upper) per joint in the vendor's get_robot_info()
_GRAVITY_COMP_FACTOR = 'gravity_comp_factor'  # the factor per motor that the chain runs, in get_robot_info()
# The Coulomb friction per motor that the chain adds, and whether it adds it, in get_robot_info()
_COULOMB_FRICTION, _USE_COULOMB_FRICTION = 'coulomb_friction', 'use_coulomb_friction'
_COULOMB_FRICTION_FADE = 'coulomb_friction_fade'  # the FrictionFade that _fade_coulomb_friction adds to that report
_LIMIT_GRIPPER_EFFORT = 'limit_gripper_effort'  # the force limit of i2rt's gripper force limiter, in get_robot_info()
_YAM_EXTRA_HINT = 'Re-run with the yam extra:\n  uv run --locked --extra yam ...\n'
_LOOP_STOPPED = 'the control loop of the chain stopped, so its motors take no commands'
_MOTORS_SILENT = 'the motors stopped answering, as after an e-stop press, so the control loop of the chain stopped'
_SILENT_MOTOR_ERROR = 'fail to communicate with the motor'  # i2rt/motor_drivers/can_interface.py:71
_RELEASED_UNPARKED = f'Releasing the arm with no park and no hold: {_LOOP_STOPPED}'


class ChainFault(RuntimeError):
    """A call into the i2rt chain that raised, or a reading that ends the run of the chain: its control loop stopped,
    or a motor is too hot."""


class ChainStopped(ChainFault):
    """A reading from a chain whose control loop stopped because its motors stopped answering."""


class MotorsHot(ChainFault):
    """A reading with a motor at a stop level of the ``HeatLimits``, or at the resume level at an open of the chain or
    at a ready or a recover call."""


def _chain_fault(exc: Exception) -> DeviceFault:
    """The ``DeviceFault`` for ``exc``: E_STOP for a ``ChainStopped``, OVERHEAT for a ``MotorsHot``, else ARM."""
    if isinstance(exc, ChainStopped):
        message = f'The YAM arm stopped: {exc}. Release the e-stop, then start the run again'
        return device_fault(exc, FaultKind.E_STOP, message)
    if isinstance(exc, MotorsHot):
        return device_fault(exc, FaultKind.OVERHEAT, f'The YAM arm parks and powers off to cool: {exc}')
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
    # i2rt lives in the `yam` extra. Importing it here keeps the module, and `YamState` with it, loadable without it.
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
    The e-stop of the rig cuts the power of the motors, so a press makes them stop answering. A CAN fault does
    the same, so the driver reports it as a press too. TODO: read an e-stop input when the rig has one.
    """
    if not isinstance(loop, _ControlLoop):
        raise TypeError(f'{type(loop).__name__} lacks a member of _ControlLoop, which the e-stop report needs')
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


class _Pairs(NamedTuple):
    """Pairs of a point of the arm and an obstacle, in the world frame."""

    key: np.ndarray  # the index of the body of the point times the number of obstacles, plus the index of the obstacle
    body: np.ndarray  # the index of the body of the point in ``CLEAR_BODIES``
    point: np.ndarray  # the index of the point over the points of ``YamKinematics.clear_shapes``, in order
    box: np.ndarray  # the index of the obstacle
    gap: np.ndarray  # meters
    normal: np.ndarray  # x 3, the direction in which the gap grows
    lever: np.ndarray  # x 3, the arm from the origin of the body to the point, crossed with the normal
    pose: np.ndarray  # the index of the pose of the gap, the normal and the lever: 0 for the joints sent, 1 for read


class _Scene:
    """The bodies of the arm of ``kin`` at ``base``, and ``obstacles``, as the arrays that ``_Gaps`` reads at any
    joints."""

    def __init__(self, kin: YamKinematics, obstacles: Obstacles, base: geom.Transform3D):
        matrix = base.as_matrix
        self.kin, self.shapes, self.boxes = kin, kin.clear_shapes, obstacles.boxes
        self.rotation, self.shift = matrix[:3, :3], matrix[:3, 3]
        self.radii = np.array([s.radius_m for s in self.shapes])
        self.centers = np.array([s.center for s in self.shapes])
        self.clearance = np.array([
            obstacles.fingertip_clearance_m if s.fingertip else obstacles.link_clearance_m for s in self.shapes
        ])
        self.lower = np.array([box.lower for box in self.boxes])
        self.upper = np.array([box.upper for box in self.boxes])
        self.first = np.cumsum([0] + [len(s.points) for s in self.shapes])  # the index of the first point of a body
        self.points = np.concatenate([s.points for s in self.shapes])
        self.cover = np.concatenate([s.cover_m for s in self.shapes])


class _Gaps:
    """The gaps of the points of the arm of ``scene`` to its obstacles at joints ``q``, in the world frame. With
    ``measured`` joints, each point has a pair at ``q`` and a pair at ``measured``, and ``least`` is the smaller limit.
    A point stands for the mesh near it, so its gap is its distance less its cover and its clearance.

    A sphere around the points of each body gives a lower limit of the gaps of the body to each obstacle, ``least``,
    and of the approach of the body to each obstacle in a joint step, ``least_approach``. ``pairs`` finds the gap of
    each point of a body to an obstacle once, when it is first asked for.
    """

    # A sphere test takes each lower limit this much lower, so that a rounding error does not let it pass a point
    ROUNDING_M = 1e-9

    def __init__(self, scene: _Scene, q: np.ndarray, measured: np.ndarray | None = None):
        kin, rotation = scene.kin, scene.rotation
        self._scene, self._kin, self._rotation = scene, kin, rotation
        self._qs = [q] if measured is None else [q, measured]
        self._shapes, self._boxes = scene.shapes, scene.boxes
        frames = [kin.clear_bodies(q)] if measured is None else [kin.clear_bodies(q), kin.clear_bodies(measured)]
        self._poses = [(rotation @ f.rotations, f.origins @ rotation.T + scene.shift) for f in frames]
        self._radii, self._clearance, self._first = scene.radii, scene.clearance, scene.first
        self._lower, self._upper = scene.lower, scene.upper
        self._pairs: dict[tuple[int, int], _Pairs] = {}
        self._at: dict[int, list[np.ndarray]] = {}
        self._least_approach: dict[bytes, np.ndarray] = {}  # of each joint step asked for, by its bytes
        none = np.empty(0, dtype=int)
        self._none = _Pairs(none, none, none, none, np.empty(0), np.empty((0, 3)), np.empty((0, 3)), none)

    @functools.cached_property
    def _middles(self) -> np.ndarray:
        """The middle of the sphere of each body at each pose (poses x bodies x 3)."""
        return np.array([np.einsum('bij,bj->bi', r, self._scene.centers) + o for r, o in self._poses])

    @functools.cached_property
    def least(self) -> np.ndarray:
        """A lower limit of the gap of each body to each obstacle (bodies x obstacles), over the points of each pose."""
        distance = np.min([box_distances(c[:, None, :], self._lower, self._upper)[0] for c in self._middles], axis=0)
        return distance - (self._radii + self._clearance)[:, None]

    @functools.cached_property
    def _spheres(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The arm from the origin of each body to the middle of its sphere at each pose, and the least and the most
        coordinates of the normal of each sphere and obstacle."""
        at = self._middles
        arms = at - np.array([o for _, o in self._poses])
        # Each coordinate of the offset from an obstacle to a point of a sphere is in [low, high]. A point outside the
        # obstacle has the offset over its length as its normal; a point inside has the normal of a face.
        lower, upper = self._lower, self._upper
        near, far = at[:, :, None] - self._radii[:, None, None], at[:, :, None] + self._radii[:, None, None]
        low, high = near - np.clip(near, lower, upper), far - np.clip(far, lower, upper)
        shortest = np.linalg.norm(np.where(low > 0, low, np.minimum(high, 0.0)), axis=-1, keepdims=True)
        outside = shortest > 0
        safe = np.where(outside, shortest, 1.0)
        normal_low = np.where(outside, np.clip(np.minimum(low, 0.0) / safe, -1.0, 0.0), -1.0)
        normal_high = np.where(outside, np.clip(np.maximum(high, 0.0) / safe, 0.0, 1.0), 1.0)
        return arms, normal_low, normal_high

    @functools.cached_property
    def _jacobians(self) -> tuple[np.ndarray, np.ndarray]:
        """The Jacobians of the shift of the origin and of the turn of each body at each pose (poses x bodies x 3 x
        joints), in the world frame."""
        both = [self._kin.clear_jacobians(q) for q in self._qs]
        return np.array([self._rotation @ s for s, _ in both]), np.array([self._rotation @ t for _, t in both])

    @staticmethod
    def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """``np.cross`` of two arrays of 3D vectors (... x 3), in less time."""
        return a[..., [1, 2, 0]] * b[..., [2, 0, 1]] - a[..., [2, 0, 1]] * b[..., [1, 2, 0]]

    def least_approach(self, x: np.ndarray) -> np.ndarray:
        """A lower limit of how far the joint step ``x`` from ``q`` moves a point of each body along its normal to each
        obstacle (bodies x obstacles), over the points of each pose."""
        key = x.tobytes()
        if key not in self._least_approach:
            self._least_approach[key] = self._sphere_approach(x)
        return self._least_approach[key]

    def _sphere_approach(self, x: np.ndarray) -> np.ndarray:
        shift, turn = self._jacobians
        arms, low, high = self._spheres
        turn = turn @ x
        middle = shift @ x + self._cross(turn, arms)
        # Each coordinate of the move of a point is in the move of the middle, plus or less the radius times the
        # turn about the other two axes
        spread = self._radii[:, None] * np.sqrt(np.maximum(np.sum(turn**2, axis=-1, keepdims=True) - turn**2, 0.0))
        least, most = (middle - spread)[:, :, None], (middle + spread)[:, :, None]
        per_axis = np.minimum(np.minimum(low * least, low * most), np.minimum(high * least, high * most)).sum(axis=-1)
        farthest = np.linalg.norm(middle, axis=-1) + self._radii * np.linalg.norm(turn, axis=-1)
        return np.maximum(per_axis, -farthest[..., None]).min(axis=0)

    def pairs(self, keys: np.ndarray) -> _Pairs:
        """The pairs of each point of a body and an obstacle, for each (body, obstacle) of ``keys``, in the order of
        ``keys`` and then of the points."""
        if fresh := [(int(b), int(k)) for b, k in keys if (b, k) not in self._pairs]:
            self._pairs.update(zip(fresh, self._fresh_pairs(fresh), strict=True))
        blocks = [self._pairs[b, k] for b, k in keys] or [self._none]
        if len(blocks) == 1:
            return blocks[0]
        return _Pairs(*(np.concatenate(fields) for fields in zip(*blocks, strict=True)))

    def _fresh_pairs(self, keys: list[tuple[int, int]]) -> list[_Pairs]:
        """The pairs of each (body, obstacle) of ``keys``, found together."""
        shapes, (body, box) = self._shapes, np.array(keys).T
        sizes = [len(shapes[b].points) for b in body]
        of_point = np.repeat(np.arange(len(keys)), sizes)
        bodies, boxes = body[of_point], box[of_point]
        low, high = self._lower[boxes], self._upper[boxes]
        at = [np.concatenate(points) for points in zip(*(self._points(b) for b in body), strict=True)]
        point = np.concatenate([self._first[b] + np.arange(n) for b, n in zip(body, sizes, strict=True)])
        cover = np.concatenate([shapes[b].cover_m for b in body])
        cuts = np.cumsum(sizes)[:-1]
        # Each pose keeps clear: the step turns each by the same joints, and a step away at one can enter at the other
        of_pose = []
        for index, (points, (_, origins)) in enumerate(zip(at, self._poses, strict=True)):
            distance, normal = box_distances(points, low, high)
            found = _Pairs(
                bodies * len(self._boxes) + boxes,
                bodies,
                point,
                boxes,
                distance - cover - self._clearance[bodies],
                normal,
                self._cross(points - origins[bodies], normal),
                np.full(len(bodies), index),
            )
            of_pose.append([np.split(f, cuts) for f in found])
        return [
            _Pairs(*(np.concatenate([fields[f][k] for fields in of_pose]) for f in range(len(_Pairs._fields))))
            for k in range(len(keys))
        ]

    def _points(self, b: int) -> list[np.ndarray]:
        """The points of body ``b`` at each of the joints."""
        if b not in self._at:
            self._at[b] = [self._shapes[b].points @ r[b].T + o[b] for r, o in self._poses]
        return self._at[b]

    def gaps_of(self, pairs: _Pairs) -> np.ndarray:
        """The gap of each point and obstacle of ``pairs`` at the joints of these gaps, at the pose of the pair."""
        local, cover = self._scene.points[pairs.point], self._scene.cover[pairs.point]
        low, high = self._lower[pairs.box], self._upper[pairs.box]
        rotations, origins = (np.array(part)[pairs.pose, pairs.body] for part in zip(*self._poses, strict=True))
        distance = box_distances(np.einsum('nij,nj->ni', rotations, local) + origins, low, high)[0]
        return distance - cover - self._clearance[pairs.body]

    def approach(self, pairs: _Pairs, x: np.ndarray) -> np.ndarray:
        """How far the joint step ``x`` from ``q`` moves each point of ``pairs`` along its normal."""
        shift, turn = self._jacobians
        moves, turns = (shift @ x)[pairs.pose, pairs.body], (turn @ x)[pairs.pose, pairs.body]
        return np.einsum('ij,ij->i', pairs.normal, moves) + np.einsum('ij,ij->i', pairs.lever, turns)

    def row(self, pairs: _Pairs, i: int) -> np.ndarray:
        """The approach of pair ``i`` of ``pairs`` per joint."""
        shift, turn = self._jacobians
        at, b = pairs.pose[i], pairs.body[i]
        return pairs.normal[i] @ shift[at, b] + pairs.lever[i] @ turn[at, b]


class _Cap(NamedTuple):
    """A capped step: the joint speed sent before it and the time the step covers."""

    speed: np.ndarray
    elapsed: float


class _Arm(DriverRun[command.CommandType]):
    """Control and report one YAM arm and its gripper for a driver run."""

    # A streamed target moves the joint that travels farthest no faster than this
    _MAX_STREAMED_JOINT_SPEED_RAD_S = np.pi
    # A followed step that brings the tool nearer by less than this per radian of joint turn is not taken
    _MIN_PROGRESS_M_PER_RAD = 0.02
    # A followed pose this far from its target, for `StreamTuning.turn_after_s`, is checked by `YamKinematics.reach`
    _MISS_M, _MISS_RAD = 0.01, np.radians(5.0)
    # A target that stays this near one pose for _STILL_S is still: the noise of a sensor, not a move
    _STILL_M, _STILL_RAD, _STILL_S = 0.005, np.radians(2.0), 0.3
    # The nearest pose of a stream is found by this many follows at most, to keep a tick short
    _STREAM_REACH_FOLLOWS = 8
    # `_kept_clear` adds the pairs that a step breaks this many times, then scales the step toward rest
    _CLEAR_ROUNDS = 3
    # `_kept_clear` halves a step that curves into a clearance this many times at most, then stops the arm
    _KEPT_OUT_HALVINGS = 4
    # No point of the arm and its gripper is farther than this from a joint axis
    _REACH_M = 1.0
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
    # A target out of reach is logged at most this often
    _WARN_EVERY_S = 5.0
    # i2rt halts the chain once a joint reads 0.1 rad past its limits (i2rt/robots/motor_chain_robot.py:254).
    _CHAIN_LIMIT_MARGIN_RAD = 0.15
    # The float error of a joint step that the guard passes whole
    _GUARD_ROUNDING_RAD = 1e-9
    # A ramped step, a step of a blocking move, and a step with no acceleration cap that the obstacles check cover the
    # real time since the last joints sent, up to this, so that a late tick keeps the speed of the move
    _MAX_CATCH_UP_S = 0.04
    # The float error of a streamed step that lands on its target
    _LANDING_ROUNDING_RAD = 1e-9

    def __init__(
        self,
        vendor: Any,
        sync_move: pimm.calls.ControlSystemHandler[command.CommandType, MoveStatus],
        async_move: pimm.SignalReceiver[command.CommandType],
        out: pimm.SignalEmitter[YamState],
        grip_out: pimm.SignalEmitter[float],
        setpoint_out: pimm.SignalEmitter[Setpoint],
        base_pose: geom.Transform3D,
        should_stop: pimm.SignalReceiver,
        clock: pimm.Clock,
        park_tuning: SettleTuning,
        move_tuning: SettleTuning,
        kinematics: YamKinematics,
        state: YamState,
        meta_out: pimm.SignalEmitter[dict[str, Any]],
        ee_mass: float | None,
        gripper_force_cap_n: float | None,
        take_gripper_force_cap: Callable[[], float | None],
        grasp_tuning: GraspTuning | None,
        stream: StreamTuning,
        obstacles: Obstacles,
        guard: YamGuard | None,
        arm_to_arm: ArmToArmGuard | None,
        heat_limits: HeatLimits,
    ):
        super().__init__(sync_move, async_move, should_stop, clock, hz=_CONTROL_HZ)
        self.vendor = vendor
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
        self._readings_withheld = False
        self._publish_failure_logged = False
        self._setpoint: Setpoint | None = None  # None until the chain receives its first command
        self._measured_joints: np.ndarray | None = None  # the joints of the last reading, None until the first
        self._sent_at = 0.0
        self._stream = stream
        # Whether a followed target out of reach of the posture can turn the arm to another one. The driver loop
        # writes it from ``Robot.posture_turns_on``.
        self.posture_turns_on = True
        self._obstacles = obstacles
        self._scene = _Scene(kinematics, obstacles, base_pose)
        self._follow: _Follow | None = None  # None while no stream of world poses runs
        self._warned_at = -np.inf  # when a target out of reach was last logged
        # Whether the stream keeps the acceleration cap, from a refused or cut target or a held step until it settles
        self._ramping = False
        # Whether the last step sent was a ramped one
        self._ramped = False
        # The joint speeds of the last streamed step, which the next ramped one changes within the acceleration cap
        self._stream_speeds = np.zeros(len(YAM_JOINT_NAMES))
        self.meta_out = meta_out
        self._ee_mass = ee_mass
        self._force_cap_n = gripper_force_cap_n  # the gripper force cap in force
        self._take_gripper_force_cap = take_gripper_force_cap
        self._grasp_tuning = grasp_tuning
        self._reported_force_cap_n: float | None = None  # the gripper force cap in the last arm meta
        self._guard = guard
        self._arm_to_arm = arm_to_arm
        self._heat_limits = heat_limits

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
        and no gripper force limit, and reports neither. A guard with a box adds the box."""
        self._reported_force_cap_n = self._force_cap_n
        info = self._robot_info
        meta = {
            roboarm_keys.GRAVITY_COMP_FACTOR: np.asarray(info[_GRAVITY_COMP_FACTOR], np.float64).tolist(),
            roboarm_keys.EE_MASS: self._ee_mass,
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

    def _guard_heat(self, obs: dict[str, np.ndarray]) -> None:
        """Raise ``MotorsHot`` at a stop level, except in the shutdown: its park lets the motors cool. A chain that
        reads no temperatures, such as i2rt's sim chain, has no guard."""
        if _TEMP_MOS in obs and not self._shutting_down:
            if (reason := self._heat_limits.stop_reason(obs[_TEMP_MOS], obs[_TEMP_ROTOR])) is not None:
                raise MotorsHot(reason)

    def observations(self) -> dict[str, np.ndarray]:
        with _chain_call():
            obs = self.vendor.get_observations()
        if self._loop_stopped():
            if self._silent_motors.is_set():
                raise ChainStopped(_MOTORS_SILENT)
            raise ChainFault(_LOOP_STOPPED)
        self._measured_joints = np.array(obs[_JOINT_POS], dtype=np.float64)  # the vendor can reuse its buffer
        self._guard_heat(obs)
        return obs

    def refuse_while_hot(self) -> None:
        """Raise ``MotorsHot`` where a motor reads at or above the resume level."""
        obs = self.observations()
        if _TEMP_MOS in obs and (reason := self._heat_limits.open_refusal(obs[_TEMP_MOS], obs[_TEMP_ROTOR])):
            raise MotorsHot(reason)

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
            self._guard.record_depth(q)
        report = None if self._guard is None else self._guard.report
        temperatures = MotorTemperatures(obs[_TEMP_MOS], obs[_TEMP_ROTOR]) if _TEMP_MOS in obs else None
        self.state.encode(q, obs[_JOINT_VEL], self._base_pose * self._kin.fk(q), status, report, temperatures)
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

    def _send(self, joints: np.ndarray, open_width: float, goal: np.ndarray) -> None:
        # The control thread of the chain can take a command at once, so the newest cap goes in force first. The park on
        # shutdown keeps the cap in force.
        if not self._shutting_down:
            self._force_cap_n = self._take_gripper_force_cap()
        if self._guard is not None:
            read = self.observations()[_JOINT_POS]
            sent = None if self._setpoint is None else self._setpoint.q
            if sent is not None:
                # The park presses joints 2 and 3 past the range onto their stops once the guard passes the move inside
                inside = np.clip(joints, *self._joint_range)
                guarded = self._guard.step(np.clip(sent, *self._joint_range), read, inside, 1 / _CONTROL_HZ)
                joints = joints if np.allclose(guarded, inside, rtol=0.0, atol=self._GUARD_ROUNDING_RAD) else guarded
            if self._arm_to_arm is not None:
                joints = self._arm_to_arm.admit(read if sent is None else sent, read, joints, goal)
        # The time of the send is read before the chain takes the command, as each step reads the time it covers
        sent_at = self.clock.now()
        with _chain_call():
            self.vendor.command_joint_pos(np.append(joints, open_width))
        self._setpoint = Setpoint(np.array(joints, dtype=np.float64), aperture.flip_grip(open_width))
        self._sent_at = sent_at
        self._follow = None
        # A move, a hold and a park end at rest
        self._ramping, self._ramped, self._stream_speeds = False, False, np.zeros(len(YAM_JOINT_NAMES))

    def _since_sent(self) -> float:
        """The time since the joints sent, within one tick and ``_MAX_CATCH_UP_S``: the time the next step covers."""
        return min(max(self.clock.now() - self._sent_at, 1 / _CONTROL_HZ), self._MAX_CATCH_UP_S)

    def command_target(
        self,
        joints: np.ndarray,
        grip: float,
        receipt: CommandReceipt | None = None,
        cap: _Cap | None = None,
        goal: np.ndarray | None = None,
    ) -> None:
        """Command the joints and the grip; the vendor takes the grip as open width.

        ``receipt`` is of the command that the joints serve; it is applied once the chain takes them. The step from
        the joints sent keeps the arm clear of the obstacles, at the joints sent and at the joints read, and within the
        acceleration ``cap`` of a capped step. ``goal`` is where the arm moves on to after ``joints``, or ``joints``
        where it is None.
        """
        sent = None if self._setpoint is None else self._setpoint.q
        if self._obstacles.boxes and sent is not None:
            joints = sent + self._kept_clear(sent, np.asarray(joints, dtype=np.float64) - sent, cap)
        self._send(joints, aperture.flip_grip(grip), joints if goal is None else goal)
        if receipt is not None:
            receipt.applied()

    def _stop_speed(self, distance: np.ndarray | float, dt: float) -> np.ndarray:
        """The highest speed of a step of ``dt`` s after which a joint can still stop within the rest of
        ``distance`` at the acceleration cap. Zero for a distance that is not positive.

        The speed ``v`` solves ``v**2 + 2 accel dt v = 2 accel distance``: the step leaves ``v**2 / (2 accel)`` to
        stop in, and the speed of the next step is then ``accel * dt`` lower at most, for any ``dt``."""
        accel = self._stream.max_joint_accel_rad_s2
        brake = accel * dt
        return np.sqrt(brake**2 + 2.0 * accel * np.maximum(distance, 0.0)) - brake

    def _kept_clear(self, sent: np.ndarray, step: np.ndarray, cap: _Cap | None = None) -> np.ndarray:
        """The joint step nearest to ``step`` from ``sent`` that keeps each point of the arm clear of the obstacles: it
        moves toward an obstacle no faster than ``approach_rate_per_s`` times its gap. It turns no joint farther than
        ``step`` turns its farthest one, and it leaves the joint range only as far as ``step`` does.

        Under an acceleration ``cap``, ``step`` is within the cap, and so is the step kept clear, unless only a sharper
        stop keeps the arm clear."""
        if self._measured_joints is None:
            raise RuntimeError('the arm keeps clear of the obstacles at the joints it reads; read them first')
        rate = self._obstacles.approach_rate_per_s * (self._since_sent() if cap is None else cap.elapsed)
        gaps = _Gaps(self._scene, sent, self._measured_joints)
        if self._spheres_keep_clear(gaps.least, rate, step):
            return step
        # A step whose least approach of a body to an obstacle is no less than this keeps each pair of the two
        keeps = _Gaps.ROUNDING_M - rate * np.maximum(gaps.least, 0.0)

        def near(x: np.ndarray) -> tuple[_Pairs, np.ndarray]:
            """The pairs of a point and an obstacle that the step ``x`` can break, and the bound of each: a pair keeps
            clear where its approach in the step is no less than its bound."""
            found = gaps.pairs(np.argwhere(gaps.least_approach(x) < keeps))
            return found, -rate * np.maximum(found.gap, 0.0)

        low, high = self._step_range(sent, step, cap)
        farthest = float(np.max(np.abs(step)))
        chosen: dict[tuple[int, int, int], tuple[np.ndarray, float]] = {}  # the row and the bound of a pair
        for _ in range(self._CLEAR_ROUNDS):
            pairs, bounds = near(step)
            slack = gaps.approach(pairs, step) - bounds
            if np.all(slack >= -1e-12):
                pairs, entered, curve = self._entered(gaps, sent, step)
                if not len(entered):
                    return step
                # The linear bound of a pair that curves into its clearance grows by how far the point curves
                for i, extra in zip(entered, curve, strict=True):
                    bound = -rate * max(float(pairs.gap[i]), 0.0) + extra
                    chosen[int(pairs.point[i]), int(pairs.box[i]), int(pairs.pose[i])] = (gaps.row(pairs, i), bound)
            else:
                # Of each body and obstacle that the step brings too near, the nearest point and the point it breaks
                # most
                keys = np.unique(pairs.key[slack < -1e-12])
                starts, ends = np.searchsorted(pairs.key, keys), np.searchsorted(pairs.key, keys, 'right')
                for start, end in zip(starts, ends, strict=True):
                    for score in (bounds[start:end], -slack[start:end]):
                        i = start + int(np.argmax(score))
                        chosen[int(pairs.point[i]), int(pairs.box[i]), int(pairs.pose[i])] = (
                            gaps.row(pairs, i),
                            float(bounds[i]),
                        )
            rows, row_bounds = zip(*(chosen[key] for key in sorted(chosen)), strict=True)
            step = np.clip(bounded_step(step, np.array(rows), np.array(row_bounds)), low, high)
            if cap is None:  # a shorter step keeps each bound of zero or less, and curves less
                step = step * min(1.0, farthest / max(float(np.max(np.abs(step))), 1e-12))
        # The step shrinks toward the slowest step within the cap. That step brakes as hard as the cap lets it, so the
        # arm takes it where it keeps each point out of its clearance, though it comes nearer than the approach rate.
        # Only where it does not, the step shrinks toward rest.
        rest = np.zeros_like(step)
        slowest = np.clip(rest, low, high)
        towards = [slowest, rest] if np.any(slowest) else [rest]
        part = self._kept_part(gaps, rate, step, slowest)
        if part is None and self._kept_part(gaps, 1.0, slowest, slowest) is None:
            towards = [rest]
            part = self._kept_part(gaps, rate, step, rest)
        step = towards[0] + (step - towards[0]) * (part or 0.0)
        # A step that curves into a clearance halves toward the same steps, and toward rest where those curve in too
        for toward in [toward for toward in towards if np.any(toward != step)]:
            for _ in range(self._KEPT_OUT_HALVINGS):
                if not len(self._entered(gaps, sent, step)[1]):
                    return step
                step = toward + (step - toward) / 2.0
        return rest

    def _step_range(self, sent: np.ndarray, step: np.ndarray, cap: _Cap | None) -> tuple[np.ndarray, np.ndarray]:
        """The least and the most turn of each joint in the step from ``sent`` that ``_kept_clear`` gives: within the
        joint range, or no farther out of it than ``step``, and within the acceleration ``cap``."""
        lower, upper = self._joint_range
        low, high = (
            np.minimum(lower, sent + np.minimum(step, 0.0)) - sent,
            np.maximum(upper, sent + np.maximum(step, 0.0)) - sent,
        )
        if cap is not None:
            # Each joint changes its speed within the cap, can stop at its limits within it, and turns no farther than
            # the farthest joint of ``step``, as ``step`` does
            farthest, elapsed = float(np.max(np.abs(step))), cap.elapsed
            coast, change = cap.speed * elapsed, self._stream.max_joint_accel_rad_s2 * elapsed**2
            least = np.maximum(coast - change, -self._stop_speed(sent - lower, elapsed) * elapsed)
            most = np.minimum(coast + change, self._stop_speed(upper - sent, elapsed) * elapsed)
            least, most = np.maximum(least, -farthest), np.minimum(most, farthest)
            low, high = np.maximum(low, np.minimum(least, step)), np.minimum(high, np.maximum(most, step))
        return low, high

    @classmethod
    def _spheres_keep_clear(cls, least: np.ndarray, rate: float, step: np.ndarray) -> bool:
        """Whether the lower limits ``least`` of the gaps of each body show that ``step`` keeps clear: no point moves
        far enough to come nearer to an obstacle than ``rate`` times its gap, or to curve into its clearance."""
        # No point of the sphere of a body is farther than _REACH_M from a joint axis, so it moves no farther than this
        travel = cls._REACH_M * float(np.sum(np.abs(step)))
        curve = 0.5 * cls._REACH_M * float(np.sum(np.abs(step))) ** 2
        return bool(
            np.all(rate * np.maximum(least, 0.0) - travel >= 2 * _Gaps.ROUNDING_M)
            and np.all(least - travel >= curve + _Gaps.ROUNDING_M)
        )

    @staticmethod
    def _kept_part(gaps: _Gaps, rate: float, step: np.ndarray, toward: np.ndarray) -> float | None:
        """The largest part, up to 1, of the way from ``toward`` to ``step`` whose joint step moves each point toward
        an obstacle no farther than ``rate`` times its gap. None where no part does."""
        keeps = _Gaps.ROUNDING_M - rate * np.maximum(gaps.least, 0.0)
        found = gaps.pairs(np.argwhere(np.minimum(gaps.least_approach(step), gaps.least_approach(toward)) < keeps))
        bounds = -rate * np.maximum(found.gap, 0.0)
        # The approach is linear along the way, so the parts that keep each pair are a range
        base = gaps.approach(found, toward)
        change = gaps.approach(found, step) - base
        with np.errstate(divide='ignore', invalid='ignore'):
            limit = (bounds - base) / change
        most = min(1.0, float(np.min(limit[change < 0], initial=1.0)))
        least = max(0.0, float(np.max(limit[change > 0], initial=0.0)))
        return most if least <= most and np.all(base[change == 0] >= bounds[change == 0]) else None

    def _entered(self, gaps: _Gaps, sent: np.ndarray, step: np.ndarray) -> tuple[_Pairs, np.ndarray, np.ndarray]:
        """The pairs near enough for ``step`` to bring into a clearance, the index of each pair that the joints the step
        reaches hold deeper in its clearance than ``gaps`` does, and how far each of those curves past its linear
        approach. The bounds of a step are linear, so a turn can curve a point along an obstacle into it."""
        # A point curves off its linear move by half of its distance to the joint axes times the square of the turn
        curve = 0.5 * self._REACH_M * float(np.sum(np.abs(step))) ** 2
        pairs = gaps.pairs(np.argwhere(gaps.least + gaps.least_approach(step) < curve))
        linear = pairs.gap + gaps.approach(pairs, step)
        near = np.flatnonzero(linear < curve)
        if not len(near):
            return pairs, near, np.empty(0)
        measured = cast(np.ndarray, self._measured_joints)
        after = _Gaps(self._scene, sent + step, measured + step)
        gap = after.gaps_of(_Pairs(*(field[near] for field in pairs)))
        deeper = gap < np.minimum(pairs.gap[near], 0.0) - _Gaps.ROUNDING_M
        return pairs, near[deeper], linear[near[deeper]] - gap[deeper]

    def _capped_speeds(
        self, sent: np.ndarray, speeds: np.ndarray, target: np.ndarray, dt: float, top: float
    ) -> np.ndarray:
        """The joint speeds of a step of ``dt`` s from ``sent`` at ``speeds`` toward ``target``, no faster than ``top``.
        The joints keep the line to ``target`` from rest, and brake to stop on it and inside the joint range."""
        accel = self._stream.max_joint_accel_rad_s2
        step = target - sent
        farthest = float(np.max(np.abs(step)))
        wanted = np.zeros_like(step)
        if farthest > 0:
            wanted = step * (min(top, float(self._stop_speed(farthest, dt))) / farthest)
        # One scale for the change of every joint keeps the direction of the change
        change = wanted - speeds
        largest = float(np.max(np.abs(change)))
        if largest > accel * dt:
            change *= accel * dt / largest
        lower, upper = self._joint_range
        return np.clip(speeds + change, -self._stop_speed(sent - lower, dt), self._stop_speed(upper - sent, dt))

    def _blocked(self, q: np.ndarray) -> bool:
        """Whether the arm at joints ``q`` is inside the clearance of an obstacle."""
        if not self._obstacles.boxes:
            return False
        gaps = _Gaps(self._scene, q)
        near = np.argwhere(gaps.least < -self._BLOCKED_M + _Gaps.ROUNDING_M)
        # The pair of the least lower limit first: it is the most likely to hold a point inside the clearance
        for key in near[np.argsort(gaps.least[near[:, 0], near[:, 1]])]:
            if float(gaps.pairs(key[None]).gap.min()) < -self._BLOCKED_M:
                return True
        return False

    def command_step_toward(
        self, target: np.ndarray, grip: float, receipt: CommandReceipt | None = None, top: float | None = None
    ) -> None:
        """Command the grip, and the joints toward ``target`` as far as the speed cap ``top`` (the stream cap when
        None) allows since the last joints sent, counting at most one tick: a late tick does not catch up. In a ramp,
        the acceleration cap of the stream holds as well until a step lands on its target at a speed that can stop in
        one control tick, and a late tick catches up ``_MAX_CATCH_UP_S`` at most. A refused or cut target, a held
        step and a followed pose start a ramp. A ramp starts at the speed of the last step, as low as it must be to
        stop on ``target``. A tick later than the catch-up counts as a hold: the chain kept the joints, so the ramp
        starts again from rest. ``receipt`` is of the command that asked for ``target``."""
        if self._setpoint is None:
            raise RuntimeError('the chain has received no joints to step from')
        now = self.clock.now()
        sent, ramping, speeds = self._setpoint.q, self._ramping, self._stream_speeds
        elapsed = now - self._sent_at
        # The time that the step counts, which a stall makes shorter than the time it took
        dt = min(elapsed, self._MAX_CATCH_UP_S)
        if ramping:
            if elapsed > dt:
                speeds = np.zeros_like(speeds)
            fastest = float(np.max(np.abs(speeds)))
            if not self._ramped and dt > 0 and fastest > 0:
                stop = float(self._stop_speed(np.max(np.abs(target - sent)), dt))
                speeds = speeds * min(1.0, stop / fastest)
            top = self._MAX_STREAMED_JOINT_SPEED_RAD_S if top is None else top
            joints = sent if dt <= 0 else sent + self._capped_speeds(sent, speeds, target, dt, top) * dt
            if np.allclose(joints, target, rtol=0.0, atol=self._LANDING_ROUNDING_RAD):
                joints = target
        else:
            step = target - sent
            farthest = float(np.max(np.abs(step)))
            max_step = self._MAX_STREAMED_JOINT_SPEED_RAD_S * min(elapsed, 1 / _CONTROL_HZ)
            joints = target if farthest <= max_step else sent + step * (max_step / farthest)
        cap = _Cap(speeds, dt) if ramping and dt > 0 else None
        self.command_target(joints, grip, receipt, cap, goal=target)
        self._sent_at = now  # the next step covers the time from this one, also when this one took long to compute
        taken = cast(Setpoint, self._setpoint).q
        self._stream_speeds = speeds if dt <= 0 else (taken - sent) / dt
        settled = (
            np.array_equal(taken, target)
            and not np.array_equal(sent, target)
            and np.max(np.abs(self._stream_speeds)) <= self._stream.max_joint_accel_rad_s2 / _CONTROL_HZ
        )
        held = np.array_equal(taken, sent) and not np.array_equal(joints, sent)
        self._ramping, self._ramped = held or (ramping and not settled), ramping

    def step_toward(
        self, goal: np.ndarray | geom.Transform3D, grip: float, receipt: CommandReceipt | None = None
    ) -> None:
        """Command the grip, and the joints toward ``goal``: joints, or a world pose followed from the joints sent.
        ``receipt`` is of the command that asked for ``goal``, or None in a tick with no new command. A turn to another
        posture, and a followed pose whose target the search of the postures found out of reach, move only while
        commands come: they hold after ``StreamTuning.turn_after_s`` with no command."""
        sent = None if self._setpoint is None else self._setpoint.q
        if sent is None:
            raise RuntimeError('the chain has received no joints to step from')
        if not isinstance(goal, geom.Transform3D):
            self.command_step_toward(goal, grip, receipt)
            return
        follow = self._follow or _Follow()
        target = self._base_pose.inv * goal
        if receipt is not None:
            follow.commanded_at = self.clock.now()
            follow.cut_counted = False
            last = follow.target or target
            follow.moving = np.concatenate([
                target.translation - last.translation,
                (last.rotation.inv * target.rotation).as_rotvec,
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
            joints = self._followed_joints(follow, goal, target, sent)  # can start a turn
            if stopped and (follow.out_of_reach or follow.turn is not None):
                joints = sent
        elif stopped:
            joints = sent
        else:
            joints = turn.via[0] if turn.via else turn.to
        follow.target = target
        # The guard cuts the followed joints as it cuts a joint target. The follow can reach the cut ticks after the
        # command, so the first cut since each command counts
        asked = np.clip(joints, *self._joint_range)
        joints = self._guarded(sent, asked, count=not follow.cut_counted)
        follow.cut_counted |= not np.array_equal(joints, asked)
        # A followed pose steps under the acceleration cap: a follow and a turn can ask for a far step at any tick
        self._ramping = True
        top = None if follow.turn is None else min(self._stream.turn_speed_rad_s, self._MAX_STREAMED_JOINT_SPEED_RAD_S)
        self.command_step_toward(joints, grip, receipt, top)
        self._follow = follow

    def _followed_joints(
        self, follow: _Follow, goal: geom.Transform3D, target: geom.Transform3D, sent: np.ndarray
    ) -> np.ndarray:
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
        return self._checked_reach(follow, goal, target, sent, joints)

    def _checked_reach(
        self, follow: _Follow, goal: geom.Transform3D, target: geom.Transform3D, sent: np.ndarray, joints: np.ndarray
    ) -> np.ndarray:
        """``joints``, followed toward the arm-base ``target`` of ``goal``, or the IK answer in another posture that the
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
            follow.search = _Search(self._posture_search(follow, goal, target, sent, joints), target)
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
        self, follow: _Follow, goal: geom.Transform3D, target: geom.Transform3D, sent: np.ndarray, joints: np.ndarray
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
        turns_on = self.posture_turns_on
        answer = None
        if turns_on:
            answer = yield from self._kin.ik_steps(target, sent, *joint_range, accept=self._unblocked)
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
        if answer is not None and self._cost(target, answer, sent) < self._cost(target, nearest, sent):
            logger.warning(
                f'{goal} is {pos * 1000:.0f} mm and {np.degrees(rot):.0f}° from the nearest pose of this posture; '
                f'turning the joints to {np.round(answer, 3)}, at most '
                f'{np.degrees(np.max(np.abs(answer - sent))):.0f}° a joint'
            )
            follow.turn = _Turn(answer, sent, target, now, (now, sent, answer))
            follow.missing_since, follow.out_of_reach = None, False
            return answer
        if now - self._warned_at >= self._WARN_EVERY_S:
            if not turns_on:
                where = 'out of reach of this posture, and posture turns are off'
            elif answer is None:
                where = 'out of reach'
            else:
                where = 'reached only in a posture that costs more to turn to'
            logger.warning(
                f'{goal} is {where}; the arm reaches toward it, {pos * 1000:.0f} mm and {np.degrees(rot):.0f}° off'
            )
            self._warned_at = now
        return None

    def _turn_on(self, follow: _Follow, turn: _Turn, goal: geom.Transform3D, sent: np.ndarray) -> np.ndarray | None:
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
                target = self._base_pose.inv * goal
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
        solved = self._turn_goal(follow, turn, goal)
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

    def _turn_goal(self, follow: _Follow, turn: _Turn, goal: geom.Transform3D) -> np.ndarray:
        """The joints that ``turn``, of ``follow``, moves to: the answer of the last search that ended, also where the
        target moved on while the search ran. A search starts for ``goal`` every ``turn_after_s``, and at once where
        ``goal`` left the target of that answer. Thus the turn does not wait for a moving target to stop."""
        now = self.clock.now()
        target = self._base_pose.inv * goal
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

    # A pose target with a coordinate past this in the arm-base frame is refused: the kinematics cannot take it
    _MAX_TARGET_M = 10.0

    def _checked_target(self, world_pose: geom.Transform3D) -> geom.Transform3D:
        """``world_pose`` in the arm-base frame; raise ValueError where it is not a finite 3D pose with each coordinate
        within ``_MAX_TARGET_M`` of the arm."""
        finite = np.all(np.isfinite(world_pose.translation)) and np.all(np.isfinite(world_pose.rotation.as_quat))
        if world_pose.translation.shape != (3,) or not finite:
            raise ValueError(f'pose target {world_pose} is not a finite 3D pose')
        target = self._base_pose.inv * world_pose
        if np.any(np.abs(target.translation) > self._MAX_TARGET_M):
            raise ValueError(
                f'pose target {world_pose} is not a finite 3D pose within {self._MAX_TARGET_M} m of the arm'
            )
        return target

    def _ik(self, world_pose: geom.Transform3D, q: np.ndarray) -> np.ndarray:
        """IK in the arm-base frame; raise ValueError where each IK answer puts the arm in an obstacle, and with the
        miss of the nearest pose in the posture of ``q`` where the IK finds no answer."""
        target = self._checked_target(world_pose)
        solution = self._kin.ik(target, q, *self._joint_range, accept=self._unblocked)
        if solution is not None:
            return solution
        if self._obstacles.boxes and self._kin.ik(target, q, *self._joint_range) is not None:
            raise ValueError(f'{world_pose} is refused: each IK answer puts the arm in an obstacle')
        pos, rot = self._kin.miss(target, self._kin.reach(target, q, *self._joint_range))
        raise ValueError(
            f'{world_pose} has no IK answer; the nearest pose of this posture is {pos * 1000:.0f} mm and '
            f'{np.degrees(rot):.0f}° off'
        )

    def to_joints(self, cmd: command.CommandType, q: np.ndarray) -> np.ndarray:
        """Convert a command to joint targets; reject unsupported modes, and a pose with no IK answer."""
        # TODO: accept the modes the arm can run instead of leaving them to what a command omits. Its
        # joints are position-servoed, so `PositionControl` names the rule already running.
        command.require_native_mode(cmd, 'YAM')
        match cmd:
            case command.JointPosition(positions):
                return np.asarray(positions, dtype=np.float64)
            case command.JointDelta(velocities=delta):
                return q + np.asarray(delta, dtype=np.float64)
            case command.CartesianPosition(pose):
                return self._ik(pose, q)
            case command.CartesianDelta() as delta_cmd:
                return self._ik(delta_cmd.apply(self._base_pose * self._kin.fk(q)), q)
            case other:
                raise NotImplementedError(f'Unsupported command {other}')

    def finite_target(self, cmd: command.CommandType, q: np.ndarray) -> np.ndarray:
        """The joint target of ``cmd``; reject one that is not a finite joint position."""
        target = self.to_joints(cmd, q)
        if target.shape != (len(YAM_JOINT_NAMES),) or not np.all(np.isfinite(target)):
            raise ValueError(f'joint target {target} is not a finite position of the {len(YAM_JOINT_NAMES)} joints')
        return target

    def _guarded(self, q: np.ndarray, target: np.ndarray, *, count: bool = True) -> np.ndarray:
        """``target`` inside the joint range, cut where the guard stops the straight move to it from the joints sent
        last, or from ``q`` before the first command. The report of the guard keeps it, and with ``count`` counts the
        cut."""
        target = np.clip(target, *self._joint_range)
        if self._guard is None:
            return target
        start = q if self._setpoint is None else self._setpoint.q
        others = [] if self._arm_to_arm is None else self._arm_to_arm.take_other_claim()
        return self._guard.commit(start, target, others, count=count)

    def streamed_goal(self, cmd: command.CommandType, q: np.ndarray) -> np.ndarray | geom.Transform3D:
        """The goal of a streamed command: joints, guarded, or a world pose that ``step_toward`` follows. Reject one
        that is not a finite joint position or a finite pose. The stream ramps after a goal that it rejects or a joint
        target that the guard cuts, as the next goal can lie far away."""
        try:
            command.require_native_mode(cmd, 'YAM')
            match cmd:
                case command.CartesianPosition(pose):
                    self._checked_target(pose)
                    return pose.copy()  # the driver keeps the pose it checked, whatever the sender does with its own
                case command.CartesianDelta() as delta_cmd:
                    pose = delta_cmd.apply(self._base_pose * self._kin.fk(q))
                    self._checked_target(pose)
                    return pose
                case _:
                    asked = np.clip(self.finite_target(cmd, q), *self._joint_range)
        except Exception:
            self._ramping = True
            raise
        target = self._guarded(q, asked)
        self._ramping |= not np.array_equal(target, asked)
        return target

    def _arrived(self, obs: dict[str, np.ndarray], target: np.ndarray, grip: float, tuning: SettleTuning) -> bool:
        if not np.all(np.abs(obs[_JOINT_POS] - target) < tuning.tolerance_rad):
            return False
        return abs(self.read_grip(obs) - grip) < tuning.grip_tolerance

    def _move_timeout(
        self, obs: dict[str, np.ndarray], target: np.ndarray, grip: float, timeout_s: float, tolerance_rad: float
    ) -> TimeoutError:
        joint_error = np.max(np.abs(obs[_JOINT_POS] - target))
        joint_speed = np.max(np.abs(obs[_JOINT_VEL]))
        return TimeoutError(
            f'joint error {joint_error:.4f} rad (tolerance {tolerance_rad:.4f}) after '
            f'{timeout_s:g}s; target={target}, measured={obs[_JOINT_POS]}, '
            f'max joint speed={joint_speed:.4f} rad/s; '
            f'grip target={grip:.3f}, measured={self.read_grip(obs):.3f}'
        )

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
        before it brought to rest, so that no command moves the arm back to where it reads.

        The chain is still when each joint's position spans at most ``still_position_rad`` over ``still_time_s``.
        The velocity readings are not used: a real chain reports speed spikes at rest. Return None on a stop.
        """
        sent = None if self._setpoint is None else self._setpoint.q
        start = np.asarray(self.observations()[_JOINT_POS] if sent is None else sent, dtype=np.float64)
        travel_s = max(tuning.min_ramp_s, float(np.max(np.abs(reference - start))) / tuning.max_speed_rad_s)
        # When the joints sent reach ``reference``: later than ``travel_s`` where an obstacle held them back
        ramp_end_s = None
        window: deque[tuple[float, np.ndarray, bool]] = deque()  # (elapsed, joints, on goal) since the ramp ended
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
            if elapsed > ramp_end + tuning.settle_timeout_s:
                raise self._move_timeout(obs, goal, grip, elapsed, tuning.tolerance_rad)

            if elapsed >= travel_s:
                window.append((
                    elapsed,
                    np.asarray(obs[_JOINT_POS], dtype=np.float64),
                    self._arrived(obs, goal, grip, tuning),
                ))
                while len(window) > 1 and window[1][0] <= elapsed - tuning.still_time_s:
                    window.popleft()
                if self._still(window, elapsed, tuning):
                    if all(on_goal for _, _, on_goal in window):
                        return obs, MoveStatus.ARRIVED
                    if not window[-1][2]:
                        return obs, MoveStatus.GAVE_UP

            self._ramp(start, reference, grip, elapsed / travel_s, obs, receipt, tuning.max_speed_rad_s)
            yield self.limiter.wait()

    @staticmethod
    def _still(window: deque[tuple[float, np.ndarray, bool]], elapsed: float, tuning: SettleTuning) -> bool:
        """Whether the window spans ``still_time_s`` and each joint's spread is within ``still_position_rad``."""
        if window[0][0] > elapsed - tuning.still_time_s:
            return False
        joints = np.stack([q for _, q, _ in window])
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
        settle or None. On a failure or a stop, hold where the arm stopped. A ``ChainFault`` is raised."""
        logger.info('Moving the arm to the parking pose')
        try:
            reference = yield from self._settle_onto(
                _PARK_JOINTS, grip, self.park_tuning, interrupt_on_stop=interrupt_on_stop, within_joint_limits=False
            )
        except ChainFault:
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

    def go_to_start(self) -> Generator[pimm.Command, None, tuple[np.ndarray, float, Exception | None]]:
        """Settle onto the start pose with the gripper open, and return the joints and grip to hold, with the failure
        or the stop that ended the settle, or None once the arm arrives. On a failure or a stop, hold where the arm
        stopped. A ``ChainFault`` is raised."""
        logger.info('Moving the arm to the start pose')
        # rules-allow: swallowed-error — an arm that will not reach its start pose reads ERROR; the run goes on
        try:
            reference = yield from self._settle_onto(
                _START_JOINTS, _OPEN_GRIP, self.move_tuning, interrupt_on_stop=True, within_joint_limits=True
            )
        except ChainFault:
            raise
        except Exception as exc:
            logger.error(f'The arm did not reach the start pose: {exc}')
            return *self.hold_where_it_stopped(), exc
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

    def shutdown(self, *, withhold_readings: bool) -> Generator[pimm.Command, None, None]:
        """Park and release the arm, or release it with no park where the control loop of the chain stopped.
        ``withhold_readings`` keeps a fault already on the state and the grip there."""
        self._shutting_down = True
        self._readings_withheld = withhold_readings
        hold_target = None
        try:
            joints, grip, failure = yield from self.park(self.read_grip(self.observations()), interrupt_on_stop=False)
            if failure is None:
                if self._arm_to_arm is not None:
                    self._arm_to_arm.finish()
                return
            hold_target = joints, grip
        # rules-allow: swallowed-error — a failure before a verified park keeps the torque on, unless the loop stopped
        except Exception:
            if self._loop_stopped():
                logger.error(_RELEASED_UNPARKED)
                return
            self.moves.errored = True
            logger.exception('Could not verify parking; keeping the arm powered')

        logger.critical('Parking failed; arm still powered. Shutdown blocked: operator assistance required.')
        while True:
            try:
                if hold_target is None:
                    hold_target = self.hold_where_it_stopped()
                q, grip = hold_target
                self.command_target(q, grip)
                self.publish(self.observations())
            # rules-allow: swallowed-error — a failed hold keeps the shutdown blocked, unless the loop stopped
            except Exception:
                if self._loop_stopped():
                    logger.error(_RELEASED_UNPARKED)
                    return
                logger.exception('Could not hold the arm; shutdown remains blocked')
            yield self.limiter.wait()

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
            target = self._guarded(q, asked, count=False)  # the first target of the move counted the cut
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
            asked = self.finite_target(call.request, q)
            if self._blocked(np.clip(asked, *self._joint_range)):
                raise ValueError(f'joint target {asked} is refused: it puts the arm in an obstacle')
            # The stream comes to rest first: the guard checks the move from the joints the ramp starts at, and a hold
            # for the claim does not stop the stream at once
            yield from self._brake_to_rest(_OPEN_GRIP, receipt)
            target = self._guarded(q, asked)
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

    # Joints to step toward, or a world pose to follow
    goal: np.ndarray | geom.Transform3D
    grip_target: float
    # Why a start or idle park did not arrive; None once the arm reaches the start pose
    failed_move: Exception | None
    idle_since: float | None = None
    parking: Generator[pimm.Command, None, tuple[np.ndarray, float, Exception | None]] | None = None


class Robot(pimm.ControlSystem):
    """Drives one YAM chain: FK/IK in the driver, joint-space position-PD on the arm.

    ``base_pose`` places the arm base in the world frame (identity = arm-base frame): IK targets are pulled
    back through it and the emitted ``ee_pose`` is pushed forward, so a bimanual embodiment can mount both
    arms in the training world frame. The gripper shares the CAN chain, so the arm driver carries the
    ``grip``/``target_grip``/``sync_grip`` ports (SO-101 precedent).
    """

    shutdown_policy = pimm.ShutdownPolicy.WAIT_FOR_COMPLETION

    def __init__(
        self,
        channel: str = 'can0',
        *,
        base_pose: geom.Transform3D | None = None,
        sim: bool = False,
        compensation: Compensation = I2RT_COMPENSATION,
        park_after_idle_s: float | None = 60.0,
        park_tuning: SettleTuning = PARK_SETTLE,
        move_tuning: SettleTuning = MOVE_SETTLE,
        grasp_tuning: GraspTuning | None = None,
        gripper_force_cap_n: float | None = None,
        stream: StreamTuning = DEFAULT_STREAM,
        obstacles: Obstacles = NO_OBSTACLES,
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
            None disables idle parking; the driver still parks on shutdown.
        :param park_tuning: How the park settles on this arm.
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
        :param obstacles: The fixed obstacles that each command to the chain keeps the arm clear of, in any move.
        :param box: The sides of the work space in the world frame. The guard keeps each command inside them, and the
            links clear of each other. The arm meta carries the box. None runs no guard. A box needs
            ``shared_kinematics``; ``guard.yam_box`` sets the YAM clearances.
        :param shared_space: How the arm shares its work space with one other arm, which ``claim`` and
            ``other_claim`` connect to. None runs no arm-to-arm guard. It needs ``shared_kinematics``, as a box does.
        :param heat_limits: The motor temperatures at which the driver parks the arm and powers it off, and opens it
            again. The state gives the temperatures of each motor. A chain that reads no temperatures, such as i2rt's
            sim chain, runs no heat guard and gives none.
        :param connect: ``(channel, sim, compensation) -> i2rt Robot`` factory; the fake-mode smoke
            injects ``_FakeYam``.
        """
        if park_after_idle_s is not None:
            check_finite_positive(park_after_idle_s, 'park_after_idle_s')
        # The cap that the control thread of the chain reads. The driver loop writes it from ``gripper_force_cap_n``.
        self._gripper_force_cap_n = self._checked_gripper_force_cap(gripper_force_cap_n)
        # The setter writes the friction on an open chain, past the length and sign checks of i2rt. So the conversion
        # it does, those checks and a check that each value is finite run here first.
        friction = compensation.coulomb_friction
        if friction is not None:
            values = np.asarray(friction, np.float64)
            if values.shape != (len(YAM_JOINT_NAMES),) or not np.all(np.isfinite(values) & (values >= 0)):
                raise ValueError(f'coulomb_friction needs one finite, non-negative value per arm joint, not {friction}')
        self._park_after_idle_s = park_after_idle_s
        self._park_tuning = park_tuning
        self._move_tuning = move_tuning
        self._grasp_tuning = grasp_tuning
        self._channel = channel
        self._base_pose = base_pose if base_pose is not None else geom.Transform3D.identity
        self._sim = sim
        self._compensation = compensation
        self._connect = connect
        self._stream = stream
        self._obstacles = obstacles
        self._shared_space = shared_space
        self._heat_limits = heat_limits
        guarded = box is not None or shared_space is not None
        # The run builds the guard: `World.start` pickles a background control system, and a guard does not pickle
        self._guard_box = (box or yam_box([])) if guarded else None
        if self._guard_box is not None:
            YamGuard(self._guard_box, self._base_pose)  # refuses a bad box here, not in the background process

        self.commands = pimm.ControlSystemReceiver[command.CommandType](self)
        self.sync_move = pimm.calls.ControlSystemHandler[command.CommandType, MoveStatus](self)
        self.target_grip = pimm.ControlSystemReceiver[float](self)
        self.sync_grip = pimm.calls.ControlSystemHandler[float, MoveStatus](self)
        self.state = pimm.ControlSystemEmitter[YamState](self)
        self.grip = pimm.ControlSystemEmitter[float](self)
        # The joints and the grip that the driver sent to the chain last, with each state it publishes: the joints
        # after IK, and the grip before the gripper force cap of the chain
        self.setpoint = pimm.ControlSystemEmitter[Setpoint](self)
        self.robot_meta = pimm.ControlSystemEmitter[dict[str, Any]](self)
        self.arm_meta = pimm.ControlSystemEmitter[dict[str, Any]](self)
        # The claim of this arm to the other arm of ``shared_space``, and the claim of that arm
        self.claim = pimm.ControlSystemEmitter[Claim](self)
        self.other_claim = pimm.ControlSystemReceiver[Claim](self)
        # Answers once the arm is at the start pose, and opens a lost chain first. After a miss, each call moves the
        # arm to that pose again and fails until it arrives.
        self.ready = pimm.calls.ControlSystemHandler[None, None](self)
        # Answers CLEARED once the arm is at the start pose; an arm with no fault answers at once and does not move.
        self.recover = pimm.calls.ControlSystemHandler[None, RecoveryOutcome](self)
        # On until a message says otherwise; the park on shutdown does not read it.
        self.idle_park_on = pimm.DefaultingReceiver[bool](self, default=True)
        # On until a message says otherwise. Off, a streamed target out of reach of the posture of the arm does not turn
        # the arm to another posture: the arm reaches toward it in its posture, as far as the joint limits. A blocking
        # move turns the posture either way.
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

    def _should_park(self, idle_since: float | None, now: float) -> bool:
        return (
            idle_since is not None
            and self._park_after_idle_s is not None
            and now - idle_since >= self._park_after_idle_s
        )

    @staticmethod
    @contextlib.contextmanager
    def _answer_failed_setup(asked: pimm.calls.Call | command.CommandType | None) -> Iterator[None]:
        try:
            yield
        except Exception as exc:
            if isinstance(asked, pimm.calls.Call):
                asked.set_exception(_chain_fault(exc))
            raise
        except BaseException as exc:
            if isinstance(asked, pimm.calls.Call):
                asked.set_exception(exc)
            raise

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Generator[pimm.Command, None, None]:
        # Built before the chain opens, so nothing can raise between enabling the motors and the protected region.
        kinematics, state = YamKinematics(), YamState()
        guard = None if self._guard_box is None else YamGuard(self._guard_box, self._base_pose)
        meta = bundled_yam_model()
        asked: list[pimm.calls.Call[None, None]] = []
        while not should_stop.value:
            error = yield from self._drive_chain(kinematics, state, guard, meta, asked, should_stop, clock)
            if error is None:
                return
            hot = error.kind is FaultKind.OVERHEAT
            cool_until = clock.now() + self._heat_limits.recheck_s if hot else None
            asked = yield from self._hold(error, should_stop, clock, cool_until=cool_until)

    def _arm_to_arm(self, guard: YamGuard | None, clock: pimm.Clock) -> ArmToArmGuard | None:
        """The arm-to-arm guard of a run of the chain; each run counts from a later time."""
        if self._shared_space is None or guard is None:
            return None
        return ArmToArmGuard(guard, self._shared_space, clock.now_ns(), self.claim, self.other_claim, clock)

    def _drive_chain(
        self,
        kinematics: YamKinematics,
        state: YamState,
        guard: YamGuard | None,
        meta: dict[str, Any],
        asked: list[pimm.calls.Call[None, None]],
        should_stop: pimm.SignalReceiver,
        clock: pimm.Clock,
    ) -> Generator[pimm.Command, None, DeviceFault | None]:
        """Open the chain, set its friction, refuse it while a motor is hot, move the arm to the start pose, answer
        ``asked``, and serve the arm until ``should_stop``. Park and release it after.

        A ``ChainFault`` goes on the state and the grip once, before a park that publishes no readings. It answers
        ``asked`` if the start move has not ended, and comes back as the return value once the arm is parked, or
        released where the control loop of the chain stopped. Any other fault is raised again.
        """
        try:
            with _chain_call():
                vendor = self._connect(self._channel, self._sim, self._compensation)
        except ChainFault as exc:
            lost = self._report_lost(exc)
            for call in asked:
                call.set_exception(lost)
            return lost
        fault, lost = None, None
        with _opened(vendor):
            arm = _Arm(
                vendor,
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
                self._obstacles,
                guard,
                self._arm_to_arm(guard, clock),
                self._heat_limits,
            )
            # rules-allow: swallowed-error — a chain fault comes back, and any other is raised again, after the shutdown
            try:
                _set_coulomb_friction(vendor, self._compensation, self._sim)
                _limit_gripper(vendor, self._grasp_tuning, lambda: self._gripper_force_cap_n)
                self.robot_meta.emit(meta)
                arm.emit_meta()
                arm.refuse_while_hot()
                joints, grip, missed = yield from arm.go_to_start()
                self._answer_start_calls(asked, missed)
                asked = []
                serving = _Serving(joints, grip, missed, idle_since=clock.now())
                yield from self._serve(arm, serving, should_stop, clock)
            except ChainFault as exc:
                if not isinstance(exc, MotorsHot):  # its reason names the hot motor and its reading
                    logger.exception('The chain failed during the run; parking the arm before it lets go')
                lost = self._report_lost(exc)
                for call in asked:
                    call.set_exception(lost)
            except Exception as exc:
                fault = exc
                logger.exception('The arm driver failed during the run; parking the arm before it lets go')
                for call in asked:
                    call.set_exception(_chain_fault(exc))
            yield from arm.shutdown(withhold_readings=lost is not None)
        if fault is not None:
            raise fault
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
        self.state.emit(cast(YamState, error))
        self.grip.emit(cast(float, error))

    class _Recovery(pimm.calls.Call[None, None]):
        """A recover call that the driver answers as a ready call: an answer with no error is ``CLEARED``."""

        def __init__(self, call: pimm.calls.Call[None, RecoveryOutcome]):
            self._call = call

        @property
        def request(self) -> None:
            return None

        def set_result(self, value: None) -> None:
            self._call.set_result(RecoveryOutcome.CLEARED)

        def set_exception(self, exc: BaseException) -> None:
            self._call.set_exception(exc)

    def _recoveries(self) -> list[pimm.calls.Call[None, None]]:
        """The recover calls that wait, each to be answered as a ready call."""
        return [self._Recovery(call) for call in self.recover.incoming()]

    def _hold(
        self, error: DeviceFault, should_stop: pimm.SignalReceiver, clock: pimm.Clock, *, cool_until: float | None
    ) -> Generator[pimm.Command, None, list[pimm.calls.Call[None, None]]]:
        """Answer every move with ``error``, which is on the state and the grip already, until a ready or a recover
        call. Keep such a call until ``cool_until``, with the chain closed, so that hot motors stay off while they cool.

        Return those calls. Where the world stops first, answer them with ``error`` and return none.
        """
        limiter = pimm.RateLimiter(clock, hz=_CONTROL_HZ)
        refused = (
            Moves[command.CommandType](self.sync_move, self.commands),
            Moves[float](self.sync_grip, self.target_grip),
        )
        asked: list[pimm.calls.Call[None, None]] = []
        while not should_stop.value:
            for moves in refused:
                while isinstance(move := moves.next_request(), pimm.calls.Call):
                    move.set_exception(error)
            if taken := [*self.ready.incoming(), *self._recoveries()]:
                asked += taken
                if cool_until is not None and clock.now() < cool_until:
                    logger.warning(
                        f'A ready call waits {cool_until - clock.now():.0f} s with the motors off, then the driver '
                        'reads their temperatures'
                    )
            if asked and (cool_until is None or clock.now() >= cool_until):
                return asked
            yield limiter.wait()
        for call in asked:
            call.set_exception(error)
        return []

    def _serve(
        self, arm: _Arm, serving: _Serving, should_stop: pimm.SignalReceiver, clock: pimm.Clock
    ) -> Generator[pimm.Command, None, None]:
        """Hold the targets of ``serving``, then answer calls and commands and park when idle until ``should_stop``."""
        try:
            with Moves[float](self.sync_grip, self.target_grip) as fingers, self._answer_failed_grip_move(fingers):
                while not should_stop.value:
                    if ready := list(self.ready.incoming()):
                        yield from self._serve_start_calls(
                            arm, serving, ready, clock, move=serving.failed_move is not None
                        )
                    if recoveries := self._recoveries():
                        yield from self._serve_start_calls(arm, serving, recoveries, clock, move=arm.moves.errored)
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
                serving.idle_since = clock.now()
                missed = serving.failed_move
        self._answer_start_calls(asked, missed)

    def _take_request(
        self, arm: _Arm, fingers: Moves[float], serving: _Serving, clock: pimm.Clock
    ) -> tuple[pimm.calls.Call | command.CommandType | None, CommandReceipt | None, np.ndarray]:
        """Read the grip, the next request, ``idle_park_on`` and ``posture_turns_on``, and return the request with its
        receipt and the joints. A grip, a request or ``idle_park_on`` off stops an idle park."""
        asked = arm.moves.next_request()
        receipt = arm.moves.take()
        with self._answer_failed_setup(asked):
            grip = grip_setpoint(fingers, arm.read_grip(arm.observations()), clock.now())
            idle_park_off = not self.idle_park_on.value
            arm.posture_turns_on = self.posture_turns_on.value
            if serving.parking is not None and (grip is not None or asked is not None or idle_park_off):
                serving.parking.close()
                serving.parking = None
                serving.goal, serving.grip_target = arm.hold_where_it_stopped()
                serving.idle_since = clock.now()
            if grip is not None:
                serving.grip_target = grip
                serving.idle_since = clock.now()
            # A park that ended leaves ``idle_since`` None until a command, so the arm does not park again.
            if idle_park_off and serving.idle_since is not None:
                serving.idle_since = clock.now()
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
        """Run a blocking move, take a streamed target, or start an idle park. ``receipt`` is of ``asked``.

        Return the receipt of the streamed target taken, for the command that steps toward it; None otherwise.
        """
        taken = None
        if isinstance(asked, pimm.calls.Call):
            serving.goal, serving.grip_target = yield from arm.sync_move(asked, q, receipt)
            serving.idle_since = clock.now()
        elif asked is not None:
            with log_failure(asked):
                serving.goal = arm.streamed_goal(asked, q)
                taken = receipt
            serving.idle_since = clock.now()
        elif self._should_park(serving.idle_since, clock.now()):
            serving.parking = arm.park(arm.read_grip(arm.observations()))
            serving.idle_since = None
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
