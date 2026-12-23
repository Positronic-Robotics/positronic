"""Collection of commands that can be sent to the robot.

A command may pin the control mode it executes under; ``mode=None`` pins nothing, and the arm runs
its native law. What a pinned mode does is the driver's: a simulator runs its own law and ignores it,
a robot driver that cannot execute it raises.

TODO: have an embodiment state the modes it supports, so a policy selects one it works with instead of
pinning a mode the driver may not run.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from positronic import geom


@dataclass
class PositionControl:
    """Arm control mode: a position servo tracking shaped references.

    ``stiffness`` biases the servo's joint-space stiffness on an arm that exposes it; ``None`` names none
    and the arm keeps its own, as damping always does.
    """

    TYPE = 'position_control'
    stiffness: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.stiffness is None:
            return
        self.stiffness = tuple(self.stiffness)
        if not self.stiffness:
            raise ValueError('stiffness must name at least one joint; naming none is None, not an empty vector')
        if not all(math.isfinite(v) and v > 0 for v in self.stiffness):
            raise ValueError('stiffness must be finite and strictly positive')


@dataclass
class Impedance:
    """Arm control mode: the hybrid joint/Cartesian impedance law with instantly-stepped references.

    ``tau = (J^T Kx J + Kq)(q_d - q) - (J^T Kxd J + Kqd) dq + coriolis``, with ``J`` the Jacobian of the point
    ``frame`` names. ``frame`` is measured from the receiver's control frame, whatever frame the policy speaks.
    """

    TYPE = 'impedance'
    kq: tuple[float, ...]
    kqd: tuple[float, ...]
    kx: tuple[float, ...]
    kxd: tuple[float, ...]
    # A fresh identity per mode: `Transform3D` attributes are writable, as `CartesianDelta.frame` says.
    frame: geom.Transform3D = field(default_factory=lambda: geom.Transform3D.identity)

    @staticmethod
    def _validate_gains(name: str, k: tuple[float, ...], kd: tuple[float, ...]) -> None:
        """Check one half's stiffness against its damping."""
        if len(k) != len(kd):
            raise ValueError(f'{name} stiffness and damping must have the same length')
        if not k:
            raise ValueError(f'{name} must name at least one axis; a half is disabled by zeroing it, not emptying it')
        disabled = all(v == 0 for v in k) and all(v == 0 for v in kd)
        active = all(math.isfinite(v) and v > 0 for v in k) and all(math.isfinite(v) and v > 0 for v in kd)
        if not (disabled or active):
            raise ValueError(
                f'{name} stiffness and damping must be either all zero (half disabled) or strictly positive'
            )

    def __post_init__(self):
        self.kq, self.kqd = tuple(self.kq), tuple(self.kqd)
        self.kx, self.kxd = tuple(self.kx), tuple(self.kxd)
        if len(self.kx) != 6:
            raise ValueError('Cartesian (kx/kxd) gains must have length 6')
        self._validate_gains('joint (kq/kqd)', self.kq, self.kqd)
        self._validate_gains('Cartesian (kx/kxd)', self.kx, self.kxd)
        if all(v == 0 for v in self.kq) and all(v == 0 for v in self.kx):
            raise ValueError('at least one of the joint or Cartesian halves must be active')


ControlModeType = PositionControl | Impedance


@dataclass
class CartesianPosition:
    """Move the robot end-effector to the given pose."""

    TYPE = 'cartesian_pos'
    pose: geom.Transform3D
    mode: ControlModeType | None = None


@dataclass
class JointPosition:
    """Move the robot joints to the given positions."""

    TYPE = 'joint_pos'
    positions: np.ndarray
    mode: ControlModeType | None = None


def sampled_joints(
    nominal: Sequence[float] | np.ndarray, spread: Sequence[float] | np.ndarray, mode: ControlModeType | None = None
) -> JointPosition:
    """A joint target drawn uniformly from ``nominal`` ± ``spread``, per joint, to run under ``mode``."""
    nominal = np.asarray(nominal, dtype=np.float64)
    spread = np.asarray(spread, dtype=np.float64)
    return JointPosition(nominal + np.random.uniform(-spread, spread), mode)


@dataclass
class JointDelta:
    """Move the robot joints with the given velocities.

    The driver adds ``velocities`` to the joints it measures. An arm that stands off its command adds a delta to
    its last command instead, because a delta added to the measured joints adds the standoff too. An arm that
    sags under gravity does this for a streamed delta. The Franka arm, which rests off its command under
    impedance, does this once it stands still at its last target.
    """

    TYPE = 'joint_delta'
    velocities: np.ndarray
    mode: ControlModeType | None = None


def _compose_delta(base: geom.Transform3D, delta: geom.Transform3D) -> geom.Transform3D:
    """Compose a world-frame ``delta`` onto ``base``.

    Translation adds in the world frame and rotation left-multiplies (``goal_ori = R(Δrot) @ ee_ori``), the
    robosuite OSC convention. This is not ``Transform3D.__mul__``, which composes in the body frame and would
    rotate the translation.
    """
    return geom.Transform3D(base.translation + delta.translation, delta.rotation * base.rotation)


@dataclass
class CartesianDelta:
    """Move the end-effector by a world-frame pose delta from its current pose.

    A one-shot relative motion: the driver composes ``delta`` onto the pose it measures the moment the
    command is consumed, never re-applying it. Unlike ``JointDelta`` this is end-effector space, not joint
    space.

    An arm that stands off its command composes a delta onto the pose of its last command instead, for the
    reason ``JointDelta`` gives.

    A delta has no anchor pose of its own, so it carries the frame it is expressed in instead: ``frame``
    places that frame relative to the receiver's control frame, and ``apply`` measures there before composing.
    """

    TYPE = 'cartesian_delta'
    delta: geom.Transform3D
    # Per-command, not a shared class-level default: ``Transform3D`` attributes are writable, so one instance
    # across every frameless delta means adjusting one silently relabels the rest.
    frame: geom.Transform3D = field(default_factory=lambda: geom.Transform3D.identity)
    mode: ControlModeType | None = None

    def apply(self, current: geom.Transform3D) -> geom.Transform3D:
        """The absolute target to drive to, given the pose the delta starts from at the receiver's control frame.

        ``frame`` carries the delta into the frame it was expressed in and the result back out, so a policy
        speaking a different end-effector frame moves the arm as it intended.
        """
        return _compose_delta(current * self.frame, self.delta) * self.frame.inv


CommandType = CartesianPosition | JointPosition | JointDelta | CartesianDelta
# A command that moves the arm from where it is: it names no target that a later step can hold.
DeltaCommand = JointDelta | CartesianDelta


def in_base_frame(cmd: CommandType, base_pose: geom.Transform3D) -> CommandType:
    """``cmd`` with its world-frame pose or delta carried into the frame of an arm base at ``base_pose``."""
    match cmd:
        case CartesianPosition(pose):
            return replace(cmd, pose=base_pose.inv * pose)
        case CartesianDelta(delta):
            # A world-frame delta adds its translation and left-multiplies its rotation, so only the turn of the base
            # carries it into the base frame
            turn = geom.Transform3D(rotation=base_pose.rotation)
            return replace(cmd, delta=turn.inv * delta * turn)
    return cmd


# The wire field that carries `CartesianDelta.frame` and `Impedance.frame`.
FRAME_FIELD = 'frame'


def to_wire(command: CommandType | ControlModeType) -> dict[str, Any]:
    wire: dict[str, Any]
    rep = geom.Rotation.Representation.ROTATION_MATRIX
    match command:
        case PositionControl(stiffness=stiffness):
            return {'type': command.TYPE} if stiffness is None else {'type': command.TYPE, 'stiffness': list(stiffness)}
        case Impedance(kq=kq, kqd=kqd, kx=kx, kxd=kxd, frame=frame):
            gains = {'kq': list(kq), 'kqd': list(kqd), 'kx': list(kx), 'kxd': list(kxd)}
            return {'type': command.TYPE, **gains, FRAME_FIELD: frame.as_vector(rep).tolist()}
        case CartesianPosition(pose):
            wire = {'type': command.TYPE, 'pose': pose.as_vector(rep)}
        case JointPosition(positions):
            wire = {'type': command.TYPE, 'positions': positions}
        case JointDelta(velocities):
            wire = {'type': command.TYPE, 'velocities': velocities}
        case CartesianDelta(delta, frame):
            wire = {'type': command.TYPE, 'delta': delta.as_vector(rep), FRAME_FIELD: frame.as_vector(rep)}
    if command.mode is not None:
        wire['mode'] = to_wire(command.mode)
    return wire


def from_wire(wire: dict[str, Any]) -> CommandType | ControlModeType:
    mode = from_wire(wire['mode']) if 'mode' in wire else None
    assert mode is None or isinstance(mode, PositionControl | Impedance)
    rep = geom.Rotation.Representation.ROTATION_MATRIX
    match wire['type']:
        case PositionControl.TYPE:
            return PositionControl(stiffness=wire.get('stiffness'))
        case Impedance.TYPE:
            # A sender that names no frame means the receiver's control frame.
            frame = geom.Transform3D.from_vector(np.asarray(wire[FRAME_FIELD]), rep) if FRAME_FIELD in wire else None
            return Impedance(
                kq=wire['kq'],
                kqd=wire['kqd'],
                kx=wire['kx'],
                kxd=wire['kxd'],
                frame=geom.Transform3D.identity if frame is None else frame,
            )
        case CartesianPosition.TYPE:
            return CartesianPosition(pose=geom.Transform3D.from_vector(wire['pose'], rep), mode=mode)
        case JointPosition.TYPE:
            return JointPosition(positions=wire['positions'], mode=mode)
        case JointDelta.TYPE:
            return JointDelta(velocities=wire['velocities'], mode=mode)
        case CartesianDelta.TYPE:
            return CartesianDelta(
                delta=geom.Transform3D.from_vector(wire['delta'], rep),
                frame=geom.Transform3D.from_vector(wire[FRAME_FIELD], rep),
                mode=mode,
            )
        case _:
            raise ValueError(f'Unknown command type: {wire["type"]}')


def interpolate(before: CommandType, after: CommandType, fraction: float) -> CommandType:
    """``before`` moved ``fraction`` of the way to ``after``, for a fraction in [0, 1].

    A joint target moves on a straight line. A Cartesian target moves its translation on a straight
    line and its rotation on the shortest arc. Any other pair gives ``before``.
    """
    match before, after:
        case JointPosition(), JointPosition():
            positions = before.positions + fraction * (after.positions - before.positions)
            return JointPosition(positions=positions, mode=before.mode)
        case CartesianPosition(), CartesianPosition():
            return CartesianPosition(pose=before.pose.interpolate(after.pose, fraction), mode=before.mode)
        case _:
            return before


def _interpolate_value(before: Any, after: Any, fraction: float) -> Any:
    if isinstance(before, CommandType) and isinstance(after, CommandType):
        return interpolate(before, after, fraction)
    if isinstance(before, bool) or not isinstance(before, int | float | np.ndarray):
        return before
    if isinstance(after, int | float | np.ndarray):
        return before + fraction * (after - before)
    return before


def interpolate_commands(before: Mapping[str, Any], after: Mapping[str, Any], fraction: float) -> dict[str, Any]:
    """Each command of ``before``, moved ``fraction`` of the way to the same command of ``after``.

    A number and an array move on a straight line. An arm command moves as `interpolate` says. Any
    other command keeps its value from ``before``.
    """
    return {name: _interpolate_value(value, after.get(name), fraction) for name, value in before.items()}


def require_native_mode(cmd: CommandType, embodiment: str) -> None:
    """Raises on a command that pins a control mode: ``embodiment`` runs only its native law."""
    if cmd.mode is not None:
        raise NotImplementedError(f'{embodiment} cannot execute control mode {cmd.mode}')


def pose_target(cmd: CommandType, start_pose: Callable[[], geom.Transform3D]) -> geom.Transform3D | None:
    """The pose that a Cartesian ``cmd`` asks for, a delta composed on ``start_pose()``; None for a joint command.

    A pose that is not a finite 3D pose raises ValueError: IK and a followed pose cannot take one.
    """
    match cmd:
        case CartesianPosition(pose):
            pass
        case CartesianDelta() as delta_cmd:
            pose = delta_cmd.apply(start_pose())
        case _:
            return None
    finite = np.all(np.isfinite(pose.translation)) and np.all(np.isfinite(pose.rotation.as_quat))
    if np.shape(pose.translation) != (3,) or not finite:
        raise ValueError(f'pose target {pose} is not a finite 3D pose')
    return pose


def joint_target(
    cmd: CommandType,
    joints: int,
    start_q: Callable[[], np.ndarray] | None,
    start_pose: Callable[[], geom.Transform3D],
    ik: Callable[[geom.Transform3D], np.ndarray],
) -> np.ndarray:
    """The joints that ``cmd`` asks an arm of ``joints`` joints for, not applied yet.

    A joint delta adds to ``start_q()``, and the ``pose_target`` of a Cartesian command solves through ``ik``.
    ``start_q`` None marks an arm that takes no joint delta. A delta that does not name every joint, a pose that is not
    finite, or a target that is not ``joints`` finite joints, raises ValueError, and another command
    NotImplementedError.
    """
    pose = pose_target(cmd, start_pose)
    match cmd:
        case CartesianPosition() | CartesianDelta() if pose is not None:
            target = ik(pose)
        case JointPosition(positions):
            target = np.asarray(positions, dtype=np.float64)
        case JointDelta(velocities=delta) if start_q is not None:
            step = np.asarray(delta, dtype=np.float64)
            if step.shape != (joints,):  # one number would broadcast across every joint
                raise ValueError(f'{cmd} does not name every joint: it moves {step.size} joints, not {joints}')
            target = start_q() + step
        case other:
            raise NotImplementedError(f'Unsupported command {other}')
    if np.shape(target) != (joints,) or not np.all(np.isfinite(target)):
        raise ValueError(f'{cmd} does not name a joint target: {target} is not a finite position of {joints} joints')
    return np.asarray(target, dtype=np.float64)
