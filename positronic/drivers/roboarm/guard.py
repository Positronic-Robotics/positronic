import logging
import struct
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from positronic import geom
from positronic.drivers.gripper import aperture

from . import BoxSide, GuardReport, JointBrakeReport
from . import keys as roboarm_keys

if TYPE_CHECKING:
    import shared_kinematics as sk

logger = logging.getLogger(__name__)

# A set_bounds call needs the joints that a driver sends to rest this long, in s
BOUNDS_AT_REST_S = 0.2


def refuse_box_while_moving(rest_s: float, moving: bool) -> None:
    """Refuse a set_bounds call while the arm is ``moving``, or before the joints that its driver sends rest
    ``BOUNDS_AT_REST_S``: raise RuntimeError."""
    if moving or rest_s < BOUNDS_AT_REST_S:
        raise RuntimeError(f'the arm takes a box only after {BOUNDS_AT_REST_S} s at rest, and it moves')


class SetpointRest:
    """How long the joints that a driver sends rest. They rest while they stay within ``REST_RAD`` of the joints sent
    when the rest began."""

    REST_RAD = 1e-6

    def __init__(self) -> None:
        self._joints: np.ndarray | None = None
        self._since = 0.0

    def sent(self, joints: np.ndarray, at: float) -> None:
        """Keep ``joints`` as the joints sent. Where they move, their rest begins at ``at``, the arrival time."""
        if self._joints is None or not np.allclose(joints, self._joints, rtol=0.0, atol=self.REST_RAD):
            self._joints, self._since = np.array(joints, dtype=np.float64), at

    def seconds(self, now: float) -> float:
        """How long the joints sent rest at ``now``: 0 before the first send, below 0 before the arm reaches them."""
        return 0.0 if self._joints is None else now - self._since


@dataclass(frozen=True)
class Side:
    """One side of the workspace box, in the rig frame: a point x is inside when n . x + d >= 0.

    A ``surface`` side is a real desk or wall. A ``virtual`` side is a line that an operator chose.
    """

    kind: Literal['surface', 'virtual']
    n: tuple[float, float, float]  # of unit length, toward the inside
    d: float


@dataclass(frozen=True)
class WorkspaceBox:
    """The workspace box of one arm: its sides by name, the allowances, and the arm base pose in the rig frame.

    A finger pad may go below a ``surface`` desk side by ``finger_bend_travel``, m. Every other part keeps ``margin``,
    m, inside every side. A pad meets a side that it may pass at ``touch_speed``, m/s, and presses past it with at most
    ``press_cap``, N. ``base_pose`` is the arm base in the rig frame. A box with no side, or with a key of ``sides``
    that is not a ``BoxSide``, raises ValueError.
    """

    sides: Mapping[BoxSide, Side]
    finger_bend_travel: float = 0.0
    margin: float = 0.005
    touch_speed: float = 0.05
    press_cap: float = 10.0
    base_pose: geom.Transform3D = field(default_factory=geom.Transform3D)

    def __post_init__(self):
        if not self.sides:
            raise ValueError('a workspace box with no side bounds nothing; use None for no box')
        # A config file names a side by its string
        object.__setattr__(self, 'sides', {BoxSide(name): side for name, side in self.sides.items()})


@dataclass(frozen=True)
class Attachment:
    """A rigid part fixed to an arm link that the arm model does not hold, for example a wrist camera.

    The part is the segment ``a``-``b`` grown by ``radius``, m, in the axes of the URDF link ``link``. The guard keeps
    it inside the box with the margin, and ``self_clearance``, m, from the self-collision groups ``pairs_with``. A
    ``pairs_with`` of None takes each arm link two or more joints away, and a ``self_clearance`` of None the clearance
    of the arm's own link pairs.
    """

    name: str
    mount_type: str
    link: str
    a: tuple[float, float, float]
    b: tuple[float, float, float]
    radius: float
    self_clearance: float | None = None
    pairs_with: tuple[str, ...] | None = None

    def axis_points(self, spacing: float) -> tuple[np.ndarray, np.ndarray]:
        """Points on ``a``-``b``, n x 3, no farther apart than ``spacing``, m, and the cover of each: the radius, grown
        so that the points cover the part between them."""
        a, b = np.asarray(self.a, dtype=np.float64), np.asarray(self.b, dtype=np.float64)
        length = float(np.linalg.norm(b - a))
        count = int(np.ceil(length / spacing)) + 1
        return np.linspace(a, b, count), np.full(count, np.hypot(self.radius, length / max(count - 1, 1) / 2))


@dataclass(frozen=True)
class Guard:
    """The workspace guard of one arm: the box that the arm holds at the start, the self-collision clip, and the parts
    fixed to the arm.

    ``box`` None starts the arm with no box. With ``clip_self_collision``, the guard stops each joint move before two
    arm links, the gripper and an arm link, or an attachment and an arm link, come too close. ``attachments`` join the
    checks of the box and of the self-collision clip.

    A side of the box meets each part of the gripper at the capsule around it. With ``gripper_hulls``, it meets the part
    at the hull of its mesh, which does not reach as far. Turn it on only for a box whose sides were measured with the
    hulls: at a side that was measured with the capsules, the fingers then go past the surface.
    """

    box: WorkspaceBox | None = None
    clip_self_collision: bool = True
    attachments: tuple[Attachment, ...] = ()
    gripper_hulls: bool = False


def refuse_box_without_guard(box: WorkspaceBox | None, guard: 'Guard | ArmGuard | None') -> None:
    """Refuse a set_bounds call that asks for ``box`` on an arm with no ``guard``: raise ValueError."""
    if box is not None and guard is None:
        raise ValueError('a workspace box needs a guard in the arm config')


def _sides_past(guard: 'sk.Guard', q: np.ndarray) -> list[str]:
    """The sides of ``guard`` whose floor a part of the arm at the joints ``q`` is past."""
    return sorted({row.side for row in guard.distances(q).planes if row.distance < row.floor})


def refuse_box_past_rest(guard: 'sk.Guard', rest: np.ndarray) -> None:
    """Refuse the box of ``guard`` where a part of the arm at its rest joints ``rest`` is past a side: raise
    ValueError."""
    if sides := _sides_past(guard, rest):
        raise ValueError(f'the arm at rest is past the {", ".join(sides)} side of the workspace box')


def shared_sides(sides: Mapping[BoxSide, Side]) -> list['sk.Side']:
    """``sides`` as the sides of ``shared_kinematics``."""
    import shared_kinematics as sk  # noqa: PLC0415

    return [sk.Side(name=name.value, kind=side.kind, n=side.n, d=side.d) for name, side in sides.items()]


def shared_box(box: WorkspaceBox) -> 'sk.Box':
    """``box`` as the box of ``shared_kinematics``, with the allowances of each side."""
    import shared_kinematics as sk  # noqa: PLC0415

    return sk.Box(
        sides=shared_sides(box.sides),
        finger_bend_travel=box.finger_bend_travel,
        margin=box.margin,
        touch_speed=box.touch_speed,
        press_cap=box.press_cap,
    )


def shared_attachments(attachments: Iterable[Attachment]) -> list['sk.Attachment']:
    """``attachments`` as the attachments of ``shared_kinematics``."""
    import shared_kinematics as sk  # noqa: PLC0415

    return [sk.Attachment.model_validate(a, from_attributes=True) for a in attachments]


def shared_arm(
    urdf: str,
    arm: 'sk.ArmTable',
    gripper: 'sk.GripperTable',
    attachments: Iterable[Attachment],
    *,
    clip_self_collision: bool,
    base_pose: np.ndarray | None = None,
) -> 'sk.ArmModel':
    """The arm model of ``shared_kinematics`` with the gripper and the ``attachments``, and the arm base at
    ``base_pose`` (4x4). With ``clip_self_collision`` False it has no self pair, so its guard keeps no part of the arm
    clear of another part."""
    import shared_kinematics as sk  # noqa: PLC0415

    parts = shared_attachments(attachments)
    model = sk.load_arm(urdf, arm, gripper, parts, base_pose=base_pose, gripper_self_pairs=clip_self_collision)
    if clip_self_collision:
        return model
    no_pairs = sk.SelfCollision([], [], model.self_collision.clearance)
    return sk.ArmModel(model.chain, model.bodies, no_pairs, model.base_pose)


def shared_gripper(name: str, guard: Guard) -> 'sk.GripperTable':
    """The table of the gripper ``name`` of ``shared_kinematics``, with the shape that ``guard`` checks."""
    import shared_kinematics as sk  # noqa: PLC0415

    return sk.gripper_table(name, hulls=guard.gripper_hulls)


def _in_name_order(planes: Iterable['sk.Plane']) -> list['sk.Plane']:
    return sorted(planes, key=lambda plane: plane.name.encode())


def bounds_hash(planes: Iterable['sk.Plane'], base_pose: np.ndarray, touch_speed: float, press_cap: float) -> str:
    """The hash that ``pf.WorkspaceBounds`` gives the box of ``planes`` with the arm base at ``base_pose`` (4x4), the
    touch speed ``touch_speed`` and the press cap ``press_cap``.

    It is 16 hex digits of the 64-bit FNV-1a hash of the bytes of each side in the order of the names: the name length
    and the name, the kind, the normal, the offset and the allowances. The base pose follows, column by column, then
    the touch speed and the press cap.
    """
    h = 0xCBF29CE484222325
    data = bytearray()
    for plane in _in_name_order(planes):
        name = plane.name.encode()
        data += struct.pack('<Q', len(name)) + name + bytes([0 if plane.kind.name == 'SURFACE' else 1])
        numbers = [*plane.n, plane.d, plane.pad_allowance, plane.rigid_allowance]
        data += struct.pack('<6d', *(float(v) + 0.0 for v in numbers))  # -0.0 hashes as 0.0
    data += struct.pack('<16d', *(float(v) + 0.0 for v in np.asarray(base_pose, dtype=np.float64).ravel(order='F')))
    data += struct.pack('<2d', float(touch_speed) + 0.0, float(press_cap) + 0.0)
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f'{h:016x}'


def workspace_bounds_meta(
    planes: Iterable['sk.Plane'], base_pose: np.ndarray, touch_speed: float, press_cap: float, box_hash: str
) -> dict[str, Any]:
    """The box of ``planes`` with the arm base at ``base_pose`` (4x4), the touch speed ``touch_speed``, the press cap
    ``press_cap`` and the hash ``box_hash``, as plain values in the shape that ``roboarm_keys.WORKSPACE_BOUNDS`` states.
    A ``pf.Side`` of the Franka arm is also a plane."""
    return {
        roboarm_keys.BOUNDS_HASH: box_hash,
        roboarm_keys.BOUNDS_BASE_POSE: np.asarray(base_pose, dtype=np.float64).tolist(),
        roboarm_keys.BOUNDS_TOUCH_SPEED: float(touch_speed),
        roboarm_keys.BOUNDS_PRESS_CAP: float(press_cap),
        roboarm_keys.BOUNDS_SIDES: [
            {
                roboarm_keys.SIDE_NAME: plane.name,
                roboarm_keys.SIDE_KIND: plane.kind.name.lower(),
                roboarm_keys.SIDE_NORMAL: np.asarray(plane.n, dtype=np.float64).tolist(),
                roboarm_keys.SIDE_OFFSET: float(plane.d),
                roboarm_keys.SIDE_PAD_ALLOWANCE: float(plane.pad_allowance),
                roboarm_keys.SIDE_RIGID_ALLOWANCE: float(plane.rigid_allowance),
            }
            for plane in _in_name_order(planes)
        ],
    }


def gripper_report(grip: float, wanted: float, at: float) -> 'sk.GripperReport':
    """The report that gives the checks of an ``ArmGuard`` their opening, for a gripper that reads ``grip`` at the clock
    time ``at`` and moves to ``wanted``, both 0 open to 1 closed. A reading past either end counts as that end."""
    import shared_kinematics as sk  # noqa: PLC0415

    return sk.GripperReport(aperture.flip_grip(grip), aperture.flip_grip(wanted), at)


class GuardTally:
    """The ``GuardReport`` that the guard of an arm keeps while the arm holds a workspace box, from the time that the
    box was set. A side that is not a ``BoxSide`` raises ValueError."""

    def __init__(self) -> None:
        import shared_kinematics as sk  # noqa: PLC0415

        self._holds = sk.HoldCount([side.value for side in BoxSide])
        self._deepest = dict.fromkeys(BoxSide, 0.0)
        self._committed_target: np.ndarray | None = None

    def commit(self, target: np.ndarray, clip: 'sk.ClipResult', *, new_command: bool) -> np.ndarray:
        """Keep ``clip.q`` as the committed target of the move to ``target``, and return it. Where it cuts ``target``,
        each side and the self pairs that stopped the move hold the command. ``new_command`` says that ``target`` is
        the first of its command: a command counts once at a side."""
        committed = np.asarray(clip.q, dtype=np.float64)
        self._committed_target = committed
        if new_command:
            self._holds.start_command()
        if not np.array_equal(committed, target):
            self._holds.hold(clip)
        return committed

    def yielded(self, target: np.ndarray, side: str) -> None:
        """Keep ``target`` as the committed target that took the place of the last one, and hold the command at
        ``side``."""
        self._committed_target = target
        self._holds.hold_at(side)

    def record_depth(self, distances: 'sk.Distances') -> None:
        """Keep, per side, the deepest pass of a bounded part past its floor in ``distances``."""
        for row in distances.planes:
            side = BoxSide(row.side)
            self._deepest[side] = max(self._deepest[side], row.floor - row.distance)

    @property
    def report(self) -> GuardReport:
        bindings = {BoxSide(side): count for side, count in self._holds.sides.items()}
        return GuardReport(bindings, self._holds.self_pairs, dict(self._deepest), self._committed_target)


@dataclass(frozen=True)
class JointSpring:
    """The spring with which the servo loop of an arm pulls its joints to the joints sent.

    ``stiffness`` is the torque per joint error that the loop holds at rest, in Nm/rad. ``sag`` is how far the joints
    rest from the joints sent with no contact, in rad.
    """

    stiffness: np.ndarray
    sag: np.ndarray


# `ArmGuard.ease` reads the press of a pad lower than this over a side, in m: the `PressParams.zone` of the
# `shared_kinematics` headers
_TOUCH_ZONE_M = 0.025
# A press this near to the cap counts as at the cap, in N
_AT_THE_CAP_N = 1e-3


class ArmGuard:
    """The checks of one arm on the ``shared_kinematics`` guard that ``take`` sets: the clip of each move, the step of
    each tick, the report since the guard took a box with a side, and the box as the arm meta holds it."""

    # Set by `take`, which each subclass calls as it is made: the guard in force, and the two that it is chosen from
    _guard: 'sk.Guard'
    _guard_with_allowance: 'sk.Guard'
    _guard_without_allowance: 'sk.Guard'  # each pad stops at each side

    # A slid step this close to its target, in rad, is the target: only the rounding of the guard differs
    _ROUNDING_RAD = 1e-9

    def __init__(self) -> None:
        self._tally: GuardTally | None = None
        self._pads_press = False
        self._cap: float | None = None  # the press cap of the box, in N
        self._press_cap: float | None = None  # the same; None where the box lets no pad past a side
        self._pads: set[str] = set()  # the bodies of the finger pads
        self._slides = False  # whether a step at a side goes on along it, as `sk.Box.side_rule` says
        self._bounds_meta: dict[str, Any] | None = None
        # The capsule sets of other bodies last given, and the same as `shared_kinematics` bodies
        self._others: tuple[list[np.ndarray], list[list[sk.WorldCapsule]]] = ([], [])

    def _choose_guard(self) -> None:
        self._guard = self._guard_with_allowance if self._pads_press else self._guard_without_allowance

    def take(self, guard: 'sk.Guard', box: 'sk.Box | None', base_pose: np.ndarray) -> None:
        """Check with ``guard`` from now on, and start a new report where ``box`` has a side. ``base_pose`` places the
        arm base in the frame of ``box``."""
        import shared_kinematics as sk  # noqa: PLC0415

        planes = [] if box is None else box.planes()
        self._pads = {body.capsule.name for body in guard.model.bodies if body.role == sk.Role.PAD}
        self._cap = None if box is None else box.press_cap
        self._guard_with_allowance = self._guard_without_allowance = guard
        self._press_cap = None
        self._slides = box is not None and box.side_rule == 'toward_part'
        if box is not None and any(plane.pad_allowance > 0.0 for plane in planes):
            self._press_cap = box.press_cap
            no_allowance = box.model_copy(update={'finger_bend_travel': 0.0})
            self._guard_without_allowance = sk.guard(guard.model, no_allowance, guard.params)
        self._choose_guard()
        self._tally = GuardTally() if box is not None and box.sides else None
        self._bounds_meta = None
        if box is not None and planes:
            speed, cap = box.touch_speed, box.press_cap
            self._bounds_meta = workspace_bounds_meta(
                planes, base_pose, speed, cap, bounds_hash(planes, base_pose, speed, cap)
            )

    def let_pads_press(self, allowed: bool) -> None:
        """Whether a pad may go past a side as far as the box lets it. An arm with no known ``JointSpring`` has no limit
        of the press, so its pads stop at each side."""
        self._pads_press = allowed
        self._choose_guard()
        if not allowed and self._press_cap is not None:
            logger.warning('The arm has no known joint spring, so its pads stop at each side of the box')

    @property
    def report(self) -> GuardReport | None:
        """The report since the guard took its box; None with no side."""
        return None if self._tally is None else self._tally.report

    @property
    def bounds_meta(self) -> dict[str, Any] | None:
        """The box as the arm meta key ``roboarm_keys.WORKSPACE_BOUNDS`` holds it; None with no side."""
        return self._bounds_meta

    @property
    def box_hash(self) -> str | None:
        """The hash of the box, which a set_bounds call answers; None with no side."""
        return None if self._bounds_meta is None else self._bounds_meta[roboarm_keys.BOUNDS_HASH]

    @staticmethod
    def _opening_kwargs(opening: 'sk.Opening | float | None') -> dict[str, 'sk.Opening | float']:
        """``opening`` as the keyword argument of a ``shared_kinematics`` guard call: none for None, every opening."""
        return {} if opening is None else {'opening': opening}

    def sides_past(self, q: np.ndarray) -> list[str]:
        """The sides whose floor a part of the arm at ``q`` is past."""
        return _sides_past(self._guard, q)

    def blocks(self, q: np.ndarray, opening: 'sk.Opening | float | None' = None) -> bool:
        """Whether a part of the arm at the joints ``q`` and the gripper ``opening`` of ``clip`` is past the floor of a
        side, or a self pair is nearer than its limit: the guard stops each move into such joints."""
        distances = self._guard.distances(q, **self._opening_kwargs(opening))
        if any(row.distance < row.floor for row in distances.planes):
            return True
        return any(row.clearance < self._guard.self_pair_limit(i) for i, row in enumerate(distances.pairs))

    def record_depth(self, q: np.ndarray, opening: 'sk.Opening | float | None' = None) -> None:
        """Keep, per side, the deepest pass of a bounded part past its floor at the joints ``q`` and the gripper
        ``opening``, 0 closed to 1 open; None is every opening."""
        if self._tally is not None:
            self._tally.record_depth(self._guard.distances(q, **self._opening_kwargs(opening)))

    def _bodies(self, others: Sequence[np.ndarray]) -> list[list['sk.WorldCapsule']]:
        """``others`` as the other bodies of ``shared_kinematics``; the last ones are kept, as they seldom change."""
        held, bodies = self._others
        if len(held) != len(others) or any(a is not b for a, b in zip(held, others, strict=True)):
            import shared_kinematics as sk  # noqa: PLC0415

            bodies = [[sk.WorldCapsule(row[:3], row[3:6], row[6]) for row in other] for other in others]
            self._others = (list(others), bodies)
        return bodies

    def clip(
        self,
        q_from: np.ndarray,
        q_to: np.ndarray,
        others: Sequence[np.ndarray] = (),
        opening: 'sk.Opening | float | None' = None,
    ) -> np.ndarray:
        """The joints on the straight move from ``q_from`` toward ``q_to`` where the first check stops it.

        ``others`` are capsule sets of other bodies, as ``yam.arm_to_arm`` gives them. ``opening`` is the gripper
        opening over the move, 0 closed to 1 open; None is every opening.
        """
        clip = self._guard.clip(q_from, q_to, self._bodies(others), **self._opening_kwargs(opening))
        return np.asarray(clip.q, dtype=np.float64)

    def commit(
        self,
        q_from: np.ndarray,
        q_to: np.ndarray,
        others: Sequence[np.ndarray] = (),
        *,
        new_command: bool = True,
        opening: 'sk.Opening | float | None' = None,
    ) -> np.ndarray:
        """``clip`` for the target of a move that the arm takes: the report keeps the target, and counts its command
        once at each side that cuts it. ``new_command`` is False for a later target of the same command."""
        clip = self._guard.clip(q_from, q_to, self._bodies(others), **self._opening_kwargs(opening))
        if self._tally is None:
            return np.asarray(clip.q, dtype=np.float64)
        return self._tally.commit(q_to, clip, new_command=new_command)

    def clip_plan(self, q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
        """``clip`` of a move that the controller of the arm plans, with each pad kept inside the sides: no step of the
        driver limits the press of such a move."""
        return np.asarray(self._guard_without_allowance.clip(q_from, q_to).q, dtype=np.float64)

    def commit_plan(self, q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
        """``commit`` of a move that the controller of the arm plans, with each pad kept inside the sides."""
        clip = self._guard_without_allowance.clip(q_from, q_to)
        if self._tally is None:
            return np.asarray(clip.q, dtype=np.float64)
        return self._tally.commit(q_to, clip, new_command=True)

    def ease(
        self, sent: np.ndarray, read: np.ndarray, spring: JointSpring, measured: 'sk.Opening | float | None' = None
    ) -> np.ndarray | None:
        """``sent`` raised off each side that a pad presses with more than the press cap of the box, to a press at the
        cap, for an arm that rests at ``read`` with the gripper at the opening ``measured``, or at any opening for None.
        None where no pad does. A desk that gives follows the arm up, so the press can need more than one call. The
        report keeps the raised joints, and counts a hold of the command at the side."""
        if self._cap is None or self._tally is None:
            return None
        import shared_kinematics as sk  # noqa: PLC0415

        rows = [
            row
            for row in self._guard.distances(read, **self._opening_kwargs(measured)).planes
            if row.body in self._pads and row.distance < _TOUCH_ZONE_M
        ]
        if not rows:
            return None
        gradients, stiffness = np.array([row.gradient for row in rows]), np.diag(spring.stiffness)
        free = read - spring.sag  # the joints that would hold the arm here with no press
        press = sk.cap_press(gradients=gradients, stiffness=stiffness, q=free, ref=sent, next=sent, cap=self._cap).press
        most = int(np.argmax(press))
        if press[most] <= self._cap + _AT_THE_CAP_N:
            return None
        eased = sk.cap_press(gradients=gradients, stiffness=stiffness, q=free, ref=free, next=sent, cap=self._cap).q
        self._tally.yielded(eased, rows[most].side)
        return eased

    def rest_goal(
        self, sent: np.ndarray, read: np.ndarray, goal: np.ndarray, opening: 'sk.Opening | float | None' = None
    ) -> np.ndarray:
        """``goal`` cut to joints where ``step`` lets the arm rest, for an arm that reads its joints at ``read`` with
        the joints ``sent`` last. A step along a side is also cut at the joints read, so an arm that sags never reaches
        a goal that is clear only at the joints sent."""
        offset = read - sent
        if not self._slides or not self.sides_past(goal + offset):
            return goal
        return self.clip(read, goal + offset, opening=opening) - offset

    def _capped(
        self,
        sent: np.ndarray,
        read: np.ndarray,
        target: np.ndarray,
        spring: JointSpring,
        cap: float,
        measured: 'sk.Opening | float | None',
    ) -> np.ndarray:
        """``target`` without the part of the step from ``sent`` that presses a pad past a side with more than
        ``cap``, N, at the gripper opening ``measured``. No joint steps farther than the farthest joint of the step to
        ``target``."""
        import shared_kinematics as sk  # noqa: PLC0415

        rows = self._guard.distances(read, **self._opening_kwargs(measured)).planes
        past = [row.gradient for row in rows if row.floor < 0.0 and row.distance < 0.0]
        if not past:
            return target
        capped = sk.cap_press(
            gradients=np.array(past),
            stiffness=np.diag(spring.stiffness),
            q=read - spring.sag,
            ref=sent,
            next=target,
            cap=cap,
        )
        if capped.contact is None:
            return target
        step = capped.q - sent
        farthest, most = np.max(np.abs(step)), np.max(np.abs(target - sent))
        return sent + step * min(1.0, most / farthest) if farthest > 0.0 else sent

    def step(
        self,
        sent: np.ndarray,
        read: np.ndarray,
        target: np.ndarray,
        dt: float,
        opening: 'sk.Opening | float | None' = None,
        *,
        spring: JointSpring | None,
        measured: 'sk.Opening | float | None' = None,
        bounds: 'sk.StepBounds | None' = None,
        keep_clear: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        """The joints to send in a tick of ``dt`` toward ``target``, from the joints ``sent`` last, at the gripper
        ``opening`` of ``clip``.

        The step slows near a side at the joints sent and at the joints read, so a joint that sags past a floor does
        not step farther out. Where the ``side_rule`` of the box is ``toward_part``, the step loses only its part toward
        the side, and the arm goes on along the side. Such a step turns no joint farther than the farthest joint of the
        step to ``target``, and with ``bounds`` it keeps each joint inside them.
        ``keep_clear`` takes the joints ``sent`` and the joints of a step that a side turned, and gives the joints to
        send: the caller checked ``target`` against its obstacles, not the turned step.

        With ``spring``, a pad that the box lets past a side presses with at most the press cap of the box: the step
        loses only its part into the side. With None, nothing limits the press. The press counts at
        the opening ``measured``, where the fingers are now. None is every opening: a pad that presses at one of them
        counts, so an old gripper report gives this.

        The limit acts on the steps of the arm: it cuts a step that adds press over the cap, and takes off no press that
        is there. Fingers that open at a tilt while the arm rests on a side can press harder than the cap, and the press
        stays until the arm lifts or the fingers go back.
        """
        if spring is not None and self._press_cap is not None:
            target = self._capped(sent, read, target, spring, self._press_cap, measured)
        if self._slides:
            slid = self._guard.slide_step(sent, read, target, dt, bounds=bounds, **self._opening_kwargs(opening))
            q = np.asarray(slid.q, dtype=np.float64)
            turned = not np.allclose(q, target, rtol=0.0, atol=self._ROUNDING_RAD)
            return keep_clear(sent, q) if turned and keep_clear is not None else q
        clipped = self.clip(sent, target, opening=opening)
        step = clipped - sent
        if not np.any(step):
            return clipped
        at = self._opening_kwargs(opening)
        scale = min(self._guard.speed_scale(sent, step, dt, **at).s, self._guard.speed_scale(read, step, dt, **at).s)
        return sent + scale * step


# A count takes two float32 slots, count // COUNT_BASE and count % COUNT_BASE: float32 holds each integer below 2**24.
COUNT_BASE = 2**24


def _put_count(array: np.ndarray, offset: int, count: int) -> None:
    """Write ``count`` to the two slots of ``array`` from ``offset``."""
    array[offset : offset + 2] = divmod(count, COUNT_BASE)


def _count_at(array: np.ndarray, offset: int) -> int:
    """The count in the two slots of ``array`` from ``offset``."""
    high, low = array[offset : offset + 2]
    return int(high) * COUNT_BASE + int(low)


@dataclass(frozen=True)
class GuardSlots:
    """The slots of a ``GuardReport`` in the float32 array of an arm state, from ``offset``, for an arm of ``joints``
    joints: 1 while the arm holds a box, then the bindings per side, the self bindings, the deepest pass per side and
    the committed target. The slots after the first hold a report only while it is 1."""

    offset: int
    joints: int

    @property
    def _bindings(self) -> int:
        return self.offset + 1

    @property
    def _self_bindings(self) -> int:
        return self._bindings + 2 * len(BoxSide)

    @property
    def _deepest(self) -> int:
        return self._self_bindings + 2

    @property
    def _committed_target(self) -> int:
        return self._deepest + len(BoxSide)

    @property
    def end(self) -> int:
        return self._committed_target + self.joints

    def write(self, array: np.ndarray, report: GuardReport | None) -> None:
        """Write ``report`` to ``array``, or zeros for None. The committed target is NaN before the first move."""
        array[self.offset : self.end] = 0.0
        if report is None:
            return
        array[self.offset] = 1.0
        for i, side in enumerate(BoxSide):
            _put_count(array, self._bindings + 2 * i, report.bindings[side])
        _put_count(array, self._self_bindings, report.self_bindings)
        array[self._deepest : self._committed_target] = [report.deepest[side] for side in BoxSide]
        target = report.committed_target
        array[self._committed_target : self.end] = np.nan if target is None else target

    def read(self, array: np.ndarray) -> GuardReport | None:
        """The report in ``array``; None while the arm holds no box."""
        if not array[self.offset]:
            return None
        deepest = array[self._deepest : self._committed_target]
        target = array[self._committed_target : self.end].copy()
        return GuardReport(
            bindings={side: _count_at(array, self._bindings + 2 * i) for i, side in enumerate(BoxSide)},
            self_bindings=_count_at(array, self._self_bindings),
            deepest={side: float(depth) for side, depth in zip(BoxSide, deepest, strict=True)},
            committed_target=None if np.isnan(target).any() else target,
        )


@dataclass(frozen=True)
class JointBrakeSlots:  # NOLINT(dup_struct): the layout of a JointBrakeReport, where GuardSlots lays out a GuardReport
    """The slots of a ``JointBrakeReport`` in the float32 array of an arm state, from ``offset``, for an arm of
    ``joints`` joints: the braked ticks and the clamps of each joint, two slots a count, then the margin of each
    joint."""

    offset: int
    joints: int

    @property
    def _clamps(self) -> int:
        return self.offset + 2 * self.joints

    @property
    def _margin(self) -> int:
        return self._clamps + 2 * self.joints

    @property
    def end(self) -> int:
        return self._margin + self.joints

    def write(self, array: np.ndarray, report: JointBrakeReport) -> None:
        for j in range(self.joints):
            _put_count(array, self.offset + 2 * j, int(report.braked_ticks[j]))
            _put_count(array, self._clamps + 2 * j, int(report.clamps[j]))
        array[self._margin : self.end] = report.margin

    def read(self, array: np.ndarray) -> JointBrakeReport:
        return JointBrakeReport(
            braked_ticks=np.array([_count_at(array, self.offset + 2 * j) for j in range(self.joints)], dtype=np.int64),
            clamps=np.array([_count_at(array, self._clamps + 2 * j) for j in range(self.joints)], dtype=np.int64),
            margin=array[self._margin : self.end].copy(),
        )


def range_margin(q: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """The distance of each joint in ``q`` to the nearer limit of its range from ``lower`` to ``upper``."""
    return np.minimum(q - lower, upper - q)


def clip_to_range(q: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """``q`` with each joint outside its range from ``lower`` to ``upper`` at the nearer limit."""
    return np.clip(np.asarray(q, dtype=np.float64), lower, upper)
