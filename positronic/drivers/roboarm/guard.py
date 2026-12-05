from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np

from positronic import geom

from . import BoxSide, GuardReport

if TYPE_CHECKING:
    import shared_kinematics as sk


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
    m, inside every side. ``base_pose`` is the arm base in the rig frame. A box with no side, or with a key of
    ``sides`` that is not a ``BoxSide``, raises ValueError.
    """

    sides: Mapping[BoxSide, Side]
    finger_bend_travel: float = 0.0
    margin: float = 0.005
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
    it inside the box with the margin, and ``self_clearance``, m, from each arm link two or more joints away. None
    keeps the clearance of the arm's own link pairs.
    """

    name: str
    mount_type: str
    link: str
    a: tuple[float, float, float]
    b: tuple[float, float, float]
    radius: float
    self_clearance: float | None = None


@dataclass(frozen=True)
class Guard:
    """The workspace guard of one arm: the box that the arm holds at the start, the self-collision clip, and the parts
    fixed to the arm.

    ``box`` None starts the arm with no box. With ``clip_self_collision``, the guard stops each joint move before two
    arm links, the gripper and an arm link, or an attachment and an arm link, come too close. ``attachments`` join the
    checks of the box and of the self-collision clip.
    """

    box: WorkspaceBox | None = None
    clip_self_collision: bool = True
    attachments: tuple[Attachment, ...] = ()


def shared_sides(sides: Mapping[BoxSide, Side]) -> list['sk.Side']:
    """``sides`` as the sides of ``shared_kinematics``."""
    import shared_kinematics as sk  # noqa: PLC0415

    return [sk.Side(name=name.value, kind=side.kind, n=side.n, d=side.d) for name, side in sides.items()]


def shared_box(box: WorkspaceBox) -> 'sk.Box':
    """``box`` as the box of ``shared_kinematics``, with the allowances of each side."""
    import shared_kinematics as sk  # noqa: PLC0415

    return sk.Box(sides=shared_sides(box.sides), finger_bend_travel=box.finger_bend_travel, margin=box.margin)


def shared_attachments(guard: Guard) -> list['sk.Attachment']:
    """The ``attachments`` of ``guard`` as the attachments of ``shared_kinematics``."""
    import shared_kinematics as sk  # noqa: PLC0415

    return [sk.Attachment.model_validate(a, from_attributes=True) for a in guard.attachments]


class GuardTally:
    """The ``GuardReport`` that the guard of an arm keeps while the arm holds a workspace box, from the time that the
    box was set. A side that is not a ``BoxSide`` raises ValueError."""

    def __init__(self) -> None:
        self._bindings = dict.fromkeys(BoxSide, 0)
        self._self_bindings = 0
        self._deepest = dict.fromkeys(BoxSide, 0.0)
        self._committed_target: np.ndarray | None = None

    def commit(self, target: np.ndarray, clip: 'sk.ClipResult', *, count: bool = True) -> np.ndarray:
        """Keep ``clip.q`` as the committed target of the move to ``target``, and return it. With ``count``, where it
        cuts ``target``, count each side and the self pairs that stopped the move."""
        committed = np.asarray(clip.q, dtype=np.float64)
        self._committed_target = committed
        if count and not np.array_equal(committed, target):
            for side in clip.bound_sides:
                self._bindings[BoxSide(side)] += 1
            self._self_bindings += int(clip.self_bound)
        return committed

    def record_depth(self, distances: 'sk.Distances') -> None:
        """Keep, per side, the deepest pass of a bounded part past its floor in ``distances``."""
        for row in distances.planes:
            side = BoxSide(row.side)
            self._deepest[side] = max(self._deepest[side], row.floor - row.distance)

    @property
    def report(self) -> GuardReport:
        return GuardReport(dict(self._bindings), self._self_bindings, dict(self._deepest), self._committed_target)


@dataclass(frozen=True)
class GuardSlots:
    """The slots of a ``GuardReport`` in the float32 array of an arm state, from ``offset``, for an arm of ``joints``
    joints: 1 while the arm holds a box, then the bindings per side, the self bindings, the deepest pass per side and
    the committed target. The slots after the first hold a report only while it is 1."""

    offset: int
    joints: int
    # A count takes two slots, count // COUNT_BASE and count % COUNT_BASE: float32 holds each integer below 2**24.
    COUNT_BASE: ClassVar[int] = 2**24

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
            self._put_count(array, self._bindings + 2 * i, report.bindings[side])
        self._put_count(array, self._self_bindings, report.self_bindings)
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
            bindings={side: self._count_at(array, self._bindings + 2 * i) for i, side in enumerate(BoxSide)},
            self_bindings=self._count_at(array, self._self_bindings),
            deepest={side: float(depth) for side, depth in zip(BoxSide, deepest, strict=True)},
            committed_target=None if np.isnan(target).any() else target,
        )

    @staticmethod
    def _count_at(array: np.ndarray, offset: int) -> int:
        high, low = array[offset : offset + 2]
        return int(high) * GuardSlots.COUNT_BASE + int(low)

    @staticmethod
    def _put_count(array: np.ndarray, offset: int, count: int) -> None:
        array[offset : offset + 2] = divmod(count, GuardSlots.COUNT_BASE)
