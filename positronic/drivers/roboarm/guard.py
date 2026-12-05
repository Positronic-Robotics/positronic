from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from positronic import geom

from . import BoxSide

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
class Guard:
    """The workspace guard of one arm: the box that the arm holds at the start, and the self-collision clip.

    ``box`` None starts the arm with no box. With ``clip_self_collision``, the guard stops each joint move before two
    arm links, or the gripper and an arm link, come too close.
    """

    box: WorkspaceBox | None = None
    clip_self_collision: bool = True


def shared_box(box: WorkspaceBox) -> 'sk.Box':
    """``box`` as the box of ``shared_kinematics``, with the allowances of each side."""
    import shared_kinematics as sk  # noqa: PLC0415

    return sk.Box(
        sides=[sk.Side(name=name.value, kind=side.kind, n=side.n, d=side.d) for name, side in box.sides.items()],
        finger_bend_travel=box.finger_bend_travel,
        margin=box.margin,
    )
