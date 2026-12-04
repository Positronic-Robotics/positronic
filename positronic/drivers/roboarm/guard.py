from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from positronic import geom

from . import BoxSide


@dataclass(frozen=True)
class Side:
    """One side of the workspace box, in the rig frame: a point x is inside when n . x + d >= 0.

    A ``surface`` side is a real desk or wall. A ``virtual`` side is a line that an operator chose.
    """

    kind: Literal['surface', 'virtual']
    n: tuple[float, float, float]  # of unit length, toward the inside
    d: float


@dataclass(frozen=True)
class Guard:
    """The workspace guard of one arm: the box sides, the allowances, and the self-collision clip.

    A finger pad may go below a ``surface`` desk side by ``finger_bend_travel``, m. Every other part keeps ``margin``,
    m, inside every side. ``base_pose`` is the arm base in the rig frame. With ``clip_self_collision``, the guard stops
    each joint move before two arm links, or the gripper and an arm link, come too close. A guard with no side sets no
    box. A key of ``sides`` that is not a ``BoxSide`` raises ValueError.
    """

    sides: Mapping[BoxSide, Side]
    finger_bend_travel: float = 0.0
    margin: float = 0.005
    base_pose: geom.Transform3D = field(default_factory=geom.Transform3D)
    clip_self_collision: bool = True

    def __post_init__(self):
        # A config file names a side by its string
        object.__setattr__(self, 'sides', {BoxSide(name): side for name, side in self.sides.items()})
