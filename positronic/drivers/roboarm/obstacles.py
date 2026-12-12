"""The fixed obstacles that an arm keeps clear of."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Box:
    """An axis-aligned box in meters, in the world frame: a table, the plate under the feet, a wall."""

    lower: tuple[float, float, float]
    upper: tuple[float, float, float]

    def __post_init__(self):
        corners = np.array([self.lower, self.upper], dtype=np.float64)
        if corners.shape != (2, 3) or not np.all(np.isfinite(corners)) or not np.all(corners[0] < corners[1]):
            raise ValueError(f'a box needs finite 3D corners with lower < upper, not {self.lower}, {self.upper}')


@dataclass(frozen=True)
class Obstacles:
    """The fixed obstacles of an arm. Each command of a driver that takes them keeps the arm clear of ``boxes``.

    A point of the arm moves toward an obstacle no faster than ``approach_rate_per_s`` times its gap, to first order in
    the step, and stops at the gap of zero, checked at the joints the step reaches. Along the obstacle it moves freely.
    The gap is the smaller of the gaps at the joints sent and at the last joints read, so that an arm that sags below
    its command keeps clear too. A point stands for the mesh near it, so its gap is its distance less how far that mesh
    reaches from it, less ``fingertip_clearance_m`` for a fingertip point and ``link_clearance_m`` for any other point.
    ``fingertip_clearance_m`` can be negative, so that the fingertips press on the table.
    """

    boxes: tuple[Box, ...] = ()
    fingertip_clearance_m: float = 0.0
    link_clearance_m: float = 0.01
    approach_rate_per_s: float = 2.0

    def __post_init__(self):
        rate = self.approach_rate_per_s
        if isinstance(rate, bool) or not (np.isfinite(rate) and rate > 0):
            raise ValueError(f'approach_rate_per_s needs a finite positive value, not {rate!r}')
        link = self.link_clearance_m
        if isinstance(link, bool) or not (np.isfinite(link) and link >= 0):
            raise ValueError(f'link_clearance_m needs a finite value >= 0, not {link!r}')
        if isinstance(self.fingertip_clearance_m, bool) or not np.isfinite(self.fingertip_clearance_m):
            raise ValueError(f'fingertip_clearance_m needs a finite value, not {self.fingertip_clearance_m!r}')


# No obstacles: the arm moves within its joint range alone
NO_OBSTACLES = Obstacles()
