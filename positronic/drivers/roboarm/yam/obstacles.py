"""The fixed obstacles that a YAM arm keeps clear of, in each command to its chain."""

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
    """The fixed obstacles of an arm. Each command to the chain, of any move, keeps the arm clear of ``boxes``: the
    park, the start move, blocking moves and streamed targets.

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


def distances(points: np.ndarray, boxes: tuple[Box, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The signed distance of each of ``points`` (N x 3) to each of ``boxes`` (N x B), negative inside, and the
    direction (N x B x 3) in which that distance grows."""
    lower = np.array([box.lower for box in boxes])
    upper = np.array([box.upper for box in boxes])
    return box_distances(points[:, None, :], lower, upper)


def box_distances(points: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The signed distance of ``points`` (... x 3) to the boxes from ``lower`` to ``upper`` (... x 3), which broadcast
    with ``points``, negative inside, and the direction (... x 3) in which that distance grows."""
    off = points - np.clip(points, lower, upper)
    distance = np.linalg.norm(off, axis=-1)
    inside = distance == 0.0
    normal = off / np.where(inside, 1.0, distance)[..., None]
    if inside.any():
        p, low, high = (np.broadcast_to(a, off.shape)[inside] for a in (points, lower, upper))
        to_faces = np.concatenate([p - low, high - p], axis=-1)
        face = np.argmin(to_faces, axis=-1)
        distance[inside] = -to_faces[np.arange(len(face)), face]
        normal[inside] = np.eye(3)[face % 3] * np.where(face < 3, -1.0, 1.0)[:, None]
    return distance, normal


# A projection of a step onto its obstacle bounds adds the bounds it breaks this many times at most
_PROJECTION_PASSES = 8


def bounded_step(step: np.ndarray, rows: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """The joint step nearest to ``step`` with ``rows @ step >= bounds``.

    An active set adds the rows that the step breaks and projects ``step`` onto them. A step that still breaks a row
    after ``_PROJECTION_PASSES`` is scaled toward the zero step, which keeps every row of a bound of zero or less. With
    a broken row of a positive bound, the step is zero.
    """
    x, active = step, np.zeros(len(rows), bool)
    for _ in range(_PROJECTION_PASSES):
        broken = rows @ x < bounds - 1e-12
        if not broken.any():
            return x
        active |= broken
        while True:
            a = rows[active]
            pull = np.linalg.solve(a @ a.T + 1e-12 * np.eye(len(a)), bounds[active] - a @ step)
            if np.all(pull >= 0):
                break
            active[np.flatnonzero(active)[pull < 0]] = False
        x = step + a.T @ pull
    moves = rows @ x
    shrinks = moves < bounds
    if np.any(bounds[shrinks] > 0.0):
        return np.zeros_like(x)
    if shrinks.any():
        x = x * float(np.min(bounds[shrinks] / moves[shrinks]))
    return x
