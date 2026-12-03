"""How a streamed target moves a YAM arm, and the fixed obstacles that the arm keeps clear of."""

from dataclasses import dataclass

import numpy as np

from .kinematics import FOLLOW_ITERATIONS, FOLLOW_STEPS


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
class StreamTuning:
    """How a streamed target moves this arm, past the joint speed cap that every stream has.

    ``max_joint_accel_rad_s2`` caps the joint acceleration of a followed Cartesian target and of a turn to another
    posture; None caps nothing. A joint target keeps the speed cap alone. A followed target that the posture misses for
    ``turn_after_s`` turns the arm to the IK answer in another posture where that answer costs less, at
    ``turn_speed_rad_s``. The turn holds after ``turn_after_s`` with no command. A joint that moves faster as the turn
    starts slows to that speed within the acceleration cap, and never moves faster than the joint speed cap. The cost of
    a posture is its miss, a turn of 1 rad weighing as 0.1 m, plus ``travel_cost_m_per_rad`` for each radian of the
    joint that travels farthest to it.
    ``search_steps_per_tick`` caps the LM steps of a search of the postures in a tick; it holds one follow
    (``kinematics.FOLLOW_STEPS``) at least, the largest piece of a search.
    ``follow_iterations`` sets the damped least squares steps that follow the target in each tick; the follows of a
    search keep ``kinematics.FOLLOW_ITERATIONS``.

    Each command to the chain, of any move, keeps the arm clear of ``obstacles``: a point of the arm moves toward an
    obstacle no faster than ``approach_rate_per_s`` times its gap, to first order in the step, and stops at the gap of
    zero, checked at the joints the step reaches. Along the obstacle it moves freely. The gap is the smaller of the gaps
    at the joints sent and at the last joints read, so that an arm that sags below its command keeps clear too. A point
    stands for the mesh vertices near it, so its gap is its distance less how far they reach from it, less
    ``fingertip_clearance_m`` for a fingertip point and ``link_clearance_m`` for any other point.
    ``fingertip_clearance_m`` can be negative, so that the fingertips press on the table.
    """

    max_joint_accel_rad_s2: float | None = None
    turn_speed_rad_s: float = 1.5
    turn_after_s: float = 0.3
    travel_cost_m_per_rad: float = 0.02
    search_steps_per_tick: int = 10
    follow_iterations: int = FOLLOW_ITERATIONS
    obstacles: tuple[Box, ...] = ()
    fingertip_clearance_m: float = 0.0
    link_clearance_m: float = 0.01
    approach_rate_per_s: float = 2.0

    def __post_init__(self):
        accel = self.max_joint_accel_rad_s2
        if accel is not None and (isinstance(accel, bool) or not (np.isfinite(accel) and accel > 0)):
            raise ValueError(f'max_joint_accel_rad_s2 needs a finite positive value or None, not {accel!r}')
        positive = (self.turn_speed_rad_s, self.turn_after_s, self.travel_cost_m_per_rad, self.approach_rate_per_s)
        for value in positive:
            if isinstance(value, bool) or not (np.isfinite(value) and value > 0):
                raise ValueError(f'a stream setting needs a finite positive value, not {value!r}')
        for count, least in ((self.search_steps_per_tick, FOLLOW_STEPS), (self.follow_iterations, 1)):
            if isinstance(count, bool) or not isinstance(count, int) or count < least:
                raise ValueError(f'a count of steps needs an int of {least} or more, not {count!r}')
        link = self.link_clearance_m
        if isinstance(link, bool) or not (np.isfinite(link) and link >= 0):
            raise ValueError(f'link_clearance_m needs a finite value >= 0, not {self.link_clearance_m}')
        if isinstance(self.fingertip_clearance_m, bool) or not np.isfinite(self.fingertip_clearance_m):
            raise ValueError(f'fingertip_clearance_m needs a finite value, not {self.fingertip_clearance_m}')


# The stream defaults: the joint speed cap, and no acceleration cap
DEFAULT_STREAM = StreamTuning()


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
