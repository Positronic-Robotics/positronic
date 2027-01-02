"""The numpy reference of the YAM obstacle check, which the tests compare ``shared_kinematics.ObstacleCheck`` with. Its
frames and Jacobians come from MuJoCo."""

import functools
from typing import TYPE_CHECKING, NamedTuple

import mujoco as mj
import numpy as np

from positronic import geom
from positronic.drivers.roboarm.obstacles import Box, Obstacles
from positronic.drivers.roboarm.yam.kinematics import YamKinematics

if TYPE_CHECKING:
    import shared_kinematics as sk  # pyright: ignore[reportMissingImports]

# No point of the arm and its gripper is farther than this from a joint axis
REACH_M = 1.0


class ClearBodies(NamedTuple):
    """The frames of the bodies of ``CLEAR_BODIES`` at some joints, in the arm-base frame."""

    origins: np.ndarray  # B x 3
    rotations: np.ndarray  # B x 3 x 3


def _put_clear_joints(kin: YamKinematics, q: np.ndarray) -> None:
    data = kin._data
    data.qpos[:] = 0.0
    data.qpos[kin._qpos_ids] = q
    for adr, value in kin._open_fingers.items():
        data.qpos[adr] = value
    mj.mj_kinematics(kin._model, data)


def clear_bodies(kin: YamKinematics, q: np.ndarray) -> ClearBodies:
    """The frames of ``CLEAR_BODIES`` at joints ``q``, with open fingers."""
    _put_clear_joints(kin, q)
    ids = kin._clear_body_ids
    return ClearBodies(kin._data.xpos[ids].copy(), kin._data.xmat[ids].reshape(-1, 3, 3).copy())


def clear_jacobians(kin: YamKinematics, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Jacobians in the joints of the shift of the origin and of the turn of each of ``CLEAR_BODIES``, at joints
    ``q`` with open fingers: B x 3 x 6 each, in the arm-base frame."""
    model, data = kin._model, kin._data
    _put_clear_joints(kin, q)
    mj.mj_comPos(model, data)
    shift, turn = np.zeros((len(kin._clear_body_ids), 3, 6)), np.zeros((len(kin._clear_body_ids), 3, 6))
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for i, body in enumerate(kin._clear_body_ids):
        mj.mj_jacBody(model, data, jacp, jacr, body)
        shift[i], turn[i] = jacp[:, kin._dof_ids], jacr[:, kin._dof_ids]
    return shift, turn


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


def distances(points: np.ndarray, boxes: tuple[Box, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The signed distance of each of ``points`` (N x 3) to each of ``boxes`` (N x B), negative inside, and the
    direction (N x B x 3) in which that distance grows."""
    lower = np.array([box.lower for box in boxes])
    upper = np.array([box.upper for box in boxes])
    return box_distances(points[:, None, :], lower, upper)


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


class Pairs(NamedTuple):
    """Pairs of a point of the arm and an obstacle, in the world frame."""

    key: np.ndarray  # the index of the body of the point times the number of obstacles, plus the index of the obstacle
    body: np.ndarray  # the index of the body of the point in ``CLEAR_BODIES``
    point: np.ndarray  # the index of the point over the points of ``YamKinematics.clear_shapes``, in order
    box: np.ndarray  # the index of the obstacle
    gap: np.ndarray  # meters
    normal: np.ndarray  # x 3, the direction in which the gap grows
    lever: np.ndarray  # x 3, the arm from the origin of the body to the point, crossed with the normal
    pose: np.ndarray  # the index of the pose of the gap, the normal and the lever: 0 for the joints sent, 1 for read


class Scene:
    """The bodies of the arm of ``kin`` at ``base``, and ``obstacles``, as the arrays that ``Gaps`` reads at any
    joints."""

    def __init__(self, kin: YamKinematics, obstacles: Obstacles, base: geom.Transform3D):
        matrix = base.as_matrix
        self.kin, self.shapes, self.boxes = kin, kin.clear_shapes, obstacles.boxes
        self.rotation, self.shift = matrix[:3, :3], matrix[:3, 3]
        # The sphere of each body: the middle of the bounds of its points, out to the farthest point plus its cover
        self.centers = np.array([(s.points.min(axis=0) + s.points.max(axis=0)) / 2 for s in self.shapes])
        self.radii = np.array([
            np.max(np.linalg.norm(s.points - c, axis=1) + s.cover_m)
            for s, c in zip(self.shapes, self.centers, strict=True)
        ])
        self.clearance = np.array([
            obstacles.fingertip_clearance_m if s.fingertip else obstacles.link_clearance_m for s in self.shapes
        ])
        self.lower = np.array([box.lower for box in self.boxes])
        self.upper = np.array([box.upper for box in self.boxes])
        self.first = np.cumsum([0] + [len(s.points) for s in self.shapes])  # the index of the first point of a body
        self.points = np.concatenate([s.points for s in self.shapes])
        self.cover = np.concatenate([s.cover_m for s in self.shapes])


class Gaps:
    """The gaps of the points of the arm of ``scene`` to its obstacles at joints ``q``, in the world frame. With
    ``measured`` joints, each point has a pair at ``q`` and a pair at ``measured``, and ``least`` is the smaller limit.
    A point stands for the mesh near it, so its gap is its distance less its cover and its clearance.

    A sphere around the points of each body gives a lower limit of the gaps of the body to each obstacle, ``least``,
    and of the approach of the body to each obstacle in a joint step, ``least_approach``. ``pairs`` finds the gap of
    each point of a body to an obstacle once, when it is first asked for.
    """

    # A sphere test takes each lower limit this much lower, so that a rounding error does not let it pass a point
    ROUNDING_M = 1e-9

    def __init__(self, scene: Scene, q: np.ndarray, measured: np.ndarray | None = None):
        kin, rotation = scene.kin, scene.rotation
        self._scene, self._kin, self._rotation = scene, kin, rotation
        self._qs = [q] if measured is None else [q, measured]
        self._shapes, self._boxes = scene.shapes, scene.boxes
        frames = [clear_bodies(kin, q)] if measured is None else [clear_bodies(kin, q), clear_bodies(kin, measured)]
        self._poses = [(rotation @ f.rotations, f.origins @ rotation.T + scene.shift) for f in frames]
        self._radii, self._clearance, self._first = scene.radii, scene.clearance, scene.first
        self._lower, self._upper = scene.lower, scene.upper
        self._pairs: dict[tuple[int, int], Pairs] = {}
        self._at: dict[int, list[np.ndarray]] = {}
        self._least_approach: dict[bytes, np.ndarray] = {}  # of each joint step asked for, by its bytes
        none = np.empty(0, dtype=int)
        self._none = Pairs(none, none, none, none, np.empty(0), np.empty((0, 3)), np.empty((0, 3)), none)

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
        both = [clear_jacobians(self._kin, q) for q in self._qs]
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

    def pairs(self, keys: np.ndarray) -> Pairs:
        """The pairs of each point of a body and an obstacle, for each (body, obstacle) of ``keys``, in the order of
        ``keys`` and then of the points."""
        if fresh := [(int(b), int(k)) for b, k in keys if (b, k) not in self._pairs]:
            self._pairs.update(zip(fresh, self._fresh_pairs(fresh), strict=True))
        blocks = [self._pairs[b, k] for b, k in keys] or [self._none]
        if len(blocks) == 1:
            return blocks[0]
        return Pairs(*(np.concatenate(fields) for fields in zip(*blocks, strict=True)))

    def _fresh_pairs(self, keys: list[tuple[int, int]]) -> list[Pairs]:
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
            found = Pairs(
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
            Pairs(*(np.concatenate([fields[f][k] for fields in of_pose]) for f in range(len(Pairs._fields))))
            for k in range(len(keys))
        ]

    def _points(self, b: int) -> list[np.ndarray]:
        """The points of body ``b`` at each of the joints."""
        if b not in self._at:
            self._at[b] = [self._shapes[b].points @ r[b].T + o[b] for r, o in self._poses]
        return self._at[b]

    def gaps_of(self, pairs: Pairs) -> np.ndarray:
        """The gap of each point and obstacle of ``pairs`` at the joints of these gaps, at the pose of the pair."""
        local, cover = self._scene.points[pairs.point], self._scene.cover[pairs.point]
        low, high = self._lower[pairs.box], self._upper[pairs.box]
        rotations, origins = (np.array(part)[pairs.pose, pairs.body] for part in zip(*self._poses, strict=True))
        distance = box_distances(np.einsum('nij,nj->ni', rotations, local) + origins, low, high)[0]
        return distance - cover - self._clearance[pairs.body]

    def approach(self, pairs: Pairs, x: np.ndarray) -> np.ndarray:
        """How far the joint step ``x`` from ``q`` moves each point of ``pairs`` along its normal."""
        shift, turn = self._jacobians
        moves, turns = (shift @ x)[pairs.pose, pairs.body], (turn @ x)[pairs.pose, pairs.body]
        return np.einsum('ij,ij->i', pairs.normal, moves) + np.einsum('ij,ij->i', pairs.lever, turns)

    def row(self, pairs: Pairs, i: int) -> np.ndarray:
        """The approach of pair ``i`` of ``pairs`` per joint."""
        shift, turn = self._jacobians
        at, b = pairs.pose[i], pairs.body[i]
        return pairs.normal[i] @ shift[at, b] + pairs.lever[i] @ turn[at, b]


# `clear_step` adds the pairs that a step breaks this many times, then scales the step toward rest
CLEAR_ROUNDS = 3
# `clear_step` halves a step that curves into a clearance this many times at most, then stops the arm
KEPT_OUT_HALVINGS = 4


def clear_step(
    scene: Scene,
    sent: np.ndarray,
    measured: np.ndarray,
    step: np.ndarray,
    rate: float,
    low: np.ndarray,
    high: np.ndarray,
    within_farthest: bool,
) -> np.ndarray:
    """The reference of ``ObstacleCheck.clear_step``: the joint step nearest to ``step`` from ``sent`` that keeps each
    point of the arm clear of the obstacles, at ``sent`` and at the joints ``measured``. It moves a point toward an
    obstacle no farther than ``rate`` times its gap, and turns each joint from ``low`` to ``high``. With
    ``within_farthest``, it turns no joint farther than ``step`` turns its farthest one.

    Where ``step`` is within ``low`` and ``high``, so is the step kept clear, unless only a sharper stop keeps the arm
    clear."""
    gaps = Gaps(scene, sent, measured)
    if spheres_keep_clear(gaps.least, rate, step):
        return step
    # A step whose least approach of a body to an obstacle is no less than this keeps each pair of the two
    keeps = Gaps.ROUNDING_M - rate * np.maximum(gaps.least, 0.0)

    def near(x: np.ndarray) -> tuple[Pairs, np.ndarray]:
        """The pairs of a point and an obstacle that the step ``x`` can break, and the bound of each: a pair keeps
        clear where its approach in the step is no less than its bound."""
        found = gaps.pairs(np.argwhere(gaps.least_approach(x) < keeps))
        return found, -rate * np.maximum(found.gap, 0.0)

    farthest = float(np.max(np.abs(step)))
    chosen: dict[tuple[int, int, int], tuple[np.ndarray, float]] = {}  # the row and the bound of a pair
    for _ in range(CLEAR_ROUNDS):
        pairs, bounds = near(step)
        slack = gaps.approach(pairs, step) - bounds
        if np.all(slack >= -1e-12):
            pairs, entered, curve = entered_pairs(scene, measured, gaps, sent, step)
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
        if within_farthest:  # a shorter step keeps each bound of zero or less, and curves less
            step = step * min(1.0, farthest / max(float(np.max(np.abs(step))), 1e-12))
    # The step shrinks toward the slowest step within the cap. That step brakes as hard as the cap lets it, so the
    # arm takes it where it keeps each point out of its clearance, though it comes nearer than the approach rate.
    # Only where it does not, the step shrinks toward rest.
    rest = np.zeros_like(step)
    slowest = np.clip(rest, low, high)
    towards = [slowest, rest] if np.any(slowest) else [rest]
    part = kept_part(gaps, rate, step, slowest)
    if part is None and kept_part(gaps, 1.0, slowest, slowest) is None:
        towards = [rest]
        part = kept_part(gaps, rate, step, rest)
    step = towards[0] + (step - towards[0]) * (part or 0.0)
    # A step that curves into a clearance halves toward the same steps, and toward rest where those curve in too
    for toward in [toward for toward in towards if np.any(toward != step)]:
        for _ in range(KEPT_OUT_HALVINGS):
            if not len(entered_pairs(scene, measured, gaps, sent, step)[1]):
                return step
            step = toward + (step - toward) / 2.0
    return rest


def spheres_keep_clear(least: np.ndarray, rate: float, step: np.ndarray) -> bool:
    """Whether the lower limits ``least`` of the gaps of each body show that ``step`` keeps clear: no point moves
    far enough to come nearer to an obstacle than ``rate`` times its gap, or to curve into its clearance."""
    # No point of the sphere of a body is farther than _REACH_M from a joint axis, so it moves no farther than this
    travel = REACH_M * float(np.sum(np.abs(step)))
    curve = 0.5 * REACH_M * float(np.sum(np.abs(step))) ** 2
    return bool(
        np.all(rate * np.maximum(least, 0.0) - travel >= 2 * Gaps.ROUNDING_M)
        and np.all(least - travel >= curve + Gaps.ROUNDING_M)
    )


def kept_part(gaps: Gaps, rate: float, step: np.ndarray, toward: np.ndarray) -> float | None:
    """The largest part, up to 1, of the way from ``toward`` to ``step`` whose joint step moves each point toward
    an obstacle no farther than ``rate`` times its gap. None where no part does."""
    keeps = Gaps.ROUNDING_M - rate * np.maximum(gaps.least, 0.0)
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


def entered_pairs(
    scene: Scene, measured: np.ndarray, gaps: Gaps, sent: np.ndarray, step: np.ndarray
) -> tuple[Pairs, np.ndarray, np.ndarray]:
    """The pairs near enough for ``step`` to bring into a clearance, the index of each pair that the joints the step
    reaches hold deeper in its clearance than ``gaps`` does, and how far each of those curves past its linear
    approach. The bounds of a step are linear, so a turn can curve a point along an obstacle into it."""
    # A point curves off its linear move by half of its distance to the joint axes times the square of the turn
    curve = 0.5 * REACH_M * float(np.sum(np.abs(step))) ** 2
    pairs = gaps.pairs(np.argwhere(gaps.least + gaps.least_approach(step) < curve))
    linear = pairs.gap + gaps.approach(pairs, step)
    near = np.flatnonzero(linear < curve)
    if not len(near):
        return pairs, near, np.empty(0)
    after = Gaps(scene, sent + step, measured + step)
    gap = after.gaps_of(Pairs(*(field[near] for field in pairs)))
    deeper = gap < np.minimum(pairs.gap[near], 0.0) - Gaps.ROUNDING_M
    return pairs, near[deeper], linear[near[deeper]] - gap[deeper]


def least_gap(scene: Scene, q: np.ndarray) -> float:
    """The least gap of any point of the arm at joints ``q`` to any obstacle."""
    gaps = Gaps(scene, q)
    bodies, boxes = gaps.least.shape
    return float(gaps.pairs(np.array([(b, k) for b in range(bodies) for k in range(boxes)])).gap.min())


class ReferenceCheck:
    """A stand-in for the ``compiled`` obstacle check of ``scene`` whose steps come from ``clear_step``. Of each step,
    ``gaps`` takes how far the compiled step is from the reference step, and ``cuts`` whether the reference cut it."""

    def __init__(self, compiled: 'sk.ObstacleCheck', scene: Scene, gaps: list[float], cuts: list[bool]):
        self._compiled, self._scene, self._gaps, self._cuts = compiled, scene, gaps, cuts

    def least_gap(self, q: np.ndarray) -> float:
        return self._compiled.least_gap(q)

    def clear_step(
        self,
        sent: np.ndarray,
        measured: np.ndarray,
        step: np.ndarray,
        rate: float,
        low: np.ndarray,
        high: np.ndarray,
        within_farthest: bool,
    ) -> np.ndarray:
        kept = clear_step(self._scene, sent, measured, step, rate, low, high, within_farthest)
        compiled = self._compiled.clear_step(sent, measured, step, rate, low, high, within_farthest)
        self._gaps.append(float(np.max(np.abs(compiled - kept))))
        self._cuts.append(bool(np.any(kept != step)))
        return kept


class Step(NamedTuple):
    q: np.ndarray


class Tick(NamedTuple):
    step: Step
    obstacle_cut: bool


class ReferenceStream:
    """A stand-in for ``shared_kinematics.GuardedStream`` with no guard: ``stream`` takes each step, and ``check`` keeps
    it clear of the obstacles, as the guarded stream does with its own check and ``approach_rate``."""

    def __init__(self, stream: 'sk.JointStream', check: ReferenceCheck, approach_rate: float):
        self._stream, self._check, self._approach_rate = stream, check, approach_rate

    @property
    def speeds(self) -> np.ndarray:
        return self._stream.speeds

    def reset(self, q: np.ndarray, now: float, speeds: np.ndarray) -> None:
        self._stream.reset(q, now, speeds)

    def set_limits(self, limits: 'sk.RateLimits') -> None:
        self._stream.set_limits(limits)

    def commit(self, q_sent: np.ndarray) -> None:
        self._stream.commit(q_sent)

    def step_bounds(self, now: float) -> 'sk.StepBounds':
        return self._stream.step_bounds(now)

    def tick(self, goal: np.ndarray, q_read: np.ndarray, now: float) -> Tick:
        sent, bounds = np.array(self._stream.sent), self.step_bounds(now)
        out = self._stream.step(goal, now)
        step = np.asarray(out.q) - sent
        if not np.any(step):
            return Tick(Step(np.asarray(out.q)), False)
        low, high = np.minimum(bounds.least, step), np.maximum(bounds.most, step)
        clear = self._check.clear_step(sent, q_read, step, self._approach_rate * out.dt, low, high, False)
        if np.array_equal(clear, step):
            return Tick(Step(np.asarray(out.q)), False)
        self._stream.commit(sent + clear)
        return Tick(Step(sent + clear), True)
