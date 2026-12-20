"""An independent judge of YAM arm motion: the Menagerie YAM model in MuJoCo measures how far each part of the arm is
from each side of the work space.

The model comes from google-deepmind/mujoco_menagerie (``menagerie_i2rt_yam/PROVENANCE.md``). It is not the model
that the driver solves on, nor the capsules of a guard, so a fault in those does not hide in the judge.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist

from positronic import geom

MODEL_PATH = Path(__file__).parent / 'menagerie_i2rt_yam' / 'yam_linear_4310.xml'
# The base body of the Menagerie model in the base frame of the bundled YAM model: the bundled base is at the bottom
# of the arm base, 9.5 mm lower (positronic/assets/i2rt_yam/PROVENANCE.md).
MENAGERIE_BASE_IN_BASE = geom.Transform3D(np.array([0.0, 0.0, 0.0095]))
ARM_JOINTS = ('joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6')
FINGER_JOINTS = ('left_finger', 'right_finger')
FINGER_TRAVEL_M = 0.0475  # the slide of each finger from closed (0) to open
# The base sits on the mount and cannot move. The D405 camera of the Menagerie model is not on the rigs.
SKIPPED_BODIES = ('arm', 'wrist_camera')


@dataclass(frozen=True)
class HalfSpace:
    """One side of the work space, in the world frame: a point x is inside when ``normal . x + offset >= 0``."""

    name: str
    normal: tuple[float, float, float]
    offset: float


@dataclass(frozen=True)
class Part:
    """The visual meshes of one body of the model, as the corners of their convex hulls in each geom frame."""

    body: str
    geoms: tuple[int, ...]
    corners: tuple[np.ndarray, ...]


class MenagerieYam:
    """The Menagerie YAM arm with its ``linear_4310`` gripper, mounted at ``base_pose`` in the world frame."""

    def _parts(self) -> tuple[Part, ...]:
        model = self.model
        by_body: dict[str, list[int]] = {}
        for g in range(model.ngeom):
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_contype[g] != 0:
                continue  # the visual meshes have no contacts; the collision geoms are simple shapes
            body = model.body(model.geom_bodyid[g]).name
            if body not in SKIPPED_BODIES:
                by_body.setdefault(body, []).append(g)
        parts = []
        for body, geoms in by_body.items():
            corners = []
            for g in geoms:
                mesh = model.geom_dataid[g]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                vertices = np.asarray(model.mesh_vert[start : start + count], dtype=np.float64)
                corners.append(vertices[ConvexHull(vertices).vertices])
            parts.append(Part(body, tuple(geoms), tuple(corners)))
        return tuple(parts)

    def __init__(self, base_pose: geom.Transform3D):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        world = base_pose * MENAGERIE_BASE_IN_BASE
        self._rotation = world.rotation.as_rotation_matrix
        self._translation = world.translation
        self._arm_qpos = [self.model.jnt_qposadr[self.model.joint(name).id] for name in ARM_JOINTS]
        self._finger_qpos = [self.model.jnt_qposadr[self.model.joint(name).id] for name in FINGER_JOINTS]
        self.parts = self._parts()
        self._geom_rows: list[tuple[int, slice, np.ndarray]] = []
        self._part_starts = np.zeros(len(self.parts), dtype=np.intp)
        row = 0
        for i, part in enumerate(self.parts):
            self._part_starts[i] = row
            for g, local in zip(part.geoms, part.corners, strict=True):
                self._geom_rows.append((g, slice(row, row + len(local)), local))
                row += len(local)
        self._world = np.empty((row, 3))

    def pose(self, joints: np.ndarray, opening: float) -> None:
        """Set the arm joints and the fingers; ``opening`` is the open width as a fraction, 0 closed and 1 open."""
        self.data.qpos[self._arm_qpos] = joints
        self.data.qpos[self._finger_qpos] = np.clip(opening, 0.0, 1.0) * FINGER_TRAVEL_M
        mujoco.mj_kinematics(self.model, self.data)

    def corners(self) -> np.ndarray:
        """The hull corners of all parts in the world frame at the last pose, part after part."""
        for g, rows, local in self._geom_rows:
            self._world[rows] = local @ self.data.geom_xmat[g].reshape(3, 3).T + self.data.geom_xpos[g]
        return self._world @ self._rotation.T + self._translation

    def side_distances(self, joints: np.ndarray, opening: float, sides: tuple[HalfSpace, ...]) -> np.ndarray:
        """The signed distance of each part (rows, in ``parts`` order) to each side (columns), in m.

        The distance of a mesh to a plane is least at a corner of its hull, so this is exact for the mesh.
        """
        self.pose(joints, opening)
        norms = np.array([np.linalg.norm(s.normal) for s in sides])
        normals = np.array([s.normal for s in sides]) / norms[:, None]
        offsets = np.array([s.offset for s in sides]) / norms
        return np.minimum.reduceat(self.corners() @ normals.T + offsets, self._part_starts, axis=0)


class Source(StrEnum):
    """Which joints of a trace the judge measured."""

    SENT = 'sent'  # the joints that the driver sent
    ARM = 'arm'  # where the arm was


@dataclass(frozen=True)
class Nearest:
    """The least distance of the arm to one side over a trace: where it was, and when."""

    side: str
    distance: float
    part: str
    at_s: float
    source: Source


@dataclass
class Verdict:
    """What the judge found over a trace: the least distance to each side, and each sample past a side."""

    nearest: dict[str, Nearest] = field(default_factory=dict)
    contacts: list[Nearest] = field(default_factory=list)  # each sample whose least distance is below 0

    @property
    def least(self) -> float:
        return min((n.distance for n in self.nearest.values()), default=np.inf)


def judge(
    model: MenagerieYam,
    sides: tuple[HalfSpace, ...],
    times: np.ndarray,
    joints: np.ndarray,
    openings: np.ndarray,
    source: Source,
    verdict: Verdict | None = None,
) -> Verdict:
    """Measure each sample of a trace against ``sides``, and add it to ``verdict``."""
    verdict = Verdict() if verdict is None else verdict
    for t, q, opening in zip(times, joints, openings, strict=True):
        distances = model.side_distances(q, float(opening), sides)
        for j, side in enumerate(sides):
            i = int(np.argmin(distances[:, j]))
            found = Nearest(side.name, float(distances[i, j]), model.parts[i].body, float(t), source)
            held = verdict.nearest.get(side.name)
            if held is None or found.distance < held.distance:
                verdict.nearest[side.name] = found
            if found.distance < 0.0:
                verdict.contacts.append(found)
    return verdict


@dataclass(frozen=True)
class ArmGap:
    """The least distance between the parts of two arms over a trace: where it was, and when."""

    distance: float
    parts: tuple[str, str]
    at_s: float
    source: Source


def _nearest_on_triangle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """The point of the triangle ``a b c`` nearest to the origin, and the corners of the face, edge or corner that
    holds it (Ericson, Real-Time Collision Detection, 5.1.5)."""
    ab, ac = b - a, c - a
    d1, d2 = -ab @ a, -ac @ a
    if d1 <= 0 and d2 <= 0:
        return a, [a]
    d3, d4 = -ab @ b, -ac @ b
    if d3 >= 0 and d4 <= d3:
        return b, [b]
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + d1 / (d1 - d3) * ab, [a, b]
    d5, d6 = -ab @ c, -ac @ c
    if d6 >= 0 and d5 <= d6:
        return c, [c]
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + d2 / (d2 - d6) * ac, [a, c]
    va = d3 * d6 - d5 * d4
    if va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
        return b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b), [b, c]
    total = va + vb + vc
    return a + ab * (vb / total) + ac * (vc / total), [a, b, c]


# A 4-point simplex whose fourth corner is this close to the plane of a face is flat
_FLAT_SIMPLEX_M = 1e-9


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``np.cross`` of two 3-vectors in float arithmetic: ``np.cross`` costs about 20 µs on a 3-vector."""
    ux, uy, uz = u.tolist()
    vx, vy, vz = v.tolist()
    return np.array([uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx])


def _nearest_on_simplex(points: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """The point of the convex hull of ``points`` (1 to 4) nearest to the origin, and the fewest of ``points`` whose
    hull holds it. Inside a tetrahedron the point is the origin."""
    if len(points) == 1:
        return points[0], points
    if len(points) == 2:
        a, b = points
        ab = b - a
        t = float(np.clip(-(a @ ab) / max(ab @ ab, 1e-300), 0.0, 1.0))
        return a + t * ab, [a] if t == 0.0 else [b] if t == 1.0 else points
    if len(points) == 3:
        return _nearest_on_triangle(*points)
    best: tuple[np.ndarray, list[np.ndarray]] | None = None
    for k in range(4):
        face = [p for i, p in enumerate(points) if i != k]
        normal = _cross(face[1] - face[0], face[2] - face[0])
        corner_side = normal @ (points[k] - face[0])
        # The origin is past this face when it and the fourth corner lie on opposite sides of it, or the simplex is flat
        if (normal @ -face[0]) * corner_side < 0 or abs(corner_side) < _FLAT_SIMPLEX_M * np.sqrt(normal @ normal):
            found = _nearest_on_triangle(*face)
            if best is None or found[0] @ found[0] < best[0] @ best[0]:
                best = found
    return (np.zeros(3), points) if best is None else best


# GJK stops where the squared distance improves by less than this
_GJK_TOLERANCE_M2 = 1e-12


def hull_distance(first: np.ndarray, second: np.ndarray) -> float:
    """The distance between the convex hulls of two point sets (GJK), or 0 where the hulls meet."""
    v = first[0] - second[0]
    simplex: list[np.ndarray] = []
    for _ in range(128):
        w = first[np.argmin(first @ v)] - second[np.argmax(second @ v)]
        if v @ v - v @ w <= _GJK_TOLERANCE_M2 or any((w == p).all() for p in simplex):
            break
        v, simplex = _nearest_on_simplex([*simplex, w])
        if v @ v <= _GJK_TOLERANCE_M2 or len(simplex) == 4:
            return 0.0
    return float(np.sqrt(v @ v))


class MenagerieYamPair:
    """Two Menagerie YAM arms in one MuJoCo model, mounted at ``mounts`` in the world frame.

    The distance of two parts is the distance of the convex hulls of their visual meshes. A hull holds its mesh, so
    the distance is never more than the distance of the meshes: the judge cannot miss a contact. The base of each arm
    counts, as the other arm can hit it.
    """

    def __init__(self, mounts: tuple[geom.Transform3D, geom.Transform3D]):
        spec = mujoco.MjSpec()
        self.prefixes = ('first/', 'second/')
        for prefix, mount in zip(self.prefixes, mounts, strict=True):
            world = mount * MENAGERIE_BASE_IN_BASE
            frame = spec.worldbody.add_frame(pos=world.translation.tolist(), quat=world.rotation.as_quat.tolist())
            frame.attach_body(mujoco.MjSpec.from_file(str(MODEL_PATH)).worldbody.first_body(), prefix, '')
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        model = self.model
        self._arm_qpos = [[model.jnt_qposadr[model.joint(p + j).id] for j in ARM_JOINTS] for p in self.prefixes]
        self._finger_qpos = [[model.jnt_qposadr[model.joint(p + j).id] for j in FINGER_JOINTS] for p in self.prefixes]
        visual = [
            g
            for g in range(model.ngeom)
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
            and model.geom_contype[g] == 0
            and not model.body(model.geom_bodyid[g]).name.endswith('/wrist_camera')
        ]
        self.geoms = tuple(
            np.array([g for g in visual if model.body(model.geom_bodyid[g]).name.startswith(p)]) for p in self.prefixes
        )
        self._corners: dict[int, np.ndarray] = {}
        for g in visual:
            start, count = model.mesh_vertadr[model.geom_dataid[g]], model.mesh_vertnum[model.geom_dataid[g]]
            vertices = np.asarray(model.mesh_vert[start : start + count], dtype=np.float64)
            self._corners[g] = vertices[ConvexHull(vertices).vertices]
        # A sphere about the middle of each hull holds the hull: per arm, the middle of each hull in the frame of its
        # geom, and the radius of the sphere
        self._middles = [
            np.array([(self._corners[g].min(axis=0) + self._corners[g].max(axis=0)) / 2 for g in geoms])
            for geoms in self.geoms
        ]
        self._reach = [
            np.array([
                np.max(np.linalg.norm(self._corners[g] - m, axis=1)) for g, m in zip(geoms, middles, strict=True)
            ])
            for geoms, middles in zip(self.geoms, self._middles, strict=True)
        ]

    def pose(self, joints: tuple[np.ndarray, np.ndarray], openings: tuple[float, float]) -> None:
        """Set the arm joints and the fingers of each arm; an opening is the open width as a fraction."""
        for arm, q, opening in zip(range(2), joints, openings, strict=True):
            self.data.qpos[self._arm_qpos[arm]] = q
            self.data.qpos[self._finger_qpos[arm]] = np.clip(opening, 0.0, 1.0) * FINGER_TRAVEL_M
        mujoco.mj_kinematics(self.model, self.data)

    def corners(self, g: int) -> np.ndarray:
        """The hull corners of the mesh of geom ``g`` in the world frame at the last pose."""
        return self._corners[g] @ self.data.geom_xmat[g].reshape(3, 3).T + self.data.geom_xpos[g]

    def gap(self, below: float) -> tuple[float, tuple[str, str]]:
        """The least distance between the parts of the two arms at the last pose, with the two parts, where it is
        below ``below``; else ``below`` and no parts."""
        first, second = self.geoms
        middles = [
            np.einsum('nij,nj->ni', self.data.geom_xmat[geoms].reshape(-1, 3, 3), mids) + self.data.geom_xpos[geoms]
            for geoms, mids in zip(self.geoms, self._middles, strict=True)
        ]
        bounds = cdist(middles[0], middles[1]) - self._reach[0][:, None] - self._reach[1][None, :]
        least, parts = below, ('', '')
        for k in np.argsort(bounds, axis=None):
            i, j = np.unravel_index(k, bounds.shape)
            if bounds[i, j] >= least:
                break
            a, b = int(first[i]), int(second[j])
            distance = hull_distance(self.corners(a), self.corners(b))
            if distance < least:
                body = self.model.geom_bodyid
                least, parts = distance, (self.model.body(body[a]).name, self.model.body(body[b]).name)
        return float(least), parts


@dataclass(frozen=True)
class PairVerdict:
    """What the judge found between two arms over a trace."""

    nearest: ArmGap
    touches: int  # the samples where the arms touch


def judge_gap(
    model: MenagerieYamPair,
    times: np.ndarray,
    joints: tuple[np.ndarray, np.ndarray],
    openings: tuple[np.ndarray, np.ndarray],
    source: Source,
) -> PairVerdict:
    """The least gap of two arms over a trace of both, and the count of samples where they touch: where the hulls of two
    parts meet, the gap is 0. With no sample the gap is infinite."""
    nearest, touches = ArmGap(np.inf, ('', ''), np.nan, source), 0
    last, gap = None, (np.inf, ('', ''))
    for k, t in enumerate(times):
        pose = np.concatenate([joints[0][k], joints[1][k], [openings[0][k], openings[1][k]]])
        if last is None or not np.array_equal(pose, last):
            model.pose((joints[0][k], joints[1][k]), (float(openings[0][k]), float(openings[1][k])))
            gap = model.gap(below=max(nearest.distance, 1e-9))
            last = pose
        distance, parts = gap
        if distance <= 0.0:
            touches += 1
        if distance < nearest.distance:
            nearest = ArmGap(distance, parts, float(t), source)
    return PairVerdict(nearest, touches)
