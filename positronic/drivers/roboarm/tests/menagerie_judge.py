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
