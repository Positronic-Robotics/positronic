"""FK/IK of the i2rt YAM arm on the vendored MJCF (``assets/i2rt_yam/yam.xml``) at ``GRIPPER_SITE``.

The driver solves FK/IK here, so its joint order and control frame must match the YAM sim's.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import mujoco as mj
import numpy as np

from positronic import geom
from positronic.drivers import vendor_import
from positronic.utils import package_assets_path

from ..guard import Attachment
from ..mjcf_kinematics import MjcfKinematics
from ..models import YAM_JOINT_NAMES, YAM_MJCF_PATH
from ..obstacles import Obstacles

if TYPE_CHECKING:
    from shared_kinematics import ObstacleCheck  # pyright: ignore[reportMissingImports]

# The bodies that keep clear of the obstacles, with the cell size of their points. The mesh of a body is its vertices
# and points on its faces no farther apart than the cell size. Each cell holds one point of the mesh, the one nearest
# the middle of the cell, and covers the others. The fingers are open, the widest they go. A face reaches past the
# cover of its points by 4.5 mm at most on a link and 2.5 mm on a fingertip, where an edge of an obstacle meets it
# between its points.
CLEAR_BODIES = {
    'link1': 0.01,
    'link2': 0.01,
    'link3': 0.01,
    'link4': 0.01,
    'link5': 0.01,
    'gripper': 0.01,
    'tip_left': 0.006,
    'tip_right': 0.006,
}
FINGERTIP_BODIES = ('tip_left', 'tip_right')
# The points on the axis of the capsule of an attachment are no farther apart than this
ATTACHMENT_SPACING_M = 0.01
FINGER_JOINT_NAMES = ('joint7', 'joint8')
# The fingertip points stand at this many openings of the fingers, from closed to open, so that an obstacle between the
# open fingers is not where the fingers close. Between two openings, the gap to a flat face is at least the smaller gap
# of the two. An edge of an obstacle, or an obstacle thinner than the step between two openings, can come between.
FINGER_OPENINGS = 3


class ClearShape(NamedTuple):
    """The points of a body of ``CLEAR_BODIES`` in the frame of the body."""

    points: np.ndarray  # n x 3
    cover_m: np.ndarray  # n
    fingertip: bool


class YamKinematics(MjcfKinematics):
    """FK/IK on the vendored YAM MJCF at ``GRIPPER_SITE``, in the arm-base frame, and the clearance shapes of its
    bodies."""

    # The clearance shapes of the bundled model, built by the first instance and shared by the others
    _clear_shapes: tuple[ClearShape, ...] | None = None

    def __init__(self):
        super().__init__(Path(package_assets_path(YAM_MJCF_PATH)), YAM_JOINT_NAMES)
        self._open_fingers = {
            self._model.joint(n).qposadr.item(): self._model.joint(n).range[1] for n in FINGER_JOINT_NAMES
        }
        self._clear_body_ids = np.array([self._model.body(name).id for name in CLEAR_BODIES])
        if YamKinematics._clear_shapes is None:  # the shapes depend only on the bundled model
            YamKinematics._clear_shapes = self._mesh_points()
        self.clear_shapes = YamKinematics._clear_shapes

    def obstacle_check(
        self, obstacles: Obstacles, base: geom.Transform3D, attachments: Sequence[Attachment] = ()
    ) -> 'ObstacleCheck':
        """The check that keeps the points of ``clear_shapes`` and of ``attachments`` clear of ``obstacles``, with the
        arm base at ``base`` in the world frame. Each body of the model is a link of its chain, with open fingers. An
        attachment keeps the link clearance."""
        hint = 'Re-run with the yam extra:\n  uv run --locked --extra yam ...\n'
        with vendor_import('shared_kinematics', 'the YAM obstacle check', hint=hint):
            from shared_kinematics import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
                Chain,
                Link,
                LinkPoints,
                Obstacle,
                ObstacleCheck,
            )
        model, arm_joints = self._model, list(self._qpos_ids)
        links = []
        for body in range(model.nbody):
            origin = np.eye(4)
            mj.mju_quat2Mat(rotation := np.empty(9), model.body_quat[body])
            origin[:3, :3], origin[:3, 3] = rotation.reshape(3, 3), model.body_pos[body]
            joint, axis = -1, np.array([0.0, 0.0, 1.0])
            for j in np.flatnonzero(model.jnt_bodyid == body):
                if np.any(model.jnt_pos[j]):
                    raise ValueError(f'joint {model.joint(j).name} is not at the origin of its body')
                adr = model.jnt_qposadr[j]
                if adr in self._open_fingers:  # a finger slides along its axis to stand open
                    origin[:3, 3] += origin[:3, :3] @ model.jnt_axis[j] * self._open_fingers[adr]
                elif joint >= 0:
                    raise ValueError(f'body {model.body(body).name} has more than one arm joint')
                else:
                    joint, axis = arm_joints.index(adr), model.jnt_axis[j]
            links.append(
                Link(model.body(body).name, int(model.body_parentid[body]) if body else -1, origin, joint, axis)
            )
        points = [
            LinkPoints(
                int(body),
                shape.points,
                shape.cover_m,
                obstacles.fingertip_clearance_m if shape.fingertip else obstacles.link_clearance_m,
            )
            for body, shape in zip(self._clear_body_ids, self.clear_shapes, strict=True)
        ]
        points += [
            LinkPoints(model.body(part.link).id, *self._axis_points(part), obstacles.link_clearance_m)
            for part in attachments
        ]
        boxes = [Obstacle(np.array(box.lower), np.array(box.upper)) for box in obstacles.boxes]
        return ObstacleCheck(Chain(links), points, boxes, base.as_matrix)

    @staticmethod
    def _axis_points(part: Attachment) -> tuple[np.ndarray, np.ndarray]:
        """Points on the axis of the capsule of ``part``, n x 3, no farther apart than ``ATTACHMENT_SPACING_M``, and the
        cover of each: the radius, grown so that the points cover the capsule between them."""
        a, b = np.asarray(part.a, dtype=np.float64), np.asarray(part.b, dtype=np.float64)
        length = float(np.linalg.norm(b - a))
        count = int(np.ceil(length / ATTACHMENT_SPACING_M)) + 1
        return np.linspace(a, b, count), np.full(count, np.hypot(part.radius, length / max(count - 1, 1) / 2))

    def _mesh_points(self) -> tuple[ClearShape, ...]:
        """The points of each of ``CLEAR_BODIES`` in the frame of its body at open fingers, the fingertip points at
        each of ``FINGER_OPENINGS``, and how far the farthest point of the mesh in the cell of each point is from it."""
        model, data = self._model, self._data
        data.qpos[:] = 0.0
        mj.mj_kinematics(model, data)
        shapes = []
        for name, cell in CLEAR_BODIES.items():
            body = model.body(name).id
            vertices = []
            for g in range(model.ngeom):
                if model.geom_bodyid[g] != body or model.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
                    continue
                mesh = model.geom_dataid[g]
                first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                world = model.mesh_vert[first : first + count] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
                local = (world - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
                faces = model.mesh_face[model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
                vertices += [local, self._face_points(local[faces], cell)]
            local = np.vstack(vertices)
            cells = [(np.zeros(3), cell)]
            if name in FINGERTIP_BODIES:  # a finger slides along its joint axis in its own frame
                joint = next(model.joint(n) for n in FINGER_JOINT_NAMES if model.joint(n).bodyid.item() == body)
                low, high = joint.range
                closing = np.linspace(low, high, FINGER_OPENINGS)[:-1]
                cells += [((opening - high) * joint.axis, cell) for opening in closing]
            points, covers = [], []
            for slide, size in cells:
                point, cover = self._cell_points(local, size)
                points.append(point + slide)
                covers.append(cover)
            shapes.append(ClearShape(np.concatenate(points), np.concatenate(covers), name in FINGERTIP_BODIES))
        return tuple(shapes)

    @staticmethod
    def _face_points(triangles: np.ndarray, spacing: float) -> np.ndarray:
        """Points on each of ``triangles`` (F x 3 x 3) on a grid of its edges, no farther apart than ``spacing``."""
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        edges = np.stack([b - a, c - a, c - b], axis=1)
        n = np.ceil(np.linalg.norm(edges, axis=2).max(axis=1) / spacing).astype(int)
        found = [np.empty((0, 3))]
        for k in np.unique(n[n > 1]):
            i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1))
            inside = i + j <= k
            u, v = i[inside] / k, j[inside] / k
            on = n == k
            grid = a[on, None] + u[None, :, None] * (b - a)[on, None] + v[None, :, None] * (c - a)[on, None]
            found.append(grid.reshape(-1, 3))
        return np.concatenate(found)

    @staticmethod
    def _cell_points(points: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
        """Of each cell of ``size`` that holds some of ``points``, the point nearest the middle of those in the cell,
        and how far the farthest of them is from it."""
        cells = np.round(points / size).astype(np.int64)
        cells -= cells.min(axis=0)
        span = cells.max(axis=0) + 1
        _, of_cell = np.unique((cells[:, 0] * span[1] + cells[:, 1]) * span[2] + cells[:, 2], return_inverse=True)
        count = np.bincount(of_cell)
        middle = np.stack([np.bincount(of_cell, weights=points[:, k]) for k in range(3)], axis=1) / count[:, None]
        off = np.linalg.norm(points - middle[of_cell], axis=1)
        # The member nearest the middle of each cell: sort by cell, then by the distance to the middle
        order = np.lexsort((off, of_cell))
        first = order[np.searchsorted(of_cell[order], np.arange(len(count)))]
        chosen = points[first]
        cover = np.zeros(len(count))
        np.maximum.at(cover, of_cell, np.linalg.norm(points - chosen[of_cell], axis=1))
        return chosen, cover

    def _reach_postures(self, x: float, y: float) -> list[np.ndarray]:
        """IK warm starts toward arm-base point (x, y): joint 1 at the target's azimuth, the elbow folded at two
        heights. The 6-DoF wrist gives LM no null space, so a seed near the goal makes limit-clamped IK reliable."""
        az = np.arctan2(y, x)
        return [np.array([az, 1.8, 2.2, 0.0, -0.9, 0.0]), np.array([az, 1.2, 1.2, 0.0, 0.6, 0.0])]

    def _wide_postures(self, x: float, y: float) -> list[np.ndarray]:
        """More IK warm starts toward arm-base point (x, y), for an IK that is not in a control tick: joint 1 at the
        target's azimuth and half a turn from it, four bends of the arm, three turns of joint 4 and two bends of the
        wrist."""
        az = np.arctan2(y, x)
        return [
            np.array([turn, j2, j3, j4, j5, 0.0])
            for turn in (az, az - np.pi if az > 0 else az + np.pi)
            for j2, j3 in ((1.8, 2.2), (1.2, 1.2), (2.6, 0.6), (0.6, 0.6))
            for j4 in (-1.5, 0.0, 1.5)
            for j5 in (-0.9, 0.6)
        ]
