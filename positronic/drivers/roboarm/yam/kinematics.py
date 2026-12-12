"""FK/IK of the i2rt YAM arm on the vendored MJCF (``assets/i2rt_yam/yam.xml``) at ``GRIPPER_SITE``.

The driver solves FK/IK here, so its joint order and control frame must match the YAM sim's.
"""

from collections.abc import Callable, Generator
from typing import TYPE_CHECKING, NamedTuple

import mujoco as mj
import numpy as np

from positronic import geom
from positronic.drivers import vendor_import
from positronic.utils import package_assets_path

from ..dls import damped_step
from ..ik import run_to_end, site_pose_steps
from ..models import GRIPPER_SITE, YAM_JOINT_NAMES, YAM_MJCF_PATH
from ..obstacles import Obstacles

if TYPE_CHECKING:
    from shared_kinematics import ObstacleCheck  # pyright: ignore[reportMissingImports]

IK_POS_TOL = 1e-3  # meters; FK-verify acceptance for an IK solution after limit clamping
IK_ROT_TOL = 1e-2  # radians
# Damped least squares steps of `YamKinematics.follow`. A turn of 1 rad weighs as a shift of 0.1 m, so near a joint
# limit the tool keeps its point and gives up its turn. The damping fades in as the smallest singular value of the
# weighted Jacobian falls below FOLLOW_SINGULAR. Each step turns a joint at most FOLLOW_MAX_STEP_RAD.
FOLLOW_ITERATIONS = 5
FOLLOW_ROT_WEIGHT = 0.1
FOLLOW_DAMPING = 0.05
FOLLOW_SINGULAR = 0.08
FOLLOW_MAX_STEP_RAD = 0.05
# `YamKinematics.reach` stops once a follow turns no joint farther than this, or after REACH_FOLLOWS follows
REACH_STEP_RAD = 1e-4
REACH_FOLLOWS = 40
# `YamKinematics.reach_steps` and `YamKinematics.ik_steps` yield their work in LM steps of `site_pose_steps`. A follow
# of FOLLOW_ITERATIONS takes about as long as FOLLOW_STEPS of them, and the check of an IK answer about CHECK_STEPS.
FOLLOW_STEPS = 7
CHECK_STEPS = 4
# The bodies that keep clear of the obstacles, with the cell size of their points. The mesh of a body is its vertices
# and points on its faces no farther apart than the cell size. Each cell holds one point of the mesh, the one nearest
# the middle of the cell, and covers the others. The fingers are open, the widest they go. A face reaches past the
# cover of its points by 4.5 mm at most on a link and 2.5 mm on a fingertip, where an edge of an obstacle meets it
# between its points.
# shortcut: a wrist camera and its bracket are not in the model, so nothing keeps them clear. Add their shape here once
# their mount on the rig is measured.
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


# TODO(#517): move this MJCF FK/IK beside `drivers/roboarm/kinematics.py`, in its vocabulary, so the MuJoCo sim
# (`simulator/mujoco/sim.py`) solves IK through it too.
class YamKinematics:
    """FK/IK on the vendored YAM MJCF at ``GRIPPER_SITE``, in the arm-base frame."""

    # The clearance shapes of the bundled model, built by the first instance and shared by the others
    _clear_shapes: tuple[ClearShape, ...] | None = None

    def __init__(self):
        model_path = package_assets_path(YAM_MJCF_PATH)
        self._model = mj.MjModel.from_xml_path(model_path)
        self._data = mj.MjData(self._model)
        self._search_data = mj.MjData(self._model)  # the data of `ik_steps`, which keeps its state between its steps
        site = mj.mjtObj.mjOBJ_SITE
        self._site_id = mj.mj_name2id(self._model, site, GRIPPER_SITE)
        self._qpos_ids = np.array([self._model.joint(name).qposadr.item() for name in YAM_JOINT_NAMES])
        self._dof_ids = np.array([self._model.joint(name).dofadr.item() for name in YAM_JOINT_NAMES])
        ranges = np.array([self._model.joint(name).range for name in YAM_JOINT_NAMES])
        self._lower, self._upper = ranges[:, 0], ranges[:, 1]
        self._open_fingers = {
            self._model.joint(n).qposadr.item(): self._model.joint(n).range[1] for n in FINGER_JOINT_NAMES
        }
        self._clear_body_ids = np.array([self._model.body(name).id for name in CLEAR_BODIES])
        if YamKinematics._clear_shapes is None:  # the shapes depend only on the bundled model
            YamKinematics._clear_shapes = self._mesh_points()
        self.clear_shapes = YamKinematics._clear_shapes

    @property
    def lower(self) -> np.ndarray:
        return self._lower.copy()

    @property
    def upper(self) -> np.ndarray:
        return self._upper.copy()

    def fk(self, q: np.ndarray) -> geom.Transform3D:
        self._data.qpos[self._qpos_ids] = q
        mj.mj_kinematics(self._model, self._data)
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, self._data.site_xmat[self._site_id].copy())
        return geom.Transform3D(self._data.site_xpos[self._site_id].copy(), geom.Rotation.from_quat(quat))

    def _site_error(self, position: np.ndarray, quat: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """In the arm-base frame: the shift and the turn, as a rotation vector, from ``GRIPPER_SITE`` at joints ``q`` to
        the pose ``position``, ``quat``, and the 6x6 Jacobian of the site at ``q``: the shift rows, then the turn
        rows."""
        model, data, site = self._model, self._data, self._site_id
        data.qpos[:] = 0.0
        data.qpos[self._qpos_ids] = q
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        now, turn, error = np.empty(4), np.empty(4), np.empty(6)
        mj.mju_mat2Quat(now, data.site_xmat[site])
        mj.mju_negQuat(now, now)
        mj.mju_mulQuat(turn, quat, now)
        mj.mju_quat2Vel(error[3:], turn, 1.0)
        error[:3] = position - data.site_xpos[site]
        jacobian = np.empty((6, model.nv))
        mj.mj_jacSite(model, data, jacobian[:3], jacobian[3:], site)
        return error, jacobian[:, self._dof_ids]

    def follow(
        self,
        target: geom.Transform3D,
        seed: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        iterations: int = FOLLOW_ITERATIONS,
    ) -> np.ndarray:
        """The joints ``iterations`` damped least squares steps from ``seed`` toward ``target``, inside
        ``[lower, upper]``.

        A joint at a limit that a step pushes further is locked for that step, and the other joints take its share.
        An unreachable target gives the nearest pose these steps find. The steps never leave the posture of ``seed``
        for another IK answer. A joint of ``seed`` past a limit does not go further and is not pushed back.
        """
        low, high = np.minimum(lower, seed), np.maximum(upper, seed)
        weight = np.array([1.0, 1.0, 1.0, FOLLOW_ROT_WEIGHT, FOLLOW_ROT_WEIGHT, FOLLOW_ROT_WEIGHT])
        position, quat = target.translation, target.rotation.as_quat
        q = np.array(seed, dtype=np.float64)
        for _ in range(iterations):
            error, jacobian = self._site_error(position, quat, q)
            error, jacobian = weight * error, weight[:, None] * jacobian

            def pushed_past_a_limit(step: np.ndarray, q: np.ndarray = q) -> np.ndarray:
                return ((q <= low) & (step < 0)) | ((q >= high) & (step > 0))

            step = damped_step(
                jacobian, error, FOLLOW_DAMPING, FOLLOW_SINGULAR, FOLLOW_MAX_STEP_RAD, pushed_past_a_limit
            )
            q = np.clip(q + step, low, high)
        return q

    def progress_per_rad(self, target: geom.Transform3D, before: np.ndarray, after: np.ndarray) -> float:
        """How much nearer the joints ``after`` take the tool to ``target`` than ``before``, in meters a turn of 1 rad
        weighs as FOLLOW_ROT_WEIGHT m, per radian of the joint that turns farthest. Infinite where no joint turns."""
        turned = float(np.max(np.abs(np.asarray(after) - np.asarray(before))))
        if turned == 0.0:
            return np.inf
        return (self._pose_error(target, before) - self._pose_error(target, after)) / turned

    def _pose_error(self, target: geom.Transform3D, q: np.ndarray) -> float:
        pos, rot = self.miss(target, q)
        return pos + FOLLOW_ROT_WEIGHT * rot

    def reach(
        self,
        target: geom.Transform3D,
        seed: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        follows: int = REACH_FOLLOWS,
    ) -> np.ndarray:
        """``follow`` from ``seed`` repeated until it turns no joint, ``follows`` times at most: the nearest pose to
        ``target`` in the posture of ``seed``, inside ``[lower, upper]``."""
        return run_to_end(self.reach_steps(target, seed, lower, upper, follows))

    def reach_steps(
        self,
        target: geom.Transform3D,
        seed: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        follows: int = REACH_FOLLOWS,
    ) -> Generator[int, None, np.ndarray]:
        """``reach`` as steps: it yields FOLLOW_STEPS after each follow."""
        q = np.array(seed, dtype=np.float64)
        for _ in range(follows):
            moved = self.follow(target, q, lower, upper)
            yield FOLLOW_STEPS
            if float(np.max(np.abs(moved - q))) < REACH_STEP_RAD:
                return moved
            q = moved
        return q

    def miss(self, target: geom.Transform3D, q: np.ndarray) -> tuple[float, float]:
        """How far the tool at joints ``q`` is from ``target``: meters, radians."""
        error, _ = self._site_error(target.translation, target.rotation.as_quat, q)
        return float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:]))

    def obstacle_check(self, obstacles: Obstacles, base: geom.Transform3D) -> 'ObstacleCheck':
        """The check that keeps the points of ``clear_shapes`` clear of ``obstacles``, with the arm base at ``base`` in
        the world frame. Each body of the model is a link of its chain, with open fingers."""
        hint = 'Re-run with the yam extra:\n  uv run --locked --extra yam ...\n'
        with vendor_import('shared_kinematics', 'the YAM obstacle check', hint=hint, platforms=('linux',)):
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
        boxes = [Obstacle(np.array(box.lower), np.array(box.upper)) for box in obstacles.boxes]
        return ObstacleCheck(Chain(links), points, boxes, base.as_matrix)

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

    @staticmethod
    def _reach_postures(x: float, y: float) -> list[np.ndarray]:
        """IK warm starts toward arm-base point (x, y): joint 1 at the target's azimuth, the elbow folded at two
        heights. The 6-DoF wrist gives LM no null space, so a seed near the goal makes limit-clamped IK reliable."""
        az = np.arctan2(y, x)
        return [np.array([az, 1.8, 2.2, 0.0, -0.9, 0.0]), np.array([az, 1.2, 1.2, 0.0, 0.6, 0.0])]

    @staticmethod
    def _wide_postures(x: float, y: float) -> list[np.ndarray]:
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

    def ik(
        self,
        target: geom.Transform3D,
        current_q: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        accept: Callable[[np.ndarray], bool] = lambda q: True,
    ) -> np.ndarray | None:
        """Multi-start LM IK: the live posture first, then the reach postures and the wide postures toward the target's
        azimuth. Each start's best answer is wrapped and clamped into ``[lower, upper]``, then FK-verified, and taken
        where ``accept`` takes it."""
        x, y = target.translation[:2]
        starts = [current_q, *self._reach_postures(x, y), *self._wide_postures(x, y)]
        return run_to_end(self._ik_steps(target, starts, lower, upper, accept, self._data))

    def ik_steps(
        self,
        target: geom.Transform3D,
        current_q: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        accept: Callable[[np.ndarray], bool] = lambda q: True,
    ) -> Generator[int, None, np.ndarray | None]:
        """``ik`` from the live posture and the reach postures only, as steps, on MuJoCo data of its own, so that other
        calls can run between its steps. Once ``accept`` refuses an answer at the target, it also tries the reach
        postures with joint 1 turned half a turn, for a reach over the shoulder. It yields 1 after each LM step, and
        CHECK_STEPS after each answer it refuses. One ``ik_steps`` search runs at a time."""
        x, y = target.translation[:2]
        starts = [current_q, *self._reach_postures(x, y)]
        behind = tuple(self._reach_postures(-x, -y))
        return self._ik_steps(target, starts, lower, upper, accept, self._search_data, behind)

    @staticmethod
    def _into_range(q: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """``q`` inside ``[lower, upper]``: a joint out of range turns a full turn back in where that fits, as the same
        pose, and is clipped to its limit where it does not."""
        q = np.where((q > upper) & (q - 2 * np.pi >= lower), q - 2 * np.pi, q)
        q = np.where((q < lower) & (q + 2 * np.pi <= upper), q + 2 * np.pi, q)
        return np.clip(q, lower, upper)

    def _ik_steps(
        self,
        target: geom.Transform3D,
        starts: list[np.ndarray],
        lower: np.ndarray,
        upper: np.ndarray,
        accept: Callable[[np.ndarray], bool],
        data: mj.MjData,
        fallback_starts: tuple[np.ndarray, ...] = (),
    ) -> Generator[int, None, np.ndarray | None]:
        """The first answer from ``starts`` at the target that ``accept`` takes, then from ``fallback_starts`` once
        ``accept`` refuses an answer at the target."""
        starts, fallback = list(starts), list(fallback_starts)
        for start in starts:
            data.qpos[:] = 0.0
            data.qpos[self._qpos_ids] = start
            # The FK check below accepts or refuses the answer: the solver reports success only below an error of 1e-14.
            qpos, _, _ = yield from site_pose_steps(
                self._model,
                data,
                self._site_id,
                self._dof_ids,
                target.translation,
                target.rotation.as_quat,
                rot_weight=0.5,
            )
            q = self._into_range(qpos[self._qpos_ids], lower, upper)
            reached = self.fk(q)
            rot_err = (reached.rotation.inv * target.rotation).angle
            rot_err = min(rot_err, 2 * np.pi - rot_err)
            if np.linalg.norm(reached.translation - target.translation) < IK_POS_TOL and rot_err < IK_ROT_TOL:
                if accept(q):
                    return q
                starts += fallback
                fallback = []
            yield CHECK_STEPS
        return None
