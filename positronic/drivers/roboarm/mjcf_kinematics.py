"""FK, IK and a damped least squares follow of an arm on its vendored MJCF, at ``GRIPPER_SITE``, in the arm-base
frame."""

import functools
from collections.abc import Callable, Generator, Sequence
from pathlib import Path

import mujoco as mj
import numpy as np

from positronic import geom

from .dls import Room, damped_step
from .ik import run_to_end, site_pose_steps
from .models import GRIPPER_SITE

IK_POS_TOL = 1e-3  # meters; FK-verify acceptance for an IK solution after limit clamping
IK_ROT_TOL = 1e-2  # radians
# Damped least squares steps of `MjcfKinematics.follow`. A turn of 1 rad weighs as a shift of 0.1 m, so near a joint
# limit the tool keeps its point and gives up its turn. The damping fades in as the smallest singular value of the
# weighted Jacobian falls below FOLLOW_SINGULAR. Each step turns a joint at most FOLLOW_MAX_STEP_RAD.
FOLLOW_ITERATIONS = 5
FOLLOW_ROT_WEIGHT = 0.1
FOLLOW_DAMPING = 0.05
FOLLOW_SINGULAR = 0.08
FOLLOW_MAX_STEP_RAD = 0.05
# `MjcfKinematics.reach` stops once a follow turns no joint farther than this, or after REACH_FOLLOWS follows
REACH_STEP_RAD = 1e-4
REACH_FOLLOWS = 40
# `MjcfKinematics.reach_steps` and `MjcfKinematics.ik_steps` yield their work in LM steps of `site_pose_steps`. A follow
# of FOLLOW_ITERATIONS takes about as long as FOLLOW_STEPS of them, and the check of an IK answer about CHECK_STEPS.
FOLLOW_STEPS = 7
CHECK_STEPS = 4


# TODO(#517): let the MuJoCo sim (`simulator/mujoco/sim.py`) solve IK through this too.
class MjcfKinematics:
    """FK/IK on the MJCF file at ``mjcf_path`` at ``GRIPPER_SITE``, over ``joint_names``, in the arm-base frame."""

    @staticmethod
    @functools.cache
    def compiled(mjcf_path: Path) -> mj.MjModel:
        """The model of ``mjcf_path``, compiled once and shared: read it, and copy it to change it."""
        return mj.MjModel.from_xml_path(str(mjcf_path))

    def __init__(self, mjcf_path: Path, joint_names: Sequence[str]):
        self._model = self.compiled(mjcf_path)
        self._data = mj.MjData(self._model)
        self._search_data = mj.MjData(self._model)  # the data of `ik_steps`, which keeps its state between its steps
        self._site_id = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_SITE, GRIPPER_SITE)
        self._qpos_ids = np.array([self._model.joint(name).qposadr.item() for name in joint_names])
        self._dof_ids = np.array([self._model.joint(name).dofadr.item() for name in joint_names])
        ranges = np.array([self._model.joint(name).range for name in joint_names])
        self._lower, self._upper = ranges[:, 0], ranges[:, 1]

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
        room: Callable[[np.ndarray], Room | None] | None = None,
    ) -> np.ndarray:
        """The joints ``iterations`` damped least squares steps from ``seed`` toward ``target``, inside
        ``[lower, upper]``.

        A joint at a limit that a step pushes further is locked for that step, and the other joints take its share.
        An unreachable target gives the nearest pose these steps find. The steps never leave the posture of ``seed``
        for another IK answer. A joint of ``seed`` past a limit does not go further and is not pushed back. ``room``
        gives how far the parts of the arm at some joints may still come toward each other: they stop at their limit as
        a joint does.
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

            near = None if room is None else room(q)
            damping = FOLLOW_DAMPING, FOLLOW_SINGULAR, FOLLOW_MAX_STEP_RAD
            if near is None or not near.distances.size:
                step = damped_step(jacobian, error, *damping, locked=pushed_past_a_limit)
            else:
                step = damped_step(jacobian, error, *damping, room=near.with_joint_range(q - low, high - q))
            q = np.clip(q + step, low, high)
        return q

    def progress_per_rad(self, target: geom.Transform3D, before: np.ndarray, after: np.ndarray) -> float:
        """How much nearer the joints ``after`` take the tool to ``target`` than ``before``, in meters a turn of 1 rad
        weighs as FOLLOW_ROT_WEIGHT m, per radian of the joint that turns farthest. Infinite where no joint turns."""
        turned = float(np.max(np.abs(np.asarray(after) - np.asarray(before))))
        if turned == 0.0:
            return np.inf
        return (self.miss_m(target, before) - self.miss_m(target, after)) / turned

    def miss_m(self, target: geom.Transform3D, q: np.ndarray) -> float:
        """``miss`` as one number, in meters: a turn of 1 rad weighs as FOLLOW_ROT_WEIGHT m."""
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
        room: Callable[[np.ndarray], Room | None] | None = None,
    ) -> Generator[int, None, np.ndarray]:
        """``reach`` as steps: it yields FOLLOW_STEPS after each follow."""
        q = np.array(seed, dtype=np.float64)
        for _ in range(follows):
            moved = self.follow(target, q, lower, upper, room=room)
            yield FOLLOW_STEPS
            if float(np.max(np.abs(moved - q))) < REACH_STEP_RAD:
                return moved
            q = moved
        return q

    def miss(self, target: geom.Transform3D, q: np.ndarray) -> tuple[float, float]:
        """How far the tool at joints ``q`` is from ``target``: meters, radians."""
        error, _ = self._site_error(target.translation, target.rotation.as_quat, q)
        return float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:]))

    def _reach_postures(self, x: float, y: float) -> list[np.ndarray]:
        """IK warm starts toward arm-base point (x, y), tried after the live posture."""
        raise NotImplementedError

    def _wide_postures(self, x: float, y: float) -> list[np.ndarray]:
        """More IK warm starts toward arm-base point (x, y), for an IK that is not in a control tick."""
        return []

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
