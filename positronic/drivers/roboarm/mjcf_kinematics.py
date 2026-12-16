"""FK and a damped least squares follow of an arm on its vendored MJCF, at ``GRIPPER_SITE``, in the arm-base frame."""

from collections.abc import Generator, Sequence

import mujoco as mj
import numpy as np

from positronic import geom
from positronic.utils import package_assets_path

from .dls import damped_step
from .ik import run_to_end
from .models import GRIPPER_SITE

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
# `MjcfKinematics.reach_steps` and `YamKinematics.ik_steps` yield their work in LM steps of `site_pose_steps`. A follow
# of FOLLOW_ITERATIONS takes about as long as FOLLOW_STEPS of them, and the check of an IK answer about CHECK_STEPS.
FOLLOW_STEPS = 7
CHECK_STEPS = 4


class MjcfKinematics:
    """FK on the MJCF at ``mjcf_path`` at ``GRIPPER_SITE``, over ``joint_names``, in the arm-base frame."""

    def __init__(self, mjcf_path: str, joint_names: Sequence[str]):
        self._model = mj.MjModel.from_xml_path(package_assets_path(mjcf_path))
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
