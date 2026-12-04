"""FK/IK of the i2rt YAM arm on the vendored MJCF (``assets/i2rt_yam/yam.xml``) at ``GRIPPER_SITE``.

The driver solves FK/IK here, so its joint order and control frame must match the YAM sim's.
"""

from collections.abc import Generator

import mujoco as mj
import numpy as np

from positronic import geom
from positronic.utils import package_assets_path

from ..ik import run_to_end, site_pose_steps
from ..models import GRIPPER_SITE, YAM_JOINT_NAMES, YAM_MJCF_PATH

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


# TODO(#517): move this MJCF FK/IK beside `drivers/roboarm/kinematics.py`, in its vocabulary, so the MuJoCo sim
# (`simulator/mujoco/sim.py`) solves IK through it too.
class YamKinematics:
    """FK/IK on the vendored YAM MJCF at ``GRIPPER_SITE``, in the arm-base frame."""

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

    @staticmethod
    def _damped_step(jacobian: np.ndarray, error: np.ndarray, damping: float) -> np.ndarray:
        return jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping * np.eye(len(error)), error)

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
            smallest = float(np.linalg.svd(jacobian, compute_uv=False)[-1])
            damping = FOLLOW_DAMPING**2 * max(0.0, 1.0 - (smallest / FOLLOW_SINGULAR) ** 2)
            step = self._damped_step(jacobian, error, damping)
            locked = ((q <= low) & (step < 0)) | ((q >= high) & (step > 0))
            if locked.any():
                step = self._damped_step(jacobian * ~locked, error, max(damping, 1e-6))
                step[locked] = 0.0
            q = np.clip(q + step * min(1.0, FOLLOW_MAX_STEP_RAD / max(float(np.max(np.abs(step))), 1e-12)), low, high)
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
        self, target: geom.Transform3D, current_q: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> np.ndarray | None:
        """Multi-start LM IK: the live posture first, then the reach postures and the wide postures toward the target's
        azimuth. Each start's best answer is wrapped and clamped into ``[lower, upper]``, then FK-verified before
        acceptance."""
        x, y = target.translation[:2]
        starts = [current_q, *self._reach_postures(x, y), *self._wide_postures(x, y)]
        return run_to_end(self._ik_steps(target, starts, lower, upper, self._data))

    def ik_steps(
        self, target: geom.Transform3D, current_q: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> Generator[int, None, np.ndarray | None]:
        """``ik`` from the live posture and the reach postures only, as steps, on MuJoCo data of its own, so that other
        calls can run between its steps. It yields 1 after each LM step, and CHECK_STEPS after each answer it refuses.
        One ``ik_steps`` search runs at a time."""
        starts = [current_q, *self._reach_postures(*target.translation[:2])]
        return self._ik_steps(target, starts, lower, upper, self._search_data)

    @staticmethod
    def _into_range(q: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """``q`` inside ``[lower, upper]``: a joint out of range turns a full turn back in where that fits, as the same
        pose, and is clipped to its limit where it does not."""
        q = np.where((q > upper) & (q - 2 * np.pi >= lower), q - 2 * np.pi, q)
        q = np.where((q < lower) & (q + 2 * np.pi <= upper), q + 2 * np.pi, q)
        return np.clip(q, lower, upper)

    def _ik_steps(
        self, target: geom.Transform3D, starts: list[np.ndarray], lower: np.ndarray, upper: np.ndarray, data: mj.MjData
    ) -> Generator[int, None, np.ndarray | None]:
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
                return q
            yield CHECK_STEPS
        return None
