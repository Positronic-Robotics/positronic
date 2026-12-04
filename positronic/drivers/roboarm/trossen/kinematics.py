"""FK/IK of the Trossen WidowX AI arm on the vendored MJCF (``assets/mujoco/trossen_wxai/wxai_follower.xml``) at
``GRIPPER_SITE``."""

import mujoco as mj
import numpy as np

from positronic import geom
from positronic.utils import package_assets_path

from ..ik import qpos_from_site_pose
from ..models import GRIPPER_SITE, TROSSEN_JOINT_NAMES, TROSSEN_MJCF_PATH

IK_POS_TOL = 1e-3  # meters; FK-verify acceptance for an IK solution after clamping
IK_ROT_TOL = 1e-2  # radians


# TODO(#517): move this MJCF FK/IK beside `drivers/roboarm/kinematics.py` with `YamKinematics`, which it repeats.
class TrossenKinematics:
    """FK/IK on the vendored Trossen MJCF at ``GRIPPER_SITE``, in the arm base frame."""

    def __init__(self):
        self._model = mj.MjModel.from_xml_path(package_assets_path(TROSSEN_MJCF_PATH))
        self._data = mj.MjData(self._model)
        self._site_id = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_SITE, GRIPPER_SITE)
        self._qpos_ids = np.array([self._model.joint(name).qposadr.item() for name in TROSSEN_JOINT_NAMES])
        self._dof_ids = np.array([self._model.joint(name).dofadr.item() for name in TROSSEN_JOINT_NAMES])
        ranges = np.array([self._model.joint(name).range for name in TROSSEN_JOINT_NAMES])
        self.lower, self.upper = ranges[:, 0], ranges[:, 1]

    def fk(self, q: np.ndarray) -> geom.Transform3D:
        self._data.qpos[self._qpos_ids] = q
        mj.mj_kinematics(self._model, self._data)
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, self._data.site_xmat[self._site_id].copy())
        return geom.Transform3D(self._data.site_xpos[self._site_id].copy(), geom.Rotation.from_quat(quat))

    @staticmethod
    def _reach_postures(x: float, y: float) -> list[np.ndarray]:
        """IK warm starts toward base-frame point (x, y): joint 0 at the target's azimuth, the arm unfolded to two
        heights. The arm rests on the lower limit of joints 1 and 2, where half the directions have no solution."""
        azimuth = np.arctan2(y, x)
        return [np.array([azimuth, 1.571, 1.178, 0.0, 0.0, 0.0]), np.array([azimuth, 1.2, 1.5, 0.0, 0.4, 0.0])]

    def ik(
        self, target: geom.Transform3D, current_q: np.ndarray, max_jump: float | np.ndarray | None = None
    ) -> np.ndarray | None:
        """LM IK for ``target``, warm-started from ``current_q``, clamped into the joint range and FK-verified.

        With ``max_jump``, the solution sits within that distance of ``current_q``, per joint or over all of them,
        so the arm keeps its shape. Without it, the reach postures are seeds too, and the arm can change shape.
        None for a target that no seed reaches.
        """
        seeds = (current_q,) if max_jump is not None else (current_q, *self._reach_postures(*target.translation[:2]))
        for start in seeds:
            self._data.qpos[:] = 0.0
            self._data.qpos[self._qpos_ids] = start
            # The FK check below accepts or refuses the answer: the solver reports success only below an error of 1e-14.
            qpos, _, _ = qpos_from_site_pose(
                self._model,
                self._data,
                self._site_id,
                self._dof_ids,
                target.translation,
                target.rotation.as_quat,
                rot_weight=0.5,
            )
            q = np.clip(qpos[self._qpos_ids].copy(), self.lower, self.upper)
            if max_jump is not None and np.any(np.abs(q - current_q) > max_jump):
                continue
            reached = self.fk(q)
            angle = (reached.rotation.inv * target.rotation).angle
            angle = min(angle, 2 * np.pi - angle)
            if np.linalg.norm(reached.translation - target.translation) < IK_POS_TOL and angle < IK_ROT_TOL:
                return q
        return None
