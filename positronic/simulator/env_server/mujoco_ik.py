"""The kinematics of a site of a MuJoCo model, and its damped-least-squares IK with ``dls_ik``.

This module must work in an isolated interpreter without Positronic installed.
"""

import logging
from collections.abc import Sequence
from typing import Any

import mujoco
import numpy as np

if __package__:
    from positronic.simulator.env_server import dls_ik
else:
    import dls_ik

logger = logging.getLogger(__name__)


def kinematics(
    model: mujoco.MjModel, *, live_qpos: Any, site_id: int, qpos_ids: Any, dof_ids: Any
) -> dls_ik.Kinematics:
    """The world-frame pose and Jacobian of the site ``site_id`` at the joints ``qpos_ids``.

    They run on a scratch ``MjData`` seeded from ``live_qpos``, so a solve moves nothing in the live scene.
    """
    data = mujoco.MjData(model)
    data.qpos[:] = live_qpos
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    def at(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        data.qpos[qpos_ids] = q
        mujoco.mj_forward(model, data)
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        site_rot = np.array(data.site_xmat[site_id]).reshape(3, 3)
        return np.array(data.site_xpos[site_id]), site_rot, np.vstack([jacp, jacr])[:, dof_ids]

    return at


class SiteChain:
    """The joints that move a site of a MuJoCo model, and their limits. A joint with no limit has the limits -inf and
    inf."""

    def __init__(self, model: mujoco.MjModel, joint_ids: Sequence[int], site_id: int):
        joints = np.asarray(joint_ids)
        self.qpos_ids = model.jnt_qposadr[joints]
        self.dof_ids = model.jnt_dofadr[joints]
        limited = model.jnt_limited[joints].astype(bool)
        self.lower = np.where(limited, model.jnt_range[joints, 0], -np.inf)
        self.upper = np.where(limited, model.jnt_range[joints, 1], np.inf)
        self.site_id = site_id

    def site_pose(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """The world position and rotation matrix of the site in ``data``."""
        return data.site_xpos[self.site_id].copy(), data.site_xmat[self.site_id].reshape(3, 3).copy()

    def solve(
        self, model: mujoco.MjModel, data: mujoco.MjData, target_pos: np.ndarray, target_rot: np.ndarray
    ) -> np.ndarray | None:
        """The joints at the target, or a near solution (``dls_ik.solve``), from the joints in ``data``; None where the
        solve misses. The solve moves nothing in ``data``."""
        site_kinematics = kinematics(
            model, live_qpos=data.qpos, site_id=self.site_id, qpos_ids=self.qpos_ids, dof_ids=self.dof_ids
        )
        solution = dls_ik.solve(
            site_kinematics,
            measured_q=data.qpos[self.qpos_ids],
            lower=self.lower,
            upper=self.upper,
            target_pos=target_pos,
            target_rot=target_rot,
        )
        if solution.fit is not dls_ik.Fit.MISS:
            return solution.q
        logger.debug(
            f'IK for the site {model.site(self.site_id).name!r} missed from either start: '
            f'{np.linalg.norm(solution.residual[:3]):.2e} m and {np.linalg.norm(solution.residual[3:]):.2e} rad '
            f'short of {target_pos.tolist()} from the measured joints'
        )
        return None
