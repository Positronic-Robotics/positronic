"""The kinematics of a site of a MuJoCo model, for the damped-least-squares IK of ``dls_ik``.

This module must work in an isolated interpreter without Positronic installed.
"""

from typing import Any

import mujoco
import numpy as np

if __package__:
    from positronic.simulator.env_server import dls_ik
else:
    import dls_ik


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
