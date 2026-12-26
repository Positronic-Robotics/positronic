"""Run robosuite 1.4.1 on MuJoCo 4."""

import types
from typing import Any

import mujoco
from robosuite.controllers import base_controller  # pyright: ignore[reportAttributeAccessIssue] -- not in robosuite 1.5
from robosuite.utils import binding_utils

_JOINT_QPOS = {
    mujoco.mjtJoint.mjJNT_FREE: 7,
    mujoco.mjtJoint.mjJNT_BALL: 4,
    mujoco.mjtJoint.mjJNT_SLIDE: 1,
    mujoco.mjtJoint.mjJNT_HINGE: 1,
}
_JOINT_DOFS = {
    mujoco.mjtJoint.mjJNT_FREE: 6,
    mujoco.mjtJoint.mjJNT_BALL: 3,
    mujoco.mjtJoint.mjJNT_SLIDE: 1,
    mujoco.mjtJoint.mjJNT_HINGE: 1,
}


def _address(start: int, size: int) -> int | tuple[int, int]:
    return start if size == 1 else (start, start + size)


def _joint_qpos_addr(self: Any, name: str) -> int | tuple[int, int]:
    joint = self.joint_name2id(name)
    return _address(self.jnt_qposadr[joint], _JOINT_QPOS[mujoco.mjtJoint(self.jnt_type[joint])])


def _joint_qvel_addr(self: Any, name: str) -> int | tuple[int, int]:
    joint = self.joint_name2id(name)
    return _address(self.jnt_dofadr[joint], _JOINT_DOFS[mujoco.mjtJoint(self.jnt_type[joint])])


def patch_robosuite() -> None:
    """Replace the calls of robosuite that MuJoCo 4 refuses."""
    # robosuite looks up a NumPy joint type in a tuple of enum members. From MuJoCo 3.12, that finds no member.
    binding_utils.MjModel.get_joint_qpos_addr = _joint_qpos_addr
    binding_utils.MjModel.get_joint_qvel_addr = _joint_qvel_addr
    # The controller calls `mj_fullM(model, dst, data.qM)`. MuJoCo 4 has no `qM` and takes `mj_fullM(model, data, dst)`.
    binding_utils.MjData.qM = property(lambda data: data._data)  # pyright: ignore[reportAttributeAccessIssue]
    base_controller.mujoco = types.SimpleNamespace(mj_fullM=lambda model, dst, data: mujoco.mj_fullM(model, data, dst))
