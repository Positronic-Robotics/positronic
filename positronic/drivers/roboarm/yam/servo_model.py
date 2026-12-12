"""The YAM adapter of the servo: the arm model, its reach and its motion limits."""

import mujoco as mj
import numpy as np

from positronic.utils import package_assets_path

from ..models import GRIPPER_SITE, YAM_MJCF_PATH
from ..servo import Motion, Reach, ServoModel
from .kinematics import FINGER_JOINT_NAMES

# The axis of joint 2 at the height that joint 1 turns it about, in the arm-base frame. The origin of link 6, the wrist
# point, reaches 0.645 m from it at most (the vendored MJCF); the servo keeps it inside 0.61 m, off the stretched pose.
_SHOULDER = np.array([0.0, 0.0, 0.1135])
_REACH_M = 0.61
# The grip site from the origin of link 6, in the site frame
_WRIST_OFFSET = np.array([0.0, -0.0408, 0.1377])
# The base and link 1 stand within this of the vertical axis of the base
_AXIS_RADIUS_M = 0.08


def yam_servo_model(lower: np.ndarray, upper: np.ndarray, speed: float, accel: float, jerk: float) -> ServoModel:
    """The servo model of a YAM arm with the joint range ``lower`` to ``upper``, and the same limit of the speed in
    rad/s, the acceleration in rad/s^2 and the jerk in rad/s^3 on each joint."""
    spec = mj.MjSpec.from_file(package_assets_path(YAM_MJCF_PATH))
    for name in FINGER_JOINT_NAMES:  # the grip site is on link 6, so the fingers do not move it
        spec.delete(spec.joint(name))
    for equality in list(spec.equalities):
        spec.delete(equality)
    model = spec.compile()
    model.jnt_range[:] = np.column_stack([lower, upper])
    each = np.ones(model.nv)
    motion = Motion(speed * each, accel * each, jerk * each)
    return ServoModel(model, GRIPPER_SITE, motion, Reach(_SHOULDER, _REACH_M, _AXIS_RADIUS_M, _WRIST_OFFSET))
