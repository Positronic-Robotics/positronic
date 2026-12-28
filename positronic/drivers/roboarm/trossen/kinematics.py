"""FK/IK of the Trossen WidowX AI arm on the vendored MJCF (``assets/mujoco/trossen_wxai/wxai_follower.xml``) at
``GRIPPER_SITE``."""

from pathlib import Path

import numpy as np

from positronic.utils import package_assets_path

from ..mjcf_kinematics import MjcfKinematics
from ..models import TROSSEN_JOINT_NAMES, TROSSEN_MJCF_PATH


class TrossenKinematics(MjcfKinematics):
    """FK/IK on the vendored Trossen MJCF at ``GRIPPER_SITE``, in the arm base frame."""

    def __init__(self):
        super().__init__(Path(package_assets_path(TROSSEN_MJCF_PATH)), TROSSEN_JOINT_NAMES)

    def _reach_postures(self, x: float, y: float) -> list[np.ndarray]:
        """IK warm starts toward base-frame point (x, y): joint 0 at the target's azimuth, the arm unfolded to two
        heights. The arm rests on the lower limit of joints 1 and 2, where half the directions have no solution."""
        azimuth = np.arctan2(y, x)
        return [np.array([azimuth, 1.571, 1.178, 0.0, 0.0, 0.0]), np.array([azimuth, 1.2, 1.5, 0.0, 0.4, 0.0])]
