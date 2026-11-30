"""MolmoAct2 codecs: the DROID action space, and the bimanual YAM one."""

from typing import Any

import configuronic as cfn
import numpy as np

from positronic import keys
from positronic.cfg import codecs
from positronic.drivers.roboarm.models import YAM_JOINTS
from positronic.policy.codecs import Codec, FlipGrip
from positronic.utils import check_rgb_frame
from positronic.vendors import molmoact2


def _image(key: str, inputs: dict[str, Any]) -> np.ndarray:
    frame = np.asarray(inputs[key])
    check_rgb_frame(frame, f"image '{key}'")
    return frame


class MolmoAct2ObservationCodec(Codec):
    """Encodes positronic observations into MolmoAct2 ``predict_action`` inputs.

    Emits three ordered RGB images, the concatenated state fields and the language task.
    MolmoAct2 normalizes the state and resizes the images itself.
    """

    def __init__(
        self,
        wrist_camera: str = keys.WRIST_IMAGE,
        exterior_camera_1: str = keys.EXTERIOR_IMAGE,
        exterior_camera_2: str | None = None,
        joint_key: str = keys.JOINTS,
        grip_key: str = keys.GRIP,
        state_keys: tuple[str, ...] | None = None,
    ):
        self._cameras = (exterior_camera_1, exterior_camera_2 or exterior_camera_1, wrist_camera)
        self._state_keys = state_keys or (joint_key, grip_key)

    def encode(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return {
            molmoact2.IMAGES: [_image(k, inputs) for k in self._cameras],
            molmoact2.STATE: np.concatenate([
                np.asarray(inputs[key], dtype=np.float32).reshape(-1) for key in self._state_keys
            ]),
            molmoact2.TASK: inputs.get(keys.TASK, ''),
        }


molmoact2_obs = cfn.Config(MolmoAct2ObservationCodec)


# MolmoAct2 returns absolute joint positions (7) + gripper (1) already in raw robot units, so the
# 8-vector decodes straight into a JointPosition command. ``tgt_*_key`` are training-only on
# AbsoluteJointsAction; serving reads the 8-vector directly.
# Its gripper follows the DROID convention (0=open, 1=closed), matching positronic's Robotiq/DH
# drivers, so the grip passes through unchanged on both state-in and target_grip-out.
_action = codecs.absolute_joints_action.override(tgt_joints_key=keys.TARGET_JOINTS, tgt_grip_key=keys.TARGET_GRIP)

# franka_droid training observations are sampled at 15 Hz.
droid = codecs.compose.override(
    obs=molmoact2_obs, action=codecs.droid_execution.override(action=_action), training_fps=15.0
)
droid_3cam = droid.override(**{'obs.exterior_camera_2': keys.EXTERIOR_IMAGE_2})


# The upstream YAM example records and runs at 30 Hz.
@cfn.config(training_fps=30.0)
def yam_bimanual(training_fps: float):
    """The bimanual YAM codec, with each arm's grip in the i2rt gripper width (1 = open) the checkpoint speaks."""
    pair = codecs.compose(
        obs=MolmoAct2ObservationCodec(
            exterior_camera_1=keys.EXTERIOR_IMAGE,
            exterior_camera_2=keys.WRIST_LEFT_IMAGE,
            wrist_camera=keys.WRIST_RIGHT_IMAGE,
            state_keys=tuple(
                field
                for arm in keys.BIMANUAL_ARMS
                for field in (
                    keys.arm_channel(keys.ROBOT_STATE, arm) + keys.JOINTS_SUFFIX,
                    keys.arm_channel(keys.GRIP, arm),
                )
            ),
        ),
        action=codecs.joint_actions_for_arms(keys.BIMANUAL_ARMS, YAM_JOINTS),
        training_fps=training_fps,
    )
    return FlipGrip(arms=keys.BIMANUAL_ARMS) | pair
