"""MolmoAct2 codecs: the DROID action space, the bimanual YAM one, and the model input that both share."""

from typing import Any

import configuronic as cfn
import numpy as np

from positronic import keys
from positronic.cfg import codecs
from positronic.drivers.roboarm.models import YAM_JOINTS
from positronic.policy.base import Capabilities, Obs, Signature
from positronic.policy.codecs import Codec, FlipGrip, Metadata, SelectObservationFields, StateObservationCodec
from positronic.policy.needs import observations_entry
from positronic.utils import check_rgb_frame
from positronic.vendors import molmoact2


@cfn.config(
    camera_keys=(keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE),
    state_features={keys.JOINTS: 7, keys.GRIP: 1},
)
def molmoact2_obs(camera_keys: tuple[str, str, str], state_features: dict[str, int]):
    """The camera image of each view, the concatenated state fields and the task. A view with the camera of the view
    before it is not sent. ``meta`` states the cameras as needs."""
    views = {
        view: camera
        for view, camera, before in zip(molmoact2.VIEWS, camera_keys, (None, *camera_keys[:-1]), strict=True)
        if camera != before
    }
    images = Metadata(observations_entry(camera_keys)) | SelectObservationFields(views)
    return images & StateObservationCodec({molmoact2.STATE: state_features}, molmoact2.TASK)


class MolmoAct2ModelInput(Codec):
    """The inputs of MolmoAct2's ``predict_action``: three ordered RGB images, the state and the language task.

    MolmoAct2 normalizes the state and resizes the images itself.
    """

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return Capabilities(frozenset({molmoact2.IMAGES, molmoact2.STATE, molmoact2.TASK}))

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature:
        first, *others = molmoact2.VIEWS
        return Signature(required=(first, molmoact2.STATE), optional=(*others, molmoact2.TASK))

    def encode(self, data: Obs) -> dict[str, Any]:
        images: list[np.ndarray] = []
        for view in molmoact2.VIEWS:
            # rules-allow: second-source — the codec leaves out a view that repeats the one before it, so that a client
            # that runs the codec uploads the image once
            if images and view not in data:
                images.append(images[-1])
                continue
            frame = np.asarray(data[view])
            check_rgb_frame(frame, f"image '{view}'")
            images.append(frame)
        return {
            molmoact2.IMAGES: images,
            molmoact2.STATE: data[molmoact2.STATE],
            molmoact2.TASK: data.get(molmoact2.TASK, ''),
        }

    def decode(self, data: Any) -> Any:
        return data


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
droid_3cam = droid.override(**{'obs.camera_keys': (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2, keys.WRIST_IMAGE)})


# The upstream YAM example records and runs at 30 Hz.
@cfn.config(training_fps=30.0)
def yam_bimanual(training_fps: float):
    """The bimanual YAM codec, with each arm's grip in the i2rt gripper width (1 = open) the checkpoint speaks."""
    pair = codecs.compose(
        obs=molmoact2_obs.override(
            camera_keys=(keys.EXTERIOR_IMAGE, keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE),
            state_features=codecs.joints_state_for_arms(keys.BIMANUAL_ARMS, YAM_JOINTS),
        ).instantiate(),
        action=codecs.joint_actions_for_arms(keys.BIMANUAL_ARMS, YAM_JOINTS),
        training_fps=training_fps,
    )
    return FlipGrip(arms=keys.BIMANUAL_ARMS) | pair
