"""The server-side codec of Dream-1. It encodes a bimanual YAM observation as a YAM station observation of DreamAPI,
and decodes each action row as one joint command and one grip target per arm."""

from typing import Any

import configuronic as cfn
import numpy as np

from positronic import keys
from positronic.cfg import codecs
from positronic.dataset.transforms import image
from positronic.drivers.roboarm.models import YAM_JOINTS
from positronic.policy import keys as policy_keys
from positronic.policy.base import Capabilities, Obs
from positronic.policy.codecs import Codec, FlipGrip, bimanual_joints_state
from positronic.policy.needs import observations_entry
from positronic.vendors import dream

# Dream-1 reads the last 9 frames of each camera, 0.2 s apart.
WINDOW_FRAMES = 9
FRAME_PERIOD_S = 1 / dream.VIDEO_FPS

# The session metadata field that states whether the codec cuts each frame to the aspect ratio of `dream.FRAME_SIZE`.
CROP_META = 'dream.crop_to_aspect'


def prepare_frame(frame: np.ndarray, crop_to_aspect: bool, size: tuple[int, int]) -> np.ndarray:
    """Scale a decoded RGB frame to `size`, optionally taking the centred crop at the policy's aspect ratio first."""
    if crop_to_aspect:
        height, width = frame.shape[:2]
        aspect = dream.FRAME_SIZE[0] / dream.FRAME_SIZE[1]
        if width / height > aspect:
            cut = round(height * aspect)
            left = (width - cut) // 2
            frame = frame[:, left : left + cut]
        else:
            cut = round(width / aspect)
            top = (height - cut) // 2
            frame = frame[top : top + cut]
    return image.transform_frame(frame, *size, mode=image.ResizeMode.STRETCH)


class DreamObservationCodec(Codec):
    """Encodes a bimanual YAM observation as the YAM station observation of DreamAPI.

    The top view is the RGB image in `dream.HEAD_VIEW`. Each wrist camera contributes one H.264 access unit to its
    view. The grip of each arm must be the gripper opening (1 = open), so `FlipGrip(arms=...)` composes to the left.
    `policy_keys.REPLAN_NOW` passes through. `dream.ROWS_AHEAD` counts the remaining rows at the sampled observation.
    ``meta`` states the wrist cameras as needs.
    """

    def __init__(
        self,
        crop_to_aspect: bool = True,
        top_camera: str = dream.HEAD_VIEW,
        left_camera: str = keys.WRIST_LEFT_IMAGE,
        right_camera: str = keys.WRIST_RIGHT_IMAGE,
    ):
        self._crop_to_aspect = crop_to_aspect
        self._cameras = {dream.TOP_CAMERA: top_camera, dream.LEFT_CAMERA: left_camera, dream.RIGHT_CAMERA: right_camera}

    def capabilities(self, parent: Capabilities) -> Capabilities:
        names = {
            dream.OBSERVATION,
            dream.FRAMES,
            CROP_META,
            dream.START_PREDICTION,
            policy_keys.SAMPLE_INDEX,
            policy_keys.REPLAN_NOW,
            dream.ROWS_AHEAD,
        }
        if dream.READ_PREDICTION in parent.observations:
            names.add(dream.READ_PREDICTION)
        return Capabilities(frozenset(names))

    def encode(self, inputs: Obs) -> dict[str, Any]:
        if inputs.get(dream.READ_PREDICTION):
            return {dream.READ_PREDICTION: True}
        state = bimanual_joints_state(inputs).reshape(len(keys.BIMANUAL_ARMS), YAM_JOINTS + 1)
        observation: dict[str, Any] = {dream.PROMPT: inputs.get(keys.TASK, ''), **dream.STATION_ROBOT}
        for arm, arm_state in zip(keys.BIMANUAL_ARMS, state, strict=True):
            slot = dream.ARM_SLOTS[arm]
            observation[dream.JOINT_POS.format(slot=slot)] = arm_state[:YAM_JOINTS].tolist()
            observation[dream.GRIPPER_POS.format(slot=slot)] = arm_state[YAM_JOINTS:].tolist()
        frames = {dream.FRAME_WINDOW.format(camera=camera): inputs[key] for camera, key in self._cameras.items()}
        replan = bool(inputs.get(policy_keys.REPLAN_NOW, False))
        return {
            dream.OBSERVATION: observation,
            dream.FRAMES: frames,
            CROP_META: self._crop_to_aspect,
            dream.START_PREDICTION: inputs.get(dream.START_PREDICTION, False),
            policy_keys.SAMPLE_INDEX: inputs[policy_keys.SAMPLE_INDEX],
            policy_keys.REPLAN_NOW: replan,
            dream.ROWS_AHEAD: inputs.get(dream.ROWS_AHEAD, 0),
        }

    def _decode_single(self, data: dict) -> dict:
        return {dream.PREDICTION_SECONDS: data[dream.PREDICTION_SECONDS]} if dream.PREDICTION_SECONDS in data else {}

    def meta(self) -> dict[str, Any]:
        # A run gives no `dream.HEAD_VIEW`. The client layer that makes it states its source camera as a need.
        cameras = [name for name in self._cameras.values() if name != dream.HEAD_VIEW]
        return {CROP_META: self._crop_to_aspect, **observations_entry(cameras)}


@cfn.config(training_fps=dream.FPS, crop_to_aspect=True)
def yam_bimanual(training_fps: float, crop_to_aspect: bool):
    """The codec of Dream-1 on a bimanual YAM: each grip goes to Dream-1 as the gripper opening (1 = open)."""
    pair = codecs.compose(
        obs=DreamObservationCodec(crop_to_aspect=crop_to_aspect),
        action=codecs.joint_actions_for_arms(keys.BIMANUAL_ARMS, YAM_JOINTS),
        training_fps=training_fps,
    )
    return FlipGrip(arms=keys.BIMANUAL_ARMS) | pair
