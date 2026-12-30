"""The codec of Dream-1, which selects the fields of a bimanual YAM observation and decodes each action row as one joint
command and one grip target per arm, and the model input that makes a YAM station observation of DreamAPI."""

from typing import Any

import configuronic as cfn
import numpy as np

from positronic import keys
from positronic.cfg import codecs
from positronic.dataset.transforms import image
from positronic.drivers.roboarm.models import YAM_JOINTS
from positronic.policy import keys as policy_keys
from positronic.policy.base import Capabilities, Obs
from positronic.policy.codecs import Codec, FlipGrip, Metadata, SelectObservationFields, bimanual_joints_state
from positronic.policy.needs import observations_entry
from positronic.vendors import dream
from positronic.vendors.dream.stream import PredictionSeconds

# Dream-1 reads the last 9 frames of each camera, 0.2 s apart.
WINDOW_FRAMES = 9
FRAME_PERIOD_S = 1 / dream.VIDEO_FPS

# The session metadata field that states whether the server cuts each frame to the aspect ratio of `dream.FRAME_SIZE`.
CROP_META = 'dream.crop_to_aspect'


def prepare_frame(frame: np.ndarray, crop_to_aspect: bool) -> np.ndarray:
    """Fit a decoded RGB frame to Dream's view, optionally taking the centred crop first."""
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
    return image.transform_frame(frame, *dream.FRAME_SIZE, mode=image.ResizeMode.STRETCH)


# The camera of each station view.
CAMERAS = {
    dream.TOP_CAMERA: keys.EXTERIOR_IMAGE,
    dream.LEFT_CAMERA: keys.WRIST_LEFT_IMAGE,
    dream.RIGHT_CAMERA: keys.WRIST_RIGHT_IMAGE,
}


@cfn.config(training_fps=dream.FPS)
def yam_bimanual(training_fps: float):
    """The codec of Dream-1 on a bimanual YAM: each grip goes to Dream-1 as the gripper opening (1 = open).

    Each field keeps its name. An absent field stays absent, because a request that reads a prediction holds
    ``dream.READ_PREDICTION`` only. ``meta`` states the cameras as needs.
    """
    fields = [
        *codecs.joints_state_for_arms(keys.BIMANUAL_ARMS, YAM_JOINTS),
        *CAMERAS.values(),
        keys.TASK,
        policy_keys.SAMPLE_INDEX,
        policy_keys.REPLAN_NOW,
        dream.ROWS_AHEAD,
        dream.START_PREDICTION,
        dream.READ_PREDICTION,
    ]
    obs = Metadata(observations_entry(CAMERAS.values())) | SelectObservationFields(
        {field: field for field in fields}, optional=fields
    )
    pair = codecs.compose(
        obs=obs & PredictionSeconds(),
        action=codecs.joint_actions_for_arms(keys.BIMANUAL_ARMS, YAM_JOINTS),
        training_fps=training_fps,
    )
    return FlipGrip(arms=keys.BIMANUAL_ARMS) | pair


class DreamModelInput(Codec):
    """The YAM station observation of DreamAPI, from the fields that ``yam_bimanual`` sends.

    Each camera contributes one H.264 access unit to its station view. `policy_keys.REPLAN_NOW` passes through.
    `dream.ROWS_AHEAD` counts the remaining rows at the sampled observation.
    """

    def __init__(self, crop_to_aspect: bool):
        self._crop_to_aspect = crop_to_aspect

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

    def encode(self, data: Obs) -> dict[str, Any]:
        if data.get(dream.READ_PREDICTION):
            return {dream.READ_PREDICTION: True}
        state = bimanual_joints_state(data).reshape(len(keys.BIMANUAL_ARMS), YAM_JOINTS + 1)
        observation: dict[str, Any] = {dream.PROMPT: data.get(keys.TASK, ''), **dream.STATION_ROBOT}
        for arm, arm_state in zip(keys.BIMANUAL_ARMS, state, strict=True):
            slot = dream.ARM_SLOTS[arm]
            observation[dream.JOINT_POS.format(slot=slot)] = arm_state[:YAM_JOINTS].tolist()
            observation[dream.GRIPPER_POS.format(slot=slot)] = arm_state[YAM_JOINTS:].tolist()
        return {
            dream.OBSERVATION: observation,
            dream.FRAMES: {dream.FRAME_WINDOW.format(camera=view): data[camera] for view, camera in CAMERAS.items()},
            CROP_META: self._crop_to_aspect,
            dream.START_PREDICTION: data.get(dream.START_PREDICTION, False),
            policy_keys.SAMPLE_INDEX: data[policy_keys.SAMPLE_INDEX],
            policy_keys.REPLAN_NOW: bool(data.get(policy_keys.REPLAN_NOW, False)),
            dream.ROWS_AHEAD: data.get(dream.ROWS_AHEAD, 0),
        }

    def decode(self, data: Any) -> Any:
        return data

    @property
    def meta(self) -> dict[str, Any]:
        return {CROP_META: self._crop_to_aspect}
