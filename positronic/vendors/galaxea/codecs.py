"""The DROID codec and the model input for non-commercial G0.5 evaluation."""

from dataclasses import dataclass
from typing import Any

import configuronic as cfn
import numpy as np

from positronic import keys
from positronic.cfg import codecs
from positronic.policy.base import Capabilities, Obs, Signature
from positronic.policy.codecs import (
    BinarizeGripInference,
    Codec,
    FlipGrip,
    JointPositionAction,
    Metadata,
    SelectObservationFields,
)
from positronic.policy.needs import observations_entry
from positronic.utils import check_finite_positive
from positronic.vendors.galaxea import protocol

# The fields that hold the joints and the grip between the codec and the model input, in both directions. The images
# and the task go under their names in ``protocol``.
JOINTS = 'joints'
GRIP = 'grip'


@dataclass(frozen=True)
class DroidSettings:
    """The observation fields that ``droid`` reads, and the rate in Hz at which G0.5 observes and acts."""

    exterior_camera: str = keys.EXTERIOR_IMAGE
    wrist_camera: str = keys.WRIST_IMAGE
    joint_key: str = keys.JOINTS
    task_key: str = keys.TASK
    fps: float = 15.0

    def __post_init__(self):
        check_finite_positive(self.fps, 'fps')


@cfn.config(settings=cfn.Config(DroidSettings))
def droid(settings: DroidSettings):
    """The DROID observation and joint commands under DROID impedance, with the grip in Galaxea's aperture (1 = open).

    A grip above 0.8 closes the gripper fully, and a grip at or below it plays as it is, as in Galaxea's DROID client
    (``eval/main.py`` of OpenGalaxea/droid-franka-client). ``meta`` states the cameras as needs.
    """
    cameras = {protocol.EXTERIOR_IMAGE: settings.exterior_camera, protocol.WRIST_IMAGE: settings.wrist_camera}
    obs = Metadata(observations_entry(cameras.values())) | SelectObservationFields({
        **cameras,
        JOINTS: settings.joint_key,
        GRIP: keys.GRIP,
        protocol.TASK: settings.task_key,
    })
    pair = obs & JointPositionAction(JOINTS, GRIP, protocol.RIGHT_ARM_WIDTH)
    return codecs.droid_execution(action=BinarizeGripInference(threshold=0.8, close_only=True) | FlipGrip() | pair)


class GalaxeaModelInput(Codec):
    """Make a G0.5 request from the fields that ``droid`` sends, and the joints and the grip from a G0.5 prediction.

    A prediction must hold the arm and the gripper. The grip is clipped to [0, 1]. The upstream processor owns resizing
    and normalization.
    """

    def __init__(self, fps: float):
        self._fps = fps

    @staticmethod
    def _vector(value, size: int, name: str) -> np.ndarray:
        array = np.asarray(value, dtype=np.float32)
        if size == 1 and array.ndim == 0:
            array = array.reshape(1)
        if array.shape != (size,) or not np.isfinite(array).all():
            raise ValueError(f'{name} must be a finite ({size},) vector, got {array.shape}')
        return array

    @staticmethod
    def _image(value, name: str) -> np.ndarray:
        image = np.asarray(value)
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8 or min(image.shape) == 0:
            raise ValueError(f'{name} must be a nonempty uint8 HWC RGB image, got {image.shape}, {image.dtype}')
        return np.ascontiguousarray(image.transpose(2, 0, 1))

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return Capabilities(
            frozenset({protocol.IMAGES, protocol.STATE, protocol.TASK, protocol.FREQUENCY, protocol.EMBODIMENT_TYPE})
        )

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature:
        return Signature(required=(protocol.EXTERIOR_IMAGE, protocol.WRIST_IMAGE, JOINTS, GRIP, protocol.TASK))

    def encode(self, data: Obs) -> dict[str, Any]:
        grip = self._vector(data[GRIP], 1, GRIP)
        if np.any((grip < 0) | (grip > 1)):
            raise ValueError('Observed grip must be in [0, 1]')
        return {
            protocol.IMAGES: {
                **{name: self._image(data[name], name) for name in (protocol.EXTERIOR_IMAGE, protocol.WRIST_IMAGE)},
                protocol.DUMMY_WRIST_RIGHT: np.zeros((3, 224, 224), dtype=np.uint8),
            },
            protocol.STATE: {
                protocol.RIGHT_ARM: self._vector(data[JOINTS], protocol.RIGHT_ARM_WIDTH, JOINTS),
                protocol.RIGHT_GRIPPER: grip,
            },
            protocol.TASK: data[protocol.TASK],
            protocol.FREQUENCY: self._fps,
            protocol.EMBODIMENT_TYPE: protocol.DROID_FRANKA,
        }

    def _decode_single(self, data: dict[str, Any]) -> dict[str, Any]:
        grip = self._vector(data[protocol.RIGHT_GRIPPER], 1, protocol.RIGHT_GRIPPER)
        return {
            JOINTS: self._vector(data[protocol.RIGHT_ARM], protocol.RIGHT_ARM_WIDTH, protocol.RIGHT_ARM),
            GRIP: float(np.clip(grip[0], 0.0, 1.0)),
        }
