"""FoveaVLA-Single codecs: the request of FoveaVLA's DROID client, and DROID's absolute joint actions."""

from typing import Any

import configuronic as cfn
import numpy as np

from positronic import keys
from positronic.cfg import codecs
from positronic.dataset.transforms.image import Resample, ResizeMode, transform_frame
from positronic.drivers.camera import BASELINE, CAMERA_MATRIX
from positronic.policy.base import Capabilities, Obs, Signature
from positronic.policy.codecs import Codec
from positronic.policy.needs import observations_entry
from positronic.utils import check_rgb_frame
from positronic.vendors import foveavla

# FoveaVLA's DROID client refuses a ZED baseline outside this range, in metres.
BASELINE_RANGE_M = (0.05, 0.2)


def full_view(image: np.ndarray) -> np.ndarray:
    """``image`` fit in the square view and padded with black, as FoveaVLA's ``image_tools.resize_with_pad``."""
    size = foveavla.VIEW_SIZE
    return transform_frame(image, size, size, mode=ResizeMode.PAD, resample=Resample.BILINEAR)


class FoveaVLAObservation(Codec):
    """Encodes a positronic observation into a FoveaVLA-Single request, less the foveal crop that the model cuts.

    ``image`` names the rectified left view of a stereo camera. Its camera matrix is of the image that the camera
    sends, and the left view reaches the server at that size, so the fx of the matrix is in pixels of the source.
    """

    def __init__(self, image: str = keys.EXTERIOR_IMAGE):
        self._image = image
        self._right = keys.camera_output(image, keys.RIGHT_VIEW)
        self._camera = keys.camera_meta_of(image)
        self._inputs = (self._image, self._right, self._camera, keys.JOINTS, keys.GRIP, keys.TASK)

    def meta(self) -> dict[str, Any]:
        return observations_entry(self._inputs)

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature:
        return Signature(required=self._inputs)

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return Capabilities(
            frozenset({
                foveavla.JOINT_POSITION,
                foveavla.GRIPPER_POSITION,
                foveavla.PROMPT,
                foveavla.EXTERIOR_IMAGE,
                foveavla.LEFT_RGB,
                foveavla.RIGHT_RGB,
                foveavla.SOURCE_SIZE,
                foveavla.FX,
                foveavla.BASELINE_M,
                foveavla.SOURCE_IMAGE,
            })
        )

    def encode(self, data: Obs) -> dict:
        left, right = np.asarray(data[self._image]), np.asarray(data[self._right])
        check_rgb_frame(left, self._image)
        check_rgb_frame(right, self._right)
        camera = data[self._camera]
        fx, baseline_m = float(camera[CAMERA_MATRIX][0][0]), float(camera[BASELINE])
        if fx <= 0.0 or not BASELINE_RANGE_M[0] <= baseline_m <= BASELINE_RANGE_M[1]:
            raise ValueError(f'Invalid stereo geometry of {self._image}: fx={fx}, baseline={baseline_m} m')
        height, width = left.shape[:2]
        stereo_width, stereo_height = foveavla.STEREO_SIZE
        # FoveaVLA's client reads the pair from the ZED SDK at this size, with a filter that the SDK does not state.
        stereo_left, stereo_right = (
            transform_frame(view, stereo_width, stereo_height, mode=ResizeMode.STRETCH, resample=Resample.AREA)
            for view in (left, right)
        )
        return {
            foveavla.JOINT_POSITION: np.asarray(data[keys.JOINTS], dtype=np.float64),
            foveavla.GRIPPER_POSITION: np.asarray(data[keys.GRIP], dtype=np.float64).reshape(1),
            foveavla.PROMPT: data[keys.TASK],
            foveavla.EXTERIOR_IMAGE: full_view(left),
            foveavla.LEFT_RGB: stereo_left,
            foveavla.RIGHT_RGB: stereo_right,
            foveavla.SOURCE_SIZE: np.asarray([width, height], dtype=np.int32),
            foveavla.FX: np.float32(fx),
            foveavla.BASELINE_M: np.float32(baseline_m),
            foveavla.SOURCE_IMAGE: left,
        }


foveavla_obs = cfn.Config(FoveaVLAObservation)

# FoveaVLA answers absolute joint positions (7) and a grip (1) in DROID's convention (0 = open, 1 = closed). Its DROID
# client closes the gripper above 0.5 and runs each chunk on DROID's controller.
droid = codecs.compose.override(
    obs=foveavla_obs,
    action=codecs.droid_execution.override(
        action=codecs.absolute_joints_action.override(tgt_joints_key=keys.TARGET_JOINTS, tgt_grip_key=keys.TARGET_GRIP)
    ),
    binarize_grip=(keys.GRIP,),
)
