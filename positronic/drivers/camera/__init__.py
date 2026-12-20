from collections.abc import Mapping
from enum import StrEnum
from typing import Any

import pimm

# Two instants of a frame on the camera's own clock: when the sensor took it, and when the driver sent it.
CAPTURE_TIME = 'camera.capture'
HANDOFF_TIME = 'camera.handoff'
# The meta of each camera of a rig, keyed by its image signal, in the statics of each episode.
CAMERAS = 'cameras'
# The 3x3 camera matrix of the image that a camera sends, in the meta of the camera.
CAMERA_MATRIX = 'camera_matrix'


def cameras_entry(cameras: Mapping[str, Any]) -> dict[str, Any]:
    """The ``CAMERAS`` entry of a statics dict: the ``meta`` of each camera under its image signal."""
    return {CAMERAS: {name: camera.meta for name, camera in cameras.items()}}


class OpenMetaSource:
    """A camera that sends, on ``open_meta`` after each open, the meta that only the open gives."""

    open_meta: pimm.ControlSystemEmitter[dict[str, Any]]


class StereoSource:
    """A camera that sends, on ``stereo``, its two rectified eyes side by side, the left eye on the left. It sends on
    ``stereo_meta`` the `CAMERA_MATRIX` of one rectified eye before its first pair, and again at each open that can
    change it."""

    stereo: pimm.ControlSystemEmitter
    stereo_meta: pimm.ControlSystemEmitter[dict[str, Any]]


def camera_meta_sources(cameras: Mapping[str, Any]) -> dict[str, pimm.ControlSystemEmitter[dict[str, Any]]]:
    """The ``open_meta`` of each ``OpenMetaSource`` of ``cameras``, under its image signal."""
    return {name: camera.open_meta for name, camera in cameras.items() if isinstance(camera, OpenMetaSource)}


class ZedDriver(StrEnum):
    """The driver of a ZED camera: the ZED SDK, or plain USB video for a host with no NVIDIA GPU."""

    SDK = 'sdk'
    UVC = 'uvc'


class CameraModel(StrEnum):
    """The model of a camera, as the meta of the camera names it. A ZED model has the lower-case name of its model in
    the ZED SDK (`sl.MODEL`)."""

    REALSENSE_D405 = 'realsense_d405'
    ZED_M = 'zed_m'
    ZED_X = 'zed_x'
    ZED_XONE_GS = 'zed_xone_gs'
