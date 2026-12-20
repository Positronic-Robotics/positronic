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
# The (width, height) in pixels of one rectified eye of a stereo pair, in the `stereo_meta` of a `StereoSource`.
EYE_SIZE = 'eye_size'


def cameras_entry(cameras: Mapping[str, Any]) -> dict[str, Any]:
    """The ``CAMERAS`` entry of a statics dict: the ``meta`` of each camera under its image signal."""
    return {CAMERAS: {name: camera.meta for name, camera in cameras.items()}}


class OpenMetaSource:
    """A camera that sends, on ``open_meta`` after each open, the meta that only the open gives."""

    open_meta: pimm.ControlSystemEmitter[dict[str, Any]]


class StereoSource:
    """A camera that sends, on ``stereo``, its two rectified eyes side by side, the left eye on the left, while
    ``stereo`` is bound and ``stereo_on`` is on. ``stereo_on`` is off until a message turns it on. The camera sends on
    ``stereo_meta`` the `CAMERA_MATRIX` and the `EYE_SIZE` of one rectified eye at the start of its run, and again at
    each open that can change them."""

    stereo: pimm.ControlSystemEmitter
    stereo_meta: pimm.ControlSystemEmitter[dict[str, Any]]
    stereo_on: pimm.ControlSystemReceiver[bool]


def camera_meta_sources(cameras: Mapping[str, Any]) -> dict[str, pimm.ControlSystemEmitter[dict[str, Any]]]:
    """The ``open_meta`` of each ``OpenMetaSource`` of ``cameras``, under its image signal."""
    return {name: camera.open_meta for name, camera in cameras.items() if isinstance(camera, OpenMetaSource)}


class ZedDriver(StrEnum):
    """The driver of a ZED camera: the ZED SDK, or plain USB video for a host with no NVIDIA GPU."""

    SDK = 'sdk'
    UVC = 'uvc'
