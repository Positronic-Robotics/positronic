from collections.abc import Mapping
from enum import StrEnum
from typing import Any

# Two instants of a frame on the camera's own clock: when the sensor took it, and when the driver sent it.
CAPTURE_TIME = 'camera.capture'
HANDOFF_TIME = 'camera.handoff'
# The meta of each camera of a rig, keyed by its image signal, in the statics of each episode.
CAMERAS = 'cameras'


def cameras_entry(cameras: Mapping[str, Any]) -> dict[str, Any]:
    """The ``CAMERAS`` entry of a statics dict: the ``meta`` of each camera under its image signal."""
    return {CAMERAS: {name: camera.meta for name, camera in cameras.items()}}


class ZedDriver(StrEnum):
    """The driver of a ZED camera: the ZED SDK, or plain USB video for a host with no NVIDIA GPU."""

    SDK = 'sdk'
    UVC = 'uvc'
