from enum import StrEnum

# Two instants of a frame on the camera's own clock: when the sensor took it, and when the driver sent it.
CAPTURE_TIME = 'camera.capture'
HANDOFF_TIME = 'camera.handoff'
# The meta of each camera of a rig, keyed by its image signal, in the statics of each episode.
CAMERAS = 'cameras'


class ZedDriver(StrEnum):
    """The driver of a ZED camera: the ZED SDK, or plain USB video for a host with no NVIDIA GPU."""

    SDK = 'sdk'
    UVC = 'uvc'
