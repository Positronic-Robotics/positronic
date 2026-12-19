from collections.abc import Mapping
from enum import StrEnum
from typing import Any

import numpy as np

import pimm
from pimm.shared_memory import NumpySMAdapter

# Two instants of a frame on the camera's own clock: when the sensor took it, and when the driver sent it.
CAPTURE_TIME = 'camera.capture'
HANDOFF_TIME = 'camera.handoff'
# The meta of each camera of a rig, keyed by its image signal, in the statics of each episode.
CAMERAS = 'cameras'
# The 3x3 camera matrix of the image that a camera sends, in the meta of the camera.
CAMERA_MATRIX = 'camera_matrix'
# The distance between the two lenses of a stereo camera in metres, in the meta of the camera.
BASELINE = 'baseline'


def cameras_entry(cameras: Mapping[str, Any]) -> dict[str, Any]:
    """The ``CAMERAS`` entry of a statics dict: the ``meta`` of each camera under its image signal."""
    return {CAMERAS: {name: camera.meta for name, camera in cameras.items()}}


class OpenMetaSource:
    """A camera that sends, on ``open_meta`` after each open, the meta that only the open gives."""

    open_meta: pimm.ControlSystemEmitter[dict[str, Any]]


def camera_meta_sources(cameras: Mapping[str, Any]) -> dict[str, pimm.ControlSystemEmitter[dict[str, Any]]]:
    """The ``open_meta`` of each ``OpenMetaSource`` of ``cameras``, under its image signal."""
    return {name: camera.open_meta for name, camera in cameras.items() if isinstance(camera, OpenMetaSource)}


class StereoSMAdapter(NumpySMAdapter):
    """A frame of a stereo camera: the left view in ``array`` and the rectified right view of the same grab in
    ``right``. The right view has a size of its own."""

    def __init__(self, shape: tuple[int, ...], dtype: np.dtype, right_shape: tuple[int, ...], right_dtype: np.dtype):
        super().__init__(shape, dtype)
        self.right = np.empty(right_shape, dtype=right_dtype)

    def instantiation_params(self) -> tuple[Any, ...]:
        return (*super().instantiation_params(), self.right.shape, self.right.dtype)

    def buf_size(self) -> int:
        return super().buf_size() + self.right.nbytes

    def set_to_buffer(self, buffer: memoryview | bytes | bytearray) -> None:
        super().set_to_buffer(buffer)
        memoryview(buffer)[self.array.nbytes : self.buf_size()] = self.right.view(np.uint8).reshape(-1).data

    def read_from_buffer(self, buffer: memoryview | bytes) -> None:
        super().read_from_buffer(buffer)
        right = np.frombuffer(buffer[self.array.nbytes : self.buf_size()], dtype=self.right.dtype)
        self.right[:] = right.reshape(self.right.shape)

    @staticmethod
    def lazy_init_views(left: np.ndarray, right: np.ndarray, adapter: 'StereoSMAdapter | None') -> 'StereoSMAdapter':
        """``adapter`` with a copy of ``left`` and ``right``, or a new adapter where ``adapter`` is None."""
        if adapter is None:
            adapter = StereoSMAdapter(left.shape, left.dtype, right.shape, right.dtype)
        adapter.array[:] = left
        adapter.right[:] = right
        return adapter


class ZedDriver(StrEnum):
    """The driver of a ZED camera: the ZED SDK, or plain USB video for a host with no NVIDIA GPU."""

    SDK = 'sdk'
    UVC = 'uvc'
