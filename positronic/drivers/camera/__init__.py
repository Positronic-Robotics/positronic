from collections.abc import Mapping
from enum import StrEnum
from typing import Any

import numpy as np

import pimm
from pimm.shared_memory import NumpySMAdapter
from positronic import keys

# Two instants of a frame on one clock: when the camera took it, and when the driver sent it. A V4L2 camera gives the
# time that the kernel stamps on the frame, which can be later than its exposure.
CAPTURE_TIME = 'camera.capture'
HANDOFF_TIME = 'camera.handoff'
# The number of a frame in the count of its V4L2 driver. A gap of n in an episode is n frames that the driver counted
# and the episode does not hold: the camera system did not send them, or the recorder did not read them. The count goes
# on after a reopen. It does not include the frames lost while the camera was away.
FRAME_NUMBER = 'camera.frame_number'
# The meta of each camera of a rig, keyed by its image signal, in the statics of each episode.
CAMERAS = 'cameras'
# The configured dimensions of the right view delivered in a camera frame, when present.
RIGHT_SIZE = 'right_size'
# The 3x3 camera matrix of the image that a camera sends, in the meta of the camera.
CAMERA_MATRIX = 'camera_matrix'
# The (width, height) in pixels of one rectified eye of a stereo pair, in the `stereo_meta` of a `StereoSource`.
EYE_SIZE = 'eye_size'
# The distance between the two lenses of a stereo camera in metres, in the meta of the camera.
BASELINE = 'baseline'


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


# The name, the shape and the dtype of each output of a `CameraFrame` other than the primary output, in order.
OutputLayout = tuple[tuple[str, tuple[int, ...], np.dtype], ...]


class CameraFrame(NumpySMAdapter):
    """The outputs of one grab of a camera: the primary output in ``array``, and each other output under its name in
    ``outputs`` (``keys.output_suffix``). The names, the order, the shapes and the dtypes of the outputs stay the same
    for the life of a channel."""

    def __init__(self, shape: tuple[int, ...], dtype: np.dtype, outputs: OutputLayout):
        super().__init__(shape, dtype)
        for name, _, _ in outputs:
            keys.output_suffix(name)
        self.outputs = {name: np.empty(out_shape, dtype=out_dtype) for name, out_shape, out_dtype in outputs}

    @staticmethod
    def _layout(outputs: Mapping[str, np.ndarray]) -> OutputLayout:
        return tuple((name, output.shape, output.dtype) for name, output in outputs.items())

    def instantiation_params(self) -> tuple[Any, ...]:
        return (*super().instantiation_params(), self._layout(self.outputs))

    def buf_size(self) -> int:
        return super().buf_size() + sum(output.nbytes for output in self.outputs.values())

    def set_to_buffer(self, buffer: memoryview | bytes | bytearray) -> None:
        super().set_to_buffer(buffer)
        view, start = memoryview(buffer), self.array.nbytes
        for output in self.outputs.values():
            view[start : start + output.nbytes] = output.view(np.uint8).reshape(-1).data
            start += output.nbytes

    def read_from_buffer(self, buffer: memoryview | bytes) -> None:
        super().read_from_buffer(buffer)
        start = self.array.nbytes
        for output in self.outputs.values():
            data = np.frombuffer(buffer[start : start + output.nbytes], dtype=output.dtype)
            output[:] = data.reshape(output.shape)
            start += output.nbytes

    @staticmethod
    def lazy_init_outputs(
        array: np.ndarray, outputs: Mapping[str, np.ndarray], frame: 'CameraFrame | None'
    ) -> 'CameraFrame':
        """``frame`` with a copy of ``array`` and ``outputs``, or a new frame where ``frame`` is None. Raise
        ``ValueError`` where their layout is not the layout of ``frame``: a shared memory pipe sends the layout once."""
        layout = (array.shape, array.dtype, CameraFrame._layout(outputs))
        if frame is None:
            frame = CameraFrame(*layout)
        elif layout != (own := frame.instantiation_params()):
            raise ValueError(f'A grab has the layout {layout}, and its camera frame has the layout {own}')
        frame.array[:] = array
        for name, output in outputs.items():
            frame.outputs[name][:] = output
        return frame


class ZedDriver(StrEnum):
    """The driver of a ZED camera: the ZED SDK, or plain USB video for a host with no NVIDIA GPU."""

    SDK = 'sdk'
    UVC = 'uvc'
