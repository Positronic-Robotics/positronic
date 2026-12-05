import logging
from collections.abc import Generator

import av
import cv2
import numpy as np

import pimm
from pimm.shared_memory import NumpySMAdapter
from positronic.drivers import vendor_import
from positronic.drivers.faults import DeviceFault, FaultKind, device_fault

with vendor_import('linuxpy', 'Linux video capture', platforms=('linux',)):
    # `linuxpy` is in the `hardware` extra, which the type check venv does not install.
    from linuxpy.video.device import Device, PixelFormat, VideoCapture  # pyright: ignore[reportMissingImports]

logger = logging.getLogger(__name__)


class LinuxVideo(pimm.ControlSystem):
    """A V4L2 camera. It sends each frame as an RGB image, and holds a camera fault until a ready call repairs it."""

    # A ready call reopens a camera whose last frame is older than this.
    STALE_FRAME_SEC = 1.0
    # A camera that sends no frame this long after it opens holds a camera fault.
    FIRST_FRAME_SEC = 5.0
    POLL_SEC = 0.002

    def __init__(self, device_path: str, width: int, height: int, fps: int, pixel_format: str):
        self.device_path = device_path
        self.width = width
        self.height = height
        self.fps = fps
        self.pixel_format = pixel_format
        self.fps_counter = pimm.utils.RateCounter(f'LinuxVideo {device_path}')
        self.frame: pimm.SignalEmitter = pimm.ControlSystemEmitter(self)
        self.ready = pimm.calls.ControlSystemHandler[None, None](self)
        self._frame_adapter: NumpySMAdapter | None = None
        # The device and the stream that a run holds open. Built in `run`, so the instance stays picklable.
        self._device = None
        self._capture = None
        self._decoders: dict[str, av.CodecContext] = {}
        self._error: DeviceFault | None = None
        self._opened_at = 0.0
        self._frame_at: float | None = None

    def _hold(self, error: DeviceFault) -> DeviceFault:
        """Keep ``error`` until a ready call repairs the camera, and send it in place of a frame."""
        logger.error('Camera %s holds an error until it is asked to be ready: %s', self.device_path, error)
        self._error = error
        self.frame.emit(error)
        return error

    def _release(self) -> None:
        capture, device = self._capture, self._device
        self._capture = self._device = None
        for part in (capture, device):
            if part is not None:
                try:
                    part.close()
                except OSError as e:
                    # The release ends the use of the device, so a failed close leaves nothing to retry.
                    logger.error('Camera %s did not close cleanly: %s', self.device_path, e)

    def _open(self, clock: pimm.Clock) -> None:
        """Open the device and start its stream, or hold the error that the open raises."""
        self._frame_at = None
        self._opened_at = clock.now()
        try:
            self._device = Device(self.device_path)
            self._device.open()
            buffer_type = self._device.info.buffers[0]
            self._device.set_format(buffer_type, self.width, self.height, self.pixel_format)
            self._device.set_fps(buffer_type, self.fps)
            self._capture = VideoCapture(self._device)
            self._capture.open()
        except OSError as e:
            self._release()
            self._hold(device_fault(e, FaultKind.CAMERA, f'Camera {self.device_path} did not open: {e}'))
            return
        self._error = None

    def _decoded(self, codec_name: str, data: np.ndarray) -> list[np.ndarray]:
        decoder = self._decoders.get(codec_name)
        if decoder is None:
            decoder = self._decoders[codec_name] = av.CodecContext.create(codec_name, 'r')
        return [
            decoded.to_ndarray(format='rgb24')
            for packet in decoder.parse(data.tobytes())
            # The `av` stubs type `CodecContext.create` as the base class, which declares no `decode`.
            for decoded in decoder.decode(packet)  # pyright: ignore[reportAttributeAccessIssue]
        ]

    def _images(self, frame) -> list[np.ndarray]:
        """The RGB images in ``frame``. No image for a raw frame whose size is not one image."""
        data = np.frombuffer(frame.data, dtype=np.uint8)
        codec_names = {
            PixelFormat.H264: 'h264',
            PixelFormat.HEVC: 'hevc',
            PixelFormat.VP8: 'vp8',
            PixelFormat.VP9: 'vp9',
            PixelFormat.MPEG4: 'mpeg4',
            PixelFormat.MJPEG: 'mjpeg',
        }
        codec_name = codec_names.get(frame.pixel_format)
        if codec_name is not None:
            return self._decoded(codec_name, data)
        packed_yuv = {PixelFormat.YUYV: cv2.COLOR_YUV2RGB_YUYV, PixelFormat.UYVY: cv2.COLOR_YUV2RGB_UYVY}
        bytes_per_pixel = 2 if frame.pixel_format in packed_yuv else 3
        if data.size != frame.height * frame.width * bytes_per_pixel:
            # A torn frame. A camera that sends no whole frame goes stale, and a ready call reopens it.
            logger.error(
                'Camera %s sent %d bytes for a %dx%d frame; dropping it',
                self.device_path,
                data.size,
                frame.width,
                frame.height,
            )
            return []
        image = data.reshape((frame.height, frame.width, bytes_per_pixel))
        if frame.pixel_format in packed_yuv:
            return [cv2.cvtColor(image, packed_yuv[frame.pixel_format])]
        return [image]

    def _read(self, clock: pimm.Clock) -> None:
        """Send each image of the frame that the device holds, if any.

        Hold a camera fault when the read fails, or when no image came in ``FIRST_FRAME_SEC`` after the open.
        """
        assert self._capture is not None, 'a camera that holds no error is open'
        try:
            frame = self._capture.buffer.frame_reader.read(timeout=0)
        except OSError as e:
            self._hold(device_fault(e, FaultKind.CAMERA, f'Camera {self.device_path} is lost: {e}'))
            return
        for image in [] if frame is None else self._images(frame):
            self._frame_adapter = NumpySMAdapter.lazy_init(image, self._frame_adapter)
            self.frame.emit(self._frame_adapter)
            self._frame_at = clock.now()
            self.fps_counter.tick()
        if self._frame_at is None and clock.now() - self._opened_at >= self.FIRST_FRAME_SEC:
            message = f'Camera {self.device_path} opened and sent no frame in {self.FIRST_FRAME_SEC:g} s'
            self._hold(DeviceFault(message, FaultKind.CAMERA))

    def _sends_recent_frames(self, clock: pimm.Clock) -> bool:
        return (
            self._error is None and self._frame_at is not None and clock.now() - self._frame_at <= self.STALE_FRAME_SEC
        )

    def _first_frame(
        self, clock: pimm.Clock, should_stop: pimm.SignalReceiver
    ) -> Generator[pimm.Sleep, None, DeviceFault | None]:
        """Wait for the first frame of the open camera. None once it arrives, else the error that the camera holds.

        A camera fault when the run stops first.
        """
        while self._error is None and self._frame_at is None and not should_stop.value:
            self._read(clock)
            yield pimm.Sleep(self.POLL_SEC)
        if self._error is None and self._frame_at is None:
            return DeviceFault(f'Camera {self.device_path} stopped before its first frame', FaultKind.CAMERA)
        return self._error

    def _make_ready(
        self, call: pimm.calls.Call[None, None], clock: pimm.Clock, should_stop: pimm.SignalReceiver
    ) -> Generator[pimm.Sleep, None, None]:
        """Answer ``call`` at once while the last frame is recent, and wait for the first frame of a camera that opens.

        Otherwise reopen the camera, and answer once it sends a frame, or with the error that it holds.
        """
        if self._sends_recent_frames(clock):
            call.set_result(None)
            return
        if self._error is not None or self._frame_at is not None:
            logger.info('Reopening camera %s to make it ready', self.device_path)
            self._release()
            self._open(clock)
        error = yield from self._first_frame(clock, should_stop)
        if error is None:
            call.set_result(None)
        else:
            call.set_exception(error)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> pimm.Run[None]:
        self._open(clock)
        try:
            while not should_stop.value:
                if self._error is None:
                    self._read(clock)
                for call in self.ready.incoming():
                    yield from self._make_ready(call, clock, should_stop)
                yield pimm.Sleep(self.POLL_SEC)
        finally:
            self._release()
