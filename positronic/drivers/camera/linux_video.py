import errno
import logging
import time
from abc import abstractmethod
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from av.error import FFmpegError
from pydantic import TypeAdapter

import pimm
from pimm.shared_memory import NumpySMAdapter
from positronic.drivers import vendor_import
from positronic.drivers.camera import CAPTURE_TIME, FRAME_NUMBER, HANDOFF_TIME
from positronic.drivers.faults import DeviceFault, FaultKind, device_fault

with vendor_import('linuxpy', 'Linux video capture', platforms=('linux',)):
    # `linuxpy` is in the `hardware` extra, which the type check venv does not install.
    from linuxpy.video.device import (  # pyright: ignore[reportMissingImports]
        BufferFlag,
        Device,
        Frame,
        PixelFormat,
        V4L2Error,
        VideoCapture,
    )

logger = logging.getLogger(__name__)


@dataclass
class _Stream:
    """One open of the device. A reopen starts a new one, so no decoder state and no deadline outlives its open."""

    device: Device
    capture: VideoCapture
    # The time by which the open must send its first image.
    first_image_by: float
    # The frame number of sequence number 0, because V4L2 restarts the sequence at each open.
    first_frame_number: int
    decoders: dict[str, av.CodecContext] = field(default_factory=dict)
    image_at: float | None = None

    def decoded(self, codec_name: str, data: np.ndarray) -> list[np.ndarray]:
        decoder = self.decoders.get(codec_name)
        if decoder is None:
            decoder = self.decoders[codec_name] = av.CodecContext.create(codec_name, 'r')
        # A V4L2 buffer holds one whole frame. `decoder.parse` keeps each frame until the next one starts, so its image
        # would carry the times of the next frame.
        packet = av.Packet(data.tobytes())
        # The `av` stubs type `CodecContext.create` as the base class, which declares no `decode`.
        images = decoder.decode(packet)  # pyright: ignore[reportAttributeAccessIssue]
        return [image.to_ndarray(format='rgb24') for image in images]


class V4l2Camera(pimm.ControlSystem):
    """A V4L2 camera. It sends each frame as an RGB image, and holds a camera fault until a ready call repairs it.

    A subclass names the device node that each open opens. ``label`` names the camera in log lines and faults. Each
    open sets the V4L2 ``controls``, by name or id, to their values, and queues ``buffers`` frame buffers.
    """

    # A ready call reopens a camera whose last frame is older than this.
    STALE_FRAME_SEC = 1.0
    # A camera that sends no image this long after it opens holds a camera fault.
    FIRST_FRAME_SEC = 5.0
    # A camera that sends no image this long after its last one holds a camera fault, which fails a running episode.
    SILENT_STREAM_SEC = 5.0
    POLL_SEC = 0.002

    def __init__(
        self,
        label: str,
        width: int,
        height: int,
        fps: int,
        pixel_format: str,
        controls: tuple[tuple[str | int, int], ...] = (),
        buffers: int = 2,
    ):
        self.label = label
        self.controls = controls
        self.buffers = buffers
        self.width = width
        self.height = height
        self.fps = fps
        self.pixel_format = pixel_format
        self.fps_counter = pimm.utils.RateCounter(f'{type(self).__name__} {label}')
        self.frame: pimm.SignalEmitter = pimm.ControlSystemEmitter(self)
        self.ready = pimm.calls.ControlSystemHandler[None, None](self)
        self._frame_adapter: NumpySMAdapter | None = None
        # The open that a run holds. Built in `run`, so the instance stays picklable.
        self._stream: _Stream | None = None
        self._error: DeviceFault | None = None
        self._next_frame_number = 0

    @abstractmethod
    def _device_node(self) -> Path:
        """The device node that the next open opens. Raises ``OSError`` while the camera is not on the bus."""

    def _hold(self, error: DeviceFault) -> DeviceFault:
        """Keep ``error`` until a ready call repairs the camera, and send it in place of a frame."""
        logger.error('Camera %s holds an error until it is asked to be ready: %s', self.label, error)
        self._error = error
        self.frame.emit(error)
        return error

    def _close(self, *parts) -> None:
        for part in parts:
            if part is not None:
                try:
                    part.close()
                except OSError as e:
                    # The close ends the use of the device, so a failed close leaves nothing to retry.
                    logger.error('Camera %s did not close cleanly: %s', self.label, e)

    def _release(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            self._close(stream.capture, stream.device)

    def _open(self, clock: pimm.Clock) -> None:
        """Close the open device, if any, then open it again and start its stream, or hold the error that the open
        raises."""
        self._release()
        device = capture = None
        try:
            device = Device(self._device_node())
            device.open()
            buffer_type = device.info.buffers[0]
            device.set_format(buffer_type, self.width, self.height, self.pixel_format)
            device.set_fps(buffer_type, self.fps)
            self._set_controls(device)
            capture = VideoCapture(device, size=self.buffers)
            capture.open()
        except (OSError, V4L2Error) as e:
            self._close(capture, device)
            self._hold(device_fault(e, FaultKind.CAMERA, f'Camera {self.label} did not open: {e}'))
            return
        self._stream = _Stream(
            device,
            capture,
            first_image_by=clock.now() + self.FIRST_FRAME_SEC,
            first_frame_number=self._next_frame_number,
        )
        self._error = None

    def _set_controls(self, device: Device) -> None:
        for name, value in self.controls:
            self._set_control(device, name, value)

    @staticmethod
    def _set_control(device: Device, name: str | int, value: int) -> None:
        try:
            device.controls[name].value = value
        except (KeyError, ValueError) as e:
            raise OSError(errno.EINVAL, f'Control {name} does not take {value}: {e}') from e

    def _images(self, stream: _Stream, frame) -> list[np.ndarray]:
        """The RGB images in ``frame``. No image for a raw frame whose size is not one image, or for a compressed frame
        that does not decode or whose image has another size than the frame."""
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
            if data.size == 0:
                # An empty packet tells the decoder that the stream ended, and it then takes no more frames.
                logger.error('Camera %s sent an empty %s frame; dropping it', self.label, codec_name)
                return []
            try:
                images = stream.decoded(codec_name, data)
            except FFmpegError as e:
                logger.error(
                    'Camera %s sent a %s frame that does not decode; dropping it: %s', self.label, codec_name, e
                )
                return []
            whole = [image for image in images if image.shape == (frame.height, frame.width, 3)]
            if len(whole) < len(images):
                logger.error(
                    'Camera %s sent %s images of %s for a %dx%d frame; dropping those of another size',
                    self.label,
                    codec_name,
                    ', '.join(f'{image.shape[1]}x{image.shape[0]}' for image in images),
                    frame.width,
                    frame.height,
                )
            return whole
        bytes_per_pixel = 2 if frame.pixel_format in (PixelFormat.YUYV, PixelFormat.UYVY) else 3
        if data.size != frame.height * frame.width * bytes_per_pixel:
            # A torn frame. A camera that sends no whole frame goes stale, and a ready call reopens it.
            logger.error(
                'Camera %s sent %d bytes for a %dx%d frame; dropping it',
                self.label,
                data.size,
                frame.width,
                frame.height,
            )
            return []
        image = data.reshape((frame.height, frame.width, bytes_per_pixel))
        return [self._rgb_image(image, frame.pixel_format)]

    def _frame_number(self, stream: _Stream, frame: Frame) -> int:
        return stream.first_frame_number + frame.buff.sequence

    def _frame_time(self, frame: Frame) -> pimm.Time:
        """The number of ``frame``, its capture time as the kernel gives it, and the hand-off now.

        Both times are on the host's monotonic clock. The V4L2 driver sets which instant of the frame the kernel marks.

        A frame that the kernel stamps on no known clock has its number only.
        """
        assert self._stream is not None, 'a frame comes from an open camera'
        number = self._frame_number(self._stream, frame)
        if frame.flags & BufferFlag.TIMESTAMP_MASK != BufferFlag.TIMESTAMP_MONOTONIC:
            return pimm.Time(**{FRAME_NUMBER: number})
        stamp = frame.buff.timestamp
        capture_ns = stamp.secs * 1_000_000_000 + stamp.usecs * 1_000
        return pimm.Time(**{FRAME_NUMBER: number, CAPTURE_TIME: capture_ns, HANDOFF_TIME: time.monotonic_ns()})

    def _rgb_image(self, image: np.ndarray, pixel_format: PixelFormat) -> np.ndarray:
        """The RGB image of the raw ``image``, which holds 2 bytes a pixel for packed YUV and 3 bytes else."""
        if pixel_format is PixelFormat.YUYV:
            return cv2.cvtColor(image, cv2.COLOR_YUV2RGB_YUYV)
        if pixel_format is PixelFormat.UYVY:
            return cv2.cvtColor(image, cv2.COLOR_YUV2RGB_UYVY)
        return image

    def _send(self, image: np.ndarray, frame: Frame) -> None:
        """Send ``image``, an RGB image of the raw ``frame``, on ``frame``."""
        self._frame_adapter = NumpySMAdapter.lazy_init(image, self._frame_adapter)
        self.frame.emit(self._frame_adapter, time=self._frame_time(frame))

    def _read(self, clock: pimm.Clock) -> None:
        """Send each image of the frame that the device holds, if any.

        Hold a camera fault when the read fails, when the open sends no image by its deadline, or when the stream sends
        no image for ``SILENT_STREAM_SEC``.
        """
        stream = self._stream
        assert stream is not None, 'a camera that holds no error is open'
        try:
            frame = stream.capture.buffer.frame_reader.read(timeout=0)
        except OSError as e:
            self._hold(device_fault(e, FaultKind.CAMERA, f'Camera {self.label} is lost: {e}'))
            return
        if frame is not None:
            self._next_frame_number = self._frame_number(stream, frame) + 1
        for image in [] if frame is None else self._images(stream, frame):
            if self._frame_adapter is not None and image.shape != self._frame_adapter.array.shape:
                # The transport takes one size, and the device can set another one at a reopen, as on a slower USB port.
                height, width, _ = image.shape
                sent_height, sent_width, _ = self._frame_adapter.array.shape
                logger.error(
                    'Camera %s sent a %dx%d image after %dx%d images; dropping it',
                    self.label,
                    width,
                    height,
                    sent_width,
                    sent_height,
                )
                continue
            self._send(image, frame)
            stream.image_at = clock.now()
            self.fps_counter.tick()
        if stream.image_at is None and clock.now() >= stream.first_image_by:
            message = f'Camera {self.label} opened and sent no frame in {self.FIRST_FRAME_SEC:g} s'
            self._hold(DeviceFault(message, FaultKind.CAMERA))
        elif stream.image_at is not None and clock.now() - stream.image_at >= self.SILENT_STREAM_SEC:
            message = f'Camera {self.label} sent no frame for {self.SILENT_STREAM_SEC:g} s'
            self._hold(DeviceFault(message, FaultKind.CAMERA))

    def _sends_recent_frames(self, clock: pimm.Clock) -> bool:
        stream = self._stream
        return (
            self._error is None
            and stream is not None
            and stream.image_at is not None
            and clock.now() - stream.image_at <= self.STALE_FRAME_SEC
        )

    def _first_frame(
        self, clock: pimm.Clock, should_stop: pimm.SignalReceiver
    ) -> Generator[pimm.Sleep, None, DeviceFault | None]:
        """Wait for the first image of the open camera. None once it arrives, else the error that the camera holds.

        A camera fault when the run stops first.
        """
        while self._error is None and not should_stop.value:
            assert self._stream is not None, 'a camera that holds no error is open'
            if self._stream.image_at is not None:
                return None
            self._read(clock)
            yield pimm.Sleep(self.POLL_SEC)
        if self._error is None:
            return DeviceFault(f'Camera {self.label} stopped before its first frame', FaultKind.CAMERA)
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
        if self._error is not None or (self._stream is not None and self._stream.image_at is not None):
            logger.info('Reopening camera %s to make it ready', self.label)
            self._open(clock)
        error = yield from self._first_frame(clock, should_stop)
        if error is None:
            call.set_result(None)
        else:
            call.set_exception(error)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> pimm.Run[None]:
        # 0 runs each OpenCV call on the calling thread, on every OpenCV build. One thread takes less CPU time than a
        # pool for the colour and the remap of a frame.
        cv2.setNumThreads(0)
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


@dataclass(frozen=True)
class LinuxVideoMeta:
    """What shapes each image of a `LinuxVideo`: its device node, the model of the camera, its stream and the V4L2
    controls that each open sets. The model is None where the config does not name it."""

    device: Path
    model: str | None
    width: int
    height: int
    fps: int
    pixel_format: str
    controls: tuple[tuple[str | int, int], ...]


class LinuxVideo(V4l2Camera):
    """The V4L2 camera at ``device_path``. ``model`` is the model of the camera, and None names no model."""

    def __init__(
        self, device_path: str, width: int, height: int, fps: int, pixel_format: str, model: str | None = None
    ):
        super().__init__(device_path, width, height, fps, pixel_format)
        self.device_path = device_path
        self.model = model

    @property
    def meta(self) -> dict[str, Any]:
        """The `LinuxVideoMeta` of this camera, as JSON values."""
        meta = LinuxVideoMeta(
            self._device_node(), self.model, self.width, self.height, self.fps, self.pixel_format, self.controls
        )
        return TypeAdapter(LinuxVideoMeta).dump_python(meta, mode='json')

    def _device_node(self) -> Path:
        return Path(self.device_path)
