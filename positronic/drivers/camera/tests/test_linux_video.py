"""The V4L2 driver with a fake device: the frames it sends, the fault it keeps for a lost camera, its ready call."""

import enum
import errno
import inspect
import types
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pytest

import pimm
from pimm.shared_memory import NumpySMAdapter
from pimm.tests.testing import MockClock, wire_call
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.dataset.serializers import Serializers
from positronic.drivers.camera import CAPTURE_TIME, FRAME_NUMBER, HANDOFF_TIME, linux_video
from positronic.drivers.faults import DeviceFault, FaultKind
from positronic.drivers.roboarm.tests.fakes import StopFlag
from positronic.tests.testing_coutils import RecordingEmitter

PATH = '/dev/v4l/by-id/usb-camera-video-index0'
WIDTH, HEIGHT, FPS = 8, 6, 30
PACKET_SIZE = (16, 16)
LOST_AT = 1.0
BACK_AT = 3.0
# A silence that a stream can end on its own. It is longer than the age at which a ready call reopens a camera.
SHORT_SILENCE_SEC = 3.0
NEVER = float('inf')
GREY = 128


class PixelFormat(enum.Enum):
    YUYV = 'YUYV'
    UYVY = 'UYVY'
    RGB24 = 'RGB3'
    H264 = 'H264'
    HEVC = 'HEVC'
    VP8 = 'VP80'
    VP9 = 'VP90'
    MPEG4 = 'MPG4'
    MJPEG = 'MJPG'


class BufferFlag(enum.IntFlag):
    TIMESTAMP_UNKNOWN = 0x0
    TIMESTAMP_MONOTONIC = 0x2000
    TIMESTAMP_COPY = 0x4000
    TIMESTAMP_MASK = 0xE000


class V4L2Error(Exception):
    """The error ``linuxpy`` raises for a request that the device does not support."""


class FakeCamera:
    """A camera on ``clock``: off the bus from ``lost_at`` until ``back_at``.

    An open takes ``open_sec``. A device opened before the camera left stays dead. A device opened by
    ``frames_stop_at`` sends no frame from then on. A device sends a frame each ``frame_interval`` seconds from its
    open: the next packet of its own entry in ``streams``, or else ``frame_bytes`` grey bytes in ``pixel_format``.
    The device gives each frame the width and height that ``size`` holds at its open.
    The device counts the frames in ``dropped``, by their number since its open, and does not send them. Each frame
    has ``flags``, and the time of ``clock`` as its time.
    A camera with ``can_capture`` false is a node with no capture capability, whose capture refuses to open.
    """

    def __init__(
        self,
        clock: MockClock,
        lost_at: float = NEVER,
        back_at: float = NEVER,
        frames_stop_at: float = NEVER,
        frame_bytes: int = WIDTH * HEIGHT * 2,
        pixel_format: PixelFormat = PixelFormat.YUYV,
        frame_interval: float = 1 / FPS,
        open_sec: float = 0.0,
        streams: tuple[list[bytes], ...] = (),
        can_capture: bool = True,
        dropped: frozenset[int] = frozenset(),
        flags: BufferFlag = BufferFlag.TIMESTAMP_MONOTONIC,
    ):
        self.clock = clock
        self.lost_at, self.back_at, self.frames_stop_at = lost_at, back_at, frames_stop_at
        self.frame_bytes, self.pixel_format, self.frame_interval = frame_bytes, pixel_format, frame_interval
        self.open_sec, self.streams, self.can_capture = open_sec, streams, can_capture
        self.dropped, self.flags = dropped, flags
        self.size: tuple[int, int] = PACKET_SIZE if streams else (WIDTH, HEIGHT)
        self.devices: list[FakeDevice] = []

    def is_away(self) -> bool:
        return self.lost_at <= self.clock.now() < self.back_at

    def device(self, path: Path) -> 'FakeDevice':
        stream = self.streams[len(self.devices)] if self.streams else None
        device = FakeDevice(self, path, stream)
        self.devices.append(device)
        return device


class FakeDevice:
    def __init__(self, camera: FakeCamera, path: Path, stream: list[bytes] | None):
        self.camera, self.path = camera, path
        self.width, self.height = camera.size
        self.packets = None if stream is None else iter(stream)
        self.info = types.SimpleNamespace(buffers=['capture'])
        self.opened_at: float | None = None
        self.closed_at: float | None = None
        self.format: tuple | None = None
        self.fps: int | None = None
        self._last_frame_at = -NEVER
        self._frames = 0

    def open(self) -> None:
        if self.camera.is_away():
            raise OSError(errno.ENOENT, 'No such file or directory', self.path)
        self.opened_at = self.camera.clock.advance(self.camera.open_sec)
        self._last_frame_at = self.opened_at

    def close(self) -> None:
        self.closed_at = self.camera.clock.now()

    def set_format(self, buffer_type, width: int, height: int, pixel_format: str) -> None:
        self.format = (buffer_type, width, height, pixel_format)

    def set_fps(self, buffer_type, fps: int) -> None:
        self.fps = fps

    def read(self, timeout: float | None) -> types.SimpleNamespace | None:
        assert timeout == 0, 'the driver never waits in a read'
        assert self.opened_at is not None, 'the driver reads an open device only'
        now = self.camera.clock.now()
        if now >= self.camera.lost_at and self.opened_at < self.camera.lost_at:
            raise OSError(errno.ENODEV, 'No such device')
        stopped = now >= self.camera.frames_stop_at and self.opened_at <= self.camera.frames_stop_at
        if stopped or now - self._last_frame_at < self.camera.frame_interval:
            return None
        self._last_frame_at = now
        sequence = self._frames
        self._frames += 1
        if sequence in self.camera.dropped:
            return None
        if self.packets is not None:
            data = next(self.packets, None)
            if data is None:
                return None
        else:
            data = np.full(self.camera.frame_bytes, GREY, dtype=np.uint8).tobytes()
        time_us = round(now * 1_000_000)
        return types.SimpleNamespace(
            data=data,
            width=self.width,
            height=self.height,
            pixel_format=self.camera.pixel_format,
            flags=self.camera.flags,
            buff=types.SimpleNamespace(
                sequence=sequence, timestamp=types.SimpleNamespace(secs=time_us // 1_000_000, usecs=time_us % 1_000_000)
            ),
        )


class FakeCapture:
    def __init__(self, device: FakeDevice, size: int = 2):
        self.device = device
        self.buffer = types.SimpleNamespace(frame_reader=types.SimpleNamespace(read=device.read))

    def open(self) -> None:
        if not self.device.camera.can_capture:
            raise V4L2Error("Device doesn't have VIDEO_CAPTURE capability")

    def close(self) -> None:
        pass


@pytest.fixture
def world():
    with pimm.World() as w:
        yield w


def _camera(monkeypatch, fake: FakeCamera, frames: RecordingEmitter) -> linux_video.LinuxVideo:
    monkeypatch.setattr(linux_video, 'Device', fake.device)
    monkeypatch.setattr(linux_video, 'VideoCapture', FakeCapture)
    monkeypatch.setattr(linux_video, 'PixelFormat', PixelFormat)
    monkeypatch.setattr(linux_video, 'V4L2Error', V4L2Error)
    monkeypatch.setattr(linux_video, 'BufferFlag', BufferFlag)
    camera = linux_video.LinuxVideo(PATH, WIDTH, HEIGHT, FPS, 'YUYV')
    assert isinstance(camera.frame, pimm.ControlSystemEmitter)
    camera.frame._bind(frames, clock=fake.clock)
    return camera


def _readier(world: pimm.World, camera: linux_video.LinuxVideo) -> pimm.calls.Caller[None, None]:
    caller = pimm.calls.ControlSystemCaller[None, None](camera)
    wire_call(world, caller, camera.ready)
    return caller


def _drive(loop: pimm.Run[None], clock: MockClock, until: float) -> None:
    """Drive ``loop`` on ``clock`` until the clock reaches ``until`` or the loop returns."""
    for command in loop:
        assert isinstance(command, pimm.Sleep)
        clock.advance(command.seconds)
        if clock.now() >= until:
            return


def _drive_to_next_image(loop: pimm.Run[None], clock: MockClock, frames: RecordingEmitter) -> NumpySMAdapter:
    """Drive ``loop`` until it sends an image, and return that image while it is the last one sent."""
    sent = len(_images(frames))
    for command in loop:
        if len(_images(frames)) > sent:
            return _images(frames)[-1]
        assert isinstance(command, pimm.Sleep)
        clock.advance(command.seconds)
    raise AssertionError('the loop ended before it sent an image')


def _packets(encoder_name: str, levels: list[int], size: tuple[int, int] = PACKET_SIZE) -> list[bytes]:
    """The packet of a uniform image of each of ``levels``. In H.264, a key frame and then predicted frames."""
    encoder = av.CodecContext.create(encoder_name, 'w')
    pixel_format = 'yuvj420p' if encoder_name == 'mjpeg' else 'yuv420p'
    width, height = size
    encoder.width, encoder.height, encoder.pix_fmt = width, height, pixel_format  # pyright: ignore[reportAttributeAccessIssue]
    encoder.time_base = Fraction(1, FPS)
    encoder.options = {'tune': 'zerolatency'} if encoder_name == 'libx264' else {}
    packets = []
    for index, level in enumerate(levels):
        image = av.VideoFrame.from_ndarray(np.full((height, width, 3), level, np.uint8), format='rgb24')
        image.pts = index
        packets.append(b''.join(bytes(p) for p in encoder.encode(image)))  # pyright: ignore[reportAttributeAccessIssue]
    return packets


def _images(frames: RecordingEmitter) -> list[NumpySMAdapter]:
    return [data for _, data in frames.emitted if not isinstance(data, pimm.SignalError)]


def _errors(frames: RecordingEmitter) -> list[pimm.SignalError]:
    return [data for _, data in frames.emitted if isinstance(data, pimm.SignalError)]


def test_each_yuyv_frame_is_sent_as_an_rgb_image_that_the_recorder_reads(monkeypatch):
    clock, frames = MockClock(), RecordingEmitter()
    fake = FakeCamera(clock)
    loop = _camera(monkeypatch, fake, frames).run(StopFlag(), clock)
    _drive(loop, clock, until=1.0)

    images = _images(frames)
    assert 25 <= len(images) <= FPS + 1
    stored = Serializers.camera_images(images[-1])
    assert isinstance(stored, np.ndarray) and stored.shape == (HEIGHT, WIDTH, 3) and stored.dtype == np.uint8
    # Y = U = V = 128 is a neutral grey; the limited-range conversion takes its level from 128 to 130.
    assert np.ptp(stored) == 0 and abs(int(stored[0, 0, 0]) - GREY) <= 2
    (device,) = fake.devices
    assert device.format == ('capture', WIDTH, HEIGHT, 'YUYV') and device.fps == FPS


def _image_times(frames: RecordingEmitter) -> list[pimm.Time]:
    return [stamp for stamp, data in frames.emitted if not isinstance(data, pimm.SignalError)]


def test_a_frame_number_that_the_device_skips_is_a_gap_in_the_frame_index_of_the_saved_episode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    clock, frames = MockClock(), RecordingEmitter()
    loop = _camera(monkeypatch, FakeCamera(clock, dropped=frozenset({3})), frames).run(StopFlag(), clock)
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as episode:
        for _ in range(5):
            image = Serializers.camera_images(_drive_to_next_image(loop, clock, frames))
            episode.append('image.d405', image, _image_times(frames)[-1])

    [saved] = LocalDataset(tmp_path)
    signal = saved.signals['image.d405']
    assert list(signal.timestamps(FRAME_NUMBER)) == [0, 1, 2, 4, 5]
    captures = np.array(signal.timestamps(CAPTURE_TIME))
    # The driver polls, so each fake frame is up to one poll late.
    np.testing.assert_allclose(np.diff(captures) * FPS / 1e9, [1, 1, 2, 1], atol=0.15)


def test_the_frame_numbers_go_on_after_a_reopen(monkeypatch: pytest.MonkeyPatch, world: pimm.World):
    clock, frames = MockClock(), RecordingEmitter()
    camera = _camera(monkeypatch, FakeCamera(clock, lost_at=LOST_AT, back_at=BACK_AT), frames)
    loop = camera.run(StopFlag(), clock)
    _drive(loop, clock, until=5.0)
    sent = len(_images(frames))
    _readier(world, camera)(None)
    _drive(loop, clock, until=clock.now() + 0.5)

    times = _image_times(frames)
    assert 0 < sent < len(times)
    assert [stamp[FRAME_NUMBER] for stamp in times] == list(range(len(times)))
    assert times[sent][CAPTURE_TIME] - times[sent - 1][CAPTURE_TIME] > (BACK_AT - LOST_AT) * 1e9


@pytest.mark.parametrize(
    'encoder_name,pixel_format', [('mjpeg', PixelFormat.MJPEG), ('libx264', PixelFormat.H264)], ids=['mjpeg', 'h264']
)
def test_each_image_of_a_compressed_camera_carries_the_number_of_its_own_frame(
    monkeypatch: pytest.MonkeyPatch, encoder_name: str, pixel_format: PixelFormat
):
    clock, frames = MockClock(), RecordingEmitter()
    levels = [40, 80, 120, 160, 200]
    fake = FakeCamera(clock, pixel_format=pixel_format, streams=(_packets(encoder_name, [*levels, 240]),))
    loop = _camera(monkeypatch, fake, frames).run(StopFlag(), clock)

    sent = [int(_drive_to_next_image(loop, clock, frames).array[0, 0, 0]) for _ in levels]

    np.testing.assert_allclose(sent, levels, atol=8)
    assert [stamp[FRAME_NUMBER] for stamp in _image_times(frames)] == [0, 1, 2, 3, 4]


def _with_a_corrupt_header(jpeg: bytes) -> bytes:
    """``jpeg`` with a component count in its start-of-frame segment that no decoder takes."""
    count = jpeg.index(b'\xff\xc0') + 9
    return jpeg[:count] + b'\xff' + jpeg[count + 1 :]


@pytest.mark.parametrize(
    'break_packet',
    [lambda packet: b'', _with_a_corrupt_header, lambda packet: b'no image'],
    ids=['empty', 'header', 'junk'],
)
def test_a_compressed_frame_that_does_not_decode_is_a_gap_and_the_next_images_go_on(
    monkeypatch: pytest.MonkeyPatch, break_packet: Callable[[bytes], bytes]
):
    clock, frames = MockClock(), RecordingEmitter()
    packets = _packets('mjpeg', [40, 80, 120, 160, 200])
    packets[2] = break_packet(packets[2])
    fake = FakeCamera(clock, pixel_format=PixelFormat.MJPEG, streams=(packets,))
    loop = _camera(monkeypatch, fake, frames).run(StopFlag(), clock)

    sent = [int(_drive_to_next_image(loop, clock, frames).array[0, 0, 0]) for _ in range(4)]

    np.testing.assert_allclose(sent, [40, 80, 160, 200], atol=8)
    assert [stamp[FRAME_NUMBER] for stamp in _image_times(frames)] == [0, 1, 3, 4]


@pytest.mark.parametrize('odd_at', [0, 2], ids=['first', 'later'])
@pytest.mark.parametrize('size', [(8, 8), (1, 16)], ids=['smaller', 'one_column'])
def test_an_image_of_another_size_is_a_gap_and_the_next_images_go_on(
    monkeypatch: pytest.MonkeyPatch, size: tuple[int, int], odd_at: int
):
    clock, frames = MockClock(), RecordingEmitter()
    packets = _packets('mjpeg', [40, 80, 160, 200])
    packets[odd_at:odd_at] = _packets('mjpeg', [120], size)
    fake = FakeCamera(clock, pixel_format=PixelFormat.MJPEG, streams=(packets,))
    loop = _camera(monkeypatch, fake, frames).run(StopFlag(), clock)

    sent = [_drive_to_next_image(loop, clock, frames).array.copy() for _ in range(4)]

    for image, level in zip(sent, [40, 80, 160, 200], strict=True):
        np.testing.assert_allclose(image, np.full((16, 16, 3), level), atol=8)
    assert [stamp[FRAME_NUMBER] for stamp in _image_times(frames)] == [n for n in range(5) if n != odd_at]


def test_a_camera_that_reopens_with_another_size_holds_a_fault_until_a_reopen_gives_the_first_size(
    monkeypatch: pytest.MonkeyPatch, world: pimm.World
):
    clock, frames = MockClock(), RecordingEmitter()
    fake = FakeCamera(clock, lost_at=LOST_AT, back_at=LOST_AT)
    camera = _camera(monkeypatch, fake, frames)
    ready = _readier(world, camera)
    loop = camera.run(StopFlag(), clock)
    _drive(loop, clock, until=BACK_AT)
    sent = len(_images(frames))

    fake.size, fake.frame_bytes = (WIDTH // 2, HEIGHT), WIDTH // 2 * HEIGHT * 2
    answer = ready(None)
    _drive(loop, clock, until=clock.now() + camera.FIRST_FRAME_SEC + 1)
    with pytest.raises(DeviceFault):
        answer.result()
    assert len(_images(frames)) == sent

    fake.size, fake.frame_bytes = (WIDTH, HEIGHT), WIDTH * HEIGHT * 2
    answer = ready(None)
    image = _drive_to_next_image(loop, clock, frames)
    next(loop)

    assert answer.result() is None and image.array.shape == (HEIGHT, WIDTH, 3)


def test_a_camera_whose_images_all_change_size_is_reopened_by_a_ready_call(
    monkeypatch: pytest.MonkeyPatch, world: pimm.World
):
    clock, frames = MockClock(), RecordingEmitter()
    first = _packets('mjpeg', [40]) + _packets('mjpeg', [120], (8, 8)) * 60
    fake = FakeCamera(clock, pixel_format=PixelFormat.MJPEG, streams=(first, _packets('mjpeg', [200] * 5)))
    camera = _camera(monkeypatch, fake, frames)
    ready = _readier(world, camera)
    loop = camera.run(StopFlag(), clock)
    _drive(loop, clock, until=1.5)
    assert len(_images(frames)) == 1

    answer = ready(None)
    image = _drive_to_next_image(loop, clock, frames)

    assert len(fake.devices) == 2
    np.testing.assert_allclose(image.array, np.full((16, 16, 3), 200), atol=8)
    next(loop)
    assert answer.result() is None


@pytest.mark.parametrize('flags', [BufferFlag.TIMESTAMP_UNKNOWN, BufferFlag.TIMESTAMP_COPY])
def test_a_frame_whose_time_is_not_on_the_monotonic_clock_carries_its_number_and_no_capture_time(
    monkeypatch: pytest.MonkeyPatch, flags: BufferFlag
):
    clock, frames = MockClock(), RecordingEmitter()
    loop = _camera(monkeypatch, FakeCamera(clock, flags=flags), frames).run(StopFlag(), clock)
    _drive_to_next_image(loop, clock, frames)

    [stamp] = _image_times(frames)
    assert stamp[FRAME_NUMBER] == 0
    assert CAPTURE_TIME not in stamp and HANDOFF_TIME not in stamp


def test_the_camera_runs_opencv_on_one_thread(monkeypatch: pytest.MonkeyPatch):
    clock, frames = MockClock(), RecordingEmitter()
    loop = _camera(monkeypatch, FakeCamera(clock), frames).run(StopFlag(), clock)
    cv2.setNumThreads(4)

    _drive_to_next_image(loop, clock, frames)

    assert cv2.getNumThreads() == 1


def test_a_frame_whose_size_is_not_one_image_is_dropped(monkeypatch):
    clock, frames = MockClock(), RecordingEmitter()
    loop = _camera(monkeypatch, FakeCamera(clock, frame_bytes=WIDTH * HEIGHT), frames).run(StopFlag(), clock)
    _drive(loop, clock, until=1.0)
    assert frames.emitted == []


def test_a_lost_camera_sends_a_camera_fault_and_keeps_it_until_it_is_asked_to_be_ready(monkeypatch):
    clock, frames = MockClock(), RecordingEmitter()
    fake = FakeCamera(clock, lost_at=LOST_AT, back_at=BACK_AT)
    loop = _camera(monkeypatch, fake, frames).run(StopFlag(), clock)
    _drive(loop, clock, until=10.0)

    (error,) = _errors(frames)
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.CAMERA
    assert 'is lost' in str(error)
    assert isinstance(frames.emitted[-1][1], pimm.SignalError)
    assert len(fake.devices) == 1


def test_a_ready_call_on_a_camera_with_a_recent_frame_is_answered_at_once(monkeypatch, world):
    clock, frames = MockClock(), RecordingEmitter()
    fake = FakeCamera(clock)
    camera = _camera(monkeypatch, fake, frames)
    loop = camera.run(StopFlag(), clock)
    _drive(loop, clock, until=2.0)
    answer = _readier(world, camera)(None)
    _drive(loop, clock, until=clock.now() + 0.1)
    assert answer.result() is None
    assert len(fake.devices) == 1


def test_a_ready_call_asked_while_the_camera_opens_is_answered_by_its_first_frame(monkeypatch, world):
    clock, frames = MockClock(), RecordingEmitter()
    fake = FakeCamera(clock)
    camera = _camera(monkeypatch, fake, frames)
    answer = _readier(world, camera)(None)
    loop = camera.run(StopFlag(), clock)
    _drive(loop, clock, until=0.05)
    assert answer.result() is None
    assert len(fake.devices) == 1


def test_a_ready_call_reopens_a_lost_camera_and_answers_once_a_frame_arrives(monkeypatch, world):
    clock, frames = MockClock(), RecordingEmitter()
    fake = FakeCamera(clock, lost_at=LOST_AT, back_at=BACK_AT)
    camera = _camera(monkeypatch, fake, frames)
    loop = camera.run(StopFlag(), clock)
    _drive(loop, clock, until=10.0)
    sent = len(_images(frames))
    answer = _readier(world, camera)(None)
    _drive(loop, clock, until=clock.now() + 0.1)

    assert answer.result() is None
    lost, reopened = fake.devices
    assert lost.closed_at is not None and reopened.opened_at is not None and reopened.opened_at >= 10.0
    assert len(_images(frames)) > sent
    assert not isinstance(frames.emitted[-1][1], pimm.SignalError)


@pytest.mark.parametrize(
    'asked_at,faults', [(LOST_AT + SHORT_SILENCE_SEC, 0), (LOST_AT + 10.0, 1)], ids=['before-the-fault', 'in-fault']
)
def test_a_ready_call_reopens_a_camera_whose_frames_stopped_with_no_error(
    monkeypatch: pytest.MonkeyPatch, world: pimm.World, asked_at: float, faults: int
):
    clock, frames = MockClock(), RecordingEmitter()
    fake = FakeCamera(clock, frames_stop_at=LOST_AT)
    camera = _camera(monkeypatch, fake, frames)
    loop = camera.run(StopFlag(), clock)
    _drive(loop, clock, until=asked_at)
    assert len(_errors(frames)) == faults
    sent = len(_images(frames))

    answer = _readier(world, camera)(None)
    _drive(loop, clock, until=clock.now() + 0.1)

    assert answer.result() is None
    stale, _ = fake.devices
    assert stale.closed_at is not None and len(_images(frames)) > sent
    assert not isinstance(frames.emitted[-1][1], pimm.SignalError)


@pytest.mark.parametrize(
    'camera_kwargs',
    [
        pytest.param({'frames_stop_at': LOST_AT}, id='no-frame'),
        pytest.param(
            {'pixel_format': PixelFormat.MJPEG, 'streams': (_packets('mjpeg', [GREY]) + [b'no image'] * 20 * FPS,)},
            id='only-dropped-frames',
        ),
    ],
)
def test_a_camera_that_goes_silent_after_its_first_image_sends_one_camera_fault_and_does_not_reopen(
    monkeypatch: pytest.MonkeyPatch, camera_kwargs: dict[str, Any]
):
    clock, frames = MockClock(), RecordingEmitter()
    fake = FakeCamera(clock, **camera_kwargs)
    loop = _camera(monkeypatch, fake, frames).run(StopFlag(), clock)
    _drive(loop, clock, until=LOST_AT + 10.0)

    assert _images(frames)
    (error,) = _errors(frames)
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.CAMERA
    assert 'sent no frame for' in str(error)
    assert frames.emitted[-1][1] is error
    assert len(fake.devices) == 1


def test_a_camera_that_goes_silent_for_a_short_time_and_sends_again_holds_no_fault(monkeypatch: pytest.MonkeyPatch):
    clock, frames = MockClock(), RecordingEmitter()
    silent = frozenset(range(FPS, FPS + round(SHORT_SILENCE_SEC * FPS)))
    fake = FakeCamera(clock, dropped=silent)
    loop = _camera(monkeypatch, fake, frames).run(StopFlag(), clock)
    _drive(loop, clock, until=10.0)

    numbers = [stamp[FRAME_NUMBER] for stamp in _image_times(frames)]
    assert not _errors(frames) and len(fake.devices) == 1
    assert min(numbers) < min(silent) and max(numbers) > max(silent)


# Each way that an open camera can give no image. A frame on every read leaves no empty read between frames.
SENDS_NO_IMAGE = pytest.mark.parametrize(
    'camera_kwargs',
    [
        pytest.param({'frames_stop_at': 0.0}, id='no-frame'),
        pytest.param({'frame_bytes': WIDTH * HEIGHT, 'frame_interval': 0.0}, id='torn-raw-frames'),
        pytest.param({'pixel_format': PixelFormat.H264, 'frame_interval': 0.0}, id='packets-that-decode-to-no-image'),
    ],
)


@SENDS_NO_IMAGE
def test_a_camera_that_opens_and_sends_no_image_sends_a_camera_fault(monkeypatch, camera_kwargs):
    clock, frames = MockClock(), RecordingEmitter()
    loop = _camera(monkeypatch, FakeCamera(clock, **camera_kwargs), frames).run(StopFlag(), clock)
    _drive(loop, clock, until=2 * linux_video.LinuxVideo.FIRST_FRAME_SEC)

    (error,) = _errors(frames)
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.CAMERA
    assert 'opened and sent no frame' in str(error)


@SENDS_NO_IMAGE
def test_a_camera_that_opens_and_sends_no_image_answers_ready_with_a_camera_fault(monkeypatch, world, camera_kwargs):
    clock, frames = MockClock(), RecordingEmitter()
    camera = _camera(monkeypatch, FakeCamera(clock, **camera_kwargs), frames)
    answer = _readier(world, camera)(None)
    loop = camera.run(StopFlag(), clock)
    _drive(loop, clock, until=2 * linux_video.LinuxVideo.FIRST_FRAME_SEC)

    with pytest.raises(DeviceFault, match='opened and sent no frame') as raised:
        answer.result()
    assert raised.value.kind is FaultKind.CAMERA
    assert _errors(frames) == [raised.value]


def test_a_ready_call_that_waits_for_a_first_frame_is_answered_with_a_camera_fault_when_the_world_stops(
    monkeypatch, world
):
    clock, frames, stop = MockClock(), RecordingEmitter(), StopFlag()
    camera = _camera(monkeypatch, FakeCamera(clock, frames_stop_at=0.0), frames)
    answer = _readier(world, camera)(None)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=1.0)
    stop.stopped = True
    _drive(loop, clock, until=NEVER)

    with pytest.raises(DeviceFault, match='stopped before its first frame') as raised:
        answer.result()
    assert raised.value.kind is FaultKind.CAMERA


def test_a_slow_open_leaves_the_whole_first_frame_time_after_the_open(monkeypatch):
    clock, frames = MockClock(), RecordingEmitter()
    open_sec = 2 * linux_video.LinuxVideo.FIRST_FRAME_SEC
    loop = _camera(monkeypatch, FakeCamera(clock, open_sec=open_sec), frames).run(StopFlag(), clock)
    _drive(loop, clock, until=open_sec + 1.0)
    assert not _errors(frames) and _images(frames)


def test_a_reopened_compressed_camera_sends_the_images_of_its_new_stream_only(monkeypatch, world):
    clock, frames = MockClock(), RecordingEmitter()
    old, new = 40, 200
    streams = (_packets('libx264', [old] * 3 * FPS), _packets('libx264', [new] * 3 * FPS))
    fake = FakeCamera(clock, lost_at=LOST_AT, back_at=BACK_AT, pixel_format=PixelFormat.H264, streams=streams)
    camera = _camera(monkeypatch, fake, frames)
    loop = camera.run(StopFlag(), clock)
    _drive(loop, clock, until=5.0)
    assert abs(int(_images(frames)[-1].array[0, 0, 0]) - old) <= 8

    answer = _readier(world, camera)(None)
    first = _drive_to_next_image(loop, clock, frames).array
    assert abs(int(first[0, 0, 0]) - new) <= 8
    _drive(loop, clock, until=clock.now() + 0.1)
    assert answer.result() is None


def test_a_camera_that_does_not_open_answers_ready_with_its_error_and_the_next_call_opens_it(monkeypatch, world):
    clock, frames = MockClock(), RecordingEmitter()
    fake = FakeCamera(clock, lost_at=0.0, back_at=NEVER)
    camera = _camera(monkeypatch, fake, frames)
    ready = _readier(world, camera)
    loop = camera.run(StopFlag(), clock)
    _drive(loop, clock, until=1.0)
    refused = ready(None)
    _drive(loop, clock, until=clock.now() + 0.1)
    with pytest.raises(DeviceFault, match='did not open') as raised:
        refused.result()
    assert raised.value.kind is FaultKind.CAMERA
    assert _images(frames) == []

    fake.back_at = clock.now()
    answer = ready(None)
    _drive(loop, clock, until=clock.now() + 0.1)
    assert answer.result() is None
    assert _images(frames)


def test_a_device_with_no_capture_capability_answers_ready_with_a_camera_fault_and_closes(monkeypatch, world):
    clock, frames = MockClock(), RecordingEmitter()
    fake = FakeCamera(clock, can_capture=False)
    camera = _camera(monkeypatch, fake, frames)
    ready = _readier(world, camera)
    loop = camera.run(StopFlag(), clock)
    _drive(loop, clock, until=1.0)
    refused = ready(None)
    _drive(loop, clock, until=clock.now() + 0.1)
    with pytest.raises(DeviceFault, match='did not open') as raised:
        refused.result()
    assert raised.value.kind is FaultKind.CAMERA
    assert fake.devices and all(device.closed_at is not None for device in fake.devices)
    assert _images(frames) == []


def test_the_device_closes_when_the_world_stops(monkeypatch):
    clock, frames, stop = MockClock(), RecordingEmitter(), StopFlag()
    fake = FakeCamera(clock)
    loop = _camera(monkeypatch, fake, frames).run(stop, clock)
    _drive(loop, clock, until=0.5)
    stop.stopped = True
    _drive(loop, clock, until=NEVER)

    assert inspect.getgeneratorstate(loop) == inspect.GEN_CLOSED
    (device,) = fake.devices
    assert device.closed_at is not None


def test_the_meta_of_a_camera_holds_its_device_its_model_its_stream_and_the_controls_that_each_open_sets():
    camera = linux_video.LinuxVideo(PATH, WIDTH, HEIGHT, FPS, 'MJPG', model='realsense_d405')

    assert camera.meta == {
        'device': PATH,
        'model': 'realsense_d405',
        'width': WIDTH,
        'height': HEIGHT,
        'fps': FPS,
        'pixel_format': 'MJPG',
        'controls': [],
    }


def test_the_meta_of_a_camera_with_no_model_names_none():
    assert linux_video.LinuxVideo(PATH, WIDTH, HEIGHT, FPS, 'MJPG').meta['model'] is None
