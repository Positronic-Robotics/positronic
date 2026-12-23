"""The ZED in plain USB video mode: the node it finds by serial in a fake sysfs, and the image it makes of a frame."""

import enum
import errno
import json
import logging
import os
import shutil
import time
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import pimm
from pimm.shared_memory import NumpySMAdapter
from pimm.tests.testing import MockClock, wire_call
from positronic import keys
from positronic.drivers.camera import (
    BASELINE,
    CAMERA_MATRIX,
    CAPTURE_TIME,
    EYE_SIZE,
    FRAME_NUMBER,
    HANDOFF_TIME,
    RIGHT_CAMERA_MATRIX,
    CameraFrame,
    linux_video,
    usb,
    zed_isp,
    zed_uvc,
)
from positronic.drivers.camera.tests.fakes import FakeExtensionUnit, StereoCopies, with_lost_blocks
from positronic.drivers.camera.zed_calibration import (
    BT601_FULL,
    BT601_LIMITED,
    DEFAULT_RECTIFICATION,
    CameraMatrix,
    Eye,
    Rectification,
    Resolution,
    StereoReading,
    YuvToRgb,
    read_calibration,
    rectified,
)
from positronic.drivers.faults import DeviceFault, FaultKind
from positronic.drivers.roboarm.tests.fakes import StopFlag
from positronic.tests.testing_coutils import ManualCommandReceiver, RecordingEmitter

FIXTURES = Path(__file__).parent / 'fixtures'
ZED_2I_SERIAL = 20000001
ZED_MINI_HID, ZED_MINI_VIDEO = 'f681', 'f682'
ZED_2I_HID, ZED_2I_VIDEO = 'f881', 'f880'
WIDTH, HEIGHT = 1280, 720


class FakeSysfs:
    """A sysfs tree of USB devices: each device in its hub's directory, with links between devices and ports."""

    def __init__(self, root: Path):
        self.devices = root / 'devices'
        self.bus = root / 'bus'
        self.devices.mkdir()
        self.bus.mkdir()

    def root_hub(self, bus: int) -> Path:
        hub = self.devices / f'usb{bus}'
        hub.mkdir()
        return hub

    def device(
        self, hub: Path, port: int, vendor: str = '2b03', serial: str | None = None, product: str | None = None
    ) -> Path:
        """A device on port ``port`` of ``hub``, with its port directory and its links."""
        root = hub.name.startswith('usb')
        name = f'{hub.name[3:]}-{port}' if root else f'{hub.name}.{port}'
        interface = f'{hub.name[3:]}-0:1.0' if root else f'{hub.name}:1.0'
        port_dir = hub / interface / f'{hub.name}-port{port}'
        port_dir.mkdir(parents=True)
        device = hub / name
        device.mkdir()
        (device / 'idVendor').write_text(f'{vendor}\n')
        if serial is not None:
            (device / 'serial').write_text(f'{serial}\n')
        if product is not None:
            (device / 'idProduct').write_text(f'{product}\n')
        (device / 'port').symlink_to(port_dir)
        (port_dir / 'device').symlink_to(device)
        (self.bus / name).symlink_to(device)
        return device

    @staticmethod
    def pair(a: Path, b: Path) -> None:
        """Make the ports of devices ``a`` and ``b`` the two halves of one USB 3 port."""
        (a / 'port' / 'peer').symlink_to((b / 'port').resolve())
        (b / 'port' / 'peer').symlink_to((a / 'port').resolve())

    @staticmethod
    def video(device: Path, first_node: int) -> None:
        """The capture node and the metadata node of a UVC device."""
        for index in (0, 1):
            node = device / f'{device.name}:1.0' / 'video4linux' / f'video{first_node + index}'
            node.mkdir(parents=True)
            (node / 'index').write_text(f'{index}\n')


@pytest.fixture
def sysfs(tmp_path, monkeypatch) -> FakeSysfs:
    fake = FakeSysfs(tmp_path)
    monkeypatch.setattr(usb, 'USB_DEVICES_DIR', fake.bus)
    return fake


class FlashSerials:
    """The serial that the ZED at each capture node in ``serials`` stores in its flash memory, and the nodes that the
    reads open. The open of another node fails with EACCES."""

    def __init__(self, monkeypatch, serials: dict[str, int]):
        self.units = {Path(node): FakeExtensionUnit(serial=serial) for node, serial in serials.items()}
        self.opened: list[Path] = []
        self.open_units: dict[int, FakeExtensionUnit] = {}
        node_os = types.SimpleNamespace(
            open=self._open, close=self.open_units.pop, O_RDWR=os.O_RDWR, O_NONBLOCK=os.O_NONBLOCK
        )
        monkeypatch.setattr(zed_uvc, 'os', node_os)
        monkeypatch.setattr(
            zed_isp, 'fcntl', types.SimpleNamespace(ioctl=lambda fd, *args: self.open_units[fd].ioctl(fd, *args))
        )
        monkeypatch.setattr(zed_isp.ZedRegisters, '_FLASH_ANSWER_SEC', 0.0)

    def _open(self, path: Path, flags: int) -> int:
        node = Path(path)
        self.opened.append(node)
        if node not in self.units:
            raise PermissionError(errno.EACCES, 'Permission denied', str(node))
        fd = 100 + len(self.opened)
        self.open_units[fd] = self.units[node]
        return fd


def test_a_zed_2i_behind_a_usb_3_hub_has_the_capture_node_of_the_video_half_beside_its_hid_half(sysfs):
    # A ZED 2i whose HID half is behind a hub inside the camera, on the high-speed half of an outer hub.
    high_speed, super_speed = sysfs.root_hub(3), sysfs.root_hub(4)
    outer_hub_hs, outer_hub_ss = sysfs.device(high_speed, 3, vendor='05e3'), sysfs.device(super_speed, 1, vendor='05e3')
    sysfs.pair(outer_hub_hs, outer_hub_ss)
    camera_hub = sysfs.device(outer_hub_hs, 4, vendor='2b03')
    sysfs.device(camera_hub, 2, serial='20000002')
    video = sysfs.device(outer_hub_ss, 4, serial='OV0001')
    sysfs.pair(camera_hub, video)
    sysfs.video(video, 0)

    assert zed_uvc.video_node(20000002) == Path('/dev/video0')


def _two_zed_2i(sysfs: FakeSysfs, high_speed: Path, super_speed: Path) -> None:
    """Two ZED 2i on the ports of a host, with capture nodes 0 and 2. Each video half carries the serial OV0001."""
    for hs_port, ss_port, serial, first_node in ((2, 3, '20000003', 0), (6, 4, '20000004', 2)):
        camera_hub = sysfs.device(high_speed, hs_port)
        sysfs.device(camera_hub, 2, serial=serial, product=ZED_2I_HID)
        video = sysfs.device(super_speed, ss_port, serial='OV0001', product=ZED_2I_VIDEO)
        sysfs.pair(camera_hub, video)
        sysfs.video(video, first_node)


def _two_zed_2i_and_a_zed_mini(sysfs: FakeSysfs) -> None:
    """Two ZED 2i and a ZED Mini on the ports of a host."""
    high_speed, super_speed = sysfs.root_hub(1), sysfs.root_hub(2)
    _two_zed_2i(sysfs, high_speed, super_speed)
    mini_hid = sysfs.device(high_speed, 5, serial='10000002', product=ZED_MINI_HID)
    mini_video = sysfs.device(super_speed, 2, product=ZED_MINI_VIDEO)
    sysfs.pair(mini_hid, mini_video)
    sysfs.video(mini_video, 4)


def test_each_of_two_zed_2i_and_a_zed_mini_has_its_own_capture_node_and_opens_no_node_to_find_it(sysfs, monkeypatch):
    _two_zed_2i_and_a_zed_mini(sysfs)
    flash = FlashSerials(monkeypatch, {})

    assert zed_uvc.video_node(20000003) == Path('/dev/video0')
    assert zed_uvc.video_node(20000004) == Path('/dev/video2')
    assert zed_uvc.video_node(10000002) == Path('/dev/video4')
    assert flash.opened == []


def test_a_zed_mini_whose_usb_halves_are_on_two_host_controllers_has_the_node_that_stores_its_serial(
    sysfs, monkeypatch, caplog
):
    # A USB-C port whose USB 2 lines go to one host controller and whose SuperSpeed lines go to another: the kernel
    # links no peer ports for it.
    high_speed, super_speed = sysfs.root_hub(1), sysfs.root_hub(2)
    _two_zed_2i(sysfs, high_speed, super_speed)
    sysfs.device(high_speed, 1, serial='10000002', product=ZED_MINI_HID)
    sysfs.video(sysfs.device(sysfs.root_hub(4), 1, product=ZED_MINI_VIDEO), 4)
    flash = FlashSerials(monkeypatch, {'/dev/video4': 10000002})

    with caplog.at_level(logging.INFO, logger=zed_uvc.__name__):
        assert zed_uvc.video_node(20000003) == Path('/dev/video0')
        assert zed_uvc.video_node(20000004) == Path('/dev/video2')
        assert not caplog.records
        assert zed_uvc.video_node(10000002) == Path('/dev/video4')

    assert flash.opened == [Path('/dev/video4')]
    assert not flash.open_units
    (record,) = caplog.records
    assert all(text in record.getMessage() for text in ('10000002', 'no video half on a peer USB port', '/dev/video4'))


def _zed_mini_with_no_peer_port(sysfs: FakeSysfs) -> tuple[Path, Path]:
    """The HID half of ZED Mini 10000002 on a host whose kernel links no peer ports. The USB 2 and the SuperSpeed root
    hub."""
    high_speed, super_speed = sysfs.root_hub(1), sysfs.root_hub(4)
    sysfs.device(high_speed, 1, serial='10000002', product=ZED_MINI_HID)
    return high_speed, super_speed


def test_the_video_half_of_the_camera_model_is_read_first_and_no_other_node_after_it_stores_the_serial(
    sysfs, monkeypatch
):
    _, super_speed = _zed_mini_with_no_peer_port(sysfs)
    # A ZED 2i video half whose HID half is not on the bus, at the lower node
    sysfs.video(sysfs.device(super_speed, 1, product=ZED_2I_VIDEO), 0)
    sysfs.video(sysfs.device(super_speed, 2, product=ZED_MINI_VIDEO), 2)
    flash = FlashSerials(monkeypatch, {'/dev/video0': 20000005, '/dev/video2': 10000002})

    assert zed_uvc.video_node(10000002) == Path('/dev/video2')
    assert flash.opened == [Path('/dev/video2')]


def test_a_zed_whose_video_half_of_its_model_stores_another_serial_has_the_node_of_another_model_that_stores_it(
    sysfs, monkeypatch
):
    _, super_speed = _zed_mini_with_no_peer_port(sysfs)
    sysfs.video(sysfs.device(super_speed, 1, product=ZED_2I_VIDEO), 0)
    sysfs.video(sysfs.device(super_speed, 2, product=ZED_MINI_VIDEO), 2)
    flash = FlashSerials(monkeypatch, {'/dev/video0': 10000002, '/dev/video2': 10000009})

    assert zed_uvc.video_node(10000002) == Path('/dev/video0')
    assert flash.opened == [Path('/dev/video2'), Path('/dev/video0')]


def test_a_node_whose_serial_read_fails_is_logged_at_error_and_a_later_node_that_stores_the_serial_is_found(
    sysfs, monkeypatch, caplog
):
    _, super_speed = _zed_mini_with_no_peer_port(sysfs)
    sysfs.video(sysfs.device(super_speed, 1, product=ZED_MINI_VIDEO), 0)
    sysfs.video(sysfs.device(super_speed, 2, product=ZED_2I_VIDEO), 2)
    FlashSerials(monkeypatch, {'/dev/video2': 10000002})

    with caplog.at_level(logging.ERROR, logger=zed_uvc.__name__):
        assert zed_uvc.video_node(10000002) == Path('/dev/video2')

    (record,) = caplog.records
    assert record.levelno == logging.ERROR
    assert all(text in record.getMessage() for text in ('10000002', '/dev/video0', 'Permission denied'))


def test_a_zed_with_no_peer_port_and_no_node_that_stores_its_serial_has_no_capture_node_and_names_each_read(
    sysfs, monkeypatch
):
    high_speed, super_speed = _zed_mini_with_no_peer_port(sysfs)
    # The one unlinked ZED Mini video half is the one of ZED Mini 10000009, whose HID half is not on the bus.
    sysfs.video(sysfs.device(super_speed, 1, product=ZED_MINI_VIDEO), 0)
    sysfs.video(sysfs.device(super_speed, 2, product=ZED_2I_VIDEO), 2)
    linked_hid = sysfs.device(high_speed, 3, serial='20000003', product=ZED_2I_HID)
    linked_video = sysfs.device(sysfs.root_hub(2), 1, product=ZED_2I_VIDEO)
    sysfs.pair(linked_hid, linked_video)
    sysfs.video(linked_video, 4)
    flash = FlashSerials(monkeypatch, {'/dev/video0': 10000009})

    with pytest.raises(OSError, match='ZED 10000002 has no video half on a peer USB port') as raised:
        zed_uvc.video_node(10000002)

    assert raised.value.errno == errno.ENODEV
    assert '/dev/video0: serial 10000009; /dev/video2: [Errno 13] Permission denied' in str(raised.value)
    assert flash.opened == [Path('/dev/video0'), Path('/dev/video2')]


def test_two_zed_mini_whose_usb_halves_have_no_peer_ports_each_have_the_node_that_stores_its_serial(sysfs, monkeypatch):
    high_speed, super_speed = sysfs.root_hub(1), sysfs.root_hub(4)
    for port, serial, first_node in ((1, '10000002', 0), (2, '10000003', 2)):
        sysfs.device(high_speed, port, serial=serial, product=ZED_MINI_HID)
        sysfs.video(sysfs.device(super_speed, port, product=ZED_MINI_VIDEO), first_node)
    flash = FlashSerials(monkeypatch, {'/dev/video0': 10000003, '/dev/video2': 10000002})

    assert zed_uvc.video_node(10000002) == Path('/dev/video2')
    assert zed_uvc.video_node(10000003) == Path('/dev/video0')
    assert not flash.open_units


def test_a_zed_of_an_unknown_model_with_no_peer_port_has_the_node_that_stores_its_serial(sysfs, monkeypatch):
    sysfs.device(sysfs.root_hub(1), 1, serial='10000002', product='f981')
    sysfs.video(sysfs.device(sysfs.root_hub(4), 1, product='f980'), 0)
    FlashSerials(monkeypatch, {'/dev/video0': 10000002})

    assert zed_uvc.video_node(10000002) == Path('/dev/video0')


def test_a_serial_that_no_device_carries_has_no_capture_node(sysfs):
    _two_zed_2i_and_a_zed_mini(sysfs)

    with pytest.raises(OSError, match='No ZED with serial 12345678 on the USB bus') as raised:
        zed_uvc.video_node(12345678)
    assert raised.value.errno == errno.ENODEV


def test_a_zed_whose_video_half_is_not_on_the_bus_has_no_capture_node(sysfs):
    # A cable that carries only the high-speed half: the HID half enumerates, and the video half does not.
    high_speed, super_speed = sysfs.root_hub(1), sysfs.root_hub(2)
    hid = sysfs.device(high_speed, 5, serial='10000002')
    empty_port = super_speed / '2-0:1.0' / 'usb2-port2'
    empty_port.mkdir(parents=True)
    (hid / 'port' / 'peer').symlink_to(empty_port)

    with pytest.raises(OSError, match=r'ZED 10000002 has no video half .* \(none on the bus\)'):
        zed_uvc.video_node(10000002)


def test_a_capture_device_of_another_vendor_on_the_peer_port_is_not_the_zed(sysfs, monkeypatch):
    high_speed, super_speed = sysfs.root_hub(1), sysfs.root_hub(2)
    hid = sysfs.device(high_speed, 5, serial='10000002')
    other = sysfs.device(super_speed, 2, vendor='046d')
    sysfs.pair(hid, other)
    sysfs.video(other, 0)
    flash = FlashSerials(monkeypatch, {})

    with pytest.raises(OSError, match='ZED 10000002 has no video half'):
        zed_uvc.video_node(10000002)
    assert flash.opened == []


class PixelFormat(enum.Enum):
    YUYV = 'YUYV'
    UYVY = 'UYVY'
    H264 = 'H264'
    HEVC = 'HEVC'
    VP8 = 'VP80'
    VP9 = 'VP90'
    MPEG4 = 'MPG4'
    MJPEG = 'MJPG'


class BufferFlag(enum.IntFlag):
    ERROR = 0x40
    TIMESTAMP_MONOTONIC = 0x2000
    TIMESTAMP_MASK = 0xE000


CONTROL_NAMES = (
    'brightness',
    'contrast',
    'saturation',
    'hue_automatic',
    'hue',
    'sharpness',
    'gamma',
    'white_balance_automatic',
)
# The value of each control of a ZED at power-on that a test reads. A ZED powers on with automatic hue.
POWER_ON_CONTROLS = {'hue_automatic': True}
# The start of the exposure of the first frame, on the monotonic clock, in microseconds
EXPOSED_AT_US = 5_000_000
FRAME_US = 33_333


class FakeControl:
    """A V4L2 control of a ZED. As uvcvideo does on Linux 7, it refuses a write to hue while automatic hue is on."""

    def __init__(self, controls: dict, name: str):
        self._controls, self._name = controls, name
        self._value = POWER_ON_CONTROLS.get(name)

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value) -> None:
        if self._name == 'hue' and self._controls['hue_automatic'].value:
            raise PermissionError(errno.EACCES, 'Permission denied')
        self._value = value


class FakeDevice:
    """A V4L2 device that sends ``frame`` at each read, ``size`` wide and high.

    The n-th read carries the n-th of ``flags``, and none after them. Its time is on the monotonic clock, and its
    exposure starts n frames after the first.
    The reads in ``torn_reads``, counted from 0, send ``frame`` as `_torn_frame` gives it. The reads in
    ``shifted_reads`` send it with one lost block in mid-frame.
    """

    def __init__(
        self,
        path: Path,
        frame: np.ndarray,
        size: tuple[int, int],
        flags: tuple[int, ...],
        torn_reads: frozenset[int] = frozenset(),
        shifted_reads: frozenset[int] = frozenset(),
    ):
        self.path, self.frame, self.size = path, frame, size
        self.flags = list(flags)
        self.torn_reads = torn_reads
        self.shifted_reads = shifted_reads
        self.reads = 0
        self.buffers: int | None = None
        self.info = types.SimpleNamespace(buffers=['capture'])
        self.format: tuple | None = None
        self.controls: dict[str, FakeControl] = {}
        self.controls.update({name: FakeControl(self.controls, name) for name in CONTROL_NAMES})

    def fileno(self) -> int:
        return 3

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def set_format(self, buffer_type, width: int, height: int, pixel_format: str) -> None:
        self.format = (buffer_type, width, height, pixel_format)

    def set_fps(self, buffer_type, fps: int) -> None:
        pass

    def _torn_frame(self) -> np.ndarray:
        """``frame`` as a ZED can send it after a frame that lost USB data: zero bytes, then the start of ``frame``."""
        # A ZED 2i sent this many zero bytes at 2560x720
        zero_fill_bytes = 14_336
        torn = np.roll(self.frame, zero_fill_bytes)
        torn.reshape(-1)[:zero_fill_bytes] = 0
        return torn

    def read(self, timeout: float | None) -> types.SimpleNamespace:
        width, height = self.size
        exposed_us = EXPOSED_AT_US + self.reads * FRAME_US
        frame = self._torn_frame() if self.reads in self.torn_reads else self.frame
        if self.reads in self.shifted_reads:
            frame = with_lost_blocks(frame, height // 2, blocks=1)
        sequence = self.reads
        self.reads += 1
        return types.SimpleNamespace(
            data=frame.tobytes(),
            width=width,
            height=height,
            pixel_format=PixelFormat.YUYV,
            flags=BufferFlag.TIMESTAMP_MONOTONIC | (self.flags.pop(0) if self.flags else 0),
            buff=types.SimpleNamespace(
                sequence=sequence,
                timestamp=types.SimpleNamespace(secs=exposed_us // 1_000_000, usecs=exposed_us % 1_000_000),
            ),
        )


class FakeCapture:
    def __init__(self, device: FakeDevice, size: int = 2):
        device.buffers = size
        self.buffer = types.SimpleNamespace(frame_reader=types.SimpleNamespace(read=device.read))

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass


def _yuyv(height: int, width: int, y: int, u: int, v: int) -> np.ndarray:
    frame = np.empty((height, width, 2), dtype=np.uint8)
    frame[..., 0] = y
    frame[:, 0::2, 1] = u
    frame[:, 1::2, 1] = v
    return frame


@pytest.fixture(autouse=True)
def extension_unit(monkeypatch) -> FakeExtensionUnit:
    """The vendor extension unit of each fake ZED."""
    unit = FakeExtensionUnit()
    monkeypatch.setattr(zed_isp, 'fcntl', types.SimpleNamespace(ioctl=unit.ioctl))
    monkeypatch.setattr(zed_isp.ZedRegisters, '_ANSWER_SEC', 0.0)
    return unit


def _camera(
    monkeypatch: pytest.MonkeyPatch,
    frame: np.ndarray,
    rectification: Rectification = DEFAULT_RECTIFICATION,
    size: tuple[int, int] = (2 * WIDTH, HEIGHT),
    flags: tuple[int, ...] = (),
    torn_reads: frozenset[int] = frozenset(),
    shifted_reads: frozenset[int] = frozenset(),
    **options: Any,
):
    """The driver for the ZED 2i fixture, whose capture node sends ``frame``, and the devices it opened."""
    opened: list[FakeDevice] = []

    def device(path: Path) -> FakeDevice:
        opened.append(FakeDevice(path, frame, size, flags, torn_reads, shifted_reads))
        return opened[-1]

    monkeypatch.setattr(linux_video, 'Device', device)
    monkeypatch.setattr(linux_video, 'VideoCapture', FakeCapture)
    monkeypatch.setattr(linux_video, 'PixelFormat', PixelFormat)
    monkeypatch.setattr(linux_video, 'BufferFlag', BufferFlag)
    monkeypatch.setattr(zed_uvc, 'BufferFlag', BufferFlag)
    found = zed_uvc.video_node
    monkeypatch.setattr(
        zed_uvc, 'video_node', lambda serial: Path('/dev/video7') if serial == ZED_2I_SERIAL else found(serial)
    )
    camera = zed_uvc.ZedUvcCamera(ZED_2I_SERIAL, calibration_dir=FIXTURES, rectification=rectification, **options)
    return camera, opened


def _messages(camera: zed_uvc.ZedUvcCamera, count: int) -> list[tuple[pimm.Time, np.ndarray]]:
    """The times and the picture of each of the first ``count`` images."""
    clock, frames = MockClock(), RecordingEmitter()
    assert isinstance(camera.frame, pimm.ControlSystemEmitter)
    camera.frame._bind(frames, clock=clock)
    for command in camera.run(StopFlag(), clock):
        images = [(stamp, data) for stamp, data in frames.emitted if not isinstance(data, pimm.SignalError)]
        if len(images) >= count:
            return [(stamp, data.array) for stamp, data in images]
        assert isinstance(command, pimm.Sleep)
        clock.advance(command.seconds)
        assert clock.now() < 1.0, f'fewer than {count} images in 1 s'
    raise AssertionError(f'the loop ended before it sent {count} images')


def _first_message(camera: zed_uvc.ZedUvcCamera) -> tuple[pimm.Time, np.ndarray]:
    return _messages(camera, 1)[0]


def _first_image(camera: zed_uvc.ZedUvcCamera) -> np.ndarray:
    return _first_message(camera)[1]


def _first_error(camera: zed_uvc.ZedUvcCamera) -> DeviceFault:
    clock, frames = MockClock(), RecordingEmitter()
    assert isinstance(camera.frame, pimm.ControlSystemEmitter)
    camera.frame._bind(frames, clock=clock)
    next(camera.run(StopFlag(), clock))
    (error,) = [data for _, data in frames.emitted]
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.CAMERA
    return error


def test_the_camera_opens_the_capture_node_of_its_serial_at_the_side_by_side_size(monkeypatch):
    camera, opened = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))
    _first_image(camera)

    (device,) = opened
    assert device.path == Path('/dev/video7')
    assert device.format == ('capture', 2 * WIDTH, HEIGHT, 'YUYV')


def test_each_open_sets_the_image_settings_of_the_sdk_with_the_sharpening_of_the_camera_off(
    monkeypatch, extension_unit
):
    camera, opened = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))
    _first_image(camera)

    (device,) = opened
    assert {name: control.value for name, control in device.controls.items()} == {
        'brightness': 4,
        'contrast': 4,
        'saturation': 4,
        'hue_automatic': 0,
        'hue': 0,
        'sharpness': 0,
        'gamma': 8,
        'white_balance_automatic': 1,
    }
    preset_8 = zed_isp.GAMMA_PRESETS[7]
    assert [extension_unit.registers[0x80181500 + offset] for offset in range(15)] == list(preset_8[:15])
    assert [extension_unit.registers[0x80181D00 + offset] for offset in range(15)] == list(preset_8[:15])
    assert extension_unit.registers[0x80181510] == extension_unit.registers[0x80181D10] == 1


def test_a_camera_that_powers_on_with_automatic_hue_opens_and_sets_hue_0_with_automatic_hue_off(monkeypatch):
    camera, opened = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))
    _first_image(camera)

    (device,) = opened
    assert (device.controls['hue_automatic'].value, device.controls['hue'].value) == (0, 0)


def test_a_camera_with_no_gamma_preset_keeps_its_tone_curve_and_its_gamma_control(monkeypatch, extension_unit):
    camera, opened = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128), gamma_preset=None)
    _first_image(camera)

    (device,) = opened
    assert device.controls['gamma'].value is None
    assert extension_unit.registers == {}


def test_a_camera_whose_tone_curve_does_not_take_holds_a_camera_fault_that_names_the_register(
    monkeypatch, extension_unit
):
    extension_unit.stuck = {0x80181510: 0}
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))

    error = _first_error(camera)

    assert 'ZED register 0x80181510 reads 0 after a write of 1' in str(error)


def test_a_gamma_preset_outside_1_to_9_refuses_to_build(monkeypatch):
    with pytest.raises(ValueError, match='not 10'):
        _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128), gamma_preset=10)


def test_a_camera_without_a_control_that_it_must_set_holds_a_camera_fault_that_names_the_control(monkeypatch):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))
    camera.controls = (*camera.controls, ('zoom_absolute', 2))

    error = _first_error(camera)

    assert 'Control zoom_absolute does not take 2' in str(error)


def test_the_camera_queues_8_frame_buffers(monkeypatch):
    camera, opened = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))
    _first_image(camera)

    (device,) = opened
    assert device.buffers == 8


def test_a_frame_with_the_error_flag_is_dropped_and_the_next_frame_is_sent(monkeypatch):
    camera, opened = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128), flags=(BufferFlag.ERROR,))

    stamp, _ = _first_message(camera)

    assert stamp[CAPTURE_TIME] == (EXPOSED_AT_US + FRAME_US) * 1_000
    assert opened[0].reads == 2


def test_a_full_size_frame_that_starts_with_zero_fill_is_dropped_and_the_frames_around_it_are_sent(
    monkeypatch: pytest.MonkeyPatch,
):
    camera, _ = _camera(
        monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128), flags=(0, BufferFlag.ERROR), torn_reads=frozenset({2})
    )

    stamps = [stamp for stamp, _ in _messages(camera, 2)]

    assert [stamp[CAPTURE_TIME] for stamp in stamps] == [(EXPOSED_AT_US + n * FRAME_US) * 1_000 for n in (0, 3)]
    assert [stamp[FRAME_NUMBER] for stamp in stamps] == [0, 3]


def _textured_yuyv() -> np.ndarray:
    frame = _yuyv(HEIGHT, 2 * WIDTH, 0, 128, 128)
    frame[..., 0] = np.random.default_rng(0).integers(60, 160, size=frame.shape[:2], dtype=np.uint8)
    return frame


def test_a_frame_whose_rows_are_shifted_from_mid_frame_on_is_dropped_and_the_frames_around_it_are_sent(
    monkeypatch: pytest.MonkeyPatch,
):
    camera, _ = _camera(monkeypatch, _textured_yuyv(), shifted_reads=frozenset({2, 4}))

    capture_times = [stamp[CAPTURE_TIME] for stamp, _ in _messages(camera, 4)]

    assert capture_times == [(EXPOSED_AT_US + n * FRAME_US) * 1_000 for n in (0, 1, 3, 5)]


def test_a_ready_call_on_a_camera_that_opens_with_a_torn_frame_is_answered_after_the_next_frame(
    monkeypatch: pytest.MonkeyPatch,
):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128), torn_reads=frozenset({0}))
    clock, frames = MockClock(), RecordingEmitter()
    assert isinstance(camera.frame, pimm.ControlSystemEmitter)
    camera.frame._bind(frames, clock=clock)
    with pimm.World() as world:
        ready = pimm.calls.ControlSystemCaller[None, None](camera)
        wire_call(world, ready, camera.ready)
        answer = ready(None)
        for command in camera.run(StopFlag(), clock):
            assert isinstance(command, pimm.Sleep)
            clock.advance(command.seconds)
            if clock.now() >= 0.1:
                break

        assert answer.result() is None
    assert frames.emitted[0][0][CAPTURE_TIME] == (EXPOSED_AT_US + FRAME_US) * 1_000


def test_a_black_frame_is_sent(monkeypatch: pytest.MonkeyPatch):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 0, 128, 128))

    assert not _first_image(camera).any()


def test_each_image_carries_the_start_of_its_exposure_and_a_later_hand_off_on_the_monotonic_clock(monkeypatch):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))
    before = time.monotonic_ns()

    stamp, _ = _first_message(camera)

    assert stamp[CAPTURE_TIME] == EXPOSED_AT_US * 1_000
    assert before <= stamp[HANDOFF_TIME] <= time.monotonic_ns()


def test_the_camera_runs_opencv_on_one_thread(monkeypatch):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))
    cv2.setNumThreads(4)

    _first_image(camera)

    assert cv2.getNumThreads() == 1


def test_the_image_is_the_left_half_of_the_frame_at_the_size_of_one_sensor(monkeypatch):
    frame = _yuyv(HEIGHT, 2 * WIDTH, 81, 90, 240)  # red on the left
    frame[:, WIDTH:] = _yuyv(HEIGHT, WIDTH, 145, 54, 34)  # green on the right
    camera, _ = _camera(monkeypatch, frame)

    image = _first_image(camera)

    assert image.shape == (HEIGHT, WIDTH, 3) and image.dtype == np.uint8
    red, green, blue = (int(level) for level in np.median(image.reshape(-1, 3), axis=0))
    assert red > 200 and green < 30 and blue < 30


def test_a_point_of_the_raw_left_image_is_where_the_calibration_puts_it_in_the_image(monkeypatch):
    raw_point = (500, 300)
    frame = _yuyv(HEIGHT, 2 * WIDTH, 16, 128, 128)
    frame[raw_point[1] - 1 : raw_point[1] + 2, raw_point[0] - 1 : raw_point[0] + 2, 0] = 235
    camera, _ = _camera(monkeypatch, frame)

    image = _first_image(camera)

    calibration = read_calibration(FIXTURES / f'SN{ZED_2I_SERIAL}.conf', Resolution.HD720)
    rotation, matrix = rectified(calibration, Rectification())
    left = calibration.left
    expected = cv2.undistortPoints(
        np.array([[raw_point]], dtype=np.float64), left.camera_matrix, left.distortion, R=rotation, P=matrix
    )[0, 0]
    brightest = np.unravel_index(np.argmax(image[..., 1]), image.shape[:2])
    assert np.abs(np.array([brightest[1], brightest[0]]) - expected).max() <= 1.5


def _stereo_switch(camera: zed_uvc.ZedUvcCamera) -> ManualCommandReceiver[bool]:
    """The input that turns the stereo pairs of ``camera`` on and off, with no message yet."""
    switch = ManualCommandReceiver[bool]()
    camera.stereo_on._bind(switch)
    return switch


def _first_frame_and_pair_messages(camera: zed_uvc.ZedUvcCamera) -> tuple[tuple[pimm.Time, NumpySMAdapter], ...]:
    """The time and the message of the first frame and of the first stereo pair, with ``stereo`` bound and on."""
    clock, frames, pairs = MockClock(), RecordingEmitter(), RecordingEmitter()
    assert isinstance(camera.frame, pimm.ControlSystemEmitter)
    camera.frame._bind(frames, clock=clock)
    camera.stereo._bind(pairs, clock=clock)
    _stereo_switch(camera).push(True)
    for command in camera.run(StopFlag(), clock):
        if pairs.emitted:
            return frames.emitted[0], pairs.emitted[0]
        assert isinstance(command, pimm.Sleep)
        clock.advance(command.seconds)
        assert clock.now() < 1.0, 'no stereo pair in 1 s'
    raise AssertionError('the loop ended before it sent a stereo pair')


def _first_frame_and_pair(camera: zed_uvc.ZedUvcCamera) -> tuple[tuple[pimm.Time, np.ndarray], ...]:
    """The time and the image of the first frame and of the first stereo pair, with ``stereo`` bound and on."""
    return tuple((stamp, data.array.copy()) for stamp, data in _first_frame_and_pair_messages(camera))


def test_a_bound_stereo_channel_sends_pairs_only_while_it_is_on_and_the_frames_go_on(monkeypatch: pytest.MonkeyPatch):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))
    clock, frames, pairs = MockClock(), RecordingEmitter(), RecordingEmitter()
    assert isinstance(camera.frame, pimm.ControlSystemEmitter)
    camera.frame._bind(frames, clock=clock)
    camera.stereo._bind(pairs, clock=clock)
    switch = _stereo_switch(camera)
    loop = camera.run(StopFlag(), clock)

    def drive(more_frames: int) -> None:
        until = len(frames.emitted) + more_frames
        while len(frames.emitted) < until:
            command = next(loop)
            assert isinstance(command, pimm.Sleep)
            clock.advance(command.seconds)

    drive(3)
    assert not pairs.emitted
    switch.push(True)
    drive(3)
    sent = len(pairs.emitted)
    assert sent >= 2
    switch.push(False)
    drive(3)
    assert len(pairs.emitted) == sent


def test_a_bound_stereo_channel_sends_the_image_of_the_frame_on_the_left_and_the_right_image_beside_it(
    monkeypatch: pytest.MonkeyPatch,
):
    frame = _yuyv(HEIGHT, 2 * WIDTH, 81, 90, 240)  # red on the left
    frame[:, WIDTH:] = _yuyv(HEIGHT, WIDTH, 145, 54, 34)  # green on the right
    camera, _ = _camera(monkeypatch, frame)

    (_, image), (_, pair) = _first_frame_and_pair(camera)

    assert pair.shape == (HEIGHT, 2 * WIDTH, 3) and pair.dtype == np.uint8
    np.testing.assert_array_equal(pair[:, :WIDTH], image)
    red, green, blue = (int(level) for level in np.median(pair[:, WIDTH:].reshape(-1, 3), axis=0))
    assert green > 200 and red < 30 and blue < 30


def test_a_point_of_the_raw_right_image_is_where_the_calibration_puts_it_in_the_right_half_of_the_pair(
    monkeypatch: pytest.MonkeyPatch,
):
    raw_point = (700, 400)
    frame = _yuyv(HEIGHT, 2 * WIDTH, 16, 128, 128)
    frame[raw_point[1] - 1 : raw_point[1] + 2, WIDTH + raw_point[0] - 1 : WIDTH + raw_point[0] + 2, 0] = 235
    camera, _ = _camera(monkeypatch, frame)

    _, (_, pair) = _first_frame_and_pair(camera)

    calibration = read_calibration(FIXTURES / f'SN{ZED_2I_SERIAL}.conf', Resolution.HD720)
    rotation, matrix = rectified(calibration, Rectification(), Eye.RIGHT)
    right = calibration.right
    expected = cv2.undistortPoints(
        np.array([[raw_point]], dtype=np.float64), right.camera_matrix, right.distortion, R=rotation, P=matrix
    )[0, 0]
    image = pair[:, WIDTH:]
    brightest = np.unravel_index(np.argmax(image[..., 1]), image.shape[:2])
    assert np.abs(np.array([brightest[1], brightest[0]]) - expected).max() <= 1.5


def test_a_stereo_pair_carries_the_exposure_of_its_frame_and_a_hand_off_after_the_frame(
    monkeypatch: pytest.MonkeyPatch,
):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))

    (frame_time, _), (pair_time, _) = _first_frame_and_pair(camera)

    assert pair_time[CAPTURE_TIME] == frame_time[CAPTURE_TIME] == EXPOSED_AT_US * 1_000
    assert pair_time[HANDOFF_TIME] >= frame_time[HANDOFF_TIME]


def test_the_run_sends_the_camera_matrix_and_the_size_of_the_image_as_the_meta_of_the_stereo_pairs(
    monkeypatch: pytest.MonkeyPatch,
):
    matrix = CameraMatrix(Resolution.HD720, 700.5, 701.25, 640.125, 360.0625)
    frame = _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128)
    camera, _ = _camera(monkeypatch, frame, rectification=Rectification(camera=matrix))
    clock, stereo_meta = MockClock(), RecordingEmitter()
    camera.stereo_meta._bind(stereo_meta, clock=clock)

    next(camera.run(StopFlag(), clock))

    expected = [[700.5, 0.0, 640.125], [0.0, 701.25, 360.0625], [0.0, 0.0, 1.0]]
    assert [meta for _, meta in stereo_meta.emitted] == [{CAMERA_MATRIX: expected, EYE_SIZE: [WIDTH, HEIGHT]}]


def test_a_camera_with_no_stereo_reading_refuses_a_bound_stereo_channel(monkeypatch: pytest.MonkeyPatch):
    rectification = Rectification(stereo=StereoReading.NONE)
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128), rectification=rectification)

    with pytest.raises(ValueError, match='StereoReading.NONE'):
        _first_frame_and_pair(camera)


def test_a_camera_with_no_stereo_reading_and_no_stereo_consumer_sends_frames(monkeypatch: pytest.MonkeyPatch):
    rectification = Rectification(stereo=StereoReading.NONE)
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128), rectification=rectification)

    assert _first_image(camera).shape == (HEIGHT, WIDTH, 3)


def test_a_camera_fault_goes_to_the_stereo_channel_too(
    monkeypatch: pytest.MonkeyPatch, extension_unit: FakeExtensionUnit
):
    extension_unit.stuck = {0x80181510: 0}
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))
    clock, pairs = MockClock(), RecordingEmitter()
    camera.stereo._bind(pairs, clock=clock)

    error = _first_error(camera)

    assert [data for _, data in pairs.emitted] == [error]


RIGHT_SIZE = (640, 360)


def _views(
    camera: zed_uvc.ZedUvcCamera, count: int, before_each_read: Callable[[], None] = lambda: None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The left view and the right view of each of the first ``count`` frames."""
    clock, frames = MockClock(), StereoCopies()
    assert isinstance(camera.frame, pimm.ControlSystemEmitter)
    camera.frame._bind(frames, clock=clock)
    for command in camera.run(StopFlag(), clock):
        if len(frames.views) >= count:
            return frames.views
        assert isinstance(command, pimm.Sleep)
        clock.advance(command.seconds)
        assert clock.now() < 1.0, f'fewer than {count} frames in 1 s'
        before_each_read()
    raise AssertionError(f'the loop ended before it sent {count} frames')


def test_each_frame_of_a_camera_with_a_right_size_holds_the_left_view_and_the_right_view_of_one_grab(
    monkeypatch: pytest.MonkeyPatch,
):
    # The left sensor and the right sensor of each grab have the grey levels of one pair
    levels = [(60, 180), (90, 150)]
    grabs = [_yuyv(HEIGHT, 2 * WIDTH, left, 128, 128) for left, _ in levels]
    for grab, (_, right) in zip(grabs, levels, strict=True):
        grab[:, WIDTH:, 0] = right
    camera, opened = _camera(monkeypatch, grabs[0], right_size=RIGHT_SIZE)

    def next_grab() -> None:
        opened[0].frame = grabs[opened[0].reads % 2]

    views = _views(camera, 4, next_grab)

    assert {(left.shape, right.shape, right.dtype.name) for left, right in views} == {
        ((HEIGHT, WIDTH, 3), (360, 640, 3), 'uint8')
    }
    assert [(np.median(left), np.median(right)) for left, right in views] == levels * 2


def _spot_frame(raw_point: tuple[int, int]) -> np.ndarray:
    """A side-by-side frame with one soft bright spot, on a grey ground of level 40, at ``raw_point`` of the right
    sensor."""
    frame = _yuyv(HEIGHT, 2 * WIDTH, 40, 128, 128)
    y, x = np.indices((HEIGHT, WIDTH))
    distance = np.hypot(x - raw_point[0], y - raw_point[1])
    frame[:, WIDTH:, 0] = np.rint(40 + 160 * np.exp(-0.5 * (distance / 6) ** 2))
    return frame


def _spot_centre(image: np.ndarray) -> np.ndarray:
    """The centre (x, y) of the brightness of the spot of `_spot_frame`, to a part of a pixel."""
    brightness = image[..., 1] - 40.0
    row, column = np.unravel_index(np.argmax(brightness), brightness.shape)
    top, left = row - 25, column - 25
    window = brightness[top : row + 26, left : column + 26]
    y, x = np.indices(window.shape)
    return np.array([left + (window * x).sum() / window.sum(), top + (window * y).sum() / window.sum()])


@pytest.mark.parametrize('raw_point', [(300, 200), (900, 560)])
@pytest.mark.parametrize('right_size', [RIGHT_SIZE, (416, 234), (WIDTH, HEIGHT)])
def test_a_point_at_u_v_of_the_right_view_is_at_u_v_times_the_shrink_factor_of_the_full_size_right_image(
    monkeypatch: pytest.MonkeyPatch, right_size: tuple[int, int], raw_point: tuple[int, int]
):
    camera, _ = _camera(monkeypatch, _spot_frame(raw_point), right_size=right_size)

    (_, frame), (_, pair) = _first_frame_and_pair_messages(camera)

    assert isinstance(frame, CameraFrame)
    factor = np.array([WIDTH, HEIGHT]) / right_size
    full_size_centre = _spot_centre(pair.array[:, WIDTH:])
    # The grid of a resize puts the point (factor - 1) / (2 * factor) pixels away, which is 0.25 at 640x360
    np.testing.assert_allclose(_spot_centre(frame.outputs[keys.RIGHT_VIEW]), full_size_centre / factor, atol=0.05)


@pytest.mark.parametrize('raw_point', [(300, 200), (900, 560)])
@pytest.mark.parametrize('right_size', [RIGHT_SIZE, (416, 234), (320, 360)])
def test_the_right_view_shows_a_raw_point_where_the_right_camera_matrix_of_the_meta_puts_it(
    monkeypatch: pytest.MonkeyPatch, right_size: tuple[int, int], raw_point: tuple[int, int]
):
    camera, _ = _camera(monkeypatch, _spot_frame(raw_point), right_size=right_size)
    calibration = read_calibration(FIXTURES / f'SN{ZED_2I_SERIAL}.conf', Resolution.HD720)
    rotation, _ = rectified(calibration, DEFAULT_RECTIFICATION, Eye.RIGHT)
    lens, matrix = calibration.right, np.array(camera.meta[RIGHT_CAMERA_MATRIX])

    _, right = _views(camera, 1)[0]

    raw = np.array([[raw_point]], dtype=np.float64)
    expected = cv2.undistortPoints(raw, lens.camera_matrix, lens.distortion, R=rotation, P=matrix)[0, 0]
    np.testing.assert_allclose(_spot_centre(right), expected, atol=0.05)


def test_the_right_view_and_the_left_view_are_the_same_with_the_stereo_pairs_on_and_off(
    monkeypatch: pytest.MonkeyPatch,
):
    noise = np.random.default_rng(0).integers(1, 256, size=(HEIGHT, 2 * WIDTH, 2), dtype=np.uint8)
    without_pairs, _ = _camera(monkeypatch, noise, right_size=RIGHT_SIZE)
    left, right = _views(without_pairs, 1)[0]
    with_pairs, _ = _camera(monkeypatch, noise, right_size=RIGHT_SIZE)
    alone, _ = _camera(monkeypatch, noise)

    (_, frame), (_, pair) = _first_frame_and_pair_messages(with_pairs)
    _, (_, pair_alone) = _first_frame_and_pair(alone)

    assert isinstance(frame, CameraFrame)
    np.testing.assert_array_equal(frame.outputs[keys.RIGHT_VIEW], right)
    np.testing.assert_array_equal(frame.array, left)
    np.testing.assert_array_equal(pair.array, pair_alone)


def test_a_camera_with_no_right_size_sends_the_left_view_alone(monkeypatch: pytest.MonkeyPatch):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))

    (_, frame), _ = _first_frame_and_pair_messages(camera)

    assert not isinstance(frame, CameraFrame)


@pytest.mark.parametrize('right_size', [(0, 360), (WIDTH + 1, HEIGHT), (WIDTH, HEIGHT + 1)])
def test_a_right_size_below_1_or_above_the_size_of_one_sensor_refuses_to_build(
    monkeypatch: pytest.MonkeyPatch, right_size: tuple[int, int]
):
    with pytest.raises(ValueError, match='right_size'):
        _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128), right_size=right_size)


# A focal length far below the sensor's, so the corners of the image see past the sensor
WIDE = Rectification(focal_px=200.0)
CONVERSIONS = [
    pytest.param(BT601_LIMITED, id='bt601_limited'),
    pytest.param(BT601_FULL, id='bt601_full'),
    pytest.param(YuvToRgb(matrix=BT601_FULL.matrix, y_offset=17.0), id='full_matrix_y_offset_17'),
]


@pytest.mark.parametrize('colour', CONVERSIONS)
def test_a_pixel_that_no_sensor_pixel_reaches_is_black_with_each_colour_conversion(monkeypatch, colour):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128), rectification=WIDE, colour=colour)

    image = _first_image(camera)

    assert image[0, 0].tolist() == [0, 0, 0]
    assert image[HEIGHT // 2, WIDTH // 2].min() > 60


@pytest.mark.parametrize('colour', CONVERSIONS)
def test_a_set_border_colour_is_the_colour_of_a_pixel_that_no_sensor_pixel_reaches(monkeypatch, colour):
    border = (40, 80, 120)
    frame = _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128)
    camera, _ = _camera(monkeypatch, frame, rectification=WIDE, colour=colour, border_rgb=border)

    image = _first_image(camera)

    assert np.abs(image[0, 0].astype(int) - np.array(border)).max() <= 2


def test_the_default_colour_conversion_is_bt601_in_full_range_as_the_zed_sdk_converts(monkeypatch):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 100, 160, 90))

    image = _first_image(camera)

    # R = Y + 1.402 (V - 128), G = Y - 0.344 (U - 128) - 0.714 (V - 128), B = Y + 1.772 (U - 128)
    assert image[HEIGHT // 2, WIDTH // 2].tolist() == [47, 116, 157]


def _grey_step(dark: int, bright: int) -> np.ndarray:
    """A side-by-side frame whose left image is ``dark`` left of its middle column and ``bright`` from it on."""
    frame = _yuyv(HEIGHT, 2 * WIDTH, dark, 128, 128)
    frame[:, WIDTH // 2 : WIDTH, 0] = bright
    return frame


def _middle_row_at_the_step(image: np.ndarray) -> tuple[np.ndarray, int, int]:
    """The middle row of ``image`` near the step, and its levels far left and far right of the step."""
    row = image[HEIGHT // 2].astype(int)
    assert (row == row[:, :1]).all(), 'a grey step stays grey'
    levels = row[:, 0]
    return levels[WIDTH // 2 - 100 : WIDTH // 2 + 100], levels[WIDTH // 4], levels[3 * WIDTH // 4]


def test_a_step_edge_gets_the_overshoot_on_both_sides_that_the_sdk_sharpening_gives(monkeypatch):
    camera, _ = _camera(monkeypatch, _grey_step(100, 140))

    near, dark, bright = _middle_row_at_the_step(_first_image(camera))

    # The SDK's kernel spans 1.5 to 2 times the step, at each sub-pixel position of the step
    assert near.max() - near.min() >= 1.4 * (bright - dark)
    assert near.min() < dark and near.max() > bright


def test_a_camera_with_sharpening_0_keeps_a_step_edge_without_overshoot(monkeypatch):
    camera, _ = _camera(monkeypatch, _grey_step(100, 140), sharpening=0.0)

    near, dark, bright = _middle_row_at_the_step(_first_image(camera))

    assert near.min() == dark and near.max() == bright


def test_the_sharpening_clips_a_strong_edge_to_0_and_255(monkeypatch):
    camera, _ = _camera(monkeypatch, _grey_step(30, 225))

    near, _, _ = _middle_row_at_the_step(_first_image(camera))

    assert near.min() == 0 and near.max() == 255


def test_the_meta_of_a_camera_states_the_uvc_driver_its_serial_its_stream_and_its_image_settings(monkeypatch):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128), gamma_preset=5)

    meta = camera.meta

    assert {name: meta[name] for name in ('driver', 'model', 'serial', 'resolution', 'fps', 'gamma_preset')} == {
        'driver': 'uvc',
        'model': None,
        'serial': ZED_2I_SERIAL,
        'resolution': 'hd720',
        'fps': 30,
        'gamma_preset': 5,
    }
    assert meta['controls'] == [[name, value] for name, value in zed_uvc.ZED_SDK_IMAGE_SETTINGS]


def test_the_meta_of_a_camera_states_its_colour_conversion_its_sharpening_and_its_border_colour(monkeypatch):
    frame = _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128)
    camera, _ = _camera(monkeypatch, frame, colour=BT601_FULL, sharpening=0.25, border_rgb=(40, 80, 120))

    meta = camera.meta

    assert meta['colour'] == {'matrix': [list(row) for row in BT601_FULL.matrix], 'y_offset': BT601_FULL.y_offset}
    assert meta['sharpening'] == 0.25
    assert meta['border_rgb'] == [40, 80, 120]


def test_the_meta_of_a_camera_states_the_size_of_its_right_view(monkeypatch: pytest.MonkeyPatch):
    frame = _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128)

    assert _camera(monkeypatch, frame)[0].meta['right_size'] is None
    assert _camera(monkeypatch, frame, right_size=RIGHT_SIZE)[0].meta['right_size'] == [640, 360]


def test_the_meta_of_a_camera_states_the_size_of_the_image_of_its_camera_matrix(monkeypatch: pytest.MonkeyPatch):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))

    assert camera.meta[EYE_SIZE] == [WIDTH, HEIGHT]


def test_the_meta_of_a_camera_states_the_camera_matrix_scaled_to_the_size_of_its_right_view(
    monkeypatch: pytest.MonkeyPatch,
):
    rectification = Rectification(camera=CameraMatrix(Resolution.HD720, 700.5, 701.25, 640.125, 360.0625))
    frame = _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128)

    without = _camera(monkeypatch, frame, rectification=rectification)[0].meta
    meta = _camera(monkeypatch, frame, rectification=rectification, right_size=RIGHT_SIZE)[0].meta

    assert without[RIGHT_CAMERA_MATRIX] is None
    assert meta[RIGHT_CAMERA_MATRIX] == [[350.25, 0.0, 320.0625], [0.0, 350.625, 180.03125], [0.0, 0.0, 1.0]]
    assert meta[CAMERA_MATRIX] == without[CAMERA_MATRIX]
    assert json.loads(json.dumps(meta)) == meta


def test_the_meta_of_a_camera_states_the_sharpening_of_the_sdk_by_default(monkeypatch):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))

    assert camera.meta['sharpening'] == zed_uvc.SDK_SHARPENING


def test_the_meta_of_a_camera_carries_the_factory_calibration_that_it_reads(monkeypatch):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))
    calibration = read_calibration(FIXTURES / f'SN{ZED_2I_SERIAL}.conf', Resolution.HD720)

    recorded = camera.meta['calibration']

    assert recorded['resolution'] == 'hd720'
    for side, lens in (('left', calibration.left), ('right', calibration.right)):
        assert recorded[side]['model'] == lens.model.value
        np.testing.assert_array_equal(recorded[side]['camera_matrix'], lens.camera_matrix)
        np.testing.assert_array_equal(recorded[side]['distortion'], lens.distortion)
    np.testing.assert_array_equal(recorded['rotation_vector'], calibration.rotation_vector)
    np.testing.assert_array_equal(recorded['translation'], calibration.translation)


def test_the_meta_of_a_camera_states_the_distance_between_its_lenses_in_metres(monkeypatch: pytest.MonkeyPatch):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))

    # The length of (119.69498, -0.06864, 0.66456) mm, the translation in the calibration file
    assert camera.meta[BASELINE] == pytest.approx(0.119697, abs=1e-6)


def test_the_meta_of_a_camera_with_a_camera_matrix_states_it_as_the_setting_and_as_the_camera_of_the_image(monkeypatch):
    matrix = CameraMatrix(Resolution.HD720, 700.5, 701.25, 640.125, 360.0625)
    frame = _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128)
    camera, _ = _camera(monkeypatch, frame, rectification=Rectification(camera=matrix))

    meta = camera.meta

    assert meta['rectification']['camera'] == {
        'resolution': 'hd720',
        'fx': 700.5,
        'fy': 701.25,
        'cx': 640.125,
        'cy': 360.0625,
    }
    assert meta['camera_matrix'] == [[700.5, 0.0, 640.125], [0.0, 701.25, 360.0625], [0.0, 0.0, 1.0]]


def test_the_meta_of_a_camera_with_the_default_rectification_states_the_rectified_camera_of_the_image(monkeypatch):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))
    calibration = read_calibration(FIXTURES / f'SN{ZED_2I_SERIAL}.conf', Resolution.HD720)

    meta = camera.meta

    assert meta['rectification'] == {
        'model': None,
        'stereo': 'negated_baseline',
        'alpha': 0.0,
        'camera': 'rectified',
        'focal_px': None,
    }
    np.testing.assert_allclose(meta['camera_matrix'], rectified(calibration, DEFAULT_RECTIFICATION)[1])


def test_a_frame_of_another_size_is_dropped_and_the_camera_holds_a_fault_after_the_first_frame_wait(monkeypatch):
    camera, _ = _camera(monkeypatch, _yuyv(HEIGHT, WIDTH, 128, 128, 128), size=(WIDTH, HEIGHT))
    clock, frames = MockClock(), RecordingEmitter()
    assert isinstance(camera.frame, pimm.ControlSystemEmitter)
    camera.frame._bind(frames, clock=clock)
    for command in camera.run(StopFlag(), clock):
        assert isinstance(command, pimm.Sleep)
        clock.advance(command.seconds)
        if clock.now() > camera.FIRST_FRAME_SEC + 0.1:
            break

    (error,) = [data for _, data in frames.emitted]
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.CAMERA
    assert 'sent no frame' in str(error)


def test_a_camera_whose_serial_is_not_on_the_bus_holds_a_camera_fault_that_names_the_serial(
    monkeypatch, tmp_path, sysfs
):
    shutil.copy(FIXTURES / f'SN{ZED_2I_SERIAL}.conf', tmp_path / 'SN30000001.conf')
    _camera(monkeypatch, _yuyv(HEIGHT, 2 * WIDTH, 128, 128, 128))
    camera = zed_uvc.ZedUvcCamera(30000001, calibration_dir=tmp_path)

    error = _first_error(camera)

    assert 'No ZED with serial 30000001' in str(error)
    assert isinstance(error.__cause__, OSError) and error.__cause__.errno == errno.ENODEV


def test_a_camera_without_its_calibration_file_refuses_to_build_and_names_the_file(tmp_path):
    with pytest.raises(FileNotFoundError, match=str(tmp_path / 'SN40000001.conf')):
        zed_uvc.ZedUvcCamera(40000001, calibration_dir=tmp_path)
