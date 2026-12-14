import errno
import logging
from collections.abc import Generator, Iterator
from enum import Enum, auto
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np

import pimm
from pimm.shared_memory import NumpySMAdapter
from positronic.drivers import vendor_import
from positronic.drivers.camera import CAPTURE_TIME, HANDOFF_TIME, PinholeIntrinsics
from positronic.drivers.camera.device_open_lock import device_open_lock
from positronic.drivers.faults import DeviceFault, FaultKind, device_fault
from positronic.drivers.utils import RecoveryOutcome

with vendor_import('pyzed', 'ZED camera support', platforms=('linux',)):
    import pyzed.sl as sl

logger = logging.getLogger(__name__)


class CameraOpenError(RuntimeError):
    """The SDK did not open the camera."""


class GrabOutcome(Enum):
    """What one grab of the camera did."""

    SENT = auto()
    NO_IMAGE = auto()  # the grab succeeded, and the SDK gave no image
    TORN = auto()  # the grab succeeded, and the image starts with zero fill
    LOST = auto()  # the grab failed, and the camera holds the error
    NEAR_BLACK = auto()  # the images stayed near-black too long, and the camera holds the error


# The BGR colour that the SDK gives a raw YUV pixel of zeros. A real pixel comes near it only at full chroma, and a
# black pixel is (0, 0, 0).
ZERO_FILL_BGR = (0, 135, 0)


def starts_with_zero_fill(raw_bgra: np.ndarray) -> bool:
    """Whether all of row 0 of an unrectified BGRA image has the zero fill colour."""
    return bool(np.all(raw_bgra[0, :, :3] == ZERO_FILL_BGR))


# A ZED can keep sending images near 6 or 20 of 255 with no error from the SDK. The dimmest real view reads near 50.
NEAR_BLACK_MEAN_LEVEL = 32


def is_near_black(bgra: np.ndarray) -> bool:
    """Whether the mean colour level of every 8th pixel of every 8th row is below ``NEAR_BLACK_MEAN_LEVEL``."""
    return bool(bgra[::8, ::8, :3].mean() < NEAR_BLACK_MEAN_LEVEL)


class DepthFormat(Enum):
    """The type and the unit of a depth image."""

    UINT8 = 'uint8'  # 0 to 255 for 0 to the largest depth, which also stands for no depth
    UINT16_MM = 'uint16_mm'  # millimetres, and 0 for no depth
    FLOAT32_M = 'float32_m'  # metres, and 0 for no depth


def depth_as_uint8(depth_m: np.ndarray, max_depth_m: float) -> np.ndarray:
    """``depth_m`` on the scale where 255 is ``max_depth_m``. NaN, +Inf and a larger depth are 255, and -Inf and a
    depth below 0 are 0."""
    depth_m = np.nan_to_num(depth_m, nan=max_depth_m, posinf=max_depth_m, neginf=0)
    return (depth_m.clip(0, max_depth_m) / max_depth_m * 255).astype(np.uint8)


def depth_as_float32_m(depth_m: np.ndarray) -> np.ndarray:
    """A copy of ``depth_m`` with 0 in place of each value that is not a finite depth above 0."""
    metres = np.nan_to_num(depth_m, nan=0, posinf=0, neginf=0).astype(np.float32, copy=False)
    return np.maximum(metres, 0, out=metres)


def depth_as_uint16_mm(depth_m: np.ndarray) -> np.ndarray:
    """``depth_m`` in millimetres, rounded in ``float32``; 0 for each value not a finite depth from 0 to 65.535 m."""
    millimetres = depth_as_float32_m(depth_m) * np.float32(1000)
    np.rint(millimetres, out=millimetres)
    millimetres[millimetres > np.iinfo(np.uint16).max] = 0
    return millimetres.astype(np.uint16)


USB_DEVICES_DIR = Path('/sys/bus/usb/devices')


class UsbAddress(NamedTuple):
    """The bus and the device number of a USB device. The kernel gives a new device number at each enumeration."""

    bus: int
    device: int


def usb_address(serial: int) -> UsbAddress | None:
    """The address of the USB device with the serial ``serial``, or None while the kernel shows no such device.

    The HID half of a ZED 2 or a ZED 2i carries the camera's serial number.
    """
    for serial_file in USB_DEVICES_DIR.glob('*/serial'):
        try:
            if serial_file.read_text().strip() != str(serial):
                continue
            device = serial_file.parent
            return UsbAddress(int((device / 'busnum').read_text()), int((device / 'devnum').read_text()))
        except OSError as e:
            # A device that leaves the bus during the read removes its files: ENOENT at the open, ENODEV at the read.
            if e.errno not in (errno.ENOENT, errno.ENODEV):
                raise
    return None


class SLCamera(pimm.ControlSystem):
    def __init__(
        self,
        serial_number: int | None = None,
        fps: int | None = None,
        view: Literal['left', 'right', 'side_by_side'] = 'left',
        resolution: Literal[
            'hd4k', 'qhdplus', 'hd2k', 'hd1080', 'hd1200', 'hd1536', 'hd720', 'svga', 'vga', 'auto'
        ] = 'auto',
        depth_mode: Literal[
            'none', 'performance', 'quality', 'ultra', 'neural_light', 'neural', 'neural_plus'
        ] = 'none',
        max_depth: float = 10,
        depth_format: Literal['uint8', 'uint16_mm', 'float32_m'] = 'uint8',
        depth_mask: bool = False,
        image_enhancement: bool = False,
        mono: bool = False,
    ):
        """
        StereoLabs camera driver.

        Args:
            fps: (int) Frames per second
            view: (sl.VIEW) View to use
            resolution: (sl.RESOLUTION) Resolution to use
            depth_mode: (sl.DEPTH_MODE) Depth mode to use. The SDK 5.4 calls 'performance', 'quality' and 'ultra'
                        deprecated.
            coordinate_units: (sl.UNIT) Coordinate units to use
            max_depth: (float) Maximum depth to use. The uint8 image writes this depth for NaN, +Inf and each larger
                        depth, and 0 for -Inf and each depth below 0. Only ``depth_format='uint8'`` uses it.
            depth_format: (DepthFormat) Type and unit of the depth image. The depth is on the pixel grid of the
                        rectified left view, which ``left_intrinsics`` describes. ``'uint16_mm'`` and ``'float32_m'``
                        need ``view='left'``, so that the frame and the depth image have the same pixels.
            depth_mask: (bool) If True, will also generate image with 0 set to NaNs pixels, and 1 set to valid pixels
            mono: (bool) Open a single-sensor camera (e.g. ZED X One) via ``sl.CameraOne``. Mono cameras
                  support only ``view='left'``, ``depth_mode='none'`` and no image enhancement.
        """
        super().__init__()
        # IMPORTANT: This control system may be spawned under multiprocessing "spawn".
        # Keep only plain-Python config on self so the instance is picklable; construct
        # pyzed objects inside `run()`.
        self._serial_number = serial_number
        self._fps = fps
        self._view_name = view
        self._resolution_name = resolution
        self._depth_mode_name = depth_mode
        self._image_enhancement = image_enhancement
        self._depth_format = DepthFormat(depth_format)
        if self._depth_format is not DepthFormat.UINT8 and view != 'left':
            raise ValueError(
                f'depth_format={depth_format!r} gives the depth of each pixel of the left view, and view is {view!r}. '
                'Set view="left".'
            )
        self._depth_mask_requested = depth_mask
        self._mono = mono

        self.max_depth = max_depth

        # Main frame channel (always present)
        self.frame: pimm.SignalEmitter = pimm.ControlSystemEmitter(self)
        self._frame_adapter = None  # Lazy init

        # Depth channels (always available for connection, but checked at runtime)
        self.depth: pimm.ControlSystemEmitter = pimm.ControlSystemEmitter(self)
        self._depth_adapter = None  # Lazy init

        self.depth_mask: pimm.ControlSystemEmitter = pimm.ControlSystemEmitter(self)
        self._depth_mask_adapter = None  # Lazy init

        # The rectified left view at the stream's resolution, sent at each open of a stereo camera
        self.left_intrinsics = pimm.ControlSystemEmitter[PinholeIntrinsics](self)

        self.ready = pimm.calls.ControlSystemHandler[None, None](self)
        # Releases the camera, reboots it and opens it again, where the SDK reboots the model
        self.recover = pimm.calls.ControlSystemHandler[None, RecoveryOutcome](self)
        # The camera a run holds open, the error it keeps until a ready call repairs the camera, and the time of
        # its last frame
        self._camera: sl.Camera | sl.CameraOne | None = None
        self._error: DeviceFault | None = None
        self._frame_at: float | None = None
        # The model that a stereo camera gave at its last open. None while no stereo camera has opened.
        self._model: sl.MODEL | None = None
        # The time of the first image of the current run of near-black images. None when the last image was not one.
        self._near_black_since: float | None = None
        # The hand-off time of the last frame sent. A recorder refuses a time that decreases.
        self._last_handoff_ns: int | None = None

    DEVICE_LIST_POLL_SEC = 0.5
    REBOOTED_CAMERA_MAX_POLLS = 60
    # A recover call waits at most this many polls for the rebooted camera to get a new USB address or leave the list.
    REBOOT_SEEN_MAX_POLLS = 20
    # A ready call reopens a camera whose last frame is older than this.
    STALE_FRAME_SEC = 1.0
    # A ready call grabs again after a torn frame, up to this many grabs.
    READY_GRABS = 3
    # A camera whose images stay near-black this long holds a camera error. Each open starts the count again.
    NEAR_BLACK_FAULT_SEC = 5.0

    @staticmethod
    def _is_listed(serial: int) -> bool:
        with device_open_lock():
            devices = sl.Camera.get_device_list()
        return any(device.serial_number == serial for device in devices)

    @staticmethod
    def _lost_by_the_sdk(error_code, serial: int) -> bool:
        return error_code == sl.ERROR_CODE.CAMERA_NOT_DETECTED or not SLCamera._is_listed(serial)

    @staticmethod
    def _reboot(serial: int, failure: str) -> None:
        """Reboot the camera over its HID half, with no replug.

        The SDK refuses the reboot for a model that does not support it, such as the ZED Mini, and while a process
        holds the camera open.
        """
        with device_open_lock():
            result = sl.Camera.reboot(serial)
        if result != sl.ERROR_CODE.SUCCESS:
            raise CameraOpenError(f'{failure}; the SDK did not reboot camera {serial}: {result}')

    @staticmethod
    def _wait_until_listed(serial: int, failure: str, should_stop: pimm.SignalReceiver) -> Iterator[pimm.Sleep]:
        for _ in range(SLCamera.REBOOTED_CAMERA_MAX_POLLS):
            if SLCamera._is_listed(serial):
                break
            if should_stop.value:
                raise CameraOpenError(f'{failure}; the world stopped before camera {serial} was listed again')
            yield pimm.Sleep(SLCamera.DEVICE_LIST_POLL_SEC)
        else:
            raise CameraOpenError(f'{failure}; camera {serial} is still not listed after its reboot')
        logger.info(f'Camera {serial} is listed again after its reboot')

    @staticmethod
    def _reboot_and_reopen(
        zed, init_params, serial: int, failure: str, should_stop: pimm.SignalReceiver
    ) -> Iterator[pimm.Sleep]:
        """Reboot the camera, wait until the SDK lists it again, and open it once."""
        logger.warning(f'The SDK cannot find camera {serial}; rebooting it')
        SLCamera._reboot(serial, failure)
        yield from SLCamera._wait_until_listed(serial, failure, should_stop)
        with device_open_lock():
            error_code = zed.open(init_params)
        if error_code != sl.ERROR_CODE.SUCCESS:
            raise CameraOpenError(f'Failed to open camera {serial} after its reboot: {error_code}')
        logger.info(f'Opened camera {serial} after its reboot')

    @staticmethod
    def _open_under_device_lock(
        zed, init_params, reboot_serial: int | None, should_stop: pimm.SignalReceiver
    ) -> Iterator[pimm.Sleep]:
        """Open the camera, retrying: the lock binds only openers that take it, so an open can still lose the bus.

        When the retries fail and the SDK cannot find the camera ``reboot_serial`` names, the camera is rebooted once
        and opened once more.
        """
        OPEN_ATTEMPTS = 3
        OPEN_RETRY_SEC = 1.0
        for attempt in range(1, OPEN_ATTEMPTS + 1):
            with device_open_lock():
                error_code = zed.open(init_params)
            if error_code == sl.ERROR_CODE.SUCCESS:
                return
            logger.error(f'Failed to open camera (attempt {attempt} of {OPEN_ATTEMPTS}): {error_code}')
            if attempt < OPEN_ATTEMPTS and not should_stop.value:
                yield pimm.Sleep(OPEN_RETRY_SEC)
                continue
            failure = f'Failed to open camera after {attempt} attempts: {error_code}'
            if should_stop.value or reboot_serial is None or not SLCamera._lost_by_the_sdk(error_code, reboot_serial):
                raise CameraOpenError(failure)
            yield from SLCamera._reboot_and_reopen(zed, init_params, reboot_serial, failure, should_stop)

    def _open_camera(self, should_stop: pimm.SignalReceiver) -> Generator[pimm.Sleep, None, 'sl.Camera | sl.CameraOne']:
        """Open a new camera object through the open path. Raise ``CameraOpenError`` when it does not open."""
        zed = sl.CameraOne() if self._mono else sl.Camera()
        # The serial `sl.Camera` lists and reboots. A mono camera is an `sl.CameraOne`, so it has none here.
        reboot_serial = None if self._mono else self._serial_number
        try:
            yield from self._open_under_device_lock(zed, self._init_params(), reboot_serial, should_stop)
        except CameraOpenError:
            zed.close()
            raise
        return zed

    def _hold(self, error: DeviceFault) -> DeviceFault:
        """Keep ``error`` until a ready call repairs the camera, and send it on each image channel in place of data.

        ``left_intrinsics`` keeps its last value: an error does not change the calibration of the camera.
        """
        logger.error('Camera %s holds an error until it is asked to be ready: %s', self._serial_number, error)
        self._error = error
        for emitter in (self.frame, self.depth, self.depth_mask):
            emitter.emit(error)
        return error

    def _open_or_hold(self, should_stop: pimm.SignalReceiver) -> Generator[pimm.Sleep, None, None]:
        """Open a new camera, keep its model and clear the error, or hold the error that the open path raises."""
        try:
            camera = yield from self._open_camera(should_stop)
        except CameraOpenError as e:
            self._hold(device_fault(e, FaultKind.CAMERA, f'Camera {self._serial_number} did not open: {e}'))
            return
        self._camera = camera
        # `sl.CameraOne` does not implement `get_camera_information`
        if not self._mono:
            information = camera.get_camera_information()
            self._model = information.camera_model
            self._send_left_intrinsics(information.camera_configuration)
        self._error = None
        self._near_black_since = None

    def _send_left_intrinsics(self, configuration: 'sl.CameraConfiguration') -> None:
        left, size = configuration.calibration_parameters.left_cam, configuration.resolution
        intrinsics = PinholeIntrinsics(size.width, size.height, left.fx, left.fy, left.cx, left.cy)
        logger.info('Camera %s sends its rectified left view with %s', self._serial_number, intrinsics)
        self.left_intrinsics.emit(intrinsics)

    def _grab_until_not_torn(self, clock: pimm.Clock) -> GrabOutcome:
        outcome = self._grab_frame(clock)
        for _ in range(self.READY_GRABS - 1):
            if outcome is not GrabOutcome.TORN:
                break
            outcome = self._grab_frame(clock)
        return outcome

    def _sends_recent_frames(self, clock: pimm.Clock) -> bool:
        return (
            self._error is None and self._frame_at is not None and clock.now() - self._frame_at <= self.STALE_FRAME_SEC
        )

    def _release(self) -> None:
        if self._camera is not None:
            self._camera.close()
            self._camera = None

    def _open_until_frame(
        self, clock: pimm.Clock, should_stop: pimm.SignalReceiver
    ) -> Generator[pimm.Sleep, None, DeviceFault | None]:
        """Open a new camera and grab. None once it sends a frame, else the error that it holds."""
        yield from self._open_or_hold(should_stop)
        if self._error is None and self._grab_until_not_torn(clock) is GrabOutcome.SENT:
            return None
        if self._error is not None:
            return self._error
        return self._hold(DeviceFault(f'Camera {self._serial_number} opened and sent no frame', FaultKind.CAMERA))

    def _make_ready(
        self, call: pimm.calls.Call[None, None], clock: pimm.Clock, should_stop: pimm.SignalReceiver
    ) -> Generator[pimm.Sleep, None, None]:
        """Answer ``call`` at once while the last frame is recent.

        Otherwise reopen the camera, and answer once it sends a frame, or with the error that it holds.
        """
        if self._sends_recent_frames(clock):
            call.set_result(None)
            return
        logger.info('Reopening camera %s to make it ready', self._serial_number)
        self._release()
        error = yield from self._open_until_frame(clock, should_stop)
        if error is None:
            call.set_result(None)
        else:
            call.set_exception(error)

    @staticmethod
    def _listed_model(serial: int) -> 'sl.MODEL | None':
        """The model of the camera ``serial``, or None while the SDK does not list it."""
        with device_open_lock():
            devices = sl.Camera.get_device_list()
        return next((device.camera_model for device in devices if device.serial_number == serial), None)

    def _rebootable_serial(self) -> int | None:
        """The serial number of a ZED 2 or a ZED 2i, or of a camera that has not opened and that the SDK does not list.

        None for any other camera.
        """
        if self._mono or self._serial_number is None:
            return None
        # The SDK before 5.4 leaves a camera that a process holds open out of the device list.
        model = self._model if self._model is not None else self._listed_model(self._serial_number)
        return self._serial_number if model is None or model in (sl.MODEL.ZED2, sl.MODEL.ZED2i) else None

    @staticmethod
    def _wait_until_reenumerated_or_unlisted(
        serial: int, address: UsbAddress | None, failure: str, should_stop: pimm.SignalReceiver
    ) -> Iterator[pimm.Sleep]:
        """Wait until the camera is on the USB bus at an address other than ``address``, or the SDK does not list it.

        A rebooted camera is off the bus for about a second, which a poll can miss. Its new address stays.
        While it is off the bus, the SDK can still list it.
        """
        for _ in range(SLCamera.REBOOT_SEEN_MAX_POLLS):
            current = usb_address(serial)
            if should_stop.value or current not in (None, address) or not SLCamera._is_listed(serial):
                return
            yield pimm.Sleep(SLCamera.DEVICE_LIST_POLL_SEC)
        raise CameraOpenError(f'{failure}; camera {serial} got no new USB address and stayed on the device list')

    def _release_and_reboot(
        self, serial: int, should_stop: pimm.SignalReceiver
    ) -> Generator[pimm.Sleep, None, CameraOpenError | None]:
        """Close the camera, reboot it, and wait until the SDK lists it again. None once listed, else the error."""
        logger.warning('A recover call releases camera %s to reboot it', serial)
        self._release()
        failure = f'A recover call asked to reboot camera {serial}'
        try:
            address = usb_address(serial)
            self._reboot(serial, failure)
            yield from self._wait_until_reenumerated_or_unlisted(serial, address, failure, should_stop)
            yield from self._wait_until_listed(serial, failure, should_stop)
        except CameraOpenError as e:
            logger.error('%s', e)
            return e
        return None

    def _recover(
        self, call: pimm.calls.Call[None, RecoveryOutcome], clock: pimm.Clock, should_stop: pimm.SignalReceiver
    ) -> Generator[pimm.Sleep, None, None]:
        """Release, reboot and reopen a camera that the SDK reboots, and answer once it sends a frame.

        Leave any other camera as it is, and answer CLEARED while its last frame is recent.
        """
        serial = self._rebootable_serial()
        if serial is None:
            sends = self._sends_recent_frames(clock)
            if not sends:
                logger.error('Camera %s sends no frames, and a recover call does not reboot it', self._serial_number)
            call.set_result(RecoveryOutcome.CLEARED if sends else RecoveryOutcome.NOT_CLEARED)
            return
        reboot_error = yield from self._release_and_reboot(serial, should_stop)
        error = yield from self._open_until_frame(clock, should_stop)
        if error is None:
            call.set_result(RecoveryOutcome.CLEARED if reboot_error is None else RecoveryOutcome.NOT_CLEARED)
        else:
            call.set_exception(error)

    def _init_params(self):
        init_params = sl.InitParametersOne() if self._mono else sl.InitParameters()
        init_params.camera_resolution = getattr(sl.RESOLUTION, self._resolution_name.upper())
        if self._fps is not None:
            init_params.camera_fps = self._fps
        if self._serial_number is not None:
            init_params.set_from_serial_number(self._serial_number)
        init_params.coordinate_units = sl.UNIT.METER
        init_params.sdk_verbose = 1
        init_params.async_grab_camera_recovery = True
        if not self._mono:
            init_params.depth_mode = self._depth_mode
            init_params.enable_image_enhancement = self._image_enhancement
        return init_params

    def _frame_time(self, camera, capture_ns: int) -> pimm.Time:
        """The capture time ``capture_ns`` and the hand-off time now, both on the camera's clock.

        The hand-off time reads the host clock, which a clock correction can step back. It then stays 1 ns after the
        last hand-off until the host clock passes it again.
        """
        handoff_ns = camera.get_timestamp(sl.TIME_REFERENCE.CURRENT).get_nanoseconds()
        if self._last_handoff_ns is not None:
            handoff_ns = max(handoff_ns, self._last_handoff_ns + 1)
        self._last_handoff_ns = handoff_ns
        return pimm.Time(**{CAPTURE_TIME: capture_ns, HANDOFF_TIME: handoff_ns})

    def _emit_depth(self, zed, capture_ns: int) -> None:
        depth = sl.Mat()
        if zed.retrieve_measure(depth, sl.MEASURE.DEPTH) != sl.ERROR_CODE.SUCCESS:
            return
        depth_data = depth.get_data()

        # Process and emit depth mask if connected
        if self.depth_mask.num_bound > 0:
            depth_mask = np.nan_to_num(depth_data, nan=0, posinf=0, neginf=0)
            depth_mask[depth_mask != 0] = 255

            self._depth_mask_adapter = NumpySMAdapter.lazy_init(
                depth_mask.astype(np.uint8)[..., np.newaxis], self._depth_mask_adapter
            )
            self.depth_mask.emit(self._depth_mask_adapter, time=self._frame_time(zed, capture_ns))

        # Process and emit depth if connected
        if self.depth.num_bound > 0:
            match self._depth_format:
                case DepthFormat.UINT8:
                    depth_image = depth_as_uint8(depth_data, self.max_depth)
                case DepthFormat.UINT16_MM:
                    depth_image = depth_as_uint16_mm(depth_data)
                case DepthFormat.FLOAT32_M:
                    depth_image = depth_as_float32_m(depth_data)

            self._depth_adapter = NumpySMAdapter.lazy_init(depth_image[..., np.newaxis], self._depth_adapter)
            self.depth.emit(self._depth_adapter, time=self._frame_time(zed, capture_ns))

    @property
    def _view(self):
        return getattr(sl.VIEW, self._view_name.upper())

    @property
    def _depth_mode(self):
        return getattr(sl.DEPTH_MODE, self._depth_mode_name.upper())

    def _grab_frame(self, clock: pimm.Clock) -> GrabOutcome:
        """Grab and send one frame. Hold the error when the grab fails or the images stay near-black, and drop a torn
        frame."""
        camera = self._camera
        assert camera is not None, 'a camera that holds no error is open'
        result = camera.grab()
        if result != sl.ERROR_CODE.SUCCESS:
            self._hold(DeviceFault(f'Camera {self._serial_number} is lost: {result}', FaultKind.CAMERA))
            return GrabOutcome.LOST
        image = sl.Mat()
        # A USB stereo camera that loses data in one frame can send the next frame with zeros at the start of its raw
        # buffer and the rest shifted. The SDK accepts that frame, and its image validity check does not flag it.
        if not self._mono:
            if camera.retrieve_image(image, sl.VIEW.LEFT_UNRECTIFIED) != sl.ERROR_CODE.SUCCESS:
                return GrabOutcome.NO_IMAGE
            if starts_with_zero_fill(image.get_data()):
                logger.warning('Camera %s sent a torn frame; dropping it', self._serial_number)
                return GrabOutcome.TORN
        capture_ns = camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        if camera.retrieve_image(image, self._view) != sl.ERROR_CODE.SUCCESS:
            return GrabOutcome.NO_IMAGE
        bgra = image.get_data()
        now = clock.now()
        if not is_near_black(bgra):
            self._near_black_since = None
        elif self._near_black_since is None:
            self._near_black_since = now
        elif now - self._near_black_since >= self.NEAR_BLACK_FAULT_SEC:
            message = f'Camera {self._serial_number} sent near-black images for {self.NEAR_BLACK_FAULT_SEC:g} s'
            self._hold(DeviceFault(message, FaultKind.CAMERA))
            return GrabOutcome.NEAR_BLACK
        # The images are in BGRA format, convert to RGB
        np_image = bgra[:, :, [2, 1, 0]]

        # Emit main frame (either single view or side-by-side)
        # Note: For side-by-side, we emit the full (H, W*2, 3) image
        # Consumer is responsible for splitting if needed
        self._frame_adapter = NumpySMAdapter.lazy_init(np_image, self._frame_adapter)
        self.frame.emit(self._frame_adapter, time=self._frame_time(camera, capture_ns))
        self._frame_at = clock.now()

        # Only retrieve depth data if depth is enabled and at least one depth channel is connected
        if self._depth_mode != sl.DEPTH_MODE.NONE and (self.depth.num_bound > 0 or self.depth_mask.num_bound > 0):
            self._emit_depth(camera, capture_ns)
        return GrabOutcome.SENT

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Sleep]:
        fps_counter = pimm.utils.RateCounter('Camera')

        if self._mono and (self._view_name != 'left' or self._depth_mode_name != 'none' or self._image_enhancement):
            raise RuntimeError('mono cameras support only view="left", depth_mode="none" and no image enhancement')

        if self._mono and self.left_intrinsics.num_bound > 0:
            raise RuntimeError('left_intrinsics channel is connected but a mono camera sends no intrinsics.')

        depth_mask_enabled = self._depth_mode != sl.DEPTH_MODE.NONE and self._depth_mask_requested

        # Runtime validation: check if depth channels are connected but not enabled
        if self.depth.num_bound > 0 and self._depth_mode == sl.DEPTH_MODE.NONE:
            raise RuntimeError(
                'depth channel is connected but depth_mode is "none". '
                'Set depth_mode to a mode other than "none" to enable depth.'
            )

        if self.depth_mask.num_bound > 0 and not depth_mask_enabled:
            raise RuntimeError(
                'depth_mask channel is connected but depth_mask parameter is False. '
                'Set depth_mask=True to enable depth mask output.'
            )

        yield from self._open_or_hold(should_stop)
        while not should_stop.value:
            # Grab first, so a ready call asked while the camera opened finds the frame that open gave.
            if self._error is None:
                self._grab_frame(clock)
                fps_counter.tick()
            for call in self.ready.incoming():
                yield from self._make_ready(call, clock, should_stop)
            for call in self.recover.incoming():
                yield from self._recover(call, clock, should_stop)
            yield pimm.Sleep(0.01)
        if self._camera is not None:
            self._camera.close()
