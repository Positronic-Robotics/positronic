import logging
import os
from collections.abc import Generator, Iterator
from enum import Enum, auto
from typing import Any, Literal, get_args

import numpy as np

import pimm
from pimm.shared_memory import NumpySMAdapter
from positronic import keys
from positronic.drivers import vendor_import
from positronic.drivers.camera import (
    BASELINE,
    CAMERA_MATRIX,
    CAPTURE_TIME,
    EYE_SIZE,
    HANDOFF_TIME,
    RIGHT_SIZE,
    CameraFrame,
    OpenMetaSource,
    StereoSource,
    ZedDriver,
)
from positronic.drivers.camera.device_open_lock import device_open_lock
from positronic.drivers.camera.usb import UsbAddress, usb_address
from positronic.drivers.camera.zed_shifted_rows import unshifted_rows
from positronic.drivers.faults import DeviceFault, FaultKind, device_fault
from positronic.drivers.utils import RecoveryOutcome

# With no calibration file of a camera on the host, the SDK downloads the factory calibration before it reads the
# calibration that the camera stores. A value set in the environment wins.
os.environ.setdefault('ZED_SDK_CALIB_PREFER_DOWNLOAD', '1')

with vendor_import('pyzed', 'ZED camera support', platforms=('linux',)):
    import pyzed.sl as sl

logger = logging.getLogger(__name__)


class CameraOpenError(RuntimeError):
    """The SDK did not open the camera."""


class GrabOutcome(Enum):
    """What one grab of the camera did."""

    SENT = auto()
    NO_IMAGE = auto()  # the grab succeeded, and the SDK gave no image
    TORN = auto()  # the grab succeeded, and the image starts with zero fill or its last rows are shifted
    LOST = auto()  # the grab failed, and the camera holds the error
    NEAR_BLACK = auto()  # the images stayed near-black too long, and the camera holds the error


# The BGR colour that the SDK gives a raw YUV pixel of zeros. A real pixel comes near it only at full chroma, and a
# black pixel is (0, 0, 0).
ZERO_FILL_BGR = (0, 135, 0)


def starts_with_zero_fill(raw_bgra: np.ndarray) -> bool:
    """Whether all of row 0 of an unrectified BGRA image has the zero fill colour."""
    return bool(np.all(raw_bgra[0, :, :3] == ZERO_FILL_BGR))


# A ZED can keep sending images near 6 or 20 of 255 with no error from the SDK. A dim real view reads near 50. The view
# of a good wrist camera in a dark bin can read near 19.
NEAR_BLACK_MEAN_LEVEL = 32


def is_near_black(bgra: np.ndarray) -> bool:
    """Whether the mean colour level of every 8th pixel of every 8th row is below ``NEAR_BLACK_MEAN_LEVEL``."""
    return bool(bgra[::8, ::8, :3].mean() < NEAR_BLACK_MEAN_LEVEL)


# The depth modes of the ZED SDK (`sl.DEPTH_MODE`), by lower-case name.
DepthModeName = Literal['none', 'performance', 'quality', 'ultra', 'neural_light', 'neural', 'neural_plus']
MAX_UINT16_DEPTH_M = np.iinfo(np.uint16).max / 1000


class SLCamera(pimm.ControlSystem, OpenMetaSource, StereoSource):
    def __init__(
        self,
        serial_number: int | None = None,
        fps: int | None = None,
        view: Literal['left', 'right', 'side_by_side'] = 'left',
        resolution: Literal[
            'hd4k', 'qhdplus', 'hd2k', 'hd1080', 'hd1200', 'hd1536', 'hd720', 'svga', 'vga', 'auto'
        ] = 'auto',
        depth_mode: DepthModeName = 'none',
        max_depth: float = 10,
        depth_size: tuple[int, int] | None = None,
        depth_every: int = 1,
        depth_step_mm: int = 1,
        depth_mask: bool = False,
        right_size: tuple[int, int] | None = None,
        image_enhancement: bool = False,
        mono: bool = False,
        model: str | None = None,
        scene_can_be_dark: bool = False,
    ):
        """
        StereoLabs camera driver.

        Args:
            fps: (int) Frames per second
            view: (sl.VIEW) View to use
            resolution: (sl.RESOLUTION) Resolution to use
            depth_mode: (sl.DEPTH_MODE) Depth mode to use, by its lower-case name
            coordinate_units: (sl.UNIT) Coordinate units to use
            max_depth: (float) The farthest depth in metres, at most 65.535. The ``depth`` channel sends uint16
                        millimetres: a farther depth and +Inf read max_depth, and NaN (no depth) and -Inf read 0.
            depth_size: (width, height) of the ``depth`` and ``depth_mask`` images. The SDK resizes them on the GPU.
                        None keeps the camera resolution.
            depth_every: The SDK computes depth on every Nth frame only, and the depth channels send those frames.
            depth_step_mm: The ``depth`` channel rounds each depth to a multiple of this step, so the error is at most
                        half the step. A measured depth reads at least one step, so 0 means only no depth. At most
                        max_depth in millimetres.
            depth_mask: (bool) If True, will also generate image with 0 set to NaNs pixels, and 1 set to valid pixels
            right_size: (width, height) of the rectified right view that each frame also carries. Each frame is then
                        a ``CameraFrame`` that holds the left view and, as the output ``keys.RIGHT_VIEW``, the right
                        view of one grab. The SDK resizes the right view on the GPU. None sends the left view alone. A
                        grab whose right view the SDK does not give sends no frame, and still sends its ``stereo`` pair.
                        The SDK gives the right view on each grab and does not wait for a teleop session to ask for the
                        ``stereo`` pair.
            mono: (bool) Open a single-sensor camera (e.g. ZED X One) via ``sl.CameraOne``. Mono cameras
                  support only ``view='left'``, ``depth_mode='none'``, no image enhancement and no bound ``stereo``.
            model: The model of the camera that the meta names. None names no model.
            scene_can_be_dark: Whether a good camera can see a dark scene for longer than ``NEAR_BLACK_FAULT_SEC``,
                        as on a wrist. Near-black images then give a camera error only until the first image of each
                        open that is not near-black.
        """
        super().__init__()
        if depth_mode not in get_args(DepthModeName):
            raise ValueError(f'depth_mode is {depth_mode!r}. Set it to one of {", ".join(get_args(DepthModeName))}.')
        if not 0 < max_depth <= MAX_UINT16_DEPTH_M:
            raise ValueError(f'max_depth is {max_depth} m. Set it above 0 and at most {MAX_UINT16_DEPTH_M} m.')
        if depth_size is not None and min(depth_size) < 1:
            raise ValueError(f'depth_size is {depth_size}. Set a width and a height of at least 1 pixel.')
        if depth_every < 1 or depth_step_mm < 1:
            raise ValueError(f'depth_every is {depth_every}, depth_step_mm is {depth_step_mm}. Set each to 1 or more.')
        if right_size is not None and min(right_size) < 1:
            raise ValueError(f'right_size is {right_size}. Set a width and a height of at least 1 pixel.')
        if right_size is not None and (view != 'left' or mono):
            raise ValueError(f'right_size needs a stereo camera that sends the left view, not {view!r}.')
        if depth_step_mm > round(max_depth * 1000):
            raise ValueError(
                f'depth_step_mm is {depth_step_mm}, more than max_depth ({max_depth} m). '
                f'Set it to at most {round(max_depth * 1000)}.'
            )
        # IMPORTANT: This control system may be spawned under multiprocessing "spawn".
        # Keep only plain-Python config on self so the instance is picklable; construct
        # pyzed objects inside `run()`.
        self._serial_number = serial_number
        self._fps = fps
        self._view_name = view
        self._resolution_name = resolution
        self._depth_mode_name = depth_mode
        self._image_enhancement = image_enhancement
        self._depth_mask_requested = depth_mask
        self._mono = mono
        self._model_name = model
        self._scene_can_be_dark = scene_can_be_dark

        self.max_depth = max_depth
        self._depth_size = depth_size
        self._depth_every = depth_every
        self._depth_step_mm = depth_step_mm
        self._right_size = right_size
        # The grabs of this driver, to pick the frames that get depth
        self._grabs = 0

        # Main frame channel (always present)
        self.frame: pimm.SignalEmitter = pimm.ControlSystemEmitter(self)
        self._frame_adapter = None  # Lazy init
        self._camera_frame: CameraFrame | None = None

        # Depth channels (always available for connection, but checked at runtime)
        self.depth: pimm.ControlSystemEmitter = pimm.ControlSystemEmitter(self)
        self._depth_adapter = None  # Lazy init

        self.depth_mask: pimm.ControlSystemEmitter = pimm.ControlSystemEmitter(self)
        self._depth_mask_adapter = None  # Lazy init

        # Both rectified views side by side, the left view on the left. The SDK gives them only while `stereo` is
        # bound and `stereo_on` is on.
        self.stereo: pimm.ControlSystemEmitter = pimm.ControlSystemEmitter(self)
        self._stereo_adapter: NumpySMAdapter | None = None
        self.stereo_on = pimm.DefaultingReceiver[bool](self, default=False)

        # The `CAMERA_MATRIX` and the `BASELINE` that the SDK gives at each open of a stereo camera that sends the left
        # or the right view
        self.open_meta = pimm.ControlSystemEmitter[dict[str, Any]](self)
        # The `CAMERA_MATRIX` and the `EYE_SIZE` of the left eye of `stereo` that the SDK gives at each open of a stereo
        # camera
        self.stereo_meta = pimm.ControlSystemEmitter[dict[str, Any]](self)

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
        # Whether images that stay near-black are a camera error now
        self._near_black_is_fault = True
        # The hand-off time of the last frame sent. A recorder refuses a time that decreases.
        self._last_handoff_ns: int | None = None
        # The `unshifted_rows` of the last frame with no zero fill
        self._last_rows: np.ndarray | None = None
        # The side-by-side retrieves in a row that failed
        self._stereo_failures = 0

    @property
    def meta(self) -> dict[str, Any]:
        """The model of this camera and the settings that it opens with, as JSON values. For the resolution `auto` and
        the frame rate None, the ZED SDK picks the value. The ZED SDK rectifies with its own calibration."""
        return {
            'driver': ZedDriver.SDK.value,
            'model': self._model_name,
            'serial': self._serial_number,
            'resolution': self._resolution_name,
            'fps': self._fps,
            'view': self._view_name,
            'image_enhancement': self._image_enhancement,
            'mono': self._mono,
            'depth_mode': self._depth_mode_name,
            'max_depth': self.max_depth,
            'depth_size': None if self._depth_size is None else list(self._depth_size),
            'depth_every': self._depth_every,
            'depth_step_mm': self._depth_step_mm,
            'depth_mask': self._depth_mask_requested,
            RIGHT_SIZE: None if self._right_size is None else list(self._right_size),
        }

    DEVICE_LIST_POLL_SEC = 0.5
    REBOOTED_CAMERA_MAX_POLLS = 60
    # A recover call waits at most this many polls for the rebooted camera to get a new USB address or leave the list.
    REBOOT_SEEN_MAX_POLLS = 20
    # A ready call reopens a camera whose last frame is older than this.
    STALE_FRAME_SEC = 1.0
    # A ready call grabs again after a torn frame, up to this many grabs.
    READY_GRABS = 3
    # A camera whose images stay near-black this long holds a camera error, within the limit that `scene_can_be_dark`
    # sets. Each open starts the count again.
    NEAR_BLACK_FAULT_SEC = 5.0
    # While the side-by-side retrieves fail, the driver logs the first failure and then each this many failures.
    STEREO_FAILURE_LOG_EVERY = 150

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
        """Keep ``error`` until a ready call repairs the camera, and send it on every channel in place of data."""
        logger.error('Camera %s holds an error until it is asked to be ready: %s', self._serial_number, error)
        self._error = error
        for emitter in (self.frame, self.depth, self.depth_mask, self.stereo):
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
            calibration = information.camera_configuration.calibration_parameters
            if self._view_name != 'side_by_side':
                lens = calibration.left_cam if self._view_name == 'left' else calibration.right_cam
                self.open_meta.emit({
                    CAMERA_MATRIX: self._camera_matrix(lens),
                    BASELINE: calibration.get_camera_baseline(),
                })
            left = calibration.left_cam
            eye_size = [left.image_size.width, left.image_size.height]
            self.stereo_meta.emit({CAMERA_MATRIX: self._camera_matrix(left), EYE_SIZE: eye_size})
        self._error = None
        self._near_black_since = None
        self._near_black_is_fault = True

    @staticmethod
    def _camera_matrix(lens: 'sl.CameraParameters') -> list[list[float]]:
        """The camera matrix of the rectified image of ``lens``, as the SDK calibrated it at this open."""
        return [[lens.fx, 0.0, lens.cx], [0.0, lens.fy, lens.cy], [0.0, 0.0, 1.0]]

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

    @staticmethod
    def depth_millimetres(depth: np.ndarray, max_depth: float, step_mm: int = 1) -> np.ndarray:
        """The SDK's depth in metres as uint16 millimetres, rounded to a multiple of ``step_mm`` and at most
        ``max_depth``.

        NaN (no depth) and -inf (nearer than the range) read 0. A measured depth reads at least ``step_mm``. +inf
        (past the range) and a depth at or past ``max_depth`` read ``max_depth``.
        """
        max_mm = round(max_depth * 1000)
        clipped = np.nan_to_num(depth, nan=0, posinf=max_depth, neginf=0).clip(0, max_depth)
        rounded = np.rint(clipped * (1000 / step_mm)) * step_mm
        measured = np.where(clipped > 0, np.clip(rounded, step_mm, max_mm), 0)
        return np.where(clipped >= max_depth, max_mm, measured).astype(np.uint16)

    def _emit_depth(self, zed, capture_ns: int) -> None:
        depth = sl.Mat()
        size = sl.Resolution(0, 0) if self._depth_size is None else sl.Resolution(*self._depth_size)
        if zed.retrieve_measure(depth, sl.MEASURE.DEPTH, sl.MEM.CPU, size) != sl.ERROR_CODE.SUCCESS:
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
            millimetres = SLCamera.depth_millimetres(depth_data, self.max_depth, self._depth_step_mm)
            self._depth_adapter = NumpySMAdapter.lazy_init(millimetres, self._depth_adapter)
            self.depth.emit(self._depth_adapter, time=self._frame_time(zed, capture_ns))

    @property
    def _view(self):
        return getattr(sl.VIEW, self._view_name.upper())

    @property
    def _depth_mode(self):
        return getattr(sl.DEPTH_MODE, self._depth_mode_name.upper())

    def _emit_stereo(self, camera: 'sl.Camera', capture_ns: int) -> None:
        pair = sl.Mat()
        result = camera.retrieve_image(pair, sl.VIEW.SIDE_BY_SIDE)
        if result != sl.ERROR_CODE.SUCCESS:
            # `frame` and the depth of this grab went out, so the camera keeps running and only this pair is lost
            if self._stereo_failures % self.STEREO_FAILURE_LOG_EVERY == 0:
                logger.error(
                    'Camera %s gave no side-by-side image (%d in a row): %s',
                    self._serial_number,
                    self._stereo_failures + 1,
                    result,
                )
            self._stereo_failures += 1
            return
        if self._stereo_failures > 0:
            logger.info(
                'Camera %s gives side-by-side images again after %d failures',
                self._serial_number,
                self._stereo_failures,
            )
            self._stereo_failures = 0
        self._stereo_adapter = NumpySMAdapter.lazy_init(pair.get_data()[:, :, [2, 1, 0]], self._stereo_adapter)
        self.stereo.emit(self._stereo_adapter, time=self._frame_time(camera, capture_ns))

    def _frame_with_right_view(
        self, camera: 'sl.Camera', left: np.ndarray, right_size: tuple[int, int]
    ) -> CameraFrame | None:
        """The frame of the grab with the ``left`` view and the rectified right view in RGB at ``right_size``, or None
        where the SDK gives no right view."""
        right, size = sl.Mat(), sl.Resolution(*right_size)
        if (result := camera.retrieve_image(right, sl.VIEW.RIGHT, sl.MEM.CPU, size)) != sl.ERROR_CODE.SUCCESS:
            logger.error('Camera %s gave no right view of a frame: %s. It sends no frame.', self._serial_number, result)
            return None
        rgb = right.get_data()[:, :, [2, 1, 0]]
        self._camera_frame = CameraFrame.lazy_init_outputs(left, {keys.RIGHT_VIEW: rgb}, self._camera_frame)
        return self._camera_frame

    def _grab_frame(self, clock: pimm.Clock) -> GrabOutcome:
        """Grab and send one frame. Hold the error when the grab fails or the images stay near-black, and drop a torn
        frame."""
        camera = self._camera
        assert camera is not None, 'a camera that holds no error is open'
        depth_bound = self.depth.num_bound > 0 or self.depth_mask.num_bound > 0
        runtime = sl.RuntimeParameters()
        runtime.enable_depth = (
            self._depth_mode != sl.DEPTH_MODE.NONE and depth_bound and self._grabs % self._depth_every == 0
        )
        self._grabs += 1
        # `sl.CameraOne.grab` takes no runtime parameters
        result = camera.grab() if self._mono else camera.grab(runtime)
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
            green = image.get_data()[:, :, 1]
            self._last_rows = unshifted_rows(green, self._last_rows)
            if self._last_rows is None:
                logger.warning('Camera %s sent a frame with shifted rows; dropping it', self._serial_number)
                return GrabOutcome.TORN
        capture_ns = camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        if camera.retrieve_image(image, self._view) != sl.ERROR_CODE.SUCCESS:
            return GrabOutcome.NO_IMAGE
        bgra = image.get_data()
        now = clock.now()
        if not is_near_black(bgra):
            self._near_black_since = None
            self._near_black_is_fault = not self._scene_can_be_dark
        elif self._near_black_since is None:
            self._near_black_since = now
        elif self._near_black_is_fault and now - self._near_black_since >= self.NEAR_BLACK_FAULT_SEC:
            message = f'Camera {self._serial_number} sent near-black images for {self.NEAR_BLACK_FAULT_SEC:g} s'
            self._hold(DeviceFault(message, FaultKind.CAMERA))
            return GrabOutcome.NEAR_BLACK
        # The images are in BGRA format, convert to RGB
        np_image = bgra[:, :, [2, 1, 0]]

        # Emit main frame (either single view or side-by-side)
        # Note: For side-by-side, we emit the full (H, W*2, 3) image
        # Consumer is responsible for splitting if needed
        if self._right_size is None:
            frame = self._frame_adapter = NumpySMAdapter.lazy_init(np_image, self._frame_adapter)
        else:
            frame = self._frame_with_right_view(camera, np_image, self._right_size)
        if frame is not None:
            self.frame.emit(frame, time=self._frame_time(camera, capture_ns))
            self._frame_at = clock.now()
            if runtime.enable_depth:
                self._emit_depth(camera, capture_ns)
        if self.stereo.num_bound > 0 and self.stereo_on.value:
            self._emit_stereo(camera, capture_ns)
        return GrabOutcome.NO_IMAGE if frame is None else GrabOutcome.SENT

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Sleep]:
        fps_counter = pimm.utils.RateCounter('Camera')

        if self._mono and (
            self._view_name != 'left'
            or self._depth_mode_name != 'none'
            or self._image_enhancement
            or self.stereo.num_bound > 0
        ):
            raise RuntimeError(
                'mono cameras support only view="left", depth_mode="none", no image enhancement and no stereo channel'
            )

        depth_mask_enabled = self._depth_mode != sl.DEPTH_MODE.NONE and self._depth_mask_requested

        # Runtime validation: check if depth channels are connected but not enabled
        if self.depth.num_bound > 0 and self._depth_mode == sl.DEPTH_MODE.NONE:
            modes = ', '.join(mode for mode in get_args(DepthModeName) if mode != 'none')
            raise RuntimeError(
                'depth channel is connected but depth_mode is "none". '
                f'Set depth_mode to one of {modes} to enable depth.'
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
