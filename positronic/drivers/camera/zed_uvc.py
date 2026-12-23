import errno
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import TypeAdapter

import pimm
from pimm.shared_memory import NumpySMAdapter
from positronic import keys
from positronic.drivers.camera import (
    CAMERA_MATRIX,
    EYE_SIZE,
    CameraFrame,
    StereoSource,
    ZedDriver,
    scaled_camera_matrix,
)
from positronic.drivers.camera.linux_video import (
    # `linux_video` takes these from `linuxpy`, which the type check venv does not install.
    BufferFlag,  # pyright: ignore[reportAttributeAccessIssue]
    Device,  # pyright: ignore[reportAttributeAccessIssue]
    Frame,  # pyright: ignore[reportAttributeAccessIssue]
    PixelFormat,  # pyright: ignore[reportAttributeAccessIssue]
    V4l2Camera,
    _Stream,
)
from positronic.drivers.camera.usb import (
    device_with_serial,
    devices_of_vendor,
    parent_device,
    port_peer,
    product_id,
    vendor_id,
)
from positronic.drivers.camera.zed_calibration import (
    BORDER_RGB,
    BT601_FULL,
    DEFAULT_RECTIFICATION,
    SDK_CALIBRATION_DIR,
    Array,
    Eye,
    Rectification,
    Resolution,
    StereoCalibration,
    YuvToRgb,
    calibration_file,
    read_calibration,
    rectification_maps,
    rectified,
    yuyv_to_yuv,
)
from positronic.drivers.camera.zed_isp import GAMMA_PRESETS, ZedRegisters
from positronic.drivers.camera.zed_shifted_rows import unshifted_rows
from positronic.drivers.faults import DeviceFault

logger = logging.getLogger(__name__)

STEREOLABS_VENDOR_ID = '2b03'
# The product ids of the HID half and the video half of the ZED Mini, the ZED 2 and the ZED 2i
ZED_PRODUCT_IDS = {('f681', 'f682'), ('f781', 'f780'), ('f881', 'f880')}

# The image settings that the ZED SDK documents as its defaults, as V4L2 controls. A camera keeps the values of the
# last open. The SDK sharpens on the host (`SDK_SHARPENING`) and keeps the sharpness of the camera at 0.
# A ZED powers on with automatic hue, and uvcvideo refuses a hue write while it is on: it goes off first.
ZED_SDK_IMAGE_SETTINGS: tuple[tuple[str | int, int], ...] = (
    ('brightness', 4),
    ('contrast', 4),
    ('saturation', 4),
    ('hue_automatic', 0),
    ('hue', 0),
    ('sharpness', 0),
    ('white_balance_automatic', 1),
)
# The SDK's default gamma. A camera powers on with a linear tone curve.
SDK_GAMMA_PRESET = 8
# The SDK sharpens R, G and B on the host. At its default sharpness 4, its kernel has 1 + 4 times this at the centre
# and minus this at each of the 4 neighbours.
SDK_SHARPENING = 0.5
# With 2 buffers, a loaded host lost a quarter of the frames of a ZED 2i at 2560x720 and 30 fps.
ZED_BUFFERS = 8


def _capture_node(video_device: Path) -> Path | None:
    """The capture node of a UVC device: of its two nodes, the one with index 0. The other sends metadata."""
    for node in sorted(video_device.glob('*/video4linux/video*')):
        if (node / 'index').read_text().strip() == '0':
            return Path('/dev') / node.name
    return None


def _peer_capture_node(device: Path) -> Path | None:
    """The capture node of the Stereolabs device on the SuperSpeed peer port of ``device``, or of a hub above it."""
    current: Path | None = device
    while current is not None:
        peer = port_peer(current)
        if peer is not None and vendor_id(peer) == STEREOLABS_VENDOR_ID and (node := _capture_node(peer)):
            return node
        current = parent_device(current)
    return None


def _stored_serial(node: Path) -> int:
    """The serial number in the flash memory of the ZED at the capture node ``node``."""
    fd = os.open(node, os.O_RDWR | os.O_NONBLOCK)
    try:
        return ZedRegisters(fd).stored_serial()
    finally:
        os.close(fd)


def video_node(serial: int) -> Path:
    """The capture node of the ZED with the serial ``serial``. Raises ``OSError`` while the kernel shows none.

    The HID half of a ZED carries the serial, and the video half does not. The video half is the SuperSpeed peer of
    the HID half, or of the hub inside the camera above the HID half. Without a peer, it is the video half that stores
    the serial in its flash memory, of those that are no HID half's peer. Those of the camera's model are read first.
    """
    hid = device_with_serial(str(serial))
    if hid is None:
        raise OSError(errno.ENODEV, f'No ZED with serial {serial} on the USB bus')
    # rules-allow: second-source — the peer link needs no open of a camera, so the stored serial is read only without it
    if (node := _peer_capture_node(hid)) is not None:
        return node
    nodes = {device: _capture_node(device) for device in devices_of_vendor(STEREOLABS_VENDOR_ID)}
    linked = {_peer_capture_node(device) for device, node in nodes.items() if node is None}
    hid_product = product_id(hid)
    suspects = sorted(
        ((hid_product, product_id(device)) not in ZED_PRODUCT_IDS, node)
        for device, node in nodes.items()
        if node is not None and node not in linked
    )
    reads: list[str] = []
    for _, node in suspects:
        try:
            stored = _stored_serial(node)
        except OSError as e:
            # A later video half can store the serial
            logger.error('ZED %s: cannot read the serial that %s stores: %s', serial, node, e)
            reads.append(f'{node}: {e}')
            continue
        reads.append(f'{node}: serial {stored}')
        if stored == serial:
            logger.info(
                'ZED %s: no video half on a peer USB port; %s stores the serial (%s)', serial, node, '; '.join(reads)
            )
            return node
    raise OSError(
        errno.ENODEV,
        f'ZED {serial} has no video half on a peer USB port, and no unlinked ZED capture node stores the serial '
        f'({"; ".join(reads) or "none on the bus"})',
    )


@dataclass(frozen=True)
class ZedUvcMeta:
    """What shapes each image of a `ZedUvcCamera`: the model of the camera, its stream, its image settings, the factory
    calibration, the rectification with the camera matrix of the image, the colour conversion and the host sharpening.
    The model is None where the config does not name it. The size and the camera matrix of the right view are None where
    the driver sends no right view."""

    driver: ZedDriver = field(default=ZedDriver.UVC, init=False)
    model: str | None
    serial: int
    resolution: Resolution
    fps: int
    controls: tuple[tuple[str | int, int], ...]
    gamma_preset: int | None
    calibration: StereoCalibration
    rectification: Rectification
    camera_matrix: Array
    # The size of the image of `camera_matrix`
    eye_size: tuple[int, int]
    # The distance between the two lenses, in metres
    baseline: float
    colour: YuvToRgb
    sharpening: float
    border_rgb: tuple[int, int, int]
    right_size: tuple[int, int] | None
    right_camera_matrix: Array | None


class ZedUvcCamera(V4l2Camera, StereoSource):
    """A ZED stereo camera in plain USB video mode, which needs no ZED SDK and no GPU.

    The camera sends both images side by side in YUYV. The driver sends the left image, rectified on the CPU from the
    factory calibration file ``SN<serial>.conf`` in ``calibration_dir``. While a consumer binds ``stereo`` and
    ``stereo_on`` is on, the driver also sends both rectified images on it, side by side, the left image on the left.
    Both images have the camera matrix of the left image, which the driver sends on ``stereo_meta`` with the size of one
    image at the start of its run. Each open sets the image
    ``controls``, and the tone curve of ``gamma_preset``, 1 to 9, as the SDK does. None keeps the tone curve that the
    camera has.
    The driver sharpens the RGB image with the kernel of ``sharpening``, as `SDK_SHARPENING` states. 0 turns it off.
    ``model`` is the model of the camera, and None names no model.

    With a ``right_size``, a width and a height, each frame is a `CameraFrame`: the left image and, as the output
    `keys.RIGHT_VIEW`, the rectified right image of the same grab at ``right_size``, with the pixel grid of
    `rectification_maps` at that size. None sends the left image alone.
    """

    def __init__(
        self,
        serial: int,
        fps: int = 30,
        resolution: Resolution = Resolution.HD720,
        calibration_dir: Path = SDK_CALIBRATION_DIR,
        rectification: Rectification = DEFAULT_RECTIFICATION,
        colour: YuvToRgb = BT601_FULL,
        sharpening: float = SDK_SHARPENING,
        controls: tuple[tuple[str | int, int], ...] = ZED_SDK_IMAGE_SETTINGS,
        gamma_preset: int | None = SDK_GAMMA_PRESET,
        border_rgb: tuple[int, int, int] = BORDER_RGB,
        model: str | None = None,
        right_size: tuple[int, int] | None = None,
    ):
        if gamma_preset is not None and not 1 <= gamma_preset <= len(GAMMA_PRESETS):
            raise ValueError(f'A ZED gamma preset is 1 to {len(GAMMA_PRESETS)}, not {gamma_preset}')
        width, height = resolution.size
        if right_size is not None and not (1 <= right_size[0] <= width and 1 <= right_size[1] <= height):
            raise ValueError(f'right_size is {right_size}. Set a width of 1 to {width} and a height of 1 to {height}.')
        super().__init__(f'ZED {serial}', 2 * width, height, fps, 'YUYV', controls, buffers=ZED_BUFFERS)
        self.serial = serial
        self.model = model
        self.gamma_preset = gamma_preset
        self.calibration = read_calibration(
            calibration_file(serial, calibration_dir), resolution, model=rectification.model
        )
        self.rectification = rectification
        self.colour = colour
        self.sharpening = sharpening
        self.border_rgb = border_rgb
        self.right_size = right_size
        self._camera_frame: CameraFrame | None = None
        # The `unshifted_rows` of the last frame that made an image
        self._last_rows: np.ndarray | None = None
        self.stereo: pimm.ControlSystemEmitter = pimm.ControlSystemEmitter(self)
        self.stereo_meta = pimm.ControlSystemEmitter[dict[str, Any]](self)
        self.stereo_on = pimm.DefaultingReceiver[bool](self, default=False)
        self._stereo_adapter: NumpySMAdapter | None = None
        # Built in `run`, so the instance stays small to pickle. The right maps only while `stereo` is bound, and the
        # maps of the right view only with a `right_size`.
        self._maps: tuple[np.ndarray, np.ndarray] | None = None
        self._right_maps: tuple[np.ndarray, np.ndarray] | None = None
        self._right_view_maps: tuple[np.ndarray, np.ndarray] | None = None
        self._yuv_to_rgb = colour.affine()
        self._sharpening_kernel = np.array(
            [[0, -sharpening, 0], [-sharpening, 1 + 4 * sharpening, -sharpening], [0, -sharpening, 0]], np.float32
        )
        self._border_yuv = colour.yuv_of(border_rgb)

    @property
    def meta(self) -> dict[str, Any]:
        """The `ZedUvcMeta` of this camera, as JSON values."""
        _, camera_matrix = rectified(self.calibration, self.rectification)
        eye_size, right_size = self.calibration.resolution.size, self.right_size
        meta = ZedUvcMeta(
            model=self.model,
            serial=self.serial,
            resolution=self.calibration.resolution,
            fps=self.fps,
            controls=self.controls,
            gamma_preset=self.gamma_preset,
            calibration=self.calibration,
            rectification=self.rectification,
            camera_matrix=camera_matrix,
            eye_size=eye_size,
            baseline=float(np.linalg.norm(self.calibration.translation)) / 1000,
            colour=self.colour,
            sharpening=self.sharpening,
            border_rgb=self.border_rgb,
            right_size=right_size,
            right_camera_matrix=(
                None if right_size is None else scaled_camera_matrix(camera_matrix, eye_size, right_size)
            ),
        )
        return TypeAdapter(ZedUvcMeta).dump_python(meta, mode='json')

    def _device_node(self) -> Path:
        return video_node(self.serial)

    def _set_controls(self, device: Device) -> None:
        super()._set_controls(device)
        if self.gamma_preset is not None:
            # The SDK writes the tone curve, then gives the V4L2 control the number of the preset.
            ZedRegisters(device.fileno()).set_gamma_preset(self.gamma_preset)
            self._set_control(device, 'gamma', self.gamma_preset)

    def _raw(self, frame: Frame) -> np.ndarray:
        """Both raw eyes of ``frame`` side by side, in YUYV of 2 bytes a pixel."""
        return np.frombuffer(frame.data, dtype=np.uint8).reshape(self.height, self.width, 2)

    def _images(self, stream: _Stream, frame: Frame) -> list[np.ndarray]:
        if frame.flags & BufferFlag.ERROR:
            # uvcvideo flags a frame that lost USB packets. Such a frame is often short.
            logger.warning('Camera %s sent a frame with the error flag; dropping it', self.label)
            return []
        if (frame.width, frame.height) != (self.width, self.height):
            logger.error(
                'Camera %s sent a %dx%d frame, not %dx%d; dropping it',
                self.label,
                frame.width,
                frame.height,
                self.width,
                self.height,
            )
            return []
        if not any(frame.data[: 2 * self.width]):
            # After a frame that lost USB data, a ZED can send a frame of full size with no error flag: zero bytes fill
            # its start, and the rest is shifted. No row of a picture is all zero bytes, because grey chroma is 128.
            logger.warning('Camera %s sent a torn frame; dropping it', self.label)
            return []
        images = super()._images(stream, frame)
        if images:
            luma = self._raw(frame)[:, : self.width // 2, 0]
            self._last_rows = unshifted_rows(luma, self._last_rows)
            if self._last_rows is None:
                logger.warning('Camera %s sent a frame with shifted rows; dropping it', self.label)
                return []
        return images

    def _hold(self, error: DeviceFault) -> DeviceFault:
        self.stereo.emit(error)
        return super()._hold(error)

    def _rectified_rgb(self, yuv: np.ndarray, maps: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """The sharpened RGB image of the YUV image ``yuv`` of one sensor, rectified with ``maps``."""
        yuv = cv2.remap(yuv, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=self._border_yuv)
        rgb = cv2.transform(yuv, self._yuv_to_rgb)
        if self.sharpening == 0:
            return rgb
        return cv2.filter2D(rgb, -1, self._sharpening_kernel, borderType=cv2.BORDER_REPLICATE)

    def _rgb_image(self, image: np.ndarray, pixel_format: PixelFormat) -> np.ndarray:
        assert self._maps is not None, 'a running camera has its maps'
        return self._rectified_rgb(yuyv_to_yuv(image[:, : self.width // 2]), self._maps)

    def _right_yuv(self, frame: Frame) -> np.ndarray:
        return yuyv_to_yuv(self._raw(frame)[:, self.width // 2 :])

    def _frame_with_right_view(self, left: np.ndarray, frame: Frame, right_size: tuple[int, int]) -> CameraFrame:
        """The ``left`` image of the raw ``frame``, with its rectified right image in RGB at ``right_size``."""
        assert self._right_view_maps is not None, 'a running camera has its maps'
        # A remap to fewer pixels than its source has skips source pixels, so the shrink comes first.
        small = cv2.resize(self._right_yuv(frame), right_size, interpolation=cv2.INTER_AREA)
        right = self._rectified_rgb(small, self._right_view_maps)
        self._camera_frame = CameraFrame.lazy_init_outputs(left, {keys.RIGHT_VIEW: right}, self._camera_frame)
        return self._camera_frame

    def _send(self, image: np.ndarray, frame: Frame) -> None:
        if self.right_size is None:
            super()._send(image, frame)
        else:
            message = self._frame_with_right_view(image, frame, self.right_size)
            self.frame.emit(message, time=self._frame_time(frame))
        if self._right_maps is None or not self.stereo_on.value:
            return
        eye_width = self.width // 2
        if self._stereo_adapter is None:
            self._stereo_adapter = NumpySMAdapter((self.height, self.width, 3), np.dtype(np.uint8))
        pair = self._stereo_adapter.array
        pair[:, :eye_width] = image
        pair[:, eye_width:] = self._rectified_rgb(self._right_yuv(frame), self._right_maps)
        self.stereo.emit(self._stereo_adapter, time=self._frame_time(frame))

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> pimm.Run[None]:
        self._maps = rectification_maps(self.calibration, self.rectification)
        if self.stereo.num_bound > 0:
            self._right_maps = rectification_maps(self.calibration, self.rectification, Eye.RIGHT)
        if self.right_size is not None:
            self._right_view_maps = rectification_maps(self.calibration, self.rectification, Eye.RIGHT, self.right_size)
        _, camera_matrix = rectified(self.calibration, self.rectification)
        self.stereo_meta.emit({CAMERA_MATRIX: camera_matrix.tolist(), EYE_SIZE: list(self.calibration.resolution.size)})
        yield from super().run(should_stop, clock)
