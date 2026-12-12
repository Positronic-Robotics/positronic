import errno
import logging
from pathlib import Path

import cv2
import numpy as np

import pimm
from positronic.drivers.camera.linux_video import (
    # `linux_video` takes `PixelFormat` from `linuxpy`, which the type check venv does not install.
    PixelFormat,  # pyright: ignore[reportAttributeAccessIssue]
    V4l2Camera,
    _Stream,
)
from positronic.drivers.camera.usb import device_with_serial, parent_device, port_peer, vendor_id
from positronic.drivers.camera.zed_calibration import (
    BT601_LIMITED,
    DEFAULT_RECTIFICATION,
    SDK_CALIBRATION_DIR,
    YUV_BLACK,
    Rectification,
    Resolution,
    YuvToRgb,
    calibration_file,
    read_calibration,
    rectification_maps,
    yuyv_to_yuv,
)

logger = logging.getLogger(__name__)

STEREOLABS_VENDOR_ID = '2b03'

# The image settings that the ZED SDK documents as its defaults, as V4L2 controls. A camera powers on with gamma 100
# and sharpness 0, and keeps the values of the last open.
ZED_SDK_IMAGE_SETTINGS: tuple[tuple[str | int, int], ...] = (
    ('brightness', 4),
    ('contrast', 4),
    ('saturation', 4),
    ('hue', 0),
    ('sharpness', 4),
    ('gamma', 8),
    ('white_balance_automatic', 1),
)


def _capture_node(video_device: Path) -> Path | None:
    """The capture node of a UVC device: of its two nodes, the one with index 0. The other sends metadata."""
    for node in sorted(video_device.glob('*/video4linux/video*')):
        if (node / 'index').read_text().strip() == '0':
            return Path('/dev') / node.name
    return None


def video_node(serial: int) -> Path | None:
    """The capture node of the ZED with the serial ``serial``, or None while the kernel shows none.

    The HID half of a ZED carries the serial, and the video half does not. The video half is the SuperSpeed peer of
    the HID half, or of the hub inside the camera above the HID half.
    """
    device = device_with_serial(str(serial))
    while device is not None:
        peer = port_peer(device)
        if peer is not None and vendor_id(peer) == STEREOLABS_VENDOR_ID and (node := _capture_node(peer)):
            return node
        device = parent_device(device)
    return None


class ZedUvcCamera(V4l2Camera):
    """A ZED stereo camera in plain USB video mode, which needs no ZED SDK and no GPU.

    The camera sends both images side by side in YUYV. The driver sends the left image, rectified on the CPU from the
    factory calibration file ``SN<serial>.conf`` in ``calibration_dir``. Each open sets the image ``controls``.
    """

    def __init__(
        self,
        serial: int,
        fps: int = 30,
        resolution: Resolution = Resolution.HD720,
        calibration_dir: Path = SDK_CALIBRATION_DIR,
        rectification: Rectification = DEFAULT_RECTIFICATION,
        colour: YuvToRgb = BT601_LIMITED,
        controls: tuple[tuple[str | int, int], ...] = ZED_SDK_IMAGE_SETTINGS,
    ):
        width, height = resolution.size
        super().__init__(f'ZED {serial}', 2 * width, height, fps, 'YUYV', controls)
        self.serial = serial
        self.calibration = read_calibration(
            calibration_file(serial, calibration_dir), resolution, model=rectification.model
        )
        self.rectification = rectification
        self.colour = colour
        # Built in `run`, so the instance stays small to pickle.
        self._maps: tuple[np.ndarray, np.ndarray] | None = None
        self._yuv_to_rgb = colour.affine()

    def _device_node(self) -> str:
        node = video_node(self.serial)
        if node is None:
            raise OSError(errno.ENODEV, f'No ZED with serial {self.serial} on the USB bus')
        return str(node)

    def _images(self, stream: _Stream, frame) -> list[np.ndarray]:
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
        return super()._images(stream, frame)

    def _rgb_image(self, image: np.ndarray, pixel_format: PixelFormat) -> np.ndarray:
        assert self._maps is not None, 'a running camera has its maps'
        left = yuyv_to_yuv(image[:, : self.width // 2])
        rectified = cv2.remap(
            left, *self._maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=YUV_BLACK
        )
        return cv2.transform(rectified, self._yuv_to_rgb)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> pimm.Run[None]:
        self._maps = rectification_maps(self.calibration, self.rectification)
        yield from super().run(should_stop, clock)
