"""The factory calibration of a ZED stereo camera, and the rectified images that the CPU makes from it.

Stereolabs publishes the calibration of each camera as ``SN<serial>.conf``. The ZED SDK keeps it in
``/usr/local/zed/settings`` and rectifies on the GPU. Each value here that the SDK does not document is a field of
``Rectification`` or ``YuvToRgb``, so a fit against images from the SDK can set it.
"""

import configparser
from dataclasses import dataclass
from enum import Enum, StrEnum, auto
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from pydantic import PlainSerializer, PlainValidator

SDK_CALIBRATION_DIR = Path('/usr/local/zed/settings')


def calibration_file(serial: int, directory: Path = SDK_CALIBRATION_DIR) -> Path:
    return directory / f'SN{serial}.conf'


class Resolution(StrEnum):
    """A stream size of one sensor of a ZED, by the SDK's name. The calibration file has one section for each."""

    HD2K = 'hd2k'
    HD1080 = 'hd1080'
    HD720 = 'hd720'
    VGA = 'vga'

    @property
    def size(self) -> tuple[int, int]:
        """The width and the height of one sensor's image."""
        sizes = {
            Resolution.HD2K: (2208, 1242),
            Resolution.HD1080: (1920, 1080),
            Resolution.HD720: (1280, 720),
            Resolution.VGA: (672, 376),
        }
        return sizes[self]

    @property
    def section_suffix(self) -> str:
        return {Resolution.HD2K: '2K', Resolution.HD1080: 'FHD', Resolution.HD720: 'HD', Resolution.VGA: 'VGA'}[self]


class DistortionModel(StrEnum):
    """How the coefficients of the calibration file bend a ray onto the sensor."""

    # OpenCV's rational model: k1, k2, p1, p2, k3, k4, k5, k6 of the `<SIDE>_DISTO` section. A ZED 2i file has it.
    RATIONAL = 'rational'
    # OpenCV's pinhole model: k1, k2, p1, p2, k3 of the resolution section.
    PINHOLE = 'pinhole'
    # OpenCV's fisheye (Kannala-Brandt) model: k1, k2, k3, k4 of the resolution section.
    FISHEYE = 'fisheye'


class StereoReading(StrEnum):
    """How the `STEREO` section gives the rotation that makes the left image parallel to the right one."""

    # Rotation vector (RX, CV, RZ) and translation (Baseline, TY, TZ), as OpenCV's `stereoRectify` takes them.
    AS_READ = 'as_read'
    # The same rotation, inverted.
    TRANSPOSED = 'transposed'
    # The same rotation, with the baseline negated. The ZED SDK reads the file so.
    NEGATED_BASELINE = 'negated_baseline'
    # No stereo rotation: the left image is only undistorted.
    NONE = 'none'


# A matrix or a vector, as nested lists in a dump
Array = Annotated[
    np.ndarray, PlainValidator(np.asarray), PlainSerializer(lambda array: array.tolist(), return_type=list)
]


@dataclass(frozen=True)
class Lens:
    """The camera matrix and the distortion coefficients of one sensor at one resolution."""

    camera_matrix: Array
    distortion: Array
    model: DistortionModel


@dataclass(frozen=True)
class StereoCalibration:
    """Both sensors of a ZED at one resolution, and the pose of the right sensor in the left sensor's frame."""

    left: Lens
    right: Lens
    rotation_vector: Array
    # Millimetres
    translation: Array
    resolution: Resolution


def _values(section: configparser.SectionProxy, keys: tuple[str, ...]) -> np.ndarray:
    missing = [key for key in keys if key not in section]
    if missing:
        raise ValueError(f'The ZED calibration section [{section.name}] has no {", ".join(missing)}')
    return np.array([float(section[key]) for key in keys])


def _lens(parser: configparser.ConfigParser, side: str, resolution: Resolution, model: DistortionModel | None) -> Lens:
    section = parser[f'{side}_CAM_{resolution.section_suffix}']
    fx, fy, cx, cy = _values(section, ('fx', 'fy', 'cx', 'cy'))
    camera_matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    if model is None:
        # The model that the keys of the file state: a `LEFT_DISTO` section, or k1 to k4 with no p1 and p2
        if parser.has_section('LEFT_DISTO'):
            model = DistortionModel.RATIONAL
        elif 'k4' in section and 'p1' not in section:
            model = DistortionModel.FISHEYE
        else:
            model = DistortionModel.PINHOLE
    if model is DistortionModel.RATIONAL:
        coefficients, keys = parser[f'{side}_DISTO'], ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6')
    elif model is DistortionModel.PINHOLE:
        coefficients, keys = section, ('k1', 'k2', 'p1', 'p2', 'k3')
    else:
        coefficients, keys = section, ('k1', 'k2', 'k3', 'k4')
    # A distortion coefficient that the file does not hold is zero
    distortion = np.array([float(coefficients.get(key, '0')) for key in keys])
    return Lens(camera_matrix, distortion, model)


def read_calibration(path: Path, resolution: Resolution, model: DistortionModel | None = None) -> StereoCalibration:
    """The calibration in the file ``path`` at ``resolution``, read with ``model``, or with the model that its keys
    state when ``model`` is None."""
    parser = configparser.ConfigParser()
    parser.optionxform = str.lower  # pyright: ignore[reportAttributeAccessIssue]
    if not parser.read(path):
        raise FileNotFoundError(f'No ZED calibration file at {path}')
    stereo = parser['STEREO']
    suffix = resolution.section_suffix
    return StereoCalibration(
        left=_lens(parser, 'LEFT', resolution, model),
        right=_lens(parser, 'RIGHT', resolution, model),
        rotation_vector=_values(stereo, (f'rx_{suffix}', f'cv_{suffix}', f'rz_{suffix}')),
        translation=_values(stereo, ('baseline', 'ty', 'tz')),
        resolution=resolution,
    )


class OutputCamera(StrEnum):
    """The camera matrix of the rectified images."""

    # The matrix that the rectification at its `alpha` gives
    RECTIFIED = 'rectified'
    # The matrix of the left sensor in the calibration file
    SENSOR = 'sensor'


@dataclass(frozen=True)
class CameraMatrix:
    """The camera matrix of an image of ``resolution``, in pixels."""

    resolution: Resolution
    fx: float
    fy: float
    cx: float
    cy: float

    def array(self, resolution: Resolution) -> np.ndarray:
        """The 3x3 matrix. Raises ValueError for an image of another resolution."""
        if resolution is not self.resolution:
            raise ValueError(f'The camera matrix is for {self.resolution.value}, not for {resolution.value}')
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class Rectification:
    """How the CPU makes the rectified images from the calibration."""

    # None reads the model that the calibration file states
    model: DistortionModel | None = None
    stereo: StereoReading = StereoReading.NEGATED_BASELINE
    # OpenCV's free scaling: 0 keeps only valid pixels, 1 keeps every pixel of the sensor, -1 is OpenCV's default
    alpha: float = 0.0
    # A `CameraMatrix` sets the output camera, for example the rectified camera that the ZED SDK reports
    camera: OutputCamera | CameraMatrix = OutputCamera.RECTIFIED
    # The focal length of the output image in pixels. None keeps the focal length of `camera`.
    focal_px: float | None = None

    def __post_init__(self):
        if isinstance(self.camera, CameraMatrix) and self.focal_px is not None:
            raise ValueError('A CameraMatrix sets the focal length: give no focal_px with it')


# OpenCV's stereo rectification at alpha 0, with the baseline negated and the model that the calibration file states
DEFAULT_RECTIFICATION = Rectification()


class Eye(Enum):  # NOLINT(dup_struct): a sensor of a stereo camera, not an arm side such as ShoulderSide
    """One sensor of a ZED."""

    LEFT = auto()
    RIGHT = auto()


def _stereo_pose(calibration: StereoCalibration, reading: StereoReading) -> tuple[np.ndarray, np.ndarray]:
    rotation = cv2.Rodrigues(calibration.rotation_vector)[0]
    translation = calibration.translation.copy()
    if reading is StereoReading.TRANSPOSED:
        rotation = rotation.T
    elif reading is StereoReading.NEGATED_BASELINE:
        translation[0] = -translation[0]
    return rotation, translation.reshape(3, 1)


def rectified(
    calibration: StereoCalibration, rectification: Rectification, eye: Eye = Eye.LEFT
) -> tuple[np.ndarray, np.ndarray]:
    """The rotation from the sensor of ``eye`` to its rectified camera, and the rectified camera matrix.

    Both eyes share the camera matrix, so a point at infinity has the same pixel in both. The right eye needs a stereo
    reading.
    """
    left, right = calibration.left, calibration.right
    size = calibration.resolution.size
    fisheye = left.model is DistortionModel.FISHEYE
    if rectification.stereo is StereoReading.NONE:
        if eye is Eye.RIGHT:
            raise ValueError('The right eye needs a stereo reading of the calibration, not StereoReading.NONE')
        rotation = np.eye(3)
        if fisheye:
            camera = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                left.camera_matrix, left.distortion, size, rotation, balance=rectification.alpha
            )
        else:
            camera, _ = cv2.getOptimalNewCameraMatrix(left.camera_matrix, left.distortion, size, rectification.alpha)
    else:
        stereo_rotation, translation = _stereo_pose(calibration, rectification.stereo)
        if fisheye:
            left_rotation, right_rotation, projection, *_ = cv2.fisheye.stereoRectify(
                left.camera_matrix,
                left.distortion,
                right.camera_matrix,
                right.distortion,
                size,
                stereo_rotation,
                translation,
                flags=cv2.CALIB_ZERO_DISPARITY,
                balance=rectification.alpha,
                fov_scale=1.0,
            )
        else:
            left_rotation, right_rotation, projection, *_ = cv2.stereoRectify(
                left.camera_matrix,
                left.distortion,
                right.camera_matrix,
                right.distortion,
                size,
                stereo_rotation,
                translation,
                flags=cv2.CALIB_ZERO_DISPARITY,
                alpha=rectification.alpha,
            )
        rotation = left_rotation if eye is Eye.LEFT else right_rotation
        camera = projection[:, :3]
    if isinstance(rectification.camera, CameraMatrix):
        camera = rectification.camera.array(calibration.resolution)
    elif rectification.camera is OutputCamera.SENSOR:
        camera = left.camera_matrix
    camera = np.array(camera, dtype=np.float64)
    if rectification.focal_px is not None:
        camera[0, 0] = camera[1, 1] = rectification.focal_px
    return rotation, camera


def rectification_maps(
    calibration: StereoCalibration,
    rectification: Rectification,
    eye: Eye = Eye.LEFT,
    size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The `cv2.remap` maps, in fixed point, from the raw image of ``eye`` to its rectified image.

    With a ``size``, a width and a height, both images have that size, and the raw image is an `INTER_AREA` resize of
    the full-size one. Pixel (u, v) of the rectified image is then pixel (u / s, v / t) of the full-size one, where s
    and t are the scales of the width and of the height. A view that the ZED SDK resizes has this grid.
    """
    rotation, camera = rectified(calibration, rectification, eye)
    lens = calibration.left if eye is Eye.LEFT else calibration.right
    full_size = calibration.resolution.size
    if size is None:
        size = full_size
    scale = np.diag([size[0] / full_size[0], size[1] / full_size[1], 1.0])
    # The area shrink keeps the corner of the image: x goes to s * (x + 0.5) - 0.5
    shrink = scale.copy()
    shrink[:2, 2] = (np.diag(scale)[:2] - 1) / 2
    fisheye = lens.model is DistortionModel.FISHEYE
    init_maps = cv2.fisheye.initUndistortRectifyMap if fisheye else cv2.initUndistortRectifyMap
    return init_maps(shrink @ lens.camera_matrix, lens.distortion, rotation, scale @ camera, size, cv2.CV_16SC2)


@dataclass(frozen=True)
class YuvToRgb:
    """RGB = ``matrix`` x (Y - ``y_offset``, U - 128, V - 128), rounded and clipped to 0..255. Y below ``y_offset``
    is not clipped.

    The default is BT.601 in full range, as the ZED SDK converts the image of a ZED. It gives the YUV pixel of zeros
    the colour (0, 135, 0) in RGB, as the SDK does.
    """

    matrix: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] = (
        (1.0, 0.0, 1.402),
        (1.0, -0.344, -0.714),
        (1.0, 1.772, 0.0),
    )
    y_offset: float = 0.0

    def affine(self) -> np.ndarray:
        """The 3x4 matrix of `cv2.transform` from a YUV pixel to an RGB pixel."""
        matrix = np.array(self.matrix, dtype=np.float64)
        offset = -matrix @ np.array([self.y_offset, 128.0, 128.0])
        return np.hstack([matrix, offset[:, None]])

    def yuv_of(self, rgb: tuple[int, int, int]) -> tuple[float, float, float]:
        """The YUV pixel, rounded and clipped to 0..255, that this conversion gives the colour ``rgb``."""
        matrix = np.array(self.matrix, dtype=np.float64)
        yuv = np.linalg.solve(matrix, np.array(rgb, dtype=np.float64)) + np.array([self.y_offset, 128.0, 128.0])
        y, u, v = np.clip(np.rint(yuv), 0, 255).tolist()
        return y, u, v


BT601_FULL = YuvToRgb()
# OpenCV's `cvtColor` of YUYV, except that OpenCV clips Y below 16 first and gives the YUV pixel of zeros (0, 154, 0)
BT601_LIMITED = YuvToRgb(matrix=((1.164, 0.0, 1.596), (1.164, -0.391, -0.813), (1.164, 2.018, 0.0)), y_offset=16.0)

# The colour of an output pixel that no sensor pixel reaches
BORDER_RGB = (0, 0, 0)


def yuyv_to_yuv(yuyv: np.ndarray) -> np.ndarray:
    """The YUV image, 3 bytes a pixel, of a YUYV image of 2 bytes a pixel. Each pixel pair shares its U and V."""
    height, width = yuyv.shape[:2]
    yuv = np.empty((height, width, 3), dtype=np.uint8)
    yuv[..., 0] = yuyv[..., 0]
    u, v = yuyv[:, 0::2, 1], yuyv[:, 1::2, 1]
    yuv[:, 0::2, 1] = u
    yuv[:, 1::2, 1] = u
    yuv[:, 0::2, 2] = v
    yuv[:, 1::2, 2] = v
    return yuv
