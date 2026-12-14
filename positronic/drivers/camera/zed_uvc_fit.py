"""Fit the CPU rectification of a ZED to images that the ZED SDK made of the same view, and report the residual.

Usage
  uv run --locked python -m positronic.drivers.camera.zed_uvc_fit --calibration SN<serial>.conf \\
      --raw <frame>.yuyv [--raw <frame>.yuyv ...] --sdk <video>.mp4 --sdk-frame 0 [--sdk-frame 30 ...] [--out <dir>]

A raw frame is the side-by-side YUYV stream of the camera in plain USB video mode, as V4L2 sends it: 2 bytes a
pixel, both sensors side by side. A raw frame can also be a PNG of the SDK's unrectified left view
(`LEFT_UNRECTIFIED`), with the rectified view (`LEFT`) of the same grab as the SDK image: then the colour fit
compares the SDK with itself. The SDK images are frames of a video that the SDK driver recorded from the same camera
pose, or PNG files. The tool takes the median of the raw frames and the median of the SDK frames, so hold the scene
still, or point it at the parts that stay still.

The geometry fit matches SIFT features between the raw left image and the SDK image. For each distortion model, each
reading of the stereo extrinsics and each output camera, it reports the residual of three fits: the calibration alone;
the calibration and a rotation of the camera, which takes up a camera that turned on its mount since the SDK images;
and the calibration, the rotation, the focal length and the principal point. The colour fit compares the raw image,
warped onto the SDK image by the best geometry fit, with the SDK image: with each named conversion, and with the
affine conversion that fits best.
"""

import argparse
import dataclasses
import json
from enum import StrEnum
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.optimize import least_squares

from positronic.drivers.camera.zed_calibration import (
    BT601_FULL,
    BT601_LIMITED,
    DistortionModel,
    OutputCamera,
    Rectification,
    Resolution,
    StereoCalibration,
    StereoReading,
    YuvToRgb,
    read_calibration,
    rectified_left,
    yuyv_to_yuv,
)

# A residual below this many pixels counts as a match of the fit, for the share of matches that the report gives.
INLIER_PX = 2.0
# The residual at which the robust loss of the geometry fit stops growing as a square.
LOSS_SCALE_PX = 1.5
# The fewest feature matches that a fit takes
MIN_MATCHES = 20
# The inversion of the lens model stops when its error is below the epsilon, or after the count of steps
INVERSE_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 1000, 1e-9)
# A raw point whose ray projects back further than this many pixels from it is a point that the inversion missed
ROUND_TRIP_PX = 0.01
# The output cameras to try: OpenCV's alpha 0 and its default scaling, and the matrix of the left sensor
OUTPUT_CAMERAS: tuple[tuple[float, OutputCamera], ...] = (
    (0.0, OutputCamera.RECTIFIED),
    (-1.0, OutputCamera.RECTIFIED),
    (0.0, OutputCamera.SENSOR),
)


class ColourConversion(StrEnum):
    """A named conversion of the camera's YUV to RGB that the colour fit tries."""

    BT601_LIMITED = 'bt601_limited'
    BT601_FULL = 'bt601_full'

    @property
    def conversion(self) -> YuvToRgb:
        return {ColourConversion.BT601_LIMITED: BT601_LIMITED, ColourConversion.BT601_FULL: BT601_FULL}[self]


class FreeParameters(StrEnum):
    """What a geometry fit moves, on top of the calibration."""

    NONE = 'none'
    # A turn of the camera on its mount since the SDK images
    ROTATION = 'rotation'
    # The turn, the focal length and the principal point of the output image
    ROTATION_AND_CAMERA = 'rotation+camera'

    @property
    def parameter_count(self) -> int:
        return {FreeParameters.NONE: 0, FreeParameters.ROTATION: 3, FreeParameters.ROTATION_AND_CAMERA: 6}[self]


@dataclasses.dataclass(frozen=True)
class GeometryFit:
    """The residual of one fit, in pixels, over all feature matches.

    A match whose raw point the lens model does not invert counts as an infinite residual, so each fit is scored over
    the same matches.
    """

    model: DistortionModel
    stereo: StereoReading
    alpha: float
    camera: OutputCamera
    free: FreeParameters
    median_px: float
    p90_px: float
    inlier_share: float
    # The matches whose raw point the inversion of the lens model missed. The fit leaves them out.
    dropped: int
    rotation_vector: tuple[float, float, float]
    # fx and fy of the output camera. A fit of the camera fits one focal length, as the driver sets one.
    focal_px: tuple[float, float]
    principal_point: tuple[float, float]


@dataclasses.dataclass(frozen=True)
class ColourFit:
    """The colour difference between the warped raw image and the SDK image, in levels of 0..255."""

    pixels: int
    # The median difference of R, G and B with each `ColourConversion`
    named_median_abs: dict[ColourConversion, tuple[float, ...]]
    fitted_median_abs: tuple[float, ...]
    # Rows of R, G and B: the weights of Y, U and V, then the offset
    fitted_matrix: tuple[tuple[float, ...], ...]


def raw_left_yuv(raw_frames: list[np.ndarray]) -> np.ndarray:
    """The YUV image, 3 bytes a pixel, of the median of the left halves of side-by-side YUYV frames."""
    stacked = np.stack([frame[:, : frame.shape[1] // 2] for frame in raw_frames])
    return yuyv_to_yuv(np.median(stacked, axis=0).astype(np.uint8))


def read_raw_frame(path: Path, resolution: Resolution) -> np.ndarray:
    width, height = resolution.size
    return np.fromfile(path, dtype=np.uint8).reshape(height, 2 * width, 2)


def unrectified_left_yuv(path: Path) -> np.ndarray:
    """The YUV image, 3 bytes a pixel, of a PNG of the SDK's unrectified left view, by the inverse of BT601_LIMITED."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f'No PNG image at {path}')
    affine = BT601_LIMITED.affine()
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float64)
    yuv = (rgb - affine[:, 3]) @ np.linalg.inv(affine[:, :3]).T
    return np.clip(np.rint(yuv), 0, 255).astype(np.uint8).reshape(image.shape)


def read_sdk_images(path: Path, frames: list[int]) -> list[np.ndarray]:
    """The RGB frames ``frames`` of the video ``path``, or the RGB image of a PNG file."""
    if path.suffix.lower() == '.png':
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f'No PNG image at {path}')
        return [cv2.cvtColor(image, cv2.COLOR_BGR2RGB)]
    wanted, images = set(frames), {}
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in wanted:
                images[index] = frame.to_ndarray(format='rgb24')
            if len(images) == len(wanted):
                break
    return [images[index] for index in frames]


def feature_matches(raw_grey: np.ndarray, sdk_grey: np.ndarray, ratio: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """The points of the raw image and of the SDK image that SIFT matches both ways, with Lowe's ratio test."""
    sift = cv2.SIFT.create(nfeatures=4000)
    raw_points, raw_descriptors = sift.detectAndCompute(raw_grey, None)
    sdk_points, sdk_descriptors = sift.detectAndCompute(sdk_grey, None)
    if raw_descriptors is None or sdk_descriptors is None:
        return np.empty((0, 2)), np.empty((0, 2))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(raw_descriptors, sdk_descriptors, k=2)
    backward = {m.queryIdx: m.trainIdx for m in matcher.match(sdk_descriptors, raw_descriptors)}
    pairs = [
        (pair[0].queryIdx, pair[0].trainIdx)
        for pair in forward
        if len(pair) == 2
        and pair[0].distance < ratio * pair[1].distance
        and backward.get(pair[0].trainIdx) == pair[0].queryIdx
    ]
    raw = np.array([raw_points[i].pt for i, _ in pairs], dtype=np.float64).reshape(-1, 2)
    sdk = np.array([sdk_points[j].pt for _, j in pairs], dtype=np.float64).reshape(-1, 2)
    return raw, sdk


def models_of(path: Path, resolution: Resolution) -> tuple[DistortionModel, ...]:
    """The models to try for the file ``path``: the one that its keys state first, then the pinhole model."""
    stated = read_calibration(path, resolution).left.model
    return (stated,) if stated is DistortionModel.PINHOLE else (stated, DistortionModel.PINHOLE)


def _project(rays: np.ndarray, rotation_vector: np.ndarray, focal: np.ndarray, centre: np.ndarray) -> np.ndarray:
    turned = rays @ cv2.Rodrigues(rotation_vector)[0].T
    return focal * turned[:, :2] / turned[:, 2:3] + centre


def _fit(
    calibration: StereoCalibration,
    stereo: StereoReading,
    output: tuple[float, OutputCamera],
    free: FreeParameters,
    raw: np.ndarray,
    sdk: np.ndarray,
) -> GeometryFit | None:
    """Fit the parameters ``free`` to the matches of the raw points ``raw`` and the SDK points ``sdk``.

    None when the inversion of the lens model reaches fewer than ``MIN_MATCHES`` raw points.
    """
    alpha, output_camera = output
    rectification = Rectification(model=calibration.left.model, stereo=stereo, alpha=alpha, camera=output_camera)
    rotation, camera = rectified_left(calibration, rectification)
    lens = calibration.left
    # The rays of the left sensor through the raw points, and the points that the rays project back onto
    if lens.model is DistortionModel.FISHEYE:
        normalised = cv2.fisheye.undistortPoints(
            raw.reshape(-1, 1, 2), lens.camera_matrix, lens.distortion, criteria=INVERSE_CRITERIA
        )
        project = cv2.fisheye.projectPoints
    else:
        normalised = cv2.undistortPointsIter(
            raw.reshape(-1, 1, 2), lens.camera_matrix, lens.distortion, np.eye(3), np.eye(3), INVERSE_CRITERIA
        )
        project = cv2.projectPoints
    rays = np.hstack([normalised[:, 0], np.ones((len(raw), 1))])
    back = project(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), lens.camera_matrix, lens.distortion)[0][:, 0]
    reached = np.linalg.norm(back - raw, axis=1) < ROUND_TRIP_PX
    if reached.sum() < MIN_MATCHES:
        return None
    # The unit rays of the rectified camera through the raw points that the inversion reached
    rays = rays[reached] @ rotation.T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    sdk = sdk[reached]
    start = np.array([0.0, 0.0, 0.0, camera[0, 0], camera[0, 2], camera[1, 2]])
    fixed_focal = np.array([camera[0, 0], camera[1, 1]])

    def parameters(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        full = start.copy()
        full[: len(x)] = x
        focal = np.array([x[3], x[3]]) if free is FreeParameters.ROTATION_AND_CAMERA else fixed_focal
        return full[:3], focal, full[4:]

    def residuals(x: np.ndarray) -> np.ndarray:
        return (_project(rays, *parameters(x)) - sdk).ravel()

    count = free.parameter_count
    x = least_squares(residuals, start[:count], loss='soft_l1', f_scale=LOSS_SCALE_PX).x if count else start[:0]
    distances = np.full(len(raw), np.inf)
    distances[reached] = np.linalg.norm(residuals(x).reshape(-1, 2), axis=1)
    rotation_vector, focal, centre = parameters(x)
    return GeometryFit(
        model=calibration.left.model,
        stereo=stereo,
        alpha=alpha,
        camera=output_camera,
        free=free,
        median_px=float(np.median(distances)),
        p90_px=float(np.percentile(distances, 90, method='higher')),
        inlier_share=float(np.mean(distances < INLIER_PX)),
        dropped=int(len(raw) - reached.sum()),
        rotation_vector=(float(rotation_vector[0]), float(rotation_vector[1]), float(rotation_vector[2])),
        focal_px=(float(focal[0]), float(focal[1])),
        principal_point=(float(centre[0]), float(centre[1])),
    )


def fit_geometry(path: Path, resolution: Resolution, raw: np.ndarray, sdk: np.ndarray) -> list[GeometryFit]:
    """Every fit of every model, stereo reading and output camera, best first by the median residual.

    A candidate whose lens inversion reaches fewer than ``MIN_MATCHES`` raw points has no fit.
    """
    fits = [
        _fit(read_calibration(path, resolution, model=model), stereo, output, free, raw, sdk)
        for model in models_of(path, resolution)
        for stereo in StereoReading
        for free in FreeParameters
        # A fit of the camera needs one start only
        for output in (OUTPUT_CAMERAS[:1] if free is FreeParameters.ROTATION_AND_CAMERA else OUTPUT_CAMERAS)
    ]
    return sorted((fit for fit in fits if fit is not None), key=lambda fit: fit.median_px)


def warp_to_sdk(calibration: StereoCalibration, fit: GeometryFit, raw_yuv: np.ndarray) -> np.ndarray:
    """The raw YUV image, warped onto the SDK image by ``fit``."""
    rotation, _ = rectified_left(calibration, Rectification(model=fit.model, stereo=fit.stereo))
    turned = cv2.Rodrigues(np.array(fit.rotation_vector))[0] @ rotation
    (fx, fy), (cx, cy) = fit.focal_px, fit.principal_point
    camera = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    lens, size = calibration.left, calibration.resolution.size
    if lens.model is DistortionModel.FISHEYE:
        maps = cv2.fisheye.initUndistortRectifyMap(
            lens.camera_matrix, lens.distortion, turned, camera, size, cv2.CV_32FC1
        )
    else:
        maps = cv2.initUndistortRectifyMap(lens.camera_matrix, lens.distortion, turned, camera, size, cv2.CV_32FC1)
    return cv2.remap(raw_yuv, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def fit_colour(warped_yuv: np.ndarray, sdk_rgb: np.ndarray) -> ColourFit:
    """Compare the warped raw image with the SDK image, and fit the affine YUV to RGB conversion.

    Pixels outside the raw image, and pixels that differ much after the fit (a moved object), do not count.
    """
    valid = warped_yuv[..., 0] > 0
    yuv = warped_yuv[valid].astype(np.float64)
    rgb = sdk_rgb[valid].astype(np.float64)
    design = np.hstack([yuv, np.ones((len(yuv), 1))])
    keep = np.ones(len(yuv), dtype=bool)
    matrix = BT601_LIMITED.affine().T
    for _ in range(3):
        matrix = np.linalg.lstsq(design[keep], rgb[keep], rcond=None)[0]
        error = np.abs(design @ matrix - rgb).max(axis=1)
        keep = error < max(3.0 * np.median(error[keep]), 3.0)

    def median_abs(converted: np.ndarray) -> tuple[float, ...]:
        return tuple(np.median(np.abs(converted[keep] - rgb[keep]), axis=0).tolist())

    fitted = np.clip(np.rint(design @ matrix), 0, 255)
    return ColourFit(
        pixels=int(keep.sum()),
        named_median_abs={
            name: median_abs(cv2.transform(warped_yuv[valid][None], name.conversion.affine())[0].astype(np.float64))
            for name in ColourConversion
        },
        fitted_median_abs=median_abs(fitted),
        fitted_matrix=tuple(tuple(row) for row in matrix.T.tolist()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--raw', type=Path, action='append', required=True)
    parser.add_argument('--sdk', type=Path, required=True)
    parser.add_argument('--sdk-frame', type=int, action='append', default=[])
    parser.add_argument('--resolution', type=Resolution, default=Resolution.HD720)
    parser.add_argument('--out', type=Path, help='write the warped raw image and the SDK image here, as PNG')
    args = parser.parse_args()

    if all(path.suffix.lower() == '.png' for path in args.raw):
        raw_yuv = np.median(np.stack([unrectified_left_yuv(path) for path in args.raw]), axis=0).astype(np.uint8)
    else:
        raw_yuv = raw_left_yuv([read_raw_frame(path, args.resolution) for path in args.raw])
    sdk_rgb = np.median(np.stack(read_sdk_images(args.sdk, args.sdk_frame or [0])), axis=0).astype(np.uint8)
    raw, sdk = feature_matches(raw_yuv[..., 0], cv2.cvtColor(sdk_rgb, cv2.COLOR_RGB2GRAY))
    if len(raw) < MIN_MATCHES:
        raise SystemExit(f'Only {len(raw)} feature matches: the raw and the SDK images do not show the same view')
    fits = fit_geometry(args.calibration, args.resolution, raw, sdk)
    if not fits:
        raise SystemExit(f'No lens model inverts {MIN_MATCHES} of the {len(raw)} feature matches')
    best = fits[0]
    calibration = read_calibration(args.calibration, args.resolution, model=best.model)
    warped = warp_to_sdk(calibration, best, raw_yuv)
    colour = fit_colour(warped, sdk_rgb)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(args.out / 'raw_warped.png'),
            cv2.cvtColor(cv2.transform(warped, BT601_LIMITED.affine()), cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(str(args.out / 'sdk.png'), cv2.cvtColor(sdk_rgb, cv2.COLOR_RGB2BGR))
    report = {
        'matches': len(raw),
        'fits': [dataclasses.asdict(fit) for fit in fits],
        'colour': dataclasses.asdict(colour),
    }
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
