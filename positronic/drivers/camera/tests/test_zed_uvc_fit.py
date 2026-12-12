"""The fit of the CPU rectification to SDK images, on a raw frame made from a known scene with known parameters."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from positronic.drivers.camera import zed_uvc_fit
from positronic.drivers.camera.zed_calibration import (
    BT601_LIMITED,
    DistortionModel,
    OutputCamera,
    Rectification,
    Resolution,
    StereoReading,
    calibration_file,
    read_calibration,
    rectified_left,
)
from positronic.drivers.camera.zed_uvc_fit import FreeParameters

ZED_2I = calibration_file(20000001, Path(__file__).parent / 'fixtures')
HD720 = Resolution.HD720
WIDTH, HEIGHT = HD720.size
# The camera turned on its mount by this rotation vector, in radians, after the SDK images
TURN = np.array([0.004, -0.006, 0.003])


def _scene(seed: int = 0) -> np.ndarray:
    """An RGB image with texture at many scales, which SIFT finds features in."""
    rng = np.random.default_rng(seed)
    coarse = cv2.resize(
        rng.integers(30, 220, size=(45, 80, 3), dtype=np.uint8), (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC
    )
    for _ in range(600):
        centre = (int(rng.integers(0, WIDTH)), int(rng.integers(0, HEIGHT)))
        colour = tuple(int(c) for c in rng.integers(20, 235, size=3))
        cv2.circle(coarse, centre, int(rng.integers(3, 14)), colour, -1)
    return coarse


def _raw_frame(scene: np.ndarray, model: DistortionModel, stereo: StereoReading) -> np.ndarray:
    """The side-by-side YUYV frame whose left image shows ``scene`` as the SDK image, through the calibration
    read with ``model`` and ``stereo``, from the camera turned by ``TURN``."""
    calibration = read_calibration(ZED_2I, HD720, model=model)
    rotation, camera = rectified_left(calibration, Rectification(model=model, stereo=stereo))
    columns, rows = np.meshgrid(np.arange(WIDTH, dtype=np.float64), np.arange(HEIGHT, dtype=np.float64))
    raw_points = np.stack([columns.ravel(), rows.ravel()], axis=1).reshape(-1, 1, 2)
    lens = calibration.left
    turned = cv2.Rodrigues(TURN)[0] @ rotation
    shown = cv2.undistortPoints(raw_points, lens.camera_matrix, lens.distortion, R=turned, P=camera)[:, 0]
    shown = shown.astype(np.float32)
    rgb = cv2.remap(scene, shown[:, 0].reshape(HEIGHT, WIDTH), shown[:, 1].reshape(HEIGHT, WIDTH), cv2.INTER_LINEAR)
    affine = BT601_LIMITED.affine()
    to_yuv = np.linalg.inv(affine[:, :3])
    yuv = np.clip(np.rint((rgb.reshape(-1, 3) - affine[:, 3]) @ to_yuv.T), 0, 255).astype(np.uint8)
    yuv = yuv.reshape(HEIGHT, WIDTH, 3)
    frame = np.zeros((HEIGHT, 2 * WIDTH, 2), dtype=np.uint8)
    frame[:, :WIDTH, 0] = yuv[..., 0]
    frame[:, 0:WIDTH:2, 1] = yuv[:, 0::2, 1]
    frame[:, 1:WIDTH:2, 1] = yuv[:, 0::2, 2]
    return frame


@pytest.fixture(scope='module')
def fitted() -> tuple[np.ndarray, np.ndarray, list[zed_uvc_fit.GeometryFit]]:
    scene = _scene()
    raw_yuv = zed_uvc_fit.raw_left_yuv([_raw_frame(scene, DistortionModel.RATIONAL, StereoReading.AS_READ)])
    raw, sdk = zed_uvc_fit.feature_matches(raw_yuv[..., 0], cv2.cvtColor(scene, cv2.COLOR_RGB2GRAY))
    return scene, raw_yuv, zed_uvc_fit.fit_geometry(ZED_2I, HD720, raw, sdk)


def _fit_of(
    fits,
    model: DistortionModel,
    stereo: StereoReading,
    free: FreeParameters,
    alpha: float = 0.0,
    camera: OutputCamera = OutputCamera.RECTIFIED,
) -> zed_uvc_fit.GeometryFit:
    (fit,) = [
        fit
        for fit in fits
        if (fit.model, fit.stereo, fit.free, fit.alpha, fit.camera) == (model, stereo, free, alpha, camera)
    ]
    return fit


def test_the_best_fit_is_the_model_that_made_the_frame(fitted):
    _, _, fits = fitted
    best = fits[0]

    assert best.model is DistortionModel.RATIONAL
    assert best.free is not FreeParameters.NONE
    assert best.median_px < 0.5 and best.inlier_share > 0.9


def test_the_fit_of_the_turn_with_the_stereo_reading_that_made_the_frame_finds_the_turn(fitted):
    _, _, fits = fitted
    fit = _fit_of(fits, DistortionModel.RATIONAL, StereoReading.AS_READ, FreeParameters.ROTATION)

    assert fit.median_px < 0.5
    np.testing.assert_allclose(fit.rotation_vector, TURN, atol=5e-4)


def test_the_fit_of_the_wrong_model_leaves_a_residual_of_pixels(fitted):
    _, _, fits = fitted
    pinhole = min(
        (fit for fit in fits if fit.model is DistortionModel.PINHOLE and fit.free is FreeParameters.ROTATION),
        key=lambda fit: fit.median_px,
    )

    assert pinhole.median_px > 3.0


def test_the_turn_fit_with_another_output_camera_leaves_a_residual_of_pixels(fitted):
    _, _, fits = fitted
    rotation = FreeParameters.ROTATION
    model, stereo = DistortionModel.RATIONAL, StereoReading.AS_READ

    assert _fit_of(fits, model, stereo, rotation, alpha=-1.0).median_px > 2.0
    assert _fit_of(fits, model, stereo, rotation, camera=OutputCamera.SENSOR).median_px > 2.0


def test_the_calibration_alone_does_not_fit_a_camera_that_turned(fitted):
    _, _, fits = fitted

    assert _fit_of(fits, DistortionModel.RATIONAL, StereoReading.AS_READ, FreeParameters.NONE).median_px > 2.0


def test_the_raw_image_warped_by_the_best_fit_has_the_colour_of_the_sdk_image(fitted):
    scene, raw_yuv, fits = fitted
    calibration = read_calibration(ZED_2I, HD720, model=fits[0].model)

    colour = zed_uvc_fit.fit_colour(zed_uvc_fit.warp_to_sdk(calibration, fits[0], raw_yuv), scene)

    assert colour.pixels > 0.8 * WIDTH * HEIGHT
    assert max(colour.named_median_abs[zed_uvc_fit.ColourConversion.BT601_LIMITED]) <= 2.0
    assert min(colour.named_median_abs[zed_uvc_fit.ColourConversion.BT601_FULL]) >= 4.0
    assert max(colour.fitted_median_abs) <= 2.0


def test_a_png_of_the_sdk_unrectified_view_reads_back_as_the_yuv_of_the_raw_frame(fitted, tmp_path):
    _, raw_yuv, _ = fitted
    rgb = cv2.transform(raw_yuv, BT601_LIMITED.affine())
    cv2.imwrite(str(tmp_path / 'LEFT_UNRECTIFIED.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    read = zed_uvc_fit.unrectified_left_yuv(tmp_path / 'LEFT_UNRECTIFIED.png')

    difference = np.abs(read.astype(int) - raw_yuv.astype(int))
    assert np.median(difference) == 0 and np.percentile(difference, 99) <= 2
