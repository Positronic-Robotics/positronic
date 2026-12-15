"""The fit of the CPU rectification to SDK images, on a raw frame made from a known scene with known parameters."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from positronic.drivers.camera import zed_uvc_fit
from positronic.drivers.camera.zed_calibration import (
    BT601_FULL,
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
ZED_MINI = calibration_file(10000001, Path(__file__).parent / 'fixtures')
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


def _raw_frame(scene: np.ndarray, path: Path, rectification: Rectification, turn: np.ndarray) -> np.ndarray:
    """The side-by-side YUYV frame whose left image shows ``scene`` as the SDK image, through the calibration file
    ``path`` read with ``rectification``, from the camera turned by ``turn``."""
    calibration = read_calibration(path, HD720, model=rectification.model)
    rotation, camera = rectified_left(calibration, rectification)
    columns, rows = np.meshgrid(np.arange(WIDTH, dtype=np.float64), np.arange(HEIGHT, dtype=np.float64))
    raw_points = np.stack([columns.ravel(), rows.ravel()], axis=1).reshape(-1, 1, 2)
    lens = calibration.left
    turned = cv2.Rodrigues(turn)[0] @ rotation
    shown = cv2.undistortPoints(raw_points, lens.camera_matrix, lens.distortion, R=turned, P=camera)[:, 0]
    shown = shown.astype(np.float32)
    rgb = cv2.remap(scene, shown[:, 0].reshape(HEIGHT, WIDTH), shown[:, 1].reshape(HEIGHT, WIDTH), cv2.INTER_LINEAR)
    affine = BT601_FULL.affine()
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
    rectification = Rectification(model=DistortionModel.RATIONAL, stereo=StereoReading.AS_READ)
    raw_yuv = zed_uvc_fit.raw_left_yuv([_raw_frame(scene, ZED_2I, rectification, TURN)])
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
    assert max(colour.named_median_abs[zed_uvc_fit.ColourConversion.BT601_FULL]) <= 2.0
    assert min(colour.named_median_abs[zed_uvc_fit.ColourConversion.BT601_LIMITED]) >= 4.0
    assert max(colour.fitted_median_abs) <= 2.0


def test_a_png_of_the_sdk_unrectified_view_reads_back_by_bt601_in_full_range_as_the_zed_sdk_converts(fitted, tmp_path):
    _, raw_yuv, _ = fitted
    rgb = cv2.transform(raw_yuv, BT601_FULL.affine())
    cv2.imwrite(str(tmp_path / 'LEFT_UNRECTIFIED.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    read = zed_uvc_fit.unrectified_left_yuv(tmp_path / 'LEFT_UNRECTIFIED.png')

    difference = np.abs(read.astype(int) - raw_yuv.astype(int))
    assert np.median(difference) == 0 and np.percentile(difference, 99) <= 2


def test_the_warped_raw_image_that_the_tool_writes_has_the_colour_of_the_sdk_image(tmp_path, monkeypatch):
    scene = _scene()
    rectification = Rectification(model=DistortionModel.RATIONAL, stereo=StereoReading.AS_READ)
    _raw_frame(scene, ZED_2I, rectification, TURN).tofile(tmp_path / 'frame.yuyv')
    cv2.imwrite(str(tmp_path / 'scene.png'), cv2.cvtColor(scene, cv2.COLOR_RGB2BGR))
    out = tmp_path / 'out'
    argv = ['--calibration', ZED_2I, '--raw', tmp_path / 'frame.yuyv', '--sdk', tmp_path / 'scene.png', '--out', out]
    monkeypatch.setattr(sys, 'argv', ['zed_uvc_fit', *map(str, argv)])

    zed_uvc_fit.main()

    warped, sdk = cv2.imread(str(out / 'raw_warped.png')), cv2.imread(str(out / 'sdk.png'))
    assert warped is not None and sdk is not None
    assert np.median(np.abs(warped.astype(int) - sdk.astype(int))) <= 2


def _exact_matches(path: Path, model: DistortionModel) -> tuple[np.ndarray, np.ndarray]:
    """Raw and SDK points of rays of the left sensor, projected forward with the lens model, up to the image edge."""
    calibration = read_calibration(path, HD720, model=model)
    rotation, camera = rectified_left(calibration, Rectification(model=model, stereo=StereoReading.AS_READ))
    x, y = np.meshgrid(np.linspace(-1.5, 1.5, 61), np.linspace(-1.0, 1.0, 41))
    rays = np.stack([x.ravel(), y.ravel(), np.ones(x.size)], axis=1)
    lens = calibration.left
    project = cv2.fisheye.projectPoints if model is DistortionModel.FISHEYE else cv2.projectPoints
    raw = project(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), lens.camera_matrix, lens.distortion)[0][:, 0]
    sdk = rays @ rotation.T @ camera.T
    sdk = sdk[:, :2] / sdk[:, 2:]
    inside = (raw[:, 0] >= 0) & (raw[:, 0] < WIDTH) & (raw[:, 1] >= 0) & (raw[:, 1] < HEIGHT)
    return raw[inside], sdk[inside]


@pytest.mark.parametrize(
    'path, model',
    [(ZED_2I, DistortionModel.PINHOLE), (ZED_2I, DistortionModel.RATIONAL), (ZED_MINI, DistortionModel.FISHEYE)],
)
def test_the_calibration_alone_fits_exact_matches_up_to_the_edge_of_the_image(path, model):
    raw, sdk = _exact_matches(path, model)

    fit = _fit_of(zed_uvc_fit.fit_geometry(path, HD720, raw, sdk), model, StereoReading.AS_READ, FreeParameters.NONE)

    assert raw[:, 0].min() < 25 and raw[:, 0].max() > WIDTH - 25
    assert fit.p90_px < 0.01 and fit.inlier_share == 1.0
    assert fit.dropped == 0


def test_a_lens_model_whose_inversion_misses_the_matches_gets_no_fit_and_the_others_stay(monkeypatch):
    raw, sdk = _exact_matches(ZED_MINI, DistortionModel.FISHEYE)
    monkeypatch.setattr(zed_uvc_fit.cv2, 'undistortPointsIter', lambda points, *_: np.zeros_like(points))

    fits = zed_uvc_fit.fit_geometry(ZED_MINI, HD720, raw, sdk)

    assert {fit.model for fit in fits} == {DistortionModel.FISHEYE}
    fit = _fit_of(fits, DistortionModel.FISHEYE, StereoReading.AS_READ, FreeParameters.NONE)
    assert fit.p90_px < 0.01


def test_a_match_that_the_lens_inversion_misses_counts_as_a_miss_of_the_fit(monkeypatch):
    raw, sdk = _exact_matches(ZED_2I, DistortionModel.RATIONAL)
    radius = np.linalg.norm(raw - [WIDTH / 2, HEIGHT / 2], axis=1)
    central = radius <= np.quantile(radius, 0.3)
    inverse = cv2.undistortPointsIter

    def inverts_the_centre_only(points, *args):
        normalised = inverse(points, *args)
        normalised[~central] = 0.0
        return normalised

    monkeypatch.setattr(zed_uvc_fit.cv2, 'undistortPointsIter', inverts_the_centre_only)

    fits = zed_uvc_fit.fit_geometry(ZED_2I, HD720, raw, sdk)
    fit = _fit_of(fits, DistortionModel.RATIONAL, StereoReading.AS_READ, FreeParameters.NONE)

    assert fit.dropped == np.count_nonzero(~central)
    assert fit.median_px == np.inf
    assert fit.inlier_share == pytest.approx(central.mean())


def test_no_fit_comes_back_when_no_lens_model_inverts_the_matches(monkeypatch):
    raw, sdk = _exact_matches(ZED_2I, DistortionModel.RATIONAL)
    monkeypatch.setattr(zed_uvc_fit, 'ROUND_TRIP_PX', 0.0)

    assert zed_uvc_fit.fit_geometry(ZED_2I, HD720, raw, sdk) == []


def test_the_sensor_camera_of_a_file_whose_fy_differs_from_fx_fits_and_warps_its_own_frame(tmp_path):
    lines, section = [], ''
    for line in ZED_2I.read_text().splitlines():
        section = line if line.startswith('[') else section
        if section == '[LEFT_CAM_HD]' and line.startswith('fy='):
            line = f'fy={1.02 * float(line[3:])}'
        lines.append(line)
    path = calibration_file(20000001, tmp_path)
    path.write_text('\n'.join(lines))
    model, stereo, sensor = DistortionModel.RATIONAL, StereoReading.AS_READ, OutputCamera.SENSOR
    calibration = read_calibration(path, HD720, model=model)
    scene = _scene(seed=1)
    raw_yuv = zed_uvc_fit.raw_left_yuv([
        _raw_frame(scene, path, Rectification(model=model, stereo=stereo, camera=sensor), np.zeros(3))
    ])
    raw, sdk = zed_uvc_fit.feature_matches(raw_yuv[..., 0], cv2.cvtColor(scene, cv2.COLOR_RGB2GRAY))

    fit = _fit_of(zed_uvc_fit.fit_geometry(path, HD720, raw, sdk), model, stereo, FreeParameters.NONE, camera=sensor)
    colour = zed_uvc_fit.fit_colour(zed_uvc_fit.warp_to_sdk(calibration, fit, raw_yuv), scene)

    assert fit.median_px < 0.5
    np.testing.assert_allclose(fit.focal_px, np.diag(calibration.left.camera_matrix)[:2])
    assert max(colour.named_median_abs[zed_uvc_fit.ColourConversion.BT601_FULL]) <= 2.0
