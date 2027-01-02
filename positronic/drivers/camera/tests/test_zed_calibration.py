"""The ZED calibration file, the rectification maps of both eyes made from it, and the YUV to RGB conversion."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from positronic.drivers.camera.zed_calibration import (
    BT601_FULL,
    BT601_LIMITED,
    DEFAULT_RECTIFICATION,
    CameraMatrix,
    DistortionModel,
    Eye,
    OutputCamera,
    Rectification,
    Resolution,
    StereoCalibration,
    StereoReading,
    YuvToRgb,
    calibration_file,
    read_calibration,
    rectification_maps,
    rectified,
    yuyv_to_yuv,
)

FIXTURES = Path(__file__).parent / 'fixtures'
# A ZED 2i file: per-resolution sections with k1, k2, p1, p2, k3, and LEFT_DISTO and RIGHT_DISTO with 8 coefficients.
ZED_2I = calibration_file(20000001, FIXTURES)
# A ZED Mini file: per-resolution sections with k1 to k4 only.
ZED_MINI = calibration_file(10000001, FIXTURES)
HD720 = Resolution.HD720


def test_a_zed_2i_file_reads_the_rational_model_of_its_disto_sections():
    calibration = read_calibration(ZED_2I, HD720)

    assert calibration.left.model is DistortionModel.RATIONAL
    np.testing.assert_allclose(
        calibration.left.distortion,
        [0.175212978, 0.497417028, -0.000171053983, 0.0000114003106, 0.327049793, 0.281810156, 0.373060985, 0.43202237],
    )
    np.testing.assert_allclose(np.diag(calibration.left.camera_matrix), [532.47378047906, 532.45901199027, 1.0])
    np.testing.assert_allclose(calibration.left.camera_matrix[:2, 2], [630.11686939945, 335.24296126387])
    np.testing.assert_allclose(calibration.rotation_vector, [0.004885510683317276, 0.009086792816099405, 0.0023751494])
    np.testing.assert_allclose(calibration.translation, [119.69498167916, -0.06864217729607391, 0.6645578849152475])


def test_a_zed_2i_file_read_with_the_pinhole_model_takes_the_five_coefficients_of_the_resolution_section():
    calibration = read_calibration(ZED_2I, HD720, model=DistortionModel.PINHOLE)

    np.testing.assert_allclose(
        calibration.left.distortion, [0.175212978, 0.497417028, -0.000171053983, 0.0000114003106, 0.327049793]
    )


def test_a_zed_mini_file_with_k1_to_k4_and_no_p1_reads_the_fisheye_model():
    calibration = read_calibration(ZED_MINI, HD720)

    assert calibration.left.model is DistortionModel.FISHEYE
    np.testing.assert_allclose(calibration.left.distortion, [-0.0308514, 0.0134765, -0.00473326, 0.00382618])
    np.testing.assert_allclose(calibration.left.camera_matrix[:2, 2], [636.305, 357.9735])


def test_each_resolution_reads_its_own_section():
    calibration = read_calibration(ZED_2I, Resolution.HD1080)

    assert calibration.left.camera_matrix[0, 0] == pytest.approx(1064.9475609581161)
    assert calibration.left.camera_matrix[0, 2] == pytest.approx(943.2337387989)


def test_a_missing_calibration_file_raises_and_names_its_path(tmp_path):
    with pytest.raises(FileNotFoundError, match=str(tmp_path / 'SN1.conf')):
        read_calibration(calibration_file(1, tmp_path), HD720)


def test_a_file_whose_section_lacks_a_principal_point_raises_and_names_the_section_and_the_value(tmp_path):
    lines, section = [], ''
    for line in ZED_2I.read_text().splitlines():
        section = line if line.startswith('[') else section
        if not (section == '[LEFT_CAM_HD]' and line.startswith('cx')):
            lines.append(line)
    (tmp_path / 'SN20000001.conf').write_text('\n'.join(lines))

    with pytest.raises(ValueError, match=r'\[LEFT_CAM_HD\] has no cx'):
        read_calibration(calibration_file(20000001, tmp_path), HD720)


def test_a_zed_mini_file_read_with_the_pinhole_model_takes_its_missing_p1_and_p2_as_zero():
    calibration = read_calibration(ZED_MINI, HD720, model=DistortionModel.PINHOLE)

    assert calibration.left.distortion[2:4].tolist() == [0.0, 0.0]


# The rectified left camera that ZED SDK 5.0.7 reports for each fixture file at HD720, with self-calibration off
SDK_CAMERA = {
    ZED_2I: CameraMatrix(HD720, fx=545.9794311523438, fy=545.9794311523438, cx=639.4904174804688, cy=352.2570495605469),
    ZED_MINI: CameraMatrix(HD720, fx=732.27880859375, fy=732.27880859375, cx=635.42138671875, cy=358.09442138671875),
}


def test_the_default_rectification_of_a_zed_2i_file_gives_the_rectified_camera_of_the_zed_sdk():
    _, camera = rectified(read_calibration(ZED_2I, HD720), DEFAULT_RECTIFICATION)
    sdk = SDK_CAMERA[ZED_2I]

    assert (camera[0, 0], camera[1, 1]) == (pytest.approx(sdk.fx, abs=0.2), pytest.approx(sdk.fy, abs=0.2))
    assert (camera[0, 2], camera[1, 2]) == (pytest.approx(sdk.cx, abs=0.05), pytest.approx(sdk.cy, abs=0.05))


@pytest.mark.parametrize('path', [ZED_2I, ZED_MINI])
def test_a_set_camera_matrix_is_the_output_camera_and_keeps_the_stereo_rotation(path):
    calibration = read_calibration(path, HD720)
    rotation, camera = rectified(calibration, Rectification(camera=SDK_CAMERA[path]))
    default_rotation, _ = rectified(calibration, DEFAULT_RECTIFICATION)

    sdk = SDK_CAMERA[path]
    np.testing.assert_array_equal(camera, [[sdk.fx, 0.0, sdk.cx], [0.0, sdk.fy, sdk.cy], [0.0, 0.0, 1.0]])
    np.testing.assert_array_equal(rotation, default_rotation)


def test_a_camera_matrix_of_another_resolution_raises_and_names_both_resolutions():
    calibration = read_calibration(ZED_MINI, Resolution.HD1080)

    with pytest.raises(ValueError, match=r'hd720.*hd1080'):
        rectified(calibration, Rectification(camera=SDK_CAMERA[ZED_MINI]))


def test_a_rectification_with_a_camera_matrix_refuses_a_second_focal_length():
    with pytest.raises(ValueError, match='focal_px'):
        Rectification(camera=SDK_CAMERA[ZED_MINI], focal_px=600.0)


# Each case by its id: a calibration file, and a rectification of it
RECTIFICATIONS: dict[str, tuple[Path, Rectification]] = {
    'zed2i-rational': (ZED_2I, Rectification()),
    # At alpha 0 the 5 coefficients alone zoom the image about 5.5 times, so this case sets the focal length.
    'zed2i-pinhole': (ZED_2I, Rectification(model=DistortionModel.PINHOLE, focal_px=532.0)),
    'zed2i-transposed': (ZED_2I, Rectification(stereo=StereoReading.TRANSPOSED)),
    'zed2i-as-read': (ZED_2I, Rectification(stereo=StereoReading.AS_READ)),
    'zed2i-undistort-only': (ZED_2I, Rectification(stereo=StereoReading.NONE, alpha=0.5)),
    'zed2i-focal': (ZED_2I, Rectification(focal_px=500.0)),
    'mini-fisheye': (ZED_MINI, Rectification()),
    'mini-fisheye-sdk-camera': (ZED_MINI, Rectification(camera=SDK_CAMERA[ZED_MINI])),
    'mini-pinhole': (ZED_MINI, Rectification(model=DistortionModel.PINHOLE)),
    'mini-fisheye-undistort-only': (ZED_MINI, Rectification(stereo=StereoReading.NONE)),
}
CASES = [
    pytest.param(path, rectification, eye, id=f'{name}-{eye.name.lower()}')
    for name, (path, rectification) in RECTIFICATIONS.items()
    for eye in Eye
    if eye is Eye.LEFT or rectification.stereo is not StereoReading.NONE
]


def _rectified_points(
    calibration: StereoCalibration, rectification: Rectification, raw: np.ndarray, eye: Eye = Eye.LEFT
) -> np.ndarray:
    """Where the rectified image of ``eye`` shows each point of its raw image, by OpenCV's point functions."""
    rotation, camera = rectified(calibration, rectification, eye)
    lens = calibration.left if eye is Eye.LEFT else calibration.right
    points = raw.reshape(-1, 1, 2)
    if lens.model is DistortionModel.FISHEYE:
        return cv2.fisheye.undistortPoints(points, lens.camera_matrix, lens.distortion, R=rotation, P=camera)[:, 0]
    return cv2.undistortPoints(points, lens.camera_matrix, lens.distortion, R=rotation, P=camera)[:, 0]


@pytest.mark.parametrize(('path', 'rectification', 'eye'), CASES)
def test_the_maps_send_each_rectified_pixel_to_the_raw_pixel_that_the_lens_model_projects_there(
    path: Path, rectification: Rectification, eye: Eye
):
    calibration = read_calibration(path, HD720, model=rectification.model)
    map_xy, map_fraction = rectification_maps(calibration, rectification, eye)
    maps = cv2.convertMaps(map_xy, map_fraction, cv2.CV_32FC1)
    # Near the centre, where the iterative undistortion of OpenCV converges for every model here.
    raw = np.array([[640.0, 360.0], [500.0, 300.0], [800.0, 420.0], [450.0, 450.0], [850.0, 250.0]])

    rectified = _rectified_points(calibration, rectification, raw, eye)

    for (x, y), expected in zip(rectified, raw, strict=True):
        column, row = round(x), round(y)
        assert 0 <= column < 1280 and 0 <= row < 720
        # The map holds whole pixels, so read it at the nearest one and allow the sub-pixel step there.
        mapped = np.array([maps[0][row, column], maps[1][row, column]])
        assert np.abs(mapped - expected).max() < 1.0, (mapped, expected)


@pytest.mark.parametrize('size', [(640, 360), (320, 360)])
@pytest.mark.parametrize(('path', 'rectification', 'eye'), CASES)
def test_the_maps_at_a_smaller_size_read_the_raw_point_that_the_full_size_maps_read_at_the_scaled_pixel(
    path: Path, rectification: Rectification, eye: Eye, size: tuple[int, int]
):
    calibration = read_calibration(path, HD720, model=rectification.model)
    full_x, full_y = cv2.convertMaps(*rectification_maps(calibration, rectification, eye), cv2.CV_32FC1)
    small_x, small_y = cv2.convertMaps(*rectification_maps(calibration, rectification, eye, size), cv2.CV_32FC1)
    factor_x, factor_y = 1280 // size[0], 720 // size[1]

    # Pixel x of an area shrink by `factor` covers the raw pixels from factor * x to factor * x + factor - 1
    raw_x, raw_y = (small_x + 0.5) * factor_x - 0.5, (small_y + 0.5) * factor_y - 0.5

    assert small_x.shape == (size[1], size[0])
    # The maps hold 1/32 of a pixel. The grid of a resize is (factor - 1) / 2 pixels away.
    np.testing.assert_allclose(raw_x, full_x[::factor_y, ::factor_x], atol=factor_x / 32)
    np.testing.assert_allclose(raw_y, full_y[::factor_y, ::factor_x], atol=factor_y / 32)


def _sensor_points(
    calibration: StereoCalibration, rectification: Rectification, scene_mm: np.ndarray, eye: Eye
) -> np.ndarray:
    """Where the raw image of ``eye`` shows each point of ``scene_mm``, in the left sensor's frame.

    The right sensor's pose is the rotation vector and the translation of the file, with the baseline negated.
    """
    lens = calibration.left if eye is Eye.LEFT else calibration.right
    rotation_vector, translation = np.zeros(3), np.zeros(3)
    if eye is Eye.RIGHT:
        rotation_vector, translation = calibration.rotation_vector, calibration.translation * [-1.0, 1.0, 1.0]
    points = scene_mm.reshape(-1, 1, 3)
    if lens.model is DistortionModel.FISHEYE:
        projected, _ = cv2.fisheye.projectPoints(
            points, rotation_vector, translation, lens.camera_matrix, lens.distortion
        )
    else:
        projected, _ = cv2.projectPoints(points, rotation_vector, translation, lens.camera_matrix, lens.distortion)
    return _rectified_points(calibration, rectification, projected.reshape(-1, 2), eye)


@pytest.mark.parametrize('path', [ZED_2I, ZED_MINI])
def test_both_rectified_eyes_show_a_point_on_one_row_with_the_disparity_of_its_depth(path: Path):
    calibration = read_calibration(path, HD720)
    scene_mm = np.array([[-300.0, -100.0, 800.0], [0.0, 0.0, 1500.0], [250.0, 150.0, 3000.0], [100.0, -200.0, 6000.0]])

    left = _sensor_points(calibration, DEFAULT_RECTIFICATION, scene_mm, Eye.LEFT)
    right = _sensor_points(calibration, DEFAULT_RECTIFICATION, scene_mm, Eye.RIGHT)

    _, camera = rectified(calibration, DEFAULT_RECTIFICATION)
    baseline_mm = np.linalg.norm(calibration.translation)
    np.testing.assert_allclose(left[:, 1], right[:, 1], atol=0.05)
    # A point in front of the camera is further right in the left eye: the eyes are not swapped.
    np.testing.assert_allclose(left[:, 0] - right[:, 0], camera[0, 0] * baseline_mm / scene_mm[:, 2], rtol=0.01)


def test_the_right_eye_needs_a_stereo_reading():
    with pytest.raises(ValueError, match='StereoReading.NONE'):
        rectified(read_calibration(ZED_2I, HD720), Rectification(stereo=StereoReading.NONE), Eye.RIGHT)


def test_at_alpha_0_every_rectified_pixel_of_a_zed_2i_comes_from_inside_the_raw_image():
    calibration = read_calibration(ZED_2I, HD720)
    map_x, map_y = cv2.convertMaps(*rectification_maps(calibration, Rectification()), cv2.CV_32FC1)

    assert map_x.min() >= -1.0 and map_x.max() <= 1280.0
    assert map_y.min() >= -1.0 and map_y.max() <= 720.0


def test_a_set_focal_length_replaces_the_focal_length_and_keeps_the_principal_point():
    calibration = read_calibration(ZED_2I, HD720)
    _, default = rectified(calibration, Rectification())
    _, focal = rectified(calibration, Rectification(focal_px=500.0))

    assert (focal[0, 0], focal[1, 1]) == (500.0, 500.0)
    np.testing.assert_array_equal(focal[:2, 2], default[:2, 2])


@pytest.mark.parametrize('path', [ZED_2I, ZED_MINI])
def test_the_sensor_output_camera_is_the_left_camera_matrix_of_the_file_and_keeps_the_stereo_rotation(path):
    calibration = read_calibration(path, HD720)
    rotation, camera = rectified(calibration, Rectification(camera=OutputCamera.SENSOR))
    rectified_rotation, _ = rectified(calibration, Rectification())

    np.testing.assert_array_equal(camera, calibration.left.camera_matrix)
    np.testing.assert_array_equal(rotation, rectified_rotation)


def test_the_stereo_rotation_rotates_the_rectified_view_by_the_same_angle_however_it_is_read():
    calibration = read_calibration(ZED_2I, HD720)
    angles = {
        reading: np.degrees(np.linalg.norm(cv2.Rodrigues(rectified(calibration, Rectification(stereo=reading))[0])[0]))
        for reading in (StereoReading.AS_READ, StereoReading.TRANSPOSED, StereoReading.NEGATED_BASELINE)
    }

    assert all(0.1 < angle < 1.0 for angle in angles.values()), angles
    assert (
        np.degrees(
            np.linalg.norm(cv2.Rodrigues(rectified(calibration, Rectification(stereo=StereoReading.NONE))[0])[0])
        )
        == 0.0
    )


def _yuv(y: int, u: int, v: int) -> np.ndarray:
    return np.array([[[y, u, v]]], dtype=np.uint8)


def test_the_yuv_of_zeros_is_the_colour_that_the_sdk_gives_it():
    assert cv2.transform(_yuv(0, 0, 0), YuvToRgb().affine())[0, 0].tolist() == [0, 135, 0]


def test_limited_range_black_and_white_are_rgb_black_and_white():
    affine = BT601_LIMITED.affine()

    assert cv2.transform(_yuv(16, 128, 128), affine)[0, 0].tolist() == [0, 0, 0]
    assert cv2.transform(_yuv(235, 128, 128), affine)[0, 0].tolist() == [255, 255, 255]


def test_full_range_bt601_keeps_grey_and_white_and_gives_the_yuv_of_zeros_the_colour_of_the_limited_range():
    affine = BT601_FULL.affine()

    assert cv2.transform(_yuv(128, 128, 128), affine)[0, 0].tolist() == [128, 128, 128]
    assert cv2.transform(_yuv(255, 128, 128), affine)[0, 0].tolist() == [255, 255, 255]
    assert cv2.transform(_yuv(0, 0, 0), affine)[0, 0].tolist() == [0, 135, 0]


def test_limited_range_bt601_is_opencvs_within_one_level_where_y_is_not_below_16():
    rng = np.random.default_rng(0)
    yuyv = rng.integers(16, 256, size=(48, 64, 2), dtype=np.uint8)

    ours = cv2.transform(yuyv_to_yuv(yuyv), BT601_LIMITED.affine()).astype(int)
    opencv = cv2.cvtColor(yuyv, cv2.COLOR_YUV2RGB_YUYV).astype(int)

    assert np.abs(ours - opencv).max() <= 1


def test_each_pixel_pair_of_a_yuyv_image_shares_its_u_and_v():
    yuyv = np.array([[[10, 100], [20, 200], [30, 101], [40, 201]]], dtype=np.uint8)

    assert yuyv_to_yuv(yuyv).tolist() == [[[10, 100, 200], [20, 100, 200], [30, 101, 201], [40, 101, 201]]]
