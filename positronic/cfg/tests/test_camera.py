import sys
import types

import configuronic as cfn
import pytest

import positronic.cfg.embodiment
from positronic import keys
from positronic.cfg.hardware import camera
from positronic.drivers.camera import StereoSource, ZedDriver
from positronic.drivers.camera.zed_calibration import DEFAULT_RECTIFICATION, CameraMatrix, Rectification, Resolution


@pytest.fixture(autouse=True)
def _no_camera_matrix_settings(monkeypatch):
    for env in (
        camera.FRANKA_WRIST_ZED_CAMERA_MATRIX_ENV,
        camera.FRANKA_LEFT_ZED_CAMERA_MATRIX_ENV,
        camera.FRANKA_RIGHT_ZED_CAMERA_MATRIX_ENV,
        camera.FRANKA_ZED_DEPTH_MODE_ENV,
        camera.FRANKA_ZED_RIGHT_VIEW_ENV,
    ):
        monkeypatch.delenv(env, raising=False)


def _serial_settings(cameras: dict) -> dict[str, str]:
    return {name: cfg.kwargs['serial_env'] for name, cfg in cameras.items()}


@pytest.mark.parametrize('value', [None, '', 'left-zed'], ids=['unset', 'blank', 'not-a-number'])
def test_a_camera_whose_serial_setting_is_not_a_number_refuses_and_names_the_setting(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(camera.FRANKA_LEFT_ZED_SERIAL_ENV, raising=False)
    else:
        monkeypatch.setenv(camera.FRANKA_LEFT_ZED_SERIAL_ENV, value)

    with pytest.raises(RuntimeError, match=f'Set {camera.FRANKA_LEFT_ZED_SERIAL_ENV} in the environment'):
        camera.sideview_left.instantiate()


def test_each_franka_camera_opens_the_serial_its_setting_names(monkeypatch):
    monkeypatch.delenv(camera.FRANKA_ZED_DRIVER_ENV, raising=False)
    monkeypatch.setitem(sys.modules, 'positronic.drivers.camera.zed', types.SimpleNamespace(SLCamera=dict))
    serials = {
        camera.FRANKA_WRIST_ZED_SERIAL_ENV: 11,
        camera.FRANKA_LEFT_ZED_SERIAL_ENV: 22,
        camera.FRANKA_RIGHT_ZED_SERIAL_ENV: 33,
    }
    for env, serial in serials.items():
        monkeypatch.setenv(env, str(serial))

    for cfg in camera.droid_3cam.values():
        assert cfg.instantiate()['serial_number'] == serials[cfg.kwargs['serial_env']]


def _uvc_driver(monkeypatch) -> None:
    """Set the rig's ZED driver to plain USB video, and make its driver a record of the arguments it gets."""
    monkeypatch.setenv(camera.FRANKA_ZED_DRIVER_ENV, 'uvc')
    module = types.SimpleNamespace(ZedUvcCamera=lambda serial, **kwargs: {'uvc_serial': serial, **kwargs})
    monkeypatch.setitem(sys.modules, 'positronic.drivers.camera.zed_uvc', module)


def test_with_the_uvc_driver_each_camera_of_each_droid_set_opens_its_serial_at_hd720_and_30_fps(monkeypatch):
    _uvc_driver(monkeypatch)
    serials = {
        camera.FRANKA_WRIST_ZED_SERIAL_ENV: 11,
        camera.FRANKA_LEFT_ZED_SERIAL_ENV: 22,
        camera.FRANKA_RIGHT_ZED_SERIAL_ENV: 33,
    }
    for env, serial in serials.items():
        monkeypatch.setenv(env, str(serial))
    models = {camera.FRANKA_WRIST_ZED_SERIAL_ENV: 'zed_m'}

    for cameras in (camera.droid, camera.droid_3cam, camera.droid_left, camera.droid_right):
        for cfg in cameras.values():
            built = cfg.instantiate()
            assert built == {
                'uvc_serial': serials[cfg.kwargs['serial_env']],
                'fps': 30,
                'resolution': 'hd720',
                'rectification': DEFAULT_RECTIFICATION,
                'model': models.get(cfg.kwargs['serial_env']),
                'right_size': None,
            }


def test_with_the_uvc_driver_each_camera_matrix_setting_sets_the_output_camera_of_its_own_camera(monkeypatch):
    _uvc_driver(monkeypatch)
    serials = {
        camera.FRANKA_WRIST_ZED_SERIAL_ENV: 11,
        camera.FRANKA_LEFT_ZED_SERIAL_ENV: 22,
        camera.FRANKA_RIGHT_ZED_SERIAL_ENV: 33,
    }
    for env, serial in serials.items():
        monkeypatch.setenv(env, str(serial))
    monkeypatch.setenv(camera.FRANKA_WRIST_ZED_CAMERA_MATRIX_ENV, 'hd720,700.5,701.25,640.125,360.0625')
    monkeypatch.setenv(camera.FRANKA_RIGHT_ZED_CAMERA_MATRIX_ENV, 'hd720,540,540,639.5,352.5')
    expected = {
        11: Rectification(camera=CameraMatrix(Resolution.HD720, 700.5, 701.25, 640.125, 360.0625)),
        22: DEFAULT_RECTIFICATION,
        33: Rectification(camera=CameraMatrix(Resolution.HD720, 540.0, 540.0, 639.5, 352.5)),
    }

    for cameras in (camera.droid_3cam, camera.droid_right):
        built = [cfg.instantiate() for cfg in cameras.values()]
        assert {each['uvc_serial']: each['rectification'] for each in built} == expected


@pytest.mark.parametrize(
    'value',
    [
        '',
        '700,700,640,360',
        'hd720,700,700,640',
        'hd720,700,700,640,360,1',
        '4k,700,700,640,360',
        'hd720,700,fy,640,360',
        'hd720,nan,700,640,360',
    ],
)
def test_a_camera_matrix_setting_that_is_not_a_camera_matrix_refuses_and_names_the_setting(monkeypatch, value):
    _uvc_driver(monkeypatch)
    monkeypatch.setenv(camera.FRANKA_WRIST_ZED_SERIAL_ENV, '11')
    monkeypatch.setenv(camera.FRANKA_WRIST_ZED_CAMERA_MATRIX_ENV, value)

    with pytest.raises(
        RuntimeError, match=f'Set {camera.FRANKA_WRIST_ZED_CAMERA_MATRIX_ENV} to resolution,fx,fy,cx,cy'
    ):
        camera.droid[keys.WRIST_IMAGE].instantiate()


def test_a_camera_matrix_for_another_resolution_than_the_stream_refuses_and_names_both(monkeypatch):
    _uvc_driver(monkeypatch)
    monkeypatch.setenv(camera.FRANKA_WRIST_ZED_SERIAL_ENV, '11')
    monkeypatch.setenv(camera.FRANKA_WRIST_ZED_CAMERA_MATRIX_ENV, 'vga,350,350,336,188')

    with pytest.raises(RuntimeError, match='is a camera matrix for vga, but the camera sends hd720'):
        camera.droid[keys.WRIST_IMAGE].instantiate()


def test_with_the_zed_sdk_a_camera_matrix_setting_refuses_and_names_the_setting(monkeypatch):
    monkeypatch.delenv(camera.FRANKA_ZED_DRIVER_ENV, raising=False)
    monkeypatch.setenv(camera.FRANKA_WRIST_ZED_SERIAL_ENV, '11')
    monkeypatch.setenv(camera.FRANKA_WRIST_ZED_CAMERA_MATRIX_ENV, 'hd720,700,700,640,360')

    with pytest.raises(RuntimeError, match=f'Unset {camera.FRANKA_WRIST_ZED_CAMERA_MATRIX_ENV}, or set'):
        camera.droid[keys.WRIST_IMAGE].instantiate()


def test_a_zed_driver_setting_that_names_no_driver_refuses_and_names_the_setting(monkeypatch):
    monkeypatch.setenv(camera.FRANKA_ZED_DRIVER_ENV, 'cuda')
    monkeypatch.setenv(camera.FRANKA_LEFT_ZED_SERIAL_ENV, '22')

    with pytest.raises(RuntimeError, match=f"{camera.FRANKA_ZED_DRIVER_ENV} is 'cuda'"):
        camera.sideview_left.instantiate()


def test_the_uvc_driver_refuses_a_stream_that_it_cannot_send(monkeypatch):
    _uvc_driver(monkeypatch)
    monkeypatch.setenv(camera.FRANKA_LEFT_ZED_SERIAL_ENV, '22')

    with pytest.raises(ValueError, match="not view='right'"):
        camera.sideview_left.override(view='right').instantiate()


DEPTH_SETTINGS = ('depth_mode', 'depth_size', 'depth_every', 'depth_step_mm')


def _sdk_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set the rig's ZED driver to the ZED SDK, give each camera a serial, and make `SLCamera` a record of the
    arguments it gets."""
    monkeypatch.delenv(camera.FRANKA_ZED_DRIVER_ENV, raising=False)
    monkeypatch.setitem(sys.modules, 'positronic.drivers.camera.zed', types.SimpleNamespace(SLCamera=dict))
    for env, serial in (
        (camera.FRANKA_WRIST_ZED_SERIAL_ENV, 11),
        (camera.FRANKA_LEFT_ZED_SERIAL_ENV, 22),
        (camera.FRANKA_RIGHT_ZED_SERIAL_ENV, 33),
    ):
        monkeypatch.setenv(env, str(serial))


@pytest.mark.parametrize('cameras', [camera.droid_left, camera.droid_right], ids=['left', 'right'])
def test_a_depth_mode_setting_gives_each_exterior_camera_depth_at_416x234_on_every_second_frame_in_2_mm_steps(
    monkeypatch: pytest.MonkeyPatch, cameras: dict[str, cfn.Config]
):
    _sdk_driver(monkeypatch)
    monkeypatch.setenv(camera.FRANKA_ZED_DEPTH_MODE_ENV, 'ultra')

    built = {name: config.instantiate() for name, config in cameras.items()}

    for name in (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2):
        assert {setting: built[name][setting] for setting in DEPTH_SETTINGS} == {
            'depth_mode': 'ultra',
            'depth_size': (416, 234),
            'depth_every': 2,
            'depth_step_mm': 2,
        }
    assert built[keys.WRIST_IMAGE]['depth_mode'] == 'none'
    assert camera.franka_depth_cameras.instantiate() == (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2)


def test_with_no_depth_mode_setting_no_camera_computes_depth_and_the_rig_observes_none(monkeypatch: pytest.MonkeyPatch):
    _sdk_driver(monkeypatch)

    assert {config.instantiate()['depth_mode'] for config in camera.droid_3cam.values()} == {'none'}
    assert camera.franka_depth_cameras.instantiate() == ()


def test_the_uvc_driver_refuses_a_depth_mode_and_names_the_setting(monkeypatch: pytest.MonkeyPatch):
    _uvc_driver(monkeypatch)
    monkeypatch.setenv(camera.FRANKA_LEFT_ZED_SERIAL_ENV, '22')
    monkeypatch.setenv(camera.FRANKA_ZED_DEPTH_MODE_ENV, 'ultra')

    with pytest.raises(RuntimeError, match=f'Unset {camera.FRANKA_ZED_DEPTH_MODE_ENV}'):
        camera.droid_3cam[keys.EXTERIOR_IMAGE].instantiate()


@pytest.mark.parametrize('driver', ZedDriver)
@pytest.mark.parametrize('cameras', [camera.droid_left, camera.droid_right], ids=['left', 'right'])
def test_a_right_view_setting_gives_each_exterior_camera_a_right_view_at_640x360(
    monkeypatch: pytest.MonkeyPatch, cameras: dict[str, cfn.Config], driver: ZedDriver
):
    _sdk_driver(monkeypatch)
    if driver is ZedDriver.UVC:
        _uvc_driver(monkeypatch)
    monkeypatch.setenv(camera.FRANKA_ZED_RIGHT_VIEW_ENV, '1')

    built = {name: config.instantiate() for name, config in cameras.items()}

    assert {name: built[name]['right_size'] for name in built} == {
        keys.WRIST_IMAGE: None,
        keys.EXTERIOR_IMAGE: (640, 360),
        keys.EXTERIOR_IMAGE_2: (640, 360),
    }


@pytest.mark.parametrize('value', [None, '0'], ids=['unset', 'zero'])
def test_with_the_right_view_setting_off_no_camera_sends_a_right_view(
    monkeypatch: pytest.MonkeyPatch, value: str | None
):
    _sdk_driver(monkeypatch)
    if value is not None:
        monkeypatch.setenv(camera.FRANKA_ZED_RIGHT_VIEW_ENV, value)

    assert {config.instantiate()['right_size'] for config in camera.droid_3cam.values()} == {None}


def test_a_right_view_setting_that_is_not_0_or_1_refuses_and_names_the_setting(monkeypatch: pytest.MonkeyPatch):
    _sdk_driver(monkeypatch)
    monkeypatch.setenv(camera.FRANKA_ZED_RIGHT_VIEW_ENV, 'yes')

    with pytest.raises(RuntimeError, match=f"{camera.FRANKA_ZED_RIGHT_VIEW_ENV} is 'yes'"):
        camera.franka_right_size.instantiate()


@pytest.mark.parametrize(
    'cameras',
    [
        camera.droid,
        camera.droid_left,
        camera.droid_right,
        positronic.cfg.embodiment.yam_bimanual.kwargs['cameras'],
        positronic.cfg.embodiment.yam_bimanual_yambox.kwargs['cameras'],
    ],
    ids=['droid', 'droid_left', 'droid_right', 'yam', 'yambox'],
)
def test_only_the_scene_of_a_wrist_zed_can_be_dark(monkeypatch: pytest.MonkeyPatch, cameras: dict[str, cfn.Config]):
    _sdk_driver(monkeypatch)
    wrists = {keys.WRIST_IMAGE, keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE}

    can_be_dark = {name for name, cfg in cameras.items() if cfg.instantiate().get('scene_can_be_dark', False)}

    assert can_be_dark == wrists & set(cameras)


def test_each_sided_droid_declares_the_three_camera_observation_keys():
    three = {keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2}

    assert set(camera.droid_left) == set(camera.droid_3cam) == three
    assert set(camera.droid_right) == three


def test_the_two_sides_bind_different_sideviews_and_share_the_wrist():
    left, right = _serial_settings(camera.droid_left), _serial_settings(camera.droid_right)

    assert left[keys.EXTERIOR_IMAGE] != right[keys.EXTERIOR_IMAGE]
    assert left[keys.WRIST_IMAGE] == right[keys.WRIST_IMAGE]


def test_each_side_takes_its_own_sideview_first_and_the_other_second():
    """`exterior` holds the named side and `exterior_2` the other, so the two dicts hold them
    swapped."""
    left, right = _serial_settings(camera.droid_left), _serial_settings(camera.droid_right)
    declared_left = camera.sideview_left.kwargs['serial_env']
    declared_right = camera.sideview_right.kwargs['serial_env']

    assert (left[keys.EXTERIOR_IMAGE], left[keys.EXTERIOR_IMAGE_2]) == (declared_left, declared_right)
    assert (right[keys.EXTERIOR_IMAGE], right[keys.EXTERIOR_IMAGE_2]) == (declared_right, declared_left)


def test_an_at_reference_overrides_cameras_and_leaves_a_sibling_override_standing():
    """An `@` reference resolves to a plain dict, and overriding `cameras` alone leaves a sibling
    override on the same config standing."""

    @cfn.config()
    def arm(brake_after_idle_s: float = 0.0):
        return brake_after_idle_s

    @cfn.config(robot_arm=arm, cameras=camera.droid)
    def embodiment(robot_arm, cameras):
        return robot_arm, cameras

    right_sideview_ref = '@positronic.cfg.hardware.camera.droid_right'

    pinned = embodiment.override(robot_arm=arm.override(brake_after_idle_s=600.0))
    bound = cfn.Config(lambda e: e, e=pinned).override(**{'e.cameras': right_sideview_ref}).kwargs['e']

    assert _serial_settings(bound.kwargs['cameras']) == _serial_settings(camera.droid_right)
    assert bound.kwargs['robot_arm'].kwargs == {'brake_after_idle_s': 600.0}
    assert _serial_settings(camera.droid) != _serial_settings(camera.droid_right)  # the module dict is not mutated


def test_each_yam_d405_opens_the_colour_stream_of_the_usb_serial_its_setting_names_at_640x480(monkeypatch):
    monkeypatch.setenv(camera.YAM_TOP_D405_SERIAL_ENV, '111111111111')
    monkeypatch.setenv(camera.YAM_WRIST_LEFT_D405_SERIAL_ENV, '222222222222')
    monkeypatch.setenv(camera.YAM_WRIST_RIGHT_D405_SERIAL_ENV, '333333333333')
    expected = {
        camera.yam_d405_top: '111111111111',
        camera.yam_d405_wrist_left: '222222222222',
        camera.yam_d405_wrist_right: '333333333333',
    }

    for cfg, serial in expected.items():
        built = cfg.instantiate()
        assert built.device_path == camera.D405_COLOR_DEVICE.format(serial=serial)
        assert (built.width, built.height, built.fps, built.pixel_format) == (640, 480, 30, 'YUYV')


def test_a_d405_opens_the_device_of_a_link_template_that_a_rig_sets(monkeypatch):
    monkeypatch.setenv(camera.YAM_TOP_D405_SERIAL_ENV, '111111111111')
    template = '/dev/v4l/by-id/usb-Intel_RealSense_D405_{serial}-video-index0'
    built = camera.yam_d405_top.override(device_path_template=template).instantiate()
    assert built.device_path == '/dev/v4l/by-id/usb-Intel_RealSense_D405_111111111111-video-index0'


def test_a_d405_serial_keeps_its_leading_zero_in_the_device_path(monkeypatch):
    monkeypatch.setenv(camera.YAM_TOP_D405_SERIAL_ENV, '012345678901')
    assert camera.yam_d405_top.instantiate().device_path == camera.D405_COLOR_DEVICE.format(serial='012345678901')


def test_a_d405_whose_serial_setting_is_unset_refuses_and_names_the_setting(monkeypatch):
    monkeypatch.delenv(camera.YAM_WRIST_LEFT_D405_SERIAL_ENV, raising=False)

    with pytest.raises(RuntimeError, match=f'Set {camera.YAM_WRIST_LEFT_D405_SERIAL_ENV} in the environment'):
        camera.yam_d405_wrist_left.instantiate()


def test_the_franka_exterior_and_the_yambox_zed_top_send_stereo_pairs_and_the_yambox_d405_top_does_not(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv(camera.FRANKA_LEFT_ZED_SERIAL_ENV, '22')
    monkeypatch.setenv(camera.YAM_TOP_D405_SERIAL_ENV, '111111111111')
    zed_top = positronic.cfg.embodiment.yam_bimanual_yambox.kwargs['cameras'][keys.EXTERIOR_IMAGE]
    d405_top = positronic.cfg.embodiment.yam_bimanual_yambox_d405.kwargs['cameras'][keys.EXTERIOR_IMAGE]
    assert isinstance(camera.droid_3cam[keys.EXTERIOR_IMAGE].instantiate(), StereoSource)
    assert isinstance(zed_top.instantiate(), StereoSource)
    assert not isinstance(d405_top.instantiate(), StereoSource)
