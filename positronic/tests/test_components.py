import pickle
from collections.abc import Callable

import pytest

import pimm
from pimm.core import ControlSystem
from positronic.drivers.camera.linux_video import LinuxVideo
from positronic.drivers.camera.luxonis import LuxonisCamera
from positronic.drivers.camera.opencv import OpenCVCamera
from positronic.drivers.camera.zed import SLCamera
from positronic.drivers.sound import SoundSystem
from positronic.gui.dpg import DearpyguiUi


def _make_linux_video() -> ControlSystem:
    return LinuxVideo('/dev/video0', 640, 480, 30, 'MJPG')


def _make_opencv_camera() -> ControlSystem:
    return OpenCVCamera(0, (640, 480), 30)


def _make_luxonis_camera() -> ControlSystem:
    return LuxonisCamera(30)


def test_dearpygui_ui_is_picklable():
    gui = DearpyguiUi()
    original_receiver = gui.cameras['cam']

    data = pickle.dumps(gui)
    restored = pickle.loads(data)

    assert isinstance(original_receiver, pimm.ControlSystemReceiver)
    assert isinstance(restored.cameras['cam'], pimm.ControlSystemReceiver)
    assert isinstance(restored.cameras['new_cam'], pimm.ControlSystemReceiver)


def test_zed_slcamera_is_picklable():
    cam = SLCamera(depth_mode='none')
    pickle.dumps(cam)


@pytest.mark.parametrize(
    'factory',
    [
        pytest.param(_make_linux_video, id='LinuxVideo'),
        pytest.param(_make_opencv_camera, id='OpenCVCamera'),
        pytest.param(_make_luxonis_camera, id='LuxonisCamera'),
    ],
)
def test_camera_drivers_are_picklable(factory: Callable[[], ControlSystem]):
    cam = factory()
    assert isinstance(cam, ControlSystem)
    pickle.dumps(cam)


def test_sound_system_level_to_frequency_clamps_extreme_values():
    sound = SoundSystem()
    # Extremely large level should not overflow (regression for pow overflow).
    master_volume, frequency = sound._level_to_frequency(1e300)
    assert master_volume == sound.enable_master_volume
    assert 0.0 < frequency < sound.sample_rate / 2.0
