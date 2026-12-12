import os
from enum import StrEnum

import configuronic as cfn

from positronic import keys
from positronic.drivers.fakes.zed import FakeSLCamera


@cfn.config()
def linux_video(**kwargs):
    from positronic.drivers.camera.linux_video import LinuxVideo

    return LinuxVideo(**kwargs)


arducam_left = linux_video.override(
    device_path='/dev/v4l/by-id/usb-Arducam_Technology_Co.__Ltd._Arducam_UC684_UC684LEFT-video-index0',
    width=1920,
    height=1080,
    fps=30,
    pixel_format='MJPG',
)


arducam_right = arducam_left.override(
    device_path='/dev/v4l/by-id/usb-Arducam_Technology_Co.__Ltd._Arducam_UC684_UC684RIGHT-video-index0'
)


@cfn.config()
def zed(**kwargs):
    from positronic.drivers.camera.zed import SLCamera

    return SLCamera(**kwargs)


# Each Franka DROID rig carries its own cameras, so the rig's environment names their serial numbers.
FRANKA_WRIST_ZED_SERIAL_ENV = 'FRANKA_WRIST_ZED_SERIAL'
FRANKA_LEFT_ZED_SERIAL_ENV = 'FRANKA_LEFT_ZED_SERIAL'
FRANKA_RIGHT_ZED_SERIAL_ENV = 'FRANKA_RIGHT_ZED_SERIAL'
# The rig's environment also names the driver of its ZED cameras. Unset is the ZED SDK.
FRANKA_ZED_DRIVER_ENV = 'FRANKA_ZED_DRIVER'


class ZedDriver(StrEnum):
    """The driver of a ZED camera: the ZED SDK, or plain USB video for a host with no NVIDIA GPU."""

    SDK = 'sdk'
    UVC = 'uvc'


def _zed_driver_from_env() -> ZedDriver:
    value = os.environ.get(FRANKA_ZED_DRIVER_ENV, ZedDriver.SDK.value)
    try:
        return ZedDriver(value)
    except ValueError:
        names = ', '.join(driver.value for driver in ZedDriver)
        raise RuntimeError(
            f'{FRANKA_ZED_DRIVER_ENV} is {value!r}. Set it to one of {names}, or leave it unset for the ZED SDK.'
        ) from None


def _serial_from_env(serial_env: str, serial_name: str) -> str:
    """The digits of the serial number in the environment variable `serial_env`, leading zeros kept. `serial_name` says
    which serial it must hold."""
    serial = os.environ.get(serial_env)
    if serial is None or not serial.isdigit():
        found = 'is not set' if serial is None else f'is {serial!r}, which is not a serial number'
        raise RuntimeError(
            f'{serial_env} {found}. Set {serial_env} in the environment to the {serial_name}, '
            f'for example {serial_env}=12345678.'
        )
    return serial


def _zed_uvc(
    serial: int, view: str = 'left', resolution: str = 'hd720', fps: int = 30, image_enhancement: bool = False
):
    """The plain USB video driver of a ZED, for the stream arguments of the SDK driver that it can serve."""
    if view != 'left' or image_enhancement:
        raise ValueError(
            f'The plain USB video driver of a ZED sends the left view with no image enhancement, not view={view!r} '
            f'and image_enhancement={image_enhancement!r}'
        )
    from positronic.drivers.camera.zed_calibration import Resolution
    from positronic.drivers.camera.zed_uvc import ZedUvcCamera

    return ZedUvcCamera(serial, fps=fps, resolution=Resolution(resolution))


@cfn.config()
def zed_from_env(serial_env: str, **kwargs):
    """A ZED camera whose serial number is the value of the environment variable `serial_env`, run by the driver
    that `FRANKA_ZED_DRIVER_ENV` names."""
    serial = int(_serial_from_env(serial_env, 'serial number of the ZED camera'))
    if _zed_driver_from_env() is ZedDriver.UVC:
        return _zed_uvc(serial, **kwargs)
    from positronic.drivers.camera.zed import SLCamera

    return SLCamera(serial_number=serial, **kwargs)


zed_m = zed_from_env.override(serial_env=FRANKA_WRIST_ZED_SERIAL_ENV)
sideview_left = zed_from_env.override(serial_env=FRANKA_LEFT_ZED_SERIAL_ENV)
sideview_right = zed_from_env.override(serial_env=FRANKA_RIGHT_ZED_SERIAL_ENV)

_DROID_STREAM = {'view': 'left', 'resolution': 'hd720', 'fps': 30, 'image_enhancement': False}

droid = {
    keys.WRIST_IMAGE: zed_m.override(**_DROID_STREAM),
    keys.EXTERIOR_IMAGE: sideview_left.override(**_DROID_STREAM),
}

droid_3cam = {**droid, keys.EXTERIOR_IMAGE_2: sideview_right.override(**_DROID_STREAM)}

zed_fake = cfn.Config(FakeSLCamera)
droid_fake = dict.fromkeys(droid, zed_fake)
droid_3cam_fake = dict.fromkeys(droid_3cam, zed_fake)

# `droid_left` holds `sideview_left` under `exterior`; `droid_right` holds `sideview_right` there.
# FOOTGUN: `exterior` and `exterior_2` hold opposite sideviews in the two dicts.
droid_left = droid_3cam  # the unsided three-camera set already binds the left sideview as `exterior`
droid_right = {
    **droid_3cam,
    keys.EXTERIOR_IMAGE: sideview_right.override(**_DROID_STREAM),
    keys.EXTERIOR_IMAGE_2: sideview_left.override(**_DROID_STREAM),
}

# YAM station (brunello): ZED X overhead + two ZED X One wrist cameras on the ZED Link Duo.
zed_x_top = zed.override(serial_number=48953814)
zed_x_one_left = zed.override(serial_number=309745677, mono=True)
zed_x_one_right = zed.override(serial_number=303714482, mono=True)

# YAM station (yambox): the same rig as brunello, with the cameras this station carries. Each wrist serial is
# checked against its arm in recorded episodes: its video changes most on the frames where that arm moves alone.
yambox_zed_x_top = zed.override(serial_number=47582904)
yambox_zed_x_one_left = zed.override(serial_number=309151692, mono=True)
yambox_zed_x_one_right = zed.override(serial_number=301008060, mono=True)


# A RealSense D405 shows its colour stream as a UVC device, at this link. The serial in the link is the USB serial of
# the camera, which is not the serial that the RealSense SDK reports. The node index depends on the host's kernel.
D405_COLOR_DEVICE = (
    '/dev/v4l/by-id/usb-Intel_R__RealSense_TM__Depth_Camera_405_Intel_R__RealSense_TM__Depth_Camera_405_'
    '{serial}-video-index4'
)


# The stream of the most common D405 setup of the ABC-130k dataset: 640x480 at 30 fps on all three cameras.
@cfn.config(device_path_template=D405_COLOR_DEVICE, width=640, height=480, fps=30, pixel_format='YUYV')
def d405_from_env(serial_env: str, device_path_template: str, width: int, height: int, fps: int, pixel_format: str):
    """The colour stream of a RealSense D405 whose USB serial is the value of the environment variable `serial_env`.

    The device is ``device_path_template`` with ``{serial}`` replaced by that serial.
    """
    serial = _serial_from_env(serial_env, 'USB serial number of the RealSense D405')
    from positronic.drivers.camera.linux_video import LinuxVideo

    return LinuxVideo(device_path_template.format(serial=serial), width, height, fps, pixel_format)


# A YAM station with RealSense D405 cameras: the station's environment names their USB serials.
YAM_TOP_D405_SERIAL_ENV = 'YAM_TOP_D405_SERIAL'
YAM_WRIST_LEFT_D405_SERIAL_ENV = 'YAM_WRIST_LEFT_D405_SERIAL'
YAM_WRIST_RIGHT_D405_SERIAL_ENV = 'YAM_WRIST_RIGHT_D405_SERIAL'
yam_d405_top = d405_from_env.override(serial_env=YAM_TOP_D405_SERIAL_ENV)
yam_d405_wrist_left = d405_from_env.override(serial_env=YAM_WRIST_LEFT_D405_SERIAL_ENV)
yam_d405_wrist_right = d405_from_env.override(serial_env=YAM_WRIST_RIGHT_D405_SERIAL_ENV)


@cfn.config()
def luxonis(**kwargs):
    from positronic.drivers.camera.luxonis import LuxonisCamera

    return LuxonisCamera(**kwargs)


@cfn.config()
def opencv(camera_id: int = 0, width: int = 640, height: int = 480, fps: int = 30):
    from positronic.drivers.camera.opencv import OpenCVCamera

    return OpenCVCamera(camera_id, (width, height), fps)
