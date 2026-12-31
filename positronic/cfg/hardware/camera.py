import dataclasses
import math
import os
from typing import TYPE_CHECKING, Any

import configuronic as cfn

from positronic import keys
from positronic.drivers.camera import ZedDriver
from positronic.drivers.fakes.zed import FakeSLCamera

if TYPE_CHECKING:
    from positronic.drivers.camera.zed import DepthModeName
    from positronic.drivers.camera.zed_calibration import CameraMatrix, Resolution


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
# With the USB video driver, the rig's environment can set the camera matrix of the image of each camera.
FRANKA_WRIST_ZED_CAMERA_MATRIX_ENV = 'FRANKA_WRIST_ZED_CAMERA_MATRIX'
FRANKA_LEFT_ZED_CAMERA_MATRIX_ENV = 'FRANKA_LEFT_ZED_CAMERA_MATRIX'
FRANKA_RIGHT_ZED_CAMERA_MATRIX_ENV = 'FRANKA_RIGHT_ZED_CAMERA_MATRIX'
# The ZED SDK depth mode of the two exterior cameras, as `SLCamera` names it. Unset is `none`.
FRANKA_ZED_DEPTH_MODE_ENV = 'FRANKA_ZED_DEPTH_MODE'
# 1 makes the two exterior cameras also send their rectified right view. Unset, or 0, sends none.
FRANKA_ZED_RIGHT_VIEW_ENV = 'FRANKA_ZED_RIGHT_VIEW'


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


def _camera_matrix(camera_matrix_env: str, value: str, resolution: 'Resolution') -> 'CameraMatrix':
    """The camera matrix that `value` of the environment variable `camera_matrix_env` gives for an image of
    `resolution`."""
    from positronic.drivers.camera.zed_calibration import CameraMatrix, Resolution

    name, *fields = value.split(',')
    try:
        numbers = [float(field) for field in fields]
    except ValueError:
        numbers = []
    resolutions = {member.value for member in Resolution}
    if name not in resolutions or len(numbers) != 4 or not all(map(math.isfinite, numbers)):
        raise RuntimeError(
            f'{camera_matrix_env} is {value!r}, which is not a camera matrix. Set {camera_matrix_env} to '
            f'resolution,fx,fy,cx,cy in pixels, for example {camera_matrix_env}={resolution.value},700,700,640,360.'
        )
    if name != resolution.value:
        raise RuntimeError(
            f'{camera_matrix_env} is a camera matrix for {name}, but the camera sends {resolution.value}. '
            f'Set the camera matrix for {resolution.value}.'
        )
    return CameraMatrix(resolution, *numbers)


@cfn.config()
def zed_from_env(
    serial_env: str,
    camera_matrix_env: str,
    depth_mode: 'DepthModeName' = 'none',
    depth_size: tuple[int, int] | None = None,
    depth_every: int = 1,
    depth_step_mm: int = 1,
    right_size: tuple[int, int] | None = None,
    scene_can_be_dark: bool = False,
    **kwargs: Any,
):
    """A ZED camera whose serial number is the value of the environment variable `serial_env`, run by the driver
    that `FRANKA_ZED_DRIVER_ENV` names. With the USB video driver, the variable `camera_matrix_env` can set the
    camera matrix of the image as `resolution,fx,fy,cx,cy`. Unset keeps the camera of `DEFAULT_RECTIFICATION`.
    The depth settings, `right_size` and `scene_can_be_dark` are those of `SLCamera`. The USB video driver takes
    `right_size` too. It computes no depth, so it takes only `none`. It has no check for near-black images, so
    `scene_can_be_dark` changes nothing there."""

    def uvc_camera(
        serial: int,
        camera_matrix: str | None,
        view: str = 'left',
        resolution: str = 'hd720',
        fps: int = 30,
        image_enhancement: bool = False,
        model: str | None = None,
        right_size: tuple[int, int] | None = None,
    ):
        """The plain USB video driver of a ZED, for the stream arguments of the SDK driver that it can serve."""
        if view != 'left' or image_enhancement:
            raise ValueError(
                f'The plain USB video driver of a ZED sends the left view with no image enhancement, '
                f'not view={view!r} and image_enhancement={image_enhancement!r}'
            )
        from positronic.drivers.camera.zed_calibration import DEFAULT_RECTIFICATION, Resolution
        from positronic.drivers.camera.zed_uvc import ZedUvcCamera

        stream = Resolution(resolution)
        rectification = DEFAULT_RECTIFICATION
        if camera_matrix is not None:
            camera = _camera_matrix(camera_matrix_env, camera_matrix, stream)
            rectification = dataclasses.replace(DEFAULT_RECTIFICATION, camera=camera)
        return ZedUvcCamera(
            serial, fps=fps, resolution=stream, rectification=rectification, model=model, right_size=right_size
        )

    serial = int(_serial_from_env(serial_env, 'serial number of the ZED camera'))
    camera_matrix = os.environ.get(camera_matrix_env)
    value = os.environ.get(FRANKA_ZED_DRIVER_ENV, ZedDriver.SDK.value)
    try:
        driver = ZedDriver(value)
    except ValueError:
        names = ', '.join(member.value for member in ZedDriver)
        raise RuntimeError(
            f'{FRANKA_ZED_DRIVER_ENV} is {value!r}. Set it to one of {names}, or leave it unset for the ZED SDK.'
        ) from None
    if driver is ZedDriver.UVC:
        if depth_mode != 'none':
            raise RuntimeError(
                f'The depth mode is {depth_mode!r}, and the plain USB video driver of a ZED computes no depth. '
                f'Unset {FRANKA_ZED_DEPTH_MODE_ENV}, or unset {FRANKA_ZED_DRIVER_ENV} for the ZED SDK.'
            )
        return uvc_camera(serial, camera_matrix, right_size=right_size, **kwargs)
    if camera_matrix is not None:
        raise RuntimeError(
            f'{camera_matrix_env} is set, but the ZED SDK sets the camera matrix itself. '
            f'Unset {camera_matrix_env}, or set {FRANKA_ZED_DRIVER_ENV}={ZedDriver.UVC.value}.'
        )
    from positronic.drivers.camera.zed import SLCamera

    return SLCamera(
        serial_number=serial,
        depth_mode=depth_mode,
        depth_size=depth_size,
        depth_every=depth_every,
        depth_step_mm=depth_step_mm,
        right_size=right_size,
        scene_can_be_dark=scene_can_be_dark,
        **kwargs,
    )


def _franka_depth_mode() -> str:
    return os.environ.get(FRANKA_ZED_DEPTH_MODE_ENV, 'none')


franka_depth_mode = cfn.Config(_franka_depth_mode)


@cfn.config()
def franka_depth_cameras() -> tuple[str, ...]:
    """The image keys of the exterior cameras whose depth a three-camera DROID rig observes: both where
    `FRANKA_ZED_DEPTH_MODE_ENV` names a depth mode, none where it is unset."""
    return () if _franka_depth_mode() == 'none' else (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2)


def _franka_right_size() -> tuple[int, int] | None:
    value = os.environ.get(FRANKA_ZED_RIGHT_VIEW_ENV, '0')
    if value not in ('0', '1'):
        raise RuntimeError(
            f'{FRANKA_ZED_RIGHT_VIEW_ENV} is {value!r}. Set it to 1 for the right view, or to 0 or unset for none.'
        )
    return (640, 360) if value == '1' else None


franka_right_size = cfn.Config(_franka_right_size)


# A DROID rig has a ZED Mini on the wrist, and a ZED 2 or a ZED 2i on each side, so only the wrist config names its
# model.
zed_m = zed_from_env.override(
    serial_env=FRANKA_WRIST_ZED_SERIAL_ENV,
    camera_matrix_env=FRANKA_WRIST_ZED_CAMERA_MATRIX_ENV,
    model='zed_m',
    scene_can_be_dark=True,
)
sideview_left = zed_from_env.override(
    serial_env=FRANKA_LEFT_ZED_SERIAL_ENV, camera_matrix_env=FRANKA_LEFT_ZED_CAMERA_MATRIX_ENV
)
sideview_right = zed_from_env.override(
    serial_env=FRANKA_RIGHT_ZED_SERIAL_ENV, camera_matrix_env=FRANKA_RIGHT_ZED_CAMERA_MATRIX_ENV
)

_DROID_STREAM = {'view': 'left', 'resolution': 'hd720', 'fps': 30, 'image_enhancement': False}

droid = {
    keys.WRIST_IMAGE: zed_m.override(**_DROID_STREAM),
    keys.EXTERIOR_IMAGE: sideview_left.override(**_DROID_STREAM),
}

# An exterior camera sends depth in the rig's depth mode at 416x234, on every second frame, in 2 mm steps. Where the
# rig turns it on, each frame also holds the right view of its grab at 640x360.
_EXTERIOR_STREAM = {
    **_DROID_STREAM,
    'depth_mode': franka_depth_mode,
    'depth_size': (416, 234),
    'depth_every': 2,
    'depth_step_mm': 2,
    'right_size': franka_right_size,
}

droid_3cam = {
    keys.WRIST_IMAGE: zed_m.override(**_DROID_STREAM),
    keys.EXTERIOR_IMAGE: sideview_left.override(**_EXTERIOR_STREAM),
    keys.EXTERIOR_IMAGE_2: sideview_right.override(**_EXTERIOR_STREAM),
}

zed_fake = cfn.Config(FakeSLCamera)
droid_fake = dict.fromkeys(droid, zed_fake)
droid_3cam_fake = dict.fromkeys(droid_3cam, zed_fake)

# `droid_left` holds `sideview_left` under `exterior`; `droid_right` holds `sideview_right` there.
# FOOTGUN: `exterior` and `exterior_2` hold opposite sideviews in the two dicts.
droid_left = droid_3cam  # the unsided three-camera set already binds the left sideview as `exterior`
droid_right = {
    **droid_3cam,
    keys.EXTERIOR_IMAGE: sideview_right.override(**_EXTERIOR_STREAM),
    keys.EXTERIOR_IMAGE_2: sideview_left.override(**_EXTERIOR_STREAM),
}

# YAM station (brunello): ZED X overhead + two ZED X One wrist cameras on the ZED Link Duo.
zed_x_top = zed.override(serial_number=48953814, model='zed_x')
zed_x_one_left = zed.override(serial_number=309745677, mono=True, model='zed_xone_gs', scene_can_be_dark=True)
zed_x_one_right = zed.override(serial_number=303714482, mono=True, model='zed_xone_gs', scene_can_be_dark=True)

# YAM station (yambox): the same rig as brunello, with the cameras this station carries. Each wrist serial is
# checked against its arm in recorded episodes: its video changes most on the frames where that arm moves alone.
yambox_zed_x_top = zed.override(serial_number=47582904, model='zed_x')
yambox_zed_x_one_left = zed.override(serial_number=309151692, mono=True, model='zed_xone_gs', scene_can_be_dark=True)
yambox_zed_x_one_right = zed.override(serial_number=301008060, mono=True, model='zed_xone_gs', scene_can_be_dark=True)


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

    return LinuxVideo(
        device_path_template.format(serial=serial), width, height, fps, pixel_format, model='realsense_d405'
    )


# A YAM station with RealSense D405 cameras: the station's environment names their USB serials.
YAM_TOP_D405_SERIAL_ENV = 'YAM_TOP_D405_SERIAL'
YAM_WRIST_LEFT_D405_SERIAL_ENV = 'YAM_WRIST_LEFT_D405_SERIAL'
YAM_WRIST_RIGHT_D405_SERIAL_ENV = 'YAM_WRIST_RIGHT_D405_SERIAL'
YAM_FOURTH_D405_SERIAL_ENV = 'YAM_FOURTH_D405_SERIAL'
yam_d405_top = d405_from_env.override(serial_env=YAM_TOP_D405_SERIAL_ENV)
yam_d405_wrist_left = d405_from_env.override(serial_env=YAM_WRIST_LEFT_D405_SERIAL_ENV)
yam_d405_wrist_right = d405_from_env.override(serial_env=YAM_WRIST_RIGHT_D405_SERIAL_ENV)
yam_d405_fourth = d405_from_env.override(serial_env=YAM_FOURTH_D405_SERIAL_ENV)

# The four RealSense D405 cameras of the bimanual Trossen station: two over the table and one on each wrist.
TROSSEN_TOP_D405_SERIAL_ENV = 'TROSSEN_TOP_D405_SERIAL'
TROSSEN_BOTTOM_D405_SERIAL_ENV = 'TROSSEN_BOTTOM_D405_SERIAL'
TROSSEN_WRIST_LEFT_D405_SERIAL_ENV = 'TROSSEN_WRIST_LEFT_D405_SERIAL'
TROSSEN_WRIST_RIGHT_D405_SERIAL_ENV = 'TROSSEN_WRIST_RIGHT_D405_SERIAL'
trossen_d405_top = d405_from_env.override(serial_env=TROSSEN_TOP_D405_SERIAL_ENV)
trossen_d405_bottom = d405_from_env.override(serial_env=TROSSEN_BOTTOM_D405_SERIAL_ENV)
trossen_d405_wrist_left = d405_from_env.override(serial_env=TROSSEN_WRIST_LEFT_D405_SERIAL_ENV)
trossen_d405_wrist_right = d405_from_env.override(serial_env=TROSSEN_WRIST_RIGHT_D405_SERIAL_ENV)


@cfn.config()
def luxonis(**kwargs):
    from positronic.drivers.camera.luxonis import LuxonisCamera

    return LuxonisCamera(**kwargs)


@cfn.config()
def opencv(camera_id: int = 0, width: int = 640, height: int = 480, fps: int = 30):
    from positronic.drivers.camera.opencv import OpenCVCamera

    return OpenCVCamera(camera_id, (width, height), fps)
