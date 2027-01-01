"""The ZED driver with the SDK faked: its open path, the error it keeps for a lost camera, and its ready call."""

import enum
import importlib.util
import inspect
import logging
import math
import os
import sys
import types
import typing
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import pytest

import pimm
from pimm.tests.testing import MockClock, wire_call
from positronic.drivers.camera import BASELINE, CAMERA_MATRIX, CAPTURE_TIME, EYE_SIZE, HANDOFF_TIME, CameraFrame
from positronic.drivers.camera.tests.fakes import StereoCopies, with_lost_blocks
from positronic.drivers.faults import DeviceFault, FaultKind
from positronic.drivers.roboarm.tests.fakes import StopFlag
from positronic.drivers.utils import RecoveryOutcome
from positronic.tests.testing_coutils import ManualCommandReceiver, RecordingEmitter

SERIAL = 39567055
ZED_PATH = Path(__file__).parents[1] / 'zed.py'
CALIBRATION_SOURCE_ENV = 'ZED_SDK_CALIB_PREFER_DOWNLOAD'


class ErrorCode(enum.Enum):
    SUCCESS = 'SUCCESS'
    CAMERA_NOT_DETECTED = 'CAMERA NOT DETECTED'
    CAMERA_REBOOTING = 'CAMERA REBOOTING'
    INVALID_FUNCTION_CALL = 'INVALID FUNCTION CALL'
    FAILURE = 'FAILURE'


class FakeSdk:
    """Stands in for `pyzed.sl`: scripted open results, a device list, and a reboot that records its calls."""

    def __init__(self, opens: list[ErrorCode], listed: list[bool], reboot_result: ErrorCode = ErrorCode.SUCCESS):
        self.opens = list(opens)
        self.listed = list(listed)
        self.reboot_result = reboot_result
        self.open_calls = 0
        self.list_calls = 0
        self.reboots: list[int] = []

    def open(self, _init_params) -> ErrorCode:
        self.open_calls += 1
        return self.opens.pop(0)

    def get_device_list(self) -> list[types.SimpleNamespace]:
        self.list_calls += 1
        present = self.listed.pop(0) if len(self.listed) > 1 else self.listed[0]
        return [types.SimpleNamespace(serial_number=SERIAL)] if present else []

    def reboot(self, serial: int) -> ErrorCode:
        self.reboots.append(serial)
        return self.reboot_result


def _load_with_fake_sdk(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Load `zed.py` under a private name against a fake `pyzed`, so no other test sees the fake."""
    sl = types.ModuleType('pyzed.sl')
    pyzed = types.ModuleType('pyzed')
    monkeypatch.setitem(sys.modules, 'pyzed', pyzed)
    monkeypatch.setitem(sys.modules, 'pyzed.sl', sl)
    spec = importlib.util.spec_from_file_location('zed_with_fake_sdk', ZED_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'device_open_lock', nullcontext)
    return module


@pytest.fixture
def zed_module(monkeypatch):
    monkeypatch.delenv(CALIBRATION_SOURCE_ENV, raising=False)
    return _load_with_fake_sdk(monkeypatch)


def _bind(module, sdk: FakeSdk) -> None:
    module.sl.ERROR_CODE = ErrorCode
    module.sl.Camera = types.SimpleNamespace(get_device_list=sdk.get_device_list, reboot=sdk.reboot)


def _opening(module, sdk: FakeSdk, reboot_serial: int | None = SERIAL, stop: StopFlag | None = None):
    _bind(module, sdk)
    zed = types.SimpleNamespace(open=sdk.open)
    return module.SLCamera._open_under_device_lock(zed, None, reboot_serial, stop or StopFlag())


def _open(module, sdk: FakeSdk, reboot_serial: int | None = SERIAL) -> list[pimm.Sleep]:
    return list(_opening(module, sdk, reboot_serial))


NOT_DETECTED = ErrorCode.CAMERA_NOT_DETECTED


def test_the_driver_has_the_sdk_download_a_missing_calibration_before_it_reads_the_camera(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv(CALIBRATION_SOURCE_ENV, raising=False)
    _load_with_fake_sdk(monkeypatch)
    assert os.environ[CALIBRATION_SOURCE_ENV] == '1'


def test_the_driver_keeps_a_calibration_source_that_the_environment_sets(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(CALIBRATION_SOURCE_ENV, '0')
    _load_with_fake_sdk(monkeypatch)
    assert os.environ[CALIBRATION_SOURCE_ENV] == '0'


def test_a_camera_the_sdk_cannot_find_is_rebooted_once_and_opened(zed_module):
    sdk = FakeSdk(opens=[NOT_DETECTED] * 3 + [ErrorCode.SUCCESS], listed=[False, True])
    _open(zed_module, sdk)
    assert sdk.reboots == [SERIAL]
    assert sdk.open_calls == 4


def test_the_open_waits_until_the_rebooted_camera_is_listed(zed_module):
    sdk = FakeSdk(opens=[NOT_DETECTED] * 3 + [ErrorCode.SUCCESS], listed=[False, False, True])
    sleeps = _open(zed_module, sdk)
    retry_sleeps, unlisted_polls = 2, 2
    assert len(sleeps) == retry_sleeps + unlisted_polls
    assert sdk.open_calls == 4


def test_a_camera_missing_from_the_device_list_is_rebooted_whatever_the_open_error(zed_module):
    sdk = FakeSdk(opens=[ErrorCode.FAILURE] * 3 + [ErrorCode.SUCCESS], listed=[False, True])
    _open(zed_module, sdk)
    assert sdk.reboots == [SERIAL]


def test_a_listed_camera_that_fails_to_open_is_not_rebooted(zed_module):
    sdk = FakeSdk(opens=[ErrorCode.FAILURE] * 3, listed=[True])
    with pytest.raises(RuntimeError, match='after 3 attempts: ErrorCode.FAILURE'):
        _open(zed_module, sdk)
    assert sdk.reboots == []


def test_a_failed_open_after_the_reboot_raises_without_a_second_reboot(zed_module):
    sdk = FakeSdk(opens=[NOT_DETECTED] * 4, listed=[True])
    with pytest.raises(RuntimeError, match='after its reboot'):
        _open(zed_module, sdk)
    assert sdk.reboots == [SERIAL]
    assert sdk.open_calls == 4


def test_a_reboot_the_sdk_refuses_raises_the_open_error(zed_module):
    sdk = FakeSdk(opens=[NOT_DETECTED] * 3, listed=[False], reboot_result=ErrorCode.FAILURE)
    with pytest.raises(RuntimeError, match='CAMERA_NOT_DETECTED; the SDK did not reboot camera'):
        _open(zed_module, sdk)
    assert sdk.open_calls == 3


def test_a_camera_that_is_not_listed_after_the_reboot_raises(zed_module):
    sdk = FakeSdk(opens=[NOT_DETECTED] * 3, listed=[False])
    with pytest.raises(RuntimeError, match='still not listed after its reboot'):
        _open(zed_module, sdk)
    assert sdk.list_calls == zed_module.SLCamera.REBOOTED_CAMERA_MAX_POLLS
    assert sdk.reboots == [SERIAL]
    assert sdk.open_calls == 3


def test_an_open_without_a_serial_is_not_rebooted(zed_module):
    sdk = FakeSdk(opens=[NOT_DETECTED] * 3, listed=[False])
    with pytest.raises(RuntimeError, match='after 3 attempts'):
        _open(zed_module, sdk, reboot_serial=None)
    assert sdk.reboots == []


def test_the_world_stopping_while_a_rebooted_camera_is_away_ends_the_open(zed_module):
    sdk = FakeSdk(opens=[NOT_DETECTED] * 3, listed=[False])
    stop = StopFlag()
    opening = _opening(zed_module, sdk, stop=stop)
    retry_sleeps = 2
    for _ in range(retry_sleeps + 3):
        next(opening)
    stop.stopped = True
    with pytest.raises(RuntimeError, match='the world stopped'):
        next(opening)
    assert sdk.list_calls < zed_module.SLCamera.REBOOTED_CAMERA_MAX_POLLS


def test_the_meta_of_a_camera_states_the_sdk_driver_its_model_and_the_settings_that_it_opens_the_camera_with(
    zed_module: types.ModuleType,
):
    camera = zed_module.SLCamera(
        serial_number=SERIAL, fps=30, resolution='hd720', image_enhancement=True, model='zed_x'
    )

    assert camera.meta == {
        'driver': 'sdk',
        'model': 'zed_x',
        'serial': SERIAL,
        'resolution': 'hd720',
        'fps': 30,
        'view': 'left',
        'image_enhancement': True,
        'mono': False,
        'depth_mode': 'none',
        'max_depth': 10.0,
        'depth_size': None,
        'depth_every': 1,
        'depth_step_mm': 1,
        'depth_mask': False,
        'right_size': None,
    }


def test_the_meta_of_a_camera_with_no_model_names_none(zed_module: types.ModuleType):
    assert zed_module.SLCamera(serial_number=SERIAL).meta['model'] is None


def test_the_meta_of_a_camera_states_the_size_of_its_right_view(zed_module: types.ModuleType):
    assert zed_module.SLCamera(right_size=(640, 360)).meta['right_size'] == [640, 360]


def test_the_meta_of_a_camera_states_the_size_rate_and_step_of_its_depth(zed_module: types.ModuleType):
    camera = zed_module.SLCamera(depth_mode='ultra', depth_size=(416, 234), depth_every=2, depth_step_mm=2)

    assert {name: camera.meta[name] for name in ('depth_mode', 'depth_size', 'depth_every', 'depth_step_mm')} == {
        'depth_mode': 'ultra',
        'depth_size': [416, 234],
        'depth_every': 2,
        'depth_step_mm': 2,
    }


def _noisy_scene(low: int, high: int, shape: tuple[int, int] = (72, 128)) -> np.ndarray:
    """A BGRA image whose colour values spread at random from ``low`` up to ``high``, with opaque alpha."""
    rng = np.random.default_rng(0)
    scene = np.full((*shape, 4), 255, dtype=np.uint8)
    scene[..., :3] = rng.integers(low, high, size=(*shape, 3), dtype=np.uint8)
    return scene


class FakeModel(enum.Enum):
    ZED_M = 'ZED_M'
    ZED2 = 'ZED2'
    ZED2i = 'ZED2i'


class DroppingSdk:
    """Stands in for `sl.Camera` over one ZED of ``model`` that leaves the device list at ``lost_at`` and returns at
    ``listed_at``.

    The grabs in ``shifted_grabs``, counted from 0, give an image with one lost block in mid-frame.

    A camera opened before the drop grabs again only from ``sdk_recovers_at``. ``None`` is a model whose loss the SDK
    never recovers, such as the ZED Mini. The first ``failed_reopens`` opens after the drop fail. A camera opened
    before ``images_stop_at`` grabs with no error from then on, and gives no image. Every image shows ``scene``, a lit
    room by default, and the grabs that ``torn_grabs`` counts from 0 give a torn image. Each image's capture time is
    ``image_age_ns`` before it arrives. From ``clock_back_at`` the host clock reads ``clock_back_ns`` earlier, as after
    a clock correction, while the image clock keeps its course. Each depth measure gives ``depth``, in metres.

    An image arrives each ``image_period_s``. The camera keeps only the newest image, and a grab waits for an image
    that no grab gave before. Each retrieve of an image takes ``retrieve_s``.
    """

    def __init__(
        self,
        clock: MockClock,
        lost_at: float,
        listed_at: float,
        sdk_recovers_at: float | None = None,
        failed_reopens: int = 0,
        images_stop_at: float = float('inf'),
        scene: np.ndarray | None = None,
        torn_grabs: frozenset[int] = frozenset(),
        shifted_grabs: frozenset[int] = frozenset(),
        image_age_ns: int = 0,
        clock_back_at: float = float('inf'),
        clock_back_ns: int = 0,
        model: FakeModel = FakeModel.ZED2i,
        depth: np.ndarray | None = None,
        image_period_s: float = 0.01,
        retrieve_s: float = 0.0,
    ):
        self.model = model
        self.image_period_s = image_period_s
        self.retrieve_s = retrieve_s
        # The number of the image that the last grab gave, and the time at which it arrived
        self._image_number = -1
        self.image_at = 0.0
        self.depth = depth
        self.clock = clock
        self.image_age_ns = image_age_ns
        self.clock_back_at = clock_back_at
        self.clock_back_ns = clock_back_ns
        self.lost_at = lost_at
        self.listed_at = listed_at
        self.sdk_recovers_at = sdk_recovers_at
        self.failed_reopens = failed_reopens
        self.images_stop_at = images_stop_at
        self.scene = _noisy_scene(60, 160) if scene is None else scene
        self.torn_grabs = torn_grabs
        self.shifted_grabs = shifted_grabs
        self.grab_times: list[float] = []
        # Whether the SDK computed depth at each grab
        self.depth_grabs: list[bool] = []
        # Whether a retrieve of the right view fails
        self.right_fails = False
        # A mono camera (`sl.CameraOne`), whose grab takes no runtime parameters
        self.mono = False
        self.cameras: list[FakeCamera] = []
        self.reboots: list[int] = []
        # The view of each image that the SDK gave
        self.views: list[str] = []

    def __call__(self) -> 'FakeCamera':
        camera = FakeCamera(self)
        self.cameras.append(camera)
        return camera

    def is_listed(self) -> bool:
        return not self.lost_at <= self.clock.now() < self.listed_at

    def wait_for_an_image(self) -> None:
        """Take the newest image, or advance the clock to the next one where a grab took the newest before."""
        newest = math.floor(self.clock.now() / self.image_period_s + 1e-6)
        self._image_number = max(newest, self._image_number + 1)
        self.image_at = self._image_number * self.image_period_s
        self.clock.advance(max(0.0, self.image_at - self.clock.now()))

    def get_device_list(self) -> list[types.SimpleNamespace]:
        return [types.SimpleNamespace(serial_number=SERIAL)] if self.is_listed() else []

    def reboot(self, serial: int) -> ErrorCode:
        self.reboots.append(serial)
        return ErrorCode.INVALID_FUNCTION_CALL


# The right view of the fake SDK, `sl.VIEW.RIGHT`
SDK_RIGHT_VIEW = 'right'


# The principal points of the rectified left and right lens that `FakeCamera` gives
LEFT_CX, RIGHT_CX, CY = 656.0, 640.0, 359.5
# The image size of each rectified lens that `FakeCamera` gives
LENS_SIZE = (1280, 720)
# The distance between the lenses that the fake SDK calibrates, in metres
BASELINE_M = 0.12


def _lens(opens: int, cx: float) -> types.SimpleNamespace:
    """The rectified lens of the SDK at its open number ``opens``: each open adds 0.25 px to the focal length."""
    focal = 532.0 + 0.25 * opens
    size = types.SimpleNamespace(width=LENS_SIZE[0], height=LENS_SIZE[1])
    return types.SimpleNamespace(fx=focal, fy=focal, cx=cx, cy=CY, image_size=size)


def _right_view(scene: np.ndarray) -> np.ndarray:
    """``scene`` as the right view sees it: 8 columns to the left."""
    return np.roll(scene, -8, axis=1)


def _right_scene(scene: np.ndarray) -> np.ndarray:
    """The right view of the fake SDK: ``scene`` mirrored."""
    return scene[:, ::-1]


def _nearest(image: np.ndarray, size: types.SimpleNamespace) -> np.ndarray:
    """``image`` at ``size`` by the nearest pixel."""
    rows = np.arange(size.height) * image.shape[0] // size.height
    columns = np.arange(size.width) * image.shape[1] // size.width
    return image[np.ix_(rows, columns)]


# The BGRA pixel that the SDK gives a raw pixel of zeros, as a ZED Mini sent it at the start of a torn frame
ZERO_FILL_BGRA = (0, 135, 0, 255)


def _torn(scene: np.ndarray) -> np.ndarray:
    """``scene`` as a torn frame: two rows of zero fill, and the rest shifted down."""
    torn = np.roll(scene, 2, axis=0)
    torn[:2] = ZERO_FILL_BGRA
    return torn


class FakeCamera:
    def __init__(self, sdk: DroppingSdk):
        self._sdk = sdk
        self._opens = len(sdk.cameras)
        self.opened_at: float | None = None
        self.closed_at: float | None = None
        self.init_params: FakeInitParameters | None = None

    def open(self, init_params: 'FakeInitParameters') -> ErrorCode:
        self.init_params = init_params
        if not self._sdk.is_listed():
            return ErrorCode.CAMERA_NOT_DETECTED
        if self._sdk.clock.now() >= self._sdk.lost_at and self._sdk.failed_reopens > 0:
            self._sdk.failed_reopens -= 1
            return ErrorCode.FAILURE
        self.opened_at = self._sdk.clock.now()
        return ErrorCode.SUCCESS

    def grab(self, *runtime: 'FakeRuntimeParameters') -> ErrorCode:
        assert self.opened_at is not None and self.closed_at is None, 'grab on a camera that is not open'
        self._sdk.wait_for_an_image()
        now, sdk = self._sdk.clock.now(), self._sdk
        assert not (sdk.mono and runtime), '`sl.CameraOne.grab` takes no runtime parameters'
        sdk.grab_times.append(now)
        # A stereo grab with no runtime parameters computes depth, as the SDK's default parameters do.
        sdk.depth_grabs.append(not sdk.mono and (not runtime or runtime[0].enable_depth))
        if now < sdk.lost_at or self.opened_at >= sdk.listed_at:
            return ErrorCode.SUCCESS
        if sdk.sdk_recovers_at is not None and now >= sdk.sdk_recovers_at:
            return ErrorCode.SUCCESS
        return ErrorCode.CAMERA_REBOOTING

    def close(self) -> None:
        self.closed_at = self._sdk.clock.now()

    def get_camera_information(self) -> types.SimpleNamespace:
        assert self.opened_at is not None and self.closed_at is None, 'camera information of a camera that is not open'
        calibration = types.SimpleNamespace(
            left_cam=_lens(self._opens, LEFT_CX),
            right_cam=_lens(self._opens, RIGHT_CX),
            get_camera_baseline=lambda: BASELINE_M,
        )
        return types.SimpleNamespace(
            camera_model=self._sdk.model, camera_configuration=types.SimpleNamespace(calibration_parameters=calibration)
        )

    def get_timestamp(self, reference) -> types.SimpleNamespace:
        now_ns = self._sdk.clock.now_ns()
        if reference == 'image':
            stamp = int(self._sdk.image_at * 1e9) - self._sdk.image_age_ns
        elif self._sdk.clock.now() >= self._sdk.clock_back_at:
            stamp = now_ns - self._sdk.clock_back_ns
        else:
            stamp = now_ns
        return types.SimpleNamespace(get_nanoseconds=lambda: stamp)

    def retrieve_measure(
        self,
        measure: 'FakeMat',
        _measure: object = None,
        _memory: object = None,
        size: types.SimpleNamespace | None = None,
    ) -> ErrorCode:
        """Give the depth at ``size``, by the nearest pixel, or at its own size for no size or 0 by 0, as the SDK."""
        depth = self._sdk.depth
        assert self.opened_at is not None and depth is not None
        if size is None or (size.width == 0 and size.height == 0):
            measure.data = depth.copy()
        else:
            rows = np.arange(size.height) * depth.shape[0] // size.height
            columns = np.arange(size.width) * depth.shape[1] // size.width
            measure.data = depth[np.ix_(rows, columns)]
        return ErrorCode.SUCCESS

    def retrieve_image(
        self, image: 'FakeMat', view: str, _memory: object = None, size: types.SimpleNamespace | None = None
    ) -> ErrorCode:
        """Give the image of ``view``: ``scene``, for the side-by-side view ``scene`` beside its right view. The right
        view alone is the scene mirrored, at ``size`` by the nearest pixel where the driver gives a size."""
        assert self.opened_at is not None
        self._sdk.clock.advance(self._sdk.retrieve_s)
        if self.opened_at < self._sdk.images_stop_at <= self._sdk.clock.now():
            return ErrorCode.FAILURE
        self._sdk.views.append(view)
        if view == SDK_RIGHT_VIEW:
            if self._sdk.right_fails:
                return ErrorCode.FAILURE
            right = _right_scene(self._sdk.scene)
            image.data = right if size is None else _nearest(right, size)
            return ErrorCode.SUCCESS
        grab, scene = len(self._sdk.grab_times) - 1, self._sdk.scene
        if grab in self._sdk.shifted_grabs:
            height, width = scene.shape[:2]
            scene = with_lost_blocks(np.hstack([scene, _right_scene(scene)]), height // 2, blocks=1)[:, :width]
        image.data = _torn(scene) if grab in self._sdk.torn_grabs else scene
        if view == 'side_by_side':
            image.data = np.hstack([image.data, _right_view(image.data)])
        return ErrorCode.SUCCESS


class FakeRuntimeParameters:
    enable_depth: bool = True


class FakeInitParameters:
    depth_mode: 'FakeDepthMode'

    def set_from_serial_number(self, serial: int) -> None:
        self.serial = serial


class FakeMat:
    data: np.ndarray

    def get_data(self) -> np.ndarray:
        return self.data


class FakeDepthMode(enum.Enum):
    """The depth modes of the ZED SDK 5.0."""

    NONE = 'NONE'
    PERFORMANCE = 'PERFORMANCE'
    QUALITY = 'QUALITY'
    ULTRA = 'ULTRA'
    NEURAL_LIGHT = 'NEURAL_LIGHT'
    NEURAL = 'NEURAL'
    NEURAL_PLUS = 'NEURAL_PLUS'


LOST_AT = 1.0
LISTED_AGAIN_AT = 3.0
NEVER = float('inf')


@pytest.fixture
def world():
    with pimm.World() as w:
        yield w


def _camera(module, sdk: DroppingSdk, frames: RecordingEmitter, **settings):
    """The driver for the camera `SERIAL` with ``settings``, bound to ``sdk``, sending its frames to ``frames``."""
    module.sl.__dict__.update(
        ERROR_CODE=ErrorCode,
        Camera=sdk,
        InitParameters=FakeInitParameters,
        Mat=FakeMat,
        RESOLUTION=types.SimpleNamespace(AUTO='auto'),
        VIEW=types.SimpleNamespace(
            LEFT='left', RIGHT=SDK_RIGHT_VIEW, SIDE_BY_SIDE='side_by_side', LEFT_UNRECTIFIED='left_unrectified'
        ),
        DEPTH_MODE=FakeDepthMode,
        MEASURE=types.SimpleNamespace(DEPTH='depth'),
        MEM=types.SimpleNamespace(CPU='cpu'),
        Resolution=lambda width, height: types.SimpleNamespace(width=width, height=height),
        RuntimeParameters=FakeRuntimeParameters,
        UNIT=types.SimpleNamespace(METER='meter'),
        TIME_REFERENCE=types.SimpleNamespace(IMAGE='image', CURRENT='current'),
    )
    camera = module.SLCamera(serial_number=SERIAL, **settings)
    camera.frame._bind(frames, clock=sdk.clock)
    return camera


def _readier(world: pimm.World, camera) -> pimm.calls.Caller[None, None]:
    caller = pimm.calls.ControlSystemCaller[None, None](camera)
    wire_call(world, caller, camera.ready)
    return caller


def _drive(loop: pimm.Run[None], clock: MockClock, until: float) -> None:
    """Drive ``loop`` on ``clock`` until the clock reaches ``until`` or the loop returns."""
    for command in loop:
        assert isinstance(command, pimm.Sleep)
        clock.advance(command.seconds)
        if clock.now() >= until:
            return


def _returned(loop: pimm.Run[None]) -> bool:
    return inspect.getgeneratorstate(loop) == inspect.GEN_CLOSED


def _frame_times(frames: RecordingEmitter) -> list[float]:
    return [time[CAPTURE_TIME] / 1e9 for time, data in frames.emitted if not isinstance(data, pimm.SignalError)]


def _errors(frames: RecordingEmitter) -> list[pimm.SignalError]:
    return [data for _, data in frames.emitted if isinstance(data, pimm.SignalError)]


def test_a_lost_camera_sends_an_error_and_keeps_it_until_it_is_asked_to_be_ready(zed_module):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=LOST_AT, listed_at=LISTED_AGAIN_AT, sdk_recovers_at=LISTED_AGAIN_AT)
    loop = _camera(zed_module, sdk, frames).run(stop, clock)
    _drive(loop, clock, until=30.0)
    assert not _returned(loop)
    (camera,) = sdk.cameras
    assert camera.closed_at is None
    (error,) = _errors(frames)
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.CAMERA
    assert 'CAMERA_REBOOTING' in str(error)
    assert isinstance(frames.emitted[-1][1], pimm.SignalError)
    assert max(_frame_times(frames)) < LOST_AT


def test_a_ready_call_on_a_camera_with_a_recent_frame_is_answered_at_once(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER)
    camera = _camera(zed_module, sdk, frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=2.0)
    answer = _readier(world, camera)(None)
    _drive(loop, clock, until=clock.now() + 0.01)
    assert answer.result() is None
    assert len(sdk.cameras) == 1


def test_a_ready_call_asked_while_the_camera_opens_is_answered_by_that_open(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER)
    camera = _camera(zed_module, sdk, frames)
    answer = _readier(world, camera)(None)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=0.05)
    assert answer.result() is None
    assert len(sdk.cameras) == 1


def test_a_ready_call_reopens_a_lost_camera_and_answers_once_a_frame_arrives(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=LOST_AT, listed_at=LISTED_AGAIN_AT)
    camera = _camera(zed_module, sdk, frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=10.0)
    sent = len(_frame_times(frames))
    answer = _readier(world, camera)(None)
    _drive(loop, clock, until=clock.now() + 0.01)
    assert answer.result() is None
    lost, reopened = sdk.cameras
    assert lost.closed_at is not None and reopened.opened_at is not None and reopened.opened_at >= 10.0
    assert len(_frame_times(frames)) > sent
    assert not isinstance(frames.emitted[-1][1], pimm.SignalError)


def _matrix(focal: float, cx: float) -> dict[str, list[list[float]]]:
    return {CAMERA_MATRIX: [[focal, 0.0, cx], [0.0, focal, CY], [0.0, 0.0, 1.0]]}


def _open_meta(focal: float, cx: float) -> dict[str, typing.Any]:
    return {**_matrix(focal, cx), BASELINE: BASELINE_M}


def test_each_open_sends_the_camera_matrix_and_the_baseline_that_the_sdk_gives_at_that_open(
    zed_module: types.ModuleType, world: pimm.World
):
    clock, stop, frames, opened = MockClock(), StopFlag(), RecordingEmitter(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=LOST_AT, listed_at=LISTED_AGAIN_AT)
    camera = _camera(zed_module, sdk, frames)
    camera.open_meta._bind(opened, clock=clock)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=10.0)
    answer = _readier(world, camera)(None)
    _drive(loop, clock, until=clock.now() + 0.01)
    assert answer.result() is None
    assert len(sdk.cameras) == 2
    assert [meta for _, meta in opened.emitted] == [_open_meta(532.0, LEFT_CX), _open_meta(532.25, LEFT_CX)]


@pytest.mark.parametrize(
    ('view', 'sent'), [('right', [_open_meta(532.0, RIGHT_CX)]), ('side_by_side', [])], ids=['right', 'side_by_side']
)
def test_the_camera_matrix_is_of_the_one_view_that_the_camera_sends(
    zed_module: types.ModuleType, view: str, sent: list[dict[str, typing.Any]]
):
    clock, stop, frames, opened = MockClock(), StopFlag(), RecordingEmitter(), RecordingEmitter()
    camera = _camera(zed_module, DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER), frames, view=view)
    camera.open_meta._bind(opened, clock=clock)
    _drive(camera.run(stop, clock), clock, until=0.05)
    assert _frame_times(frames)
    assert [meta for _, meta in opened.emitted] == sent


@pytest.mark.parametrize('view', ['left', 'right', 'side_by_side'])
def test_each_open_sends_the_camera_matrix_and_the_size_of_the_left_eye_of_the_stereo_pair_for_each_view(
    zed_module: types.ModuleType, world: pimm.World, view: str
):
    clock, stop, frames, stereo_meta = MockClock(), StopFlag(), RecordingEmitter(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=LOST_AT, listed_at=LISTED_AGAIN_AT)
    camera = _camera(zed_module, sdk, frames, view=view)
    camera.stereo_meta._bind(stereo_meta, clock=clock)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=10.0)
    answer = _readier(world, camera)(None)
    _drive(loop, clock, until=clock.now() + 0.01)
    assert answer.result() is None
    eye = [{**_matrix(focal, LEFT_CX), EYE_SIZE: list(LENS_SIZE)} for focal in (532.0, 532.25)]
    assert [meta for _, meta in stereo_meta.emitted] == eye


def test_a_ready_call_reopens_a_camera_whose_images_stopped_with_no_error(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, images_stop_at=LOST_AT)
    camera = _camera(zed_module, sdk, frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=5.0)
    assert not _errors(frames) and max(_frame_times(frames)) < LOST_AT
    sent = len(_frame_times(frames))
    answer = _readier(world, camera)(None)
    _drive(loop, clock, until=clock.now() + 0.01)
    assert answer.result() is None
    stale, _ = sdk.cameras
    assert stale.closed_at is not None and len(_frame_times(frames)) > sent


def test_a_ready_call_on_a_reopened_camera_that_gives_no_image_answers_a_camera_fault(zed_module, world, monkeypatch):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    camera = _camera(zed_module, DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER), frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=1.0)
    monkeypatch.setattr(FakeCamera, 'retrieve_image', lambda _camera, _image, _view: ErrorCode.FAILURE)
    _drive(loop, clock, until=clock.now() + 2 * zed_module.SLCamera.STALE_FRAME_SEC)

    answer = _readier(world, camera)(None)
    _drive(loop, clock, until=clock.now() + 0.01)

    with pytest.raises(DeviceFault, match='opened and sent no frame') as raised:
        answer.result()
    assert raised.value.kind is FaultKind.CAMERA
    assert _errors(frames) == [raised.value]


def test_a_camera_that_does_not_open_answers_ready_with_its_error_and_the_next_call_opens_it(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=LOST_AT, listed_at=NEVER)
    camera = _camera(zed_module, sdk, frames)
    ready = _readier(world, camera)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=10.0)
    refused = ready(None)
    _drive(loop, clock, until=clock.now() + 20.0)
    with pytest.raises(DeviceFault, match='did not open') as raised:
        refused.result()
    assert raised.value.kind is FaultKind.CAMERA
    assert not _returned(loop)
    assert max(_frame_times(frames)) < LOST_AT

    sdk.listed_at = clock.now()
    sent = len(_frame_times(frames))
    answer = ready(None)
    _drive(loop, clock, until=clock.now() + 0.01)
    assert answer.result() is None
    assert len(_frame_times(frames)) > sent


def test_a_camera_absent_at_start_up_sends_an_error_until_a_ready_call_opens_it(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=0.0, listed_at=5.0)
    camera = _camera(zed_module, sdk, frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=20.0)
    assert not _returned(loop)
    assert not _frame_times(frames) and len(_errors(frames)) == 1
    answer = _readier(world, camera)(None)
    _drive(loop, clock, until=clock.now() + 0.01)
    assert answer.result() is None
    assert _frame_times(frames)


def test_the_world_stopping_while_the_camera_is_away_ends_the_loop(zed_module):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=LOST_AT, listed_at=NEVER)
    loop = _camera(zed_module, sdk, frames).run(stop, clock)
    _drive(loop, clock, until=20.0)
    assert not _returned(loop)
    stop.stopped = True
    _drive(loop, clock, until=clock.now() + 1.0)
    assert _returned(loop)


# A rebooted camera stays on the device list for this long, then leaves it for `REBOOT_AWAY_S`.
REBOOT_LEAVES_AFTER_S = 1.0
REBOOT_AWAY_S = 4.0
# The USB bus of the camera, and the device number that the kernel gives it before its first reboot
USB_BUS = 1
FIRST_DEVICE_NUMBER = 43


class RebootingSdk(DroppingSdk):
    """A `DroppingSdk` over one camera of ``model`` that the SDK reboots.

    The SDK refuses the reboot while a camera object holds the device open. The device list leaves out a camera that a
    camera object holds open, as the SDK before 5.4 does, unless ``lists_open_camera``. A reboot that runs leaves a
    listed camera on the bus for ``leaves_after_s``, then off it for ``away_s``. The device list shows the bus as it
    was ``list_lag_s`` before.
    """

    def __init__(
        self,
        clock: MockClock,
        model: FakeModel = FakeModel.ZED2i,
        reboot_result: ErrorCode = ErrorCode.SUCCESS,
        leaves_after_s: float = REBOOT_LEAVES_AFTER_S,
        away_s: float = REBOOT_AWAY_S,
        images_stop_at: float = NEVER,
        lists_open_camera: bool = False,
        list_lag_s: float = 0.0,
    ):
        super().__init__(clock, lost_at=NEVER, listed_at=NEVER, images_stop_at=images_stop_at, model=model)
        self.reboot_result = reboot_result
        self.leaves_after_s = leaves_after_s
        self.away_s = away_s
        self.lists_open_camera = lists_open_camera
        self.list_lag_s = list_lag_s
        self.reboot_times: list[float] = []
        # The time at which each reboot that runs brings the camera back to the bus with a new device number
        self.reenumerated_at: list[float] = []

    def _held_open(self) -> bool:
        return any(camera.opened_at is not None and camera.closed_at is None for camera in self.cameras)

    def get_device_list(self) -> list[types.SimpleNamespace]:
        listed = types.SimpleNamespace(serial_number=SERIAL, camera_model=self.model)
        on_bus = not self.lost_at <= self.clock.now() - self.list_lag_s < self.listed_at
        shown = on_bus and (self.lists_open_camera or not self._held_open())
        return [listed] if shown else []

    def reboot(self, serial: int) -> ErrorCode:
        self.reboots.append(serial)
        if self._held_open():
            return ErrorCode.FAILURE
        if self.reboot_result is not ErrorCode.SUCCESS:
            return self.reboot_result
        now = self.clock.now()
        self.reboot_times.append(now)
        if self.is_listed():
            self.lost_at = now + self.leaves_after_s
        self.listed_at = max(self.lost_at, now) + self.away_s
        self.reenumerated_at.append(self.listed_at)
        return ErrorCode.SUCCESS

    def usb_address(self, serial: int):
        """The kernel's address of the camera: none while it is away from the bus, and a new one after each return."""
        if serial != SERIAL or not self.is_listed():
            return None
        returns = sum(at <= self.clock.now() for at in self.reenumerated_at)
        return (USB_BUS, FIRST_DEVICE_NUMBER + returns)


def _rebooting_camera(module, sdk: RebootingSdk, frames: RecordingEmitter, mono: bool = False):
    """The driver for the camera `SERIAL` over ``sdk``, a mono one where ``mono`` says so."""
    stereo = _camera(module, sdk, frames)
    module.sl.__dict__.update(MODEL=FakeModel, CameraOne=sdk, InitParametersOne=FakeInitParameters)
    module.usb_address = sdk.usb_address
    if not mono:
        return stereo
    sdk.mono = True
    camera = module.SLCamera(serial_number=SERIAL, mono=True)
    camera.frame._bind(frames, clock=sdk.clock)
    return camera


def _recoverer(world: pimm.World, camera) -> pimm.calls.Caller[None, RecoveryOutcome]:
    caller = pimm.calls.ControlSystemCaller[None, RecoveryOutcome](camera)
    wire_call(world, caller, camera.recover)
    return caller


def _drive_until_answered(loop: pimm.Run[None], clock: MockClock, answer, limit_s: float = 300.0) -> None:
    """Drive ``loop`` until ``answer`` is done, for at most ``limit_s`` seconds of the clock."""
    until = clock.now() + limit_s
    while not answer.done() and clock.now() < until:
        _drive(loop, clock, until=clock.now() + 0.01)


def test_a_recover_call_releases_the_camera_then_reboots_it_then_opens_it_again(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = RebootingSdk(clock)
    camera = _rebooting_camera(zed_module, sdk, frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=2.0)
    sent = len(_frame_times(frames))

    answer = _recoverer(world, camera)(None)
    _drive_until_answered(loop, clock, answer)

    assert answer.result() is RecoveryOutcome.CLEARED
    (rebooted_at,) = sdk.reboot_times
    released, reopened = sdk.cameras
    assert released.closed_at is not None and released.closed_at <= rebooted_at
    assert reopened.opened_at is not None and reopened.opened_at >= sdk.listed_at
    assert len(_frame_times(frames)) > sent
    assert not _errors(frames)


def test_a_recover_call_whose_reboot_the_sdk_refuses_opens_the_camera_again_and_answers_not_cleared(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = RebootingSdk(clock, reboot_result=ErrorCode.FAILURE)
    camera = _rebooting_camera(zed_module, sdk, frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=2.0)
    sent = len(_frame_times(frames))

    answer = _recoverer(world, camera)(None)
    _drive_until_answered(loop, clock, answer)

    assert answer.result() is RecoveryOutcome.NOT_CLEARED
    assert sdk.reboots == [SERIAL]
    _, reopened = sdk.cameras
    assert reopened.opened_at is not None and reopened.closed_at is None
    assert len(_frame_times(frames)) > sent


def test_a_recover_call_answers_cleared_for_a_reboot_that_no_device_list_poll_sees(zed_module, world):
    poll_s = zed_module.SLCamera.DEVICE_LIST_POLL_SEC
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    # The camera leaves the device list after the third poll, and is back before the fourth.
    sdk = RebootingSdk(clock, leaves_after_s=2.2 * poll_s, away_s=0.4 * poll_s)
    camera = _rebooting_camera(zed_module, sdk, frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=2.0)

    answer = _recoverer(world, camera)(None)
    _drive_until_answered(loop, clock, answer)

    assert answer.result() is RecoveryOutcome.CLEARED
    assert len(sdk.reboot_times) == 1
    assert not _errors(frames)


def test_a_recover_call_reopens_the_camera_only_once_it_is_back_on_the_usb_bus(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    # The device list still shows the camera for 2 s after it leaves the bus, and the open attempts span 2 s.
    sdk = RebootingSdk(clock, list_lag_s=2.0)
    camera = _rebooting_camera(zed_module, sdk, frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=2.0)

    answer = _recoverer(world, camera)(None)
    _drive_until_answered(loop, clock, answer)

    assert answer.result() is RecoveryOutcome.CLEARED
    assert len(sdk.reboot_times) == 1
    _, reopened = sdk.cameras
    assert reopened.opened_at is not None and reopened.opened_at >= sdk.listed_at


def test_a_recover_call_whose_camera_keeps_its_usb_address_and_its_listing_answers_not_cleared(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = RebootingSdk(clock, leaves_after_s=NEVER)
    camera = _rebooting_camera(zed_module, sdk, frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=2.0)
    sent = len(_frame_times(frames))

    answer = _recoverer(world, camera)(None)
    _drive_until_answered(loop, clock, answer)

    assert answer.result() is RecoveryOutcome.NOT_CLEARED
    assert len(sdk.reboot_times) == 1
    _, reopened = sdk.cameras
    assert reopened.opened_at is not None and reopened.closed_at is None
    assert len(_frame_times(frames)) > sent


def test_a_recover_call_on_a_camera_that_does_not_come_back_answers_a_camera_fault_and_holds_it(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = RebootingSdk(clock, away_s=NEVER)
    camera = _rebooting_camera(zed_module, sdk, frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=2.0)

    answer = _recoverer(world, camera)(None)
    _drive_until_answered(loop, clock, answer)

    with pytest.raises(DeviceFault, match='did not open') as raised:
        answer.result()
    assert raised.value.kind is FaultKind.CAMERA
    assert _errors(frames) == [raised.value]
    assert not _returned(loop)


@pytest.mark.parametrize(
    ('images_stop_at', 'outcome'),
    [(NEVER, RecoveryOutcome.CLEARED), (LOST_AT, RecoveryOutcome.NOT_CLEARED)],
    ids=['sending', 'stale'],
)
@pytest.mark.parametrize('lists_open_camera', [True, False], ids=['listed_while_open', 'unlisted_while_open'])
def test_a_recover_call_does_not_touch_a_model_the_sdk_cannot_reboot(
    zed_module, world, images_stop_at, outcome, lists_open_camera
):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = RebootingSdk(clock, model=FakeModel.ZED_M, images_stop_at=images_stop_at, lists_open_camera=lists_open_camera)
    camera = _rebooting_camera(zed_module, sdk, frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=5.0)

    answer = _recoverer(world, camera)(None)
    _drive_until_answered(loop, clock, answer)

    assert answer.result() is outcome
    assert sdk.reboots == []
    (held,) = sdk.cameras
    assert held.closed_at is None


def test_a_recover_call_reboots_a_camera_that_never_opened_and_that_the_sdk_does_not_list(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = RebootingSdk(clock, model=FakeModel.ZED_M, reboot_result=ErrorCode.INVALID_FUNCTION_CALL)
    sdk.lost_at = 0.0
    camera = _rebooting_camera(zed_module, sdk, frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=5.0)
    reboots_of_the_open = len(sdk.reboots)

    answer = _recoverer(world, camera)(None)
    _drive_until_answered(loop, clock, answer)

    assert len(sdk.reboots) > reboots_of_the_open
    with pytest.raises(DeviceFault, match='did not open'):
        answer.result()


def test_a_recover_call_does_not_reboot_a_mono_camera(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = RebootingSdk(clock)
    camera = _rebooting_camera(zed_module, sdk, frames, mono=True)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=2.0)

    answer = _recoverer(world, camera)(None)
    _drive_until_answered(loop, clock, answer)

    assert answer.result() is RecoveryOutcome.CLEARED
    assert sdk.reboots == []
    (held,) = sdk.cameras
    assert held.closed_at is None


def test_a_frame_whose_rows_are_shifted_from_mid_frame_on_is_dropped_and_the_next_frame_is_sent(
    zed_module: types.ModuleType,
):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    scene, shifted_grabs = _noisy_scene(60, 160, (720, 1280)), frozenset({3, 7})
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, scene=scene, shifted_grabs=shifted_grabs)

    _drive(_camera(zed_module, sdk, frames).run(stop, clock), clock, until=0.2)

    assert not _errors(frames)
    assert _frame_times(frames) == pytest.approx([t for i, t in enumerate(sdk.grab_times) if i not in shifted_grabs])


def test_a_torn_frame_is_dropped_with_no_error_and_the_next_frame_is_sent(zed_module):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, torn_grabs=frozenset({3, 7, 8}))
    _drive(_camera(zed_module, sdk, frames).run(stop, clock), clock, until=0.2)
    assert not _errors(frames)
    sent = [t for i, t in enumerate(sdk.grab_times) if i not in sdk.torn_grabs]
    assert _frame_times(frames) == pytest.approx(sent)


def test_a_camera_whose_retrieves_take_most_of_the_frame_period_sends_each_image(zed_module: types.ModuleType):
    clock, frames, pairs = MockClock(), RecordingEmitter(), RecordingEmitter()
    # The four views of a grab with a right view and a stereo pair take 26 ms of the 33 ms between two images.
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, image_period_s=1 / 30, retrieve_s=0.0065)
    camera = _camera(zed_module, sdk, frames, right_size=(64, 36))
    camera.stereo._bind(pairs, clock=clock)
    _stereo_switch(camera).push(True)

    _drive(camera.run(StopFlag(), clock), clock, until=2.0)

    times = _frame_times(frames)
    assert len(times) > 50 and np.diff(times) == pytest.approx(1 / 30)
    assert _frame_times(pairs) == times


def test_the_camera_runs_opencv_on_one_thread(zed_module: types.ModuleType):
    clock, frames = MockClock(), RecordingEmitter()
    loop = _camera(zed_module, DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER), frames).run(StopFlag(), clock)
    cv2.setNumThreads(4)

    _drive(loop, clock, until=0.1)

    assert _frame_times(frames) and cv2.getNumThreads() == 1


@pytest.mark.parametrize(('lost_at', 'images_stop_at'), [(LOST_AT, NEVER), (NEVER, LOST_AT)], ids=['lost', 'no_image'])
def test_a_camera_that_sends_no_frame_sleeps_between_two_tries(
    zed_module: types.ModuleType, lost_at: float, images_stop_at: float
):
    clock, frames = MockClock(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=lost_at, listed_at=NEVER, images_stop_at=images_stop_at)
    loop = _camera(zed_module, sdk, frames).run(StopFlag(), clock)
    _drive(loop, clock, until=LOST_AT + 0.1)

    assert all(isinstance(next(loop), pimm.Sleep) for _ in range(5))


def _handoff_delays_ms(frames: RecordingEmitter) -> list[float]:
    return [
        (time[HANDOFF_TIME] - time[CAPTURE_TIME]) / 1e6
        for time, data in frames.emitted
        if not isinstance(data, pimm.SignalError)
    ]


def test_each_frame_carries_its_hand_off_time_on_the_camera_clock(zed_module):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, image_age_ns=21_000_000)
    _drive(_camera(zed_module, sdk, frames).run(stop, clock), clock, until=0.2)
    delays = _handoff_delays_ms(frames)
    assert delays and delays == pytest.approx([21.0] * len(delays))
    assert _frame_times(frames) == pytest.approx([t - 0.021 for t in sdk.grab_times])


def test_hand_off_times_keep_increasing_when_the_host_clock_steps_back(zed_module):
    """A recorder refuses a frame whose time decreases, so a host clock that steps back must not abort the episode."""
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, clock_back_at=0.1, clock_back_ns=50_000_000)
    _drive(_camera(zed_module, sdk, frames).run(stop, clock), clock, until=0.2)
    handoffs = [time[HANDOFF_TIME] for time, data in frames.emitted if not isinstance(data, pimm.SignalError)]
    assert len(handoffs) > 2
    assert all(earlier < later for earlier, later in zip(handoffs, handoffs[1:], strict=False))


def test_a_ready_call_that_reopens_the_camera_grabs_again_after_a_torn_frame(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER)
    camera = _camera(zed_module, sdk, frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=1.0)
    sdk.images_stop_at = clock.now()
    _drive(loop, clock, until=clock.now() + 2 * zed_module.SLCamera.STALE_FRAME_SEC)

    answer = _readier(world, camera)(None)
    stale_grab = len(sdk.grab_times)
    sdk.torn_grabs = frozenset({stale_grab + 1, stale_grab + 2})
    _drive(loop, clock, until=clock.now() + 0.01)

    assert answer.result() is None
    assert not _errors(frames)
    assert len(sdk.cameras) == 2


@pytest.mark.parametrize(
    'scene',
    [np.full((720, 1280, 4), (0, 0, 0, 255), np.uint8), _noisy_scene(0, 12, (720, 1280))],
    ids=['black', 'dark'],
)
def test_a_black_or_dark_frame_is_sent(zed_module, scene):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, scene=scene)
    _drive(_camera(zed_module, sdk, frames).run(stop, clock), clock, until=0.2)
    assert _frame_times(frames) == pytest.approx(sdk.grab_times)


# The mean levels of these images are near 6 of 255, as a failing ZED sends, near 20 with the noise of a ZED that
# opens dark, near 52 for the dimmest real view, and near 110.
NEAR_BLACK = _noisy_scene(0, 12)
NOISY_DARK = _noisy_scene(0, 40)
DIM = _noisy_scene(32, 72)
LIT = _noisy_scene(60, 160)
NEAR_BLACK_FOR_LONG = 30.0


@pytest.mark.parametrize('scene', [NEAR_BLACK, NOISY_DARK], ids=['near-black', 'noisy-dark'])
def test_images_that_stay_near_black_send_a_camera_fault_that_the_camera_keeps(zed_module, scene):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, scene=LIT)
    loop = _camera(zed_module, sdk, frames).run(stop, clock)
    _drive(loop, clock, until=1.0)
    sdk.scene, black_from = scene, clock.now()
    _drive(loop, clock, until=black_from + NEAR_BLACK_FOR_LONG)

    (error,) = _errors(frames)
    assert isinstance(error, DeviceFault) and error.kind is FaultKind.CAMERA
    assert 'near-black' in str(error)
    assert isinstance(frames.emitted[-1][1], pimm.SignalError)
    assert max(_frame_times(frames)) == pytest.approx(black_from + zed_module.SLCamera.NEAR_BLACK_FAULT_SEC, abs=0.05)


def test_near_black_stretches_shorter_than_the_limit_send_no_fault(zed_module):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, scene=LIT)
    loop = _camera(zed_module, sdk, frames).run(stop, clock)
    short = zed_module.SLCamera.NEAR_BLACK_FAULT_SEC - 1.0
    for scene, seconds in [(NEAR_BLACK, short), (LIT, 0.1), (NEAR_BLACK, short), (LIT, 1.0)]:
        sdk.scene = scene
        _drive(loop, clock, until=clock.now() + seconds)
    assert not _errors(frames)
    assert _frame_times(frames) == pytest.approx(sdk.grab_times)


def test_dim_images_send_no_fault(zed_module):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, scene=DIM)
    _drive(_camera(zed_module, sdk, frames).run(stop, clock), clock, until=NEAR_BLACK_FOR_LONG)
    assert not _errors(frames)
    assert _frame_times(frames) == pytest.approx(sdk.grab_times)


def test_a_camera_reopened_after_a_near_black_fault_gets_the_full_limit_again(zed_module, world):
    clock, stop, frames = MockClock(), StopFlag(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, scene=NEAR_BLACK)
    camera = _camera(zed_module, sdk, frames)
    loop = camera.run(stop, clock)
    _drive(loop, clock, until=NEAR_BLACK_FOR_LONG)
    assert len(_errors(frames)) == 1

    answer = _readier(world, camera)(None)
    _drive(loop, clock, until=clock.now() + 0.01)
    assert answer.result() is None
    reopened_at = sdk.cameras[-1].opened_at
    _drive(loop, clock, until=clock.now() + NEAR_BLACK_FOR_LONG)

    assert len(_errors(frames)) == 2
    assert max(_frame_times(frames)) == pytest.approx(reopened_at + zed_module.SLCamera.NEAR_BLACK_FAULT_SEC, abs=0.05)


def test_each_depth_mode_that_the_driver_takes_opens_that_mode_of_the_sdk(zed_module):
    modes = typing.get_args(inspect.signature(zed_module.SLCamera).parameters['depth_mode'].annotation)
    opened = set()
    for mode in modes:
        clock = MockClock()
        sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER)
        _drive(_camera(zed_module, sdk, RecordingEmitter(), depth_mode=mode).run(StopFlag(), clock), clock, until=0.1)
        (camera,) = sdk.cameras
        assert camera.init_params is not None
        opened.add(camera.init_params.depth_mode)

    assert opened == set(FakeDepthMode)


def test_a_depth_mode_that_the_sdk_does_not_have_raises_when_the_camera_is_made(zed_module):
    with pytest.raises(ValueError, match="'near'.*neural_light"):
        zed_module.SLCamera(depth_mode='near')


def test_a_max_depth_past_the_millimetres_that_uint16_holds_raises_when_the_camera_is_made(zed_module):
    with pytest.raises(ValueError, match='65.535'):
        zed_module.SLCamera(depth_mode='neural', max_depth=70.0)


def test_a_camera_with_depth_on_sends_millimetres_with_0_where_the_sdk_measured_no_depth(zed_module):
    clock, stop, depths = MockClock(), StopFlag(), RecordingEmitter()
    # Metres as the SDK gives them: NaN where it measured no depth, +inf past its range, -inf nearer than its range
    measured = np.array([[0.5, 1.2346, np.nan], [np.inf, -np.inf, 12.0]], dtype=np.float32)
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, depth=measured)
    camera = _camera(zed_module, sdk, RecordingEmitter(), depth_mode='neural', max_depth=10.0)
    camera.depth._bind(depths, clock=clock)

    _drive(camera.run(stop, clock), clock, until=0.1)

    assert depths.emitted
    sent = depths.emitted[-1][1].array
    assert sent.dtype == np.uint16
    np.testing.assert_array_equal(sent, [[500, 1235, 0], [10000, 0, 10000]])


def _depths(
    zed_module: types.ModuleType, depth: np.ndarray, until: float = 0.5, connect: bool = True, **settings: typing.Any
) -> tuple:
    """The depth images that a camera with ``settings`` sends while the SDK measures ``depth``, and the SDK."""
    clock, depths = MockClock(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, depth=depth)
    camera = _camera(zed_module, sdk, RecordingEmitter(), depth_mode='neural', **settings)
    if connect:
        camera.depth._bind(depths, clock=clock)
    _drive(camera.run(StopFlag(), clock), clock, until=until)
    return [data.array for _, data in depths.emitted], sdk


def test_a_camera_with_depth_every_2_has_the_sdk_compute_and_send_depth_on_every_second_frame(
    zed_module: types.ModuleType,
):
    sent, sdk = _depths(zed_module, np.ones((2, 3), np.float32), depth_every=2)

    assert sdk.depth_grabs[:4] == [True, False, True, False]
    assert len(sent) == sum(sdk.depth_grabs) > 1


def test_a_camera_with_a_depth_channel_not_connected_has_the_sdk_compute_no_depth(zed_module: types.ModuleType):
    _, sdk = _depths(zed_module, np.ones((2, 3), np.float32), connect=False)

    assert sdk.grab_times and not any(sdk.depth_grabs)


def test_a_camera_with_a_depth_size_sends_depth_images_of_that_width_and_height(zed_module: types.ModuleType):
    sent, _ = _depths(zed_module, np.ones((8, 12), np.float32), depth_size=(6, 4))

    assert {image.shape for image in sent} == {(4, 6)}


def test_a_camera_with_a_depth_step_sends_millimetres_rounded_to_that_step(zed_module: types.ModuleType):
    sent, _ = _depths(zed_module, np.array([[0.5, 1.2346, 1.2353]], dtype=np.float32), depth_step_mm=2)

    np.testing.assert_array_equal(sent[-1], [[500, 1234, 1236]])


def test_a_depth_step_that_does_not_divide_max_depth_sends_no_depth_past_max_depth(zed_module: types.ModuleType):
    depth = np.array([[9.95, 10.0, np.inf]], dtype=np.float32)
    sent, _ = _depths(zed_module, depth, max_depth=10.0, depth_step_mm=600)

    np.testing.assert_array_equal(sent[-1], [[10000, 10000, 10000]])


@pytest.mark.parametrize('depth_step_mm', [1, 300, 600])
def test_a_depth_at_or_past_max_depth_reads_max_depth_with_any_step(zed_module: types.ModuleType, depth_step_mm: int):
    depth = np.array([[10.0, 12.0, np.inf]], dtype=np.float32)
    sent, _ = _depths(zed_module, depth, max_depth=10.0, depth_step_mm=depth_step_mm)

    np.testing.assert_array_equal(sent[-1], [[10000, 10000, 10000]])


def test_a_measured_depth_that_the_step_rounds_to_0_reads_one_step(zed_module: types.ModuleType):
    depth = np.array([[0.001, 0.1, np.nan, -np.inf]], dtype=np.float32)
    sent, _ = _depths(zed_module, depth, max_depth=10.0, depth_step_mm=300)

    np.testing.assert_array_equal(sent[-1], [[300, 300, 0, 0]])


def test_a_depth_step_past_max_depth_raises_when_the_camera_is_made(zed_module: types.ModuleType):
    with pytest.raises(ValueError, match='depth_step_mm'):
        zed_module.SLCamera(depth_mode='neural', max_depth=0.5, depth_step_mm=600)


def test_each_frame_of_a_camera_with_a_right_size_holds_the_left_view_and_the_rectified_right_view_of_one_grab(
    zed_module: types.ModuleType,
):
    clock, frames, size = MockClock(), StereoCopies(), types.SimpleNamespace(width=64, height=36)
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, scene=LIT)
    loop = _camera(zed_module, sdk, frames, right_size=(size.width, size.height)).run(StopFlag(), clock)
    _drive(loop, clock, until=0.2)
    sdk.scene = DIM
    _drive(loop, clock, until=0.4)

    assert len(frames.views) == len(frames.emitted)
    # The left view of each frame is one of the two scenes in RGB, and its right view is that scene mirrored.
    assert {left.tobytes() for left, _ in frames.views} == {scene[:, :, [2, 1, 0]].tobytes() for scene in (LIT, DIM)}
    for left, right in frames.views:
        np.testing.assert_array_equal(right, _nearest(_right_scene(left), size))


def test_a_grab_whose_right_view_the_sdk_does_not_give_sends_no_frame_and_logs_the_sdk_error(
    zed_module: types.ModuleType, caplog: pytest.LogCaptureFixture
):
    clock, frames = MockClock(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER)
    sdk.right_fails = True
    camera = _camera(zed_module, sdk, frames, right_size=(64, 36))
    with caplog.at_level(logging.ERROR, logger=zed_module.__name__):
        _drive(camera.run(StopFlag(), clock), clock, until=0.5)

    assert sdk.grab_times and not frames.emitted
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert errors and all(str(SERIAL) in message and str(ErrorCode.FAILURE) in message for message in errors)


def test_a_camera_with_no_right_size_sends_the_left_view_alone_and_retrieves_no_right_view(
    zed_module: types.ModuleType,
):
    clock, frames = MockClock(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER)
    _drive(_camera(zed_module, sdk, frames).run(StopFlag(), clock), clock, until=0.5)

    assert frames.emitted and not any(isinstance(data, CameraFrame) for _, data in frames.emitted)
    assert SDK_RIGHT_VIEW not in sdk.views


@pytest.mark.parametrize('stereo_on', [False, True], ids=['stereo_off', 'stereo_on'])
def test_a_bound_stereo_channel_leaves_the_retrieve_and_the_pixels_of_the_right_view_as_they_are(
    zed_module: types.ModuleType, monkeypatch: pytest.MonkeyPatch, stereo_on: bool
):
    retrieves: list[tuple[str, tuple[int, int] | None]] = []
    retrieve = FakeCamera.retrieve_image

    def recording(
        fake: FakeCamera, image: 'FakeMat', view: str, memory: object = None, size: types.SimpleNamespace | None = None
    ) -> ErrorCode:
        retrieves.append((view, None if size is None else (size.width, size.height)))
        return retrieve(fake, image, view, memory, size)

    monkeypatch.setattr(FakeCamera, 'retrieve_image', recording)

    def right_views(stereo_bound: bool) -> tuple[list[tuple[str, tuple[int, int] | None]], list[np.ndarray], int]:
        retrieves.clear()
        clock, frames, pairs = MockClock(), StereoCopies(), RecordingEmitter()
        camera = _camera(zed_module, DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER), frames, right_size=(64, 36))
        if stereo_bound:
            camera.stereo._bind(pairs, clock=clock)
            _stereo_switch(camera).push(stereo_on)
        _drive(camera.run(StopFlag(), clock), clock, until=0.2)
        right_retrieves = [call for call in retrieves if call[0] == SDK_RIGHT_VIEW]
        return right_retrieves, [right for _, right in frames.views], len(pairs.emitted)

    alone_retrieves, alone_views, _ = right_views(stereo_bound=False)
    stereo_retrieves, stereo_views, sent_pairs = right_views(stereo_bound=True)

    assert len(alone_views) > 2
    assert sent_pairs > 2 if stereo_on else sent_pairs == 0
    assert set(stereo_retrieves) == set(alone_retrieves) == {(SDK_RIGHT_VIEW, (64, 36))}
    np.testing.assert_array_equal(np.stack(stereo_views), np.stack(alone_views))


def test_a_grab_whose_stereo_pair_the_sdk_does_not_give_still_sends_its_frame_with_the_right_view(
    zed_module: types.ModuleType, monkeypatch: pytest.MonkeyPatch
):
    clock, frames, pairs = MockClock(), StereoCopies(), RecordingEmitter()
    camera = _camera(zed_module, DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER), frames, right_size=(64, 36))
    camera.stereo._bind(pairs, clock=clock)
    _stereo_switch(camera).push(True)
    asked: set[str] = set()
    retrieve = FakeCamera.retrieve_image

    def no_pair(fake: FakeCamera, image: 'FakeMat', view: str, *args: typing.Any) -> ErrorCode:
        asked.add(view)
        return ErrorCode.FAILURE if view == 'side_by_side' else retrieve(fake, image, view, *args)

    monkeypatch.setattr(FakeCamera, 'retrieve_image', no_pair)

    _drive(camera.run(StopFlag(), clock), clock, until=0.2)

    assert len(frames.views) > 2 and len(frames.views) == len(frames.emitted) and not pairs.emitted
    assert 'side_by_side' in asked


def test_a_grab_whose_right_view_the_sdk_does_not_give_still_sends_its_stereo_pair(zed_module: types.ModuleType):
    clock, frames, pairs = MockClock(), RecordingEmitter(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER)
    sdk.right_fails = True
    camera = _camera(zed_module, sdk, frames, right_size=(64, 36))
    camera.stereo._bind(pairs, clock=clock)
    _stereo_switch(camera).push(True)

    _drive(camera.run(StopFlag(), clock), clock, until=0.2)

    assert not frames.emitted and len(_frame_times(pairs)) > 2


@pytest.mark.parametrize(
    'setting',
    [{'right_size': (0, 360)}, {'right_size': (640, 360), 'view': 'right'}, {'right_size': (640, 360), 'mono': True}],
    ids=['size_0', 'right_view', 'mono'],
)
def test_a_right_size_below_1_or_on_a_camera_that_sends_no_left_view_raises_when_the_camera_is_made(
    zed_module: types.ModuleType, setting: dict[str, typing.Any]
):
    with pytest.raises(ValueError, match='right_'):
        zed_module.SLCamera(**setting)


@pytest.mark.parametrize('setting', [{'depth_size': (0, 234)}, {'depth_every': 0}, {'depth_step_mm': 0}])
def test_a_depth_size_rate_or_step_below_1_raises_when_the_camera_is_made(
    zed_module: types.ModuleType, setting: dict[str, typing.Any]
):
    with pytest.raises(ValueError, match='1'):
        zed_module.SLCamera(depth_mode='neural', **setting)


def _stereo_switch(camera: typing.Any) -> ManualCommandReceiver[bool]:
    """The input that turns the stereo pairs of ``camera`` on and off, with no message yet."""
    switch = ManualCommandReceiver[bool]()
    camera.stereo_on._bind(switch)
    return switch


def test_a_bound_stereo_channel_that_is_on_sends_both_views_of_each_sent_frame_side_by_side_in_rgb(
    zed_module: types.ModuleType,
):
    clock, frames, pairs = MockClock(), RecordingEmitter(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER, torn_grabs=frozenset({2}), image_age_ns=21_000_000)
    camera = _camera(zed_module, sdk, frames)
    camera.stereo._bind(pairs, clock=clock)
    _stereo_switch(camera).push(True)

    _drive(camera.run(StopFlag(), clock), clock, until=0.2)

    assert len(_frame_times(pairs)) > 2
    assert _frame_times(pairs) == _frame_times(frames)
    scene_rgb = sdk.scene[:, :, [2, 1, 0]]
    np.testing.assert_array_equal(pairs.emitted[-1][1].array, np.hstack([scene_rgb, _right_view(scene_rgb)]))
    frame_handoffs = [time[HANDOFF_TIME] for time, _ in frames.emitted]
    assert all(pair[HANDOFF_TIME] >= frame for (pair, _), frame in zip(pairs.emitted, frame_handoffs, strict=True))


def test_a_camera_with_no_stereo_consumer_has_the_sdk_give_no_side_by_side_view(zed_module: types.ModuleType):
    clock, frames = MockClock(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER)

    _drive(_camera(zed_module, sdk, frames).run(StopFlag(), clock), clock, until=0.2)

    assert _frame_times(frames)
    assert 'side_by_side' not in sdk.views


def test_a_bound_stereo_channel_has_the_sdk_give_the_side_by_side_view_only_while_it_is_on(
    zed_module: types.ModuleType,
):
    clock, frames, pairs = MockClock(), RecordingEmitter(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER)
    camera = _camera(zed_module, sdk, frames)
    camera.stereo._bind(pairs, clock=clock)
    switch = _stereo_switch(camera)
    loop = camera.run(StopFlag(), clock)

    _drive(loop, clock, until=0.1)
    assert _frame_times(frames) and not pairs.emitted and 'side_by_side' not in sdk.views
    switch.push(True)
    _drive(loop, clock, until=0.2)
    sent = len(pairs.emitted)
    assert sent > 2 and sdk.views.count('side_by_side') == sent
    switch.push(False)
    frames_before = len(_frame_times(frames))
    _drive(loop, clock, until=0.3)
    assert len(_frame_times(frames)) > frames_before
    assert len(pairs.emitted) == sdk.views.count('side_by_side') == sent


def test_a_lost_camera_sends_its_error_on_the_stereo_channel_too(zed_module: types.ModuleType):
    clock, frames, pairs = MockClock(), RecordingEmitter(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=LOST_AT, listed_at=LISTED_AGAIN_AT, sdk_recovers_at=LISTED_AGAIN_AT)
    camera = _camera(zed_module, sdk, frames)
    camera.stereo._bind(pairs, clock=clock)

    _drive(camera.run(StopFlag(), clock), clock, until=5.0)

    assert _errors(pairs) == _errors(frames) and len(_errors(pairs)) == 1
    assert isinstance(pairs.emitted[-1][1], DeviceFault)


def test_a_mono_camera_refuses_a_bound_stereo_channel(zed_module: types.ModuleType):
    clock = MockClock()
    sdk = RebootingSdk(clock)
    camera = _rebooting_camera(zed_module, sdk, RecordingEmitter(), mono=True)
    camera.stereo._bind(RecordingEmitter(), clock=clock)

    with pytest.raises(RuntimeError, match='no stereo channel'):
        _drive(camera.run(StopFlag(), clock), clock, until=0.1)


def test_failed_side_by_side_retrieves_are_logged_once_each_few_failures_and_the_frames_go_on(
    zed_module: types.ModuleType, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    clock, frames, pairs = MockClock(), RecordingEmitter(), RecordingEmitter()
    sdk = DroppingSdk(clock, lost_at=NEVER, listed_at=NEVER)
    camera = _camera(zed_module, sdk, frames)
    camera.stereo._bind(pairs, clock=clock)
    _stereo_switch(camera).push(True)
    retrieve = FakeCamera.retrieve_image
    monkeypatch.setattr(
        FakeCamera,
        'retrieve_image',
        lambda fake, image, view: ErrorCode.FAILURE if view == 'side_by_side' else retrieve(fake, image, view),
    )

    camera.STEREO_FAILURE_LOG_EVERY = 3

    _drive(camera.run(StopFlag(), clock), clock, until=0.1)

    assert len(_frame_times(frames)) > 7 and not pairs.emitted
    logged = [record.getMessage() for record in caplog.records if 'side-by-side' in record.getMessage()]
    assert logged[:3] == [
        f'Camera {SERIAL} gave no side-by-side image ({failures} in a row): ErrorCode.FAILURE' for failures in (1, 4, 7)
    ]
