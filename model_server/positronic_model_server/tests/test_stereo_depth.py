import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image
from positronic_model_server.stereo_depth import (
    BASELINE,
    CAMERA_MATRIX,
    RIGHT_SIZE,
    OnnxStereoMatcher,
    StereoCamera,
    stereo_depth,
)

# The meta of a ZED camera whose left view is 1280 pixels wide.
WIDTH = 1280
META = {
    CAMERA_MATRIX: [[532.0, 0.0, 656.0], [0.0, 532.0, 359.0], [0.0, 0.0, 1.0]],
    BASELINE: 0.12,
    RIGHT_SIZE: [640, 360],
}
CAMERA = StereoCamera.from_zed_meta(META, width=WIDTH)
# The period in pixels of the full view of the wave that covers the surface of the test scene.
PERIOD = 128


def _view(columns: np.ndarray, height: int) -> np.ndarray:
    """The wave at ``columns``, in pixels of the full view, as an RGB image."""
    row = 127.5 + 120 * np.cos(2 * np.pi * columns / PERIOD)
    return np.broadcast_to(row.round().astype(np.uint8)[None, :, None], (height, columns.size, 3)).copy()


def _pair(depth_m: float) -> tuple[np.ndarray, np.ndarray]:
    """The left view and the half-size right view that the ZED SDK gives of a flat surface at ``depth_m``."""
    shift = CAMERA.focal * CAMERA.baseline_m / depth_m
    return _view(np.arange(WIDTH), 720), _view(2 * np.arange(WIDTH // 2) + shift, 360)


def _match_wave(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """The one disparity of a pair of waves, from their phases."""
    height, width = left.shape[:2]
    period = PERIOD * width / WIDTH
    wave = np.exp(-2j * np.pi * np.arange(width) / period)
    turn = np.angle((right[0, :, 0] @ wave) / (left[0, :, 0] @ wave)) / (2 * np.pi)
    return np.full((height, width), turn * period)


def _shrunk(view: np.ndarray, width: int) -> np.ndarray:
    return np.asarray(Image.fromarray(view).resize((width, width * 9 // 16), Image.Resampling.BILINEAR))


@pytest.mark.parametrize(('left_width', 'right_width'), [(1280, 640), (640, 640), (320, 320), (320, 640)])
def test_the_depth_of_a_surface_is_exact_at_each_size_of_the_views(left_width: int, right_width: int):
    left, right = _pair(depth_m=1.2)
    depth = stereo_depth(_match_wave, _shrunk(left, left_width), _shrunk(right, right_width), CAMERA)
    assert depth.shape == (left_width * 9 // 16, left_width)
    assert depth.dtype == np.float32
    np.testing.assert_allclose(depth[:, left_width // 4 :], 1.2, rtol=1e-3)


def test_a_match_outside_the_right_view_has_no_depth():
    left, right = np.zeros((36, 64, 3), np.uint8), np.zeros((36, 64, 3), np.uint8)
    depth = stereo_depth(lambda left, right: np.full((36, 64), 5.0), left, right, StereoCamera(64, 50.0, 0.1))
    assert np.isnan(depth[:, :5]).all()
    np.testing.assert_allclose(depth[:, 5:], 1.0)


def test_a_disparity_at_or_below_that_of_infinity_has_no_depth():
    view = np.zeros((36, 64, 3), np.uint8)
    camera = StereoCamera(64, 50.0, 0.1, infinity_disparity=2.0)
    depth = stereo_depth(lambda left, right: np.repeat([[2.0, 1.0] * 16 + [3.0] * 32], 36, axis=0), view, view, camera)
    assert np.isnan(depth[:, :32]).all()
    np.testing.assert_allclose(depth[:, 32:], 5.0)


def test_views_of_different_aspect_ratios_are_refused():
    with pytest.raises(ValueError, match='aspect ratios'):
        stereo_depth(_match_wave, np.zeros((720, 1280, 3), np.uint8), np.zeros((480, 640, 3), np.uint8), CAMERA)


class _Session:
    """An onnxruntime session of a model whose disparity is the red plane of its left input."""

    def __init__(self, path: str, providers: Sequence[str | tuple[str, dict[str, Any]]]):
        self.providers = providers

    def get_inputs(self):
        return [SimpleNamespace(name='left_image'), SimpleNamespace(name='right_image')]

    def get_providers(self):
        return [provider if isinstance(provider, str) else provider[0] for provider in self.providers]

    def run(self, outputs: None, inputs: dict[str, np.ndarray]):
        left, right = inputs['left_image'], inputs['right_image']
        assert left.shape == right.shape
        assert left.shape[2] % 32 == left.shape[3] % 32 == 0
        assert left.dtype == right.dtype == np.float32
        return [left[:, :1]]


@pytest.fixture
def installed_providers(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The providers of a fake ``onnxruntime``: one for a GPU, and the processor."""
    installed = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    fake = SimpleNamespace(
        preload_dlls=lambda: None, get_available_providers=lambda: installed, InferenceSession=_Session
    )
    monkeypatch.setitem(sys.modules, 'onnxruntime', fake)
    return installed


def test_the_onnx_matcher_gives_each_pixel_the_disparity_of_its_place(installed_providers: list[str]):
    left = np.random.default_rng(0).integers(0, 256, (234, 416, 3), np.uint8)
    disparity = OnnxStereoMatcher(Path('stereo.onnx'))(left, left)
    np.testing.assert_allclose(disparity, (left[:, :, 0] / 255 - 0.485) / 0.229, atol=1e-5)


def test_the_onnx_matcher_takes_the_first_provider_that_onnxruntime_has(
    installed_providers: list[str], caplog: pytest.LogCaptureFixture
):
    providers = [('TensorrtExecutionProvider', {'trt_fp16_enable': True}), 'CUDAExecutionProvider']
    assert OnnxStereoMatcher(Path('stereo.onnx'), providers).provider == 'CUDAExecutionProvider'
    assert not caplog.records


def test_the_onnx_matcher_warns_where_it_runs_on_the_processor(
    installed_providers: list[str], caplog: pytest.LogCaptureFixture
):
    installed_providers.remove('CUDAExecutionProvider')
    with caplog.at_level(logging.WARNING):
        assert OnnxStereoMatcher(Path('stereo.onnx')).provider == 'CPUExecutionProvider'
    assert 'stereo.onnx runs on the processor' in caplog.text
