import io
import json
import math
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import msgpack
import numpy as np
import pytest
from PIL import Image as PilImage
from positronic_model_server import serialization
from positronic_model_server.spec import ARGS, LATEST, NAME, VERSION, component, sequence

from pimm.time import RECEIVED_WALL, RECEIVED_WORLD
from positronic import keys
from positronic.cfg.codecs import image_observation
from positronic.dataset.episode import EpisodeContainer
from positronic.dataset.tests.utils import DummySignal
from positronic.dataset.transforms.image import CropBox, transform_frame
from positronic.eval import InferenceCharge
from positronic.gui.video_stream import AnnexBDecoder
from positronic.policy import keys as policy_keys
from positronic.policy import spec, training
from positronic.policy.base import Obs, Policy, Processor, Runtime, Step
from positronic.policy.codecs import (
    LEROBOT_FEATURES,
    Codec,
    EncodeDepth,
    EncodeImages,
    EncodeInBackground,
    EncodeVideo,
    JpegEncoder,
    Resample,
    ResizeMode,
    TransformImages,
)
from positronic.policy.codecs import image as image_codecs
from positronic.policy.codecs.image import image_observation as image_inference
from positronic.policy.executor import Executor
from positronic.policy.keys import OBS, RTC
from positronic.policy.needs import Needs, needs_entry, stated_needs
from positronic.policy.processors import HoldLatestCommands
from positronic.policy.sequential import Sequential
from positronic.policy.tests.fakes import start_policy
from positronic.utils.lazy import LazyDict


@pytest.mark.parametrize(
    'shape, resized, pad',
    [((6, 8), (6, 4), (0, 1)), ((2, 4), (6, 3), (0, 1)), ((6, 6), (6, 6), (0, 0)), ((8, 3), (2, 6), (2, 0))],
)
def test_image_observations_preserve_pixels_training_timelines_and_metadata(shape, resized, pad):
    frame = np.random.default_rng(42).integers(0, 256, (*shape, 3), dtype=np.uint8)
    definition = image_observation(images={'video': ('camera', (6, 6))})
    description = json.loads(json.dumps(definition.to_spec()))
    codec = spec.from_spec(description)
    assert isinstance(codec, Codec)
    assert codec.to_spec() == description
    expected = np.zeros((6, 6, 3), dtype=np.uint8)
    x, y = pad
    w, h = resized
    expected[y : y + h, x : x + w] = np.asarray(PilImage.fromarray(frame).resize(resized, PilImage.Resampling.BILINEAR))

    encoded = codec.encode({'camera': frame, 'unused': 1})
    assert set(encoded) == {'video'}
    np.testing.assert_array_equal(encoded['video'], expected, strict=True)

    episode = EpisodeContainer(
        {
            'camera': DummySignal([[10, 100], [20, 200]], [frame, frame], timelines=(RECEIVED_WORLD, RECEIVED_WALL)),
            'unused': 1,
        },
        meta={'label': 'test'},
    )
    recipe = training.image_observation(images={'video': ('camera', (6, 6))})
    columns = recipe(episode)
    assert set(columns) == {'video'}
    assert columns.meta == episode.meta
    assert columns['video'].timelines == (RECEIVED_WORLD, RECEIVED_WALL)
    assert list(columns['video'].timestamps(RECEIVED_WORLD)) == [10, 20]
    assert list(columns['video'].timestamps(RECEIVED_WALL)) == [100, 200]
    np.testing.assert_array_equal(columns['video'].values(), np.stack([expected, expected]), strict=True)
    assert codec.meta == needs_entry(Needs(observations=('camera',)))
    assert recipe.meta == {
        LEROBOT_FEATURES: {'video': {'shape': (6, 6, 3), 'names': ['height', 'width', 'channel'], 'dtype': 'video'}}
    }
    assert codec.decode({'action': 1}) == {}


def test_an_image_observation_resizes_with_pillow_bilinear_by_default():
    frame = np.random.default_rng(0).integers(0, 256, (60, 96, 3), dtype=np.uint8)
    codec = image_inference({'video': ('camera', (64, 48))})
    expected = np.zeros((48, 64, 3), dtype=np.uint8)
    expected[4:44] = np.asarray(PilImage.fromarray(frame).resize((64, 40), PilImage.Resampling.BILINEAR))
    np.testing.assert_array_equal(codec.encode({'camera': frame})['video'], expected, strict=True)


@pytest.mark.parametrize('as_list', [False, True])
def test_image_observations_accept_lists_and_noncontiguous_frames(as_list):
    frame = np.arange(72, dtype=np.uint8).reshape(4, 6, 3)[:, ::-1]
    data = frame.tolist() if as_list else frame
    codec = image_observation(images={'image': ('camera', (6, 4))})
    expected = frame.astype(np.int64) if as_list else frame
    np.testing.assert_array_equal(codec.encode({'camera': data})['image'], expected, strict=True)


def test_an_image_observation_states_each_camera_that_it_reads_once_as_needs():
    codec = image_inference({
        'wrist': (keys.WRIST_IMAGE, (8, 6)),
        'top': (keys.EXTERIOR_IMAGE, (8, 6)),
        'small_top': (keys.EXTERIOR_IMAGE, (4, 3)),
    })
    assert stated_needs(codec.meta) == Needs(observations=(keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE))


def test_image_observations_require_rgb_images():
    codec = image_observation(images={'image': ('camera', (8, 6))})
    with pytest.raises(KeyError, match='camera'):
        codec.encode({})
    with pytest.raises(ValueError, match='HWC with 3 channels'):
        codec.encode({'camera': np.zeros((8, 8), dtype=np.uint8)})


@pytest.mark.parametrize('resample', list(Resample))
def test_an_image_observation_gives_each_camera_the_pixels_of_its_own_transform(resample):
    rng = np.random.default_rng(3)
    frames = {name: rng.integers(0, 256, (600, 960, 3), dtype=np.uint8) for name in 'abc'}
    sizes = {'a': (64, 48), 'b': (64, 48), 'c': (32, 24)}
    codec = image_inference({f'image.{name}': (name, size) for name, size in sizes.items()}, resample=resample)
    encoded = codec.encode(frames)
    for name, (width, height) in sizes.items():
        expected = transform_frame(frames[name], width, height, mode=ResizeMode.PAD, resample=resample)
        np.testing.assert_array_equal(encoded[f'image.{name}'], expected, strict=True)


@pytest.fixture
def image_cpus(monkeypatch):
    """Set the count of CPUs that the image codecs see. The codecs start a new shared pool, and the test stops it."""
    monkeypatch.setattr(image_codecs, '_pool', None)
    yield lambda count: monkeypatch.setattr(image_codecs, '_available_cpus', lambda: count)
    if image_codecs._pool is not None:
        image_codecs._pool.shutdown()


def _concurrency_check(cpus: int, calls: int) -> Callable[[], None]:
    """A check for each of ``calls`` calls. With a CPU for each call, all calls must run at the same time: one after
    another breaks the barrier. With one CPU, each call must run on the calling thread."""
    caller = threading.current_thread()
    barrier = threading.Barrier(calls, timeout=5)

    def check() -> None:
        if cpus >= calls:
            barrier.wait()
        else:
            assert threading.current_thread() is caller

    return check


@pytest.mark.parametrize('cpus', [1, 3])
def test_an_image_observation_resizes_the_cameras_of_one_size_on_a_thread_for_each_cpu(cpus, image_cpus, monkeypatch):
    image_cpus(cpus)
    cameras = ('a', 'b', 'c')
    check = _concurrency_check(cpus, len(cameras))
    transform_alone = TransformImages.transform_frame

    def checked_transform(self, frame):
        check()
        return transform_alone(self, frame)

    monkeypatch.setattr(TransformImages, 'transform_frame', checked_transform)
    codec = image_inference({name: (name, (64, 48)) for name in cameras})
    frame = np.zeros((600, 960, 3), dtype=np.uint8)
    encoded = codec.encode(dict.fromkeys(cameras, frame))
    assert {name: image.shape for name, image in encoded.items()} == dict.fromkeys(cameras, (48, 64, 3))


@pytest.mark.parametrize('resample, version', [(Resample.BILINEAR, 1), (Resample.AREA, 1), (Resample.LINEAR, 2)])
def test_only_a_linear_transform_publishes_version_2(resample, version):
    description = TransformImages(64, 48, mode=ResizeMode.BOUND, resample=resample).to_spec()
    assert description[VERSION] == version
    restored = spec.from_spec(json.loads(json.dumps(description)))
    assert isinstance(restored, TransformImages)
    assert restored.to_spec() == description


def test_image_observations_support_different_camera_sizes_and_no_images():
    codec = image_observation(images={'front': ('a', (8, 6)), 'wrist': ('b', (4, 4))})
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    encoded = codec.encode({'a': frame, 'b': frame})
    assert encoded['front'].shape == (6, 8, 3)
    assert encoded['wrist'].shape == (4, 4, 3)
    assert codec.meta == needs_entry(Needs(observations=('a', 'b')))
    empty = image_observation(images={})
    assert empty.encode({'unused': 1}) == {}
    assert empty.meta == {}
    assert len(empty.training_encoder(EpisodeContainer({}))) == 0
    assert empty.training_encoder.meta == {LEROBOT_FEATURES: {}}


@pytest.mark.parametrize('mode', list(ResizeMode))
@pytest.mark.parametrize('resample', list(Resample))
@pytest.mark.parametrize('stacked', [False, True])
@pytest.mark.parametrize('shape', [(8, 12), (2, 3)])
def test_transforms_use_the_selected_interpolation_for_frames_and_history(mode, resample, stacked, shape):
    frames = np.random.default_rng(30).integers(0, 256, (25, *shape, 3), dtype=np.uint8)
    expected = []
    if mode is ResizeMode.STRETCH:
        size = (6, 6)
    elif mode is ResizeMode.BOUND and shape == (2, 3):
        size = (3, 2)
    else:
        size = (6, 4)
    for frame in frames:
        if resample is Resample.BILINEAR:
            pixels = np.asarray(PilImage.fromarray(frame).resize(size, PilImage.Resampling.BILINEAR))
        else:
            interpolation = cv2.INTER_AREA if resample is Resample.AREA else cv2.INTER_LINEAR
            pixels = cv2.resize(frame, size, interpolation=interpolation)
        expected.append(np.pad(pixels, ((1, 1), (0, 0), (0, 0))) if mode is ResizeMode.PAD else pixels)
    codec = TransformImages(6, 6, mode=mode, resample=resample)
    restored = spec.from_spec(json.loads(json.dumps(codec.to_spec())))
    assert isinstance(restored, TransformImages)
    assert restored.to_spec() == codec.to_spec()
    inputs = {'video': {'wrist': frames if stacked else frames[0]}, 'state': np.array([1, 2]), 'task': 'pick'}
    output = restored.encode(inputs)
    np.testing.assert_array_equal(output['video']['wrist'], np.stack(expected) if stacked else expected[0], strict=True)
    assert output['state'] is inputs['state']
    assert output['task'] == 'pick'
    assert inputs['video']['wrist'].shape == ((25, *shape, 3) if stacked else (*shape, 3))


@pytest.mark.parametrize('mode', list(ResizeMode))
def test_exact_size_frame_is_unchanged(mode):
    frame = np.random.default_rng(5).integers(0, 256, (4, 6, 3), dtype=np.uint8)
    assert TransformImages(6, 4, mode=mode).encode({'cam': frame})['cam'] is frame


@pytest.mark.parametrize('resample', list(Resample))
def test_image_training_and_inference_share_the_selected_filter(resample):
    frame = np.random.default_rng(2).integers(0, 256, (5, 9, 3), dtype=np.uint8)
    images = {'front': ('camera', (12, 12))}
    definition = image_observation(images=images, resample=resample)
    codec = spec.from_spec(json.loads(json.dumps(definition.to_spec())))
    assert isinstance(codec, Codec)
    recipe = training.image_observation(images, resample)
    episode = EpisodeContainer({'camera': DummySignal([10, 20], [frame, frame])})
    expected = codec.encode({'camera': frame})['front']
    np.testing.assert_array_equal(recipe(episode)['front'].values(), np.stack([expected, expected]), strict=True)
    np.testing.assert_array_equal(definition.training_encoder(episode)['front'].values()[0], expected, strict=True)


def test_explicit_image_paths_preserve_names_other_images_and_containers():
    selected = np.zeros((8, 12, 3), dtype=np.uint8)
    untouched = np.ones((8, 12, 3), dtype=np.uint8)
    inputs = {'cameras': (selected, untouched), 'literal.key': selected}
    codec = TransformImages(6, 6, mode=ResizeMode.PAD, paths=[['cameras', 0], ['literal.key']])
    restored = spec.from_spec(json.loads(json.dumps(codec.to_spec())))
    assert isinstance(restored, TransformImages)
    output = restored.encode(inputs)
    assert set(output) == set(inputs)
    assert isinstance(output['cameras'], tuple)
    assert output['cameras'][0].shape == (6, 6, 3)
    assert output['cameras'][1] is untouched
    assert output['literal.key'].shape == (6, 6, 3)
    assert inputs['cameras'][0] is selected
    assert TransformImages(6, 6, paths=[], mode=ResizeMode.BOUND).encode(inputs) is inputs
    with pytest.raises(KeyError):
        codec.encode({})
    with pytest.raises(ValueError, match='HWC'):
        TransformImages(6, 6, paths=[['state']], mode=ResizeMode.BOUND).encode({'state': [1, 2]})


@pytest.mark.parametrize('explicit', [False, True])
@pytest.mark.parametrize('mode', list(ResizeMode))
@pytest.mark.parametrize('resample', list(Resample))
def test_multiple_cameras_and_histories_keep_pixels_order_and_inputs(explicit, mode, resample):
    rng = np.random.default_rng(42)
    front = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)[:, ::-1]
    history = rng.integers(0, 256, (3, 360, 480, 3), dtype=np.uint8)
    fitted = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    state = rng.standard_normal(14)
    inputs = {'cameras': (front, [history]), 'fitted': fitted, 'state': state}
    paths = [['cameras', 0], ['cameras', 1, 0], ['fitted']] if explicit else None
    codec = TransformImages(64, 48, mode=mode, resample=resample, paths=paths)
    original_front, original_history = front.copy(), history.copy()

    output = codec.encode(inputs)

    assert isinstance(output['cameras'], tuple)
    assert isinstance(output['cameras'][1], list)
    np.testing.assert_array_equal(
        output['cameras'][0], transform_frame(front, 64, 48, mode=mode, resample=resample), strict=True
    )
    np.testing.assert_array_equal(
        output['cameras'][1][0],
        np.stack([transform_frame(frame, 64, 48, mode=mode, resample=resample) for frame in history]),
        strict=True,
    )
    assert output['fitted'] is fitted
    assert output['state'] is state
    np.testing.assert_array_equal(front, original_front, strict=True)
    np.testing.assert_array_equal(history, original_history, strict=True)


def test_multiple_paths_can_select_the_same_frames():
    frames = np.random.default_rng(1).integers(0, 256, (2, 480, 640, 3), dtype=np.uint8)
    inputs = {'cameras': list(frames)}
    codec = TransformImages(
        64, 48, mode=ResizeMode.PAD, paths=[['cameras', 0], ['cameras', 1], ['cameras'], ['cameras']]
    )

    output = codec.encode(inputs)

    expected = np.stack([transform_frame(frame, 64, 48, mode=ResizeMode.PAD) for frame in frames])
    np.testing.assert_array_equal(output['cameras'], expected, strict=True)
    assert isinstance(inputs['cameras'], list)
    np.testing.assert_array_equal(inputs['cameras'], frames, strict=True)


def test_one_codec_can_encode_concurrent_observations():
    codec = TransformImages(64, 48, mode=ResizeMode.PAD)
    rng = np.random.default_rng(15)
    observations = [
        {camera: rng.integers(0, 256, (240, 320, 3), dtype=np.uint8) for camera in ('left', 'right')} for _ in range(4)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(codec.encode, observations))

    for obs, output in zip(observations, outputs, strict=True):
        for camera, frame in obs.items():
            np.testing.assert_array_equal(
                output[camera], transform_frame(frame, 64, 48, mode=ResizeMode.PAD), strict=True
            )


def _image(h, w):
    return np.zeros((h, w, 3), dtype=np.uint8)


_CAMERAS = ('camera_a', 'camera_b', 'camera_c')
_SHRINK = component('restrict_image_size', version=1, width=320, height=180)
_PLAYER = component('trajectory_player', version=1, replan_on_error=True)
_EVERY_SAMPLE = component(
    'inference_schedule',
    version=1,
    fps=15.0,
    request_timing={'reference': 'every', 'seconds': 1 / 15},
    merge={'start': 'after_previous', 'horizon_sec': 1.0},
    latency_estimate=0.0,
)
_BEFORE_END = component(
    'inference_schedule',
    version=1,
    fps=15.0,
    request_timing={'reference': 'before_end'},
    merge={'start': 'observation'},
    latency_estimate=0.0,
)
_STACKS = {
    'shrink_above_a_sampler': sequence(
        component('stop_on_fault', version=2),
        _SHRINK,
        _PLAYER,
        component('periodic', version=1, fps=15.0),
        _EVERY_SAMPLE,
    ),
    'shrink_above_a_schedule': sequence(_SHRINK, _PLAYER, _BEFORE_END),
    'shrink_in_the_call': sequence(_PLAYER, _BEFORE_END, _SHRINK),
}


def _drive(declared: dict, steps: int) -> tuple[list[dict], list[dict]]:
    """The input of each of ``steps`` steps at 50 Hz, each with new frames, and the input of each call.

    Each call answers a chunk of half a second.
    """
    rng = np.random.default_rng(3)
    now = [0]
    runtime = Executor(lambda: now[0], simulated=True, charge=InferenceCharge.NONE)
    calls = []

    def infer(obs: dict) -> list[dict]:
        calls.append(dict(obs))
        return [{'value': 1}] * 8

    inputs = []
    stack = spec.from_spec(declared)
    assert isinstance(stack, Processor)
    run = start_policy(runtime, stack, infer)
    try:
        for step in range(steps):
            now[0] = step * 20_000_000
            frames = {camera: rng.integers(0, 256, (360, 640, 3), dtype=np.uint8) for camera in _CAMERAS}
            inputs.append({**frames, 'step': step})
            run.send(inputs[-1])
            runtime.wait(timeout_sec=2)
    finally:
        runtime.close()
        run.close()
    return inputs, calls


class TestTransformImages:
    def test_bounds_every_image(self):
        result = TransformImages(64, 48, mode=ResizeMode.BOUND).encode({
            'cam_a': _image(480, 640),
            'cam_b': _image(240, 320),
            'state': np.array([1.0]),
        })
        assert result['cam_a'].shape == (48, 64, 3)
        assert result['cam_b'].shape == (48, 64, 3)
        np.testing.assert_array_equal(result['state'], np.array([1.0]))

    def test_aspect_is_kept_and_images_only_shrink(self):
        result = TransformImages(160, 160, mode=ResizeMode.BOUND).encode({
            'wide': _image(480, 640),
            'small': _image(24, 32),
        })
        assert result['wide'].shape == (120, 160, 3)
        assert result['small'].shape == (24, 32, 3)

    def test_image_within_bound_is_the_same_object(self):
        img = _image(48, 64)
        assert TransformImages(64, 48, mode=ResizeMode.BOUND).encode({'cam': img})['cam'] is img

    def test_stacked_frames_are_bounded_per_frame(self):
        stack = np.zeros((3, 480, 640, 3), dtype=np.uint8)
        assert TransformImages(64, 48, mode=ResizeMode.BOUND).encode({'cam': stack})['cam'].shape == (3, 48, 64, 3)

    @pytest.mark.parametrize('resample', list(Resample))
    def test_a_history_matches_individually_resized_frames(self, resample):
        rng = np.random.default_rng(0)
        stack = rng.integers(0, 256, size=(8, 480, 640, 3), dtype=np.uint8)
        codec = TransformImages(64, 48, resample=resample, mode=ResizeMode.BOUND)
        one_at_a_time = np.stack([codec.encode({'cam': frame})['cam'] for frame in stack])
        np.testing.assert_array_equal(codec.encode({'cam': stack})['cam'], one_at_a_time)

    def test_nested_images_are_reached(self):
        result = TransformImages(64, 48, mode=ResizeMode.BOUND).encode({
            'video': {'cam': _image(480, 640)},
            'seq': [_image(480, 640)],
        })
        assert result['video']['cam'].shape == (48, 64, 3)
        assert result['seq'][0].shape == (48, 64, 3)

    @pytest.mark.parametrize('resample', list(Resample))
    @pytest.mark.parametrize(('mode', 'height', 'padding'), [(ResizeMode.BOUND, 90, 0), (ResizeMode.PAD, 160, 35)])
    def test_a_point_goes_to_the_scaled_pixel_centre(self, resample, mode, height, padding):
        u, v = 328.3, 179.6
        rows, columns = np.mgrid[0:360, 0:640]
        blob = 255 * np.exp(-((columns - u) ** 2 + (rows - v) ** 2) / (2 * 8.0**2))
        frame = np.repeat(np.rint(blob).astype(np.uint8)[..., None], 3, axis=2)

        shrunk = TransformImages(160, height, mode=mode, resample=resample).encode({'cam': frame})['cam']

        weight = shrunk[..., 0].astype(float)
        rows, columns = np.mgrid[0 : shrunk.shape[0], 0 : shrunk.shape[1]]
        centroid = ((weight * columns).sum() / weight.sum(), (weight * rows).sum() / weight.sum())
        np.testing.assert_allclose(centroid, (0.25 * (u + 0.5) - 0.5, 0.25 * (v + 0.5) - 0.5 + padding), atol=0.02)

    def test_non_image_values_pass_through(self):
        obs = {'state': np.array([1.0, 2.0]), 'task': 'pick cube', 'flag': True}
        result = TransformImages(64, 48, mode=ResizeMode.BOUND).encode(obs)
        np.testing.assert_array_equal(result['state'], obs['state'])
        assert result['task'] == 'pick cube'
        assert result['flag'] is True

    def test_actions_pass_through_untouched(self):
        actions = [{'target_grip': 0.5}, {'target_grip': 1.0}]
        assert TransformImages(64, 48, mode=ResizeMode.BOUND).decode(actions) == actions

    def test_an_rtc_prefix_passes_through_while_the_images_shrink(self):
        prefix = {
            RTC.PREFIX_ACTIONS: [{keys.TARGET_GRIP: 0.5}, {keys.TARGET_GRIP: 1.0}],
            RTC.CHUNK_OFFSET_SEC: 0.2,
            RTC.OBSERVATION_OFFSET_SEC: -0.01,
        }
        received = []

        def model(obs):
            received.append(obs)
            return []

        codec = TransformImages(64, 48, mode=ResizeMode.BOUND)
        codec.wrap(model)({'cam': _image(480, 640), RTC.ACTION_PREFIX: prefix})

        assert received[0][RTC.ACTION_PREFIX] == prefix
        assert received[0]['cam'].shape == (48, 64, 3)

    def test_training_encoder_refuses(self):
        with pytest.raises(NotImplementedError, match='full-resolution'):
            _ = TransformImages(64, 48, mode=ResizeMode.BOUND).training_encoder

    def test_survives_a_wire_round_trip(self):
        rebuilt = spec.from_spec(TransformImages(64, 48, mode=ResizeMode.BOUND).to_spec())
        assert isinstance(rebuilt, TransformImages)
        assert rebuilt.encode({'cam': _image(480, 640)})['cam'].shape == (48, 64, 3)

    def test_a_spec_without_a_filter_uses_bilinear(self):
        description = component(TransformImages.WIRE_NAME, version=1, width=64, height=48, mode='bound')
        restored = spec.from_spec(description)
        assert isinstance(restored, TransformImages)
        assert restored.to_spec() == TransformImages(64, 48, mode=ResizeMode.BOUND).to_spec()

    @pytest.mark.parametrize('bounds', [{}, {'width': 64}, {'height': 48}])
    def test_transform_specs_require_both_dimensions(self, bounds):
        with pytest.raises(TypeError, match='required positional argument'):
            spec.from_spec(component(TransformImages.WIRE_NAME, mode='bound', **bounds))

    def test_transform_specs_require_a_known_mode(self):
        with pytest.raises(TypeError, match='mode'):
            spec.from_spec(component(TransformImages.WIRE_NAME, width=64, height=48))
        with pytest.raises(ValueError, match='unknown'):
            spec.from_spec(component(TransformImages.WIRE_NAME, width=64, height=48, mode='unknown'))

    def test_a_legacy_spec_without_bounds_takes_the_standard_bound(self):
        restored = spec.from_spec({NAME: 'restrict_image_size'})
        assert isinstance(restored, TransformImages)
        assert restored.encode({'cam': _image(1080, 1920)})['cam'].shape == (360, 640, 3)

    def test_area_survives_a_wire_round_trip(self):
        description = TransformImages(64, 48, resample=Resample.AREA, mode=ResizeMode.BOUND).to_spec()
        assert description == component(
            TransformImages.WIRE_NAME,
            version=1,
            width=64,
            height=48,
            resample=Resample.AREA.value,
            mode=ResizeMode.BOUND.value,
            paths=None,
        )
        rebuilt = spec.from_spec(description)
        assert isinstance(rebuilt, TransformImages)
        assert rebuilt.to_spec() == description

    @staticmethod
    def _textured(h, w):
        y, x = np.mgrid[0:h, 0:w]
        image = np.stack([127 + 100 * np.sin(x / 7.0) * np.cos(y / 11.0), 255 * x / w, 255 * y / h], axis=-1)
        return np.clip(image, 0, 255).astype(np.uint8)

    @pytest.mark.parametrize('version', [LATEST, 1])
    @pytest.mark.parametrize('bounds', [{}, {'width': 64}, {'height': 48}, {'width': 64, 'height': 48}])
    @pytest.mark.parametrize('resample', [None, *Resample])
    def test_server_specs_preserve_defaults_and_explicit_filters(self, version, bounds, resample):
        args = bounds if resample is None else {**bounds, 'resample': resample.value}
        rebuilt = spec.from_spec(component('restrict_image_size', version=version, **args))
        assert isinstance(rebuilt, TransformImages)
        expected = TransformImages(
            width=bounds.get('width', 640),
            height=bounds.get('height', 640),
            resample=Resample.BILINEAR if resample is None else resample,
            mode=ResizeMode.BOUND,
        )
        assert rebuilt.to_spec() == expected.to_spec()

    @pytest.mark.parametrize('resample', [None, *Resample])
    def test_a_server_spec_encodes_as_its_filter(self, resample: Resample | None):
        args = {} if resample is None else {'resample': resample.value}
        rebuilt = spec.from_spec(component('restrict_image_size', version=LATEST, **args))
        assert isinstance(rebuilt, TransformImages)
        expected = TransformImages(
            640, 640, resample=Resample.BILINEAR if resample is None else resample, mode=ResizeMode.BOUND
        )
        frame = self._textured(720, 960)
        np.testing.assert_array_equal(rebuilt.encode({'cam': frame})['cam'], expected.encode({'cam': frame})['cam'])

    @pytest.mark.parametrize('version', [LATEST, 1])
    def test_an_unknown_resample_in_a_spec_is_refused(self, version):
        description = component('restrict_image_size', version=version, resample='bicubic')
        with pytest.raises(ValueError, match='bicubic'):
            spec.from_spec(description)

    @pytest.mark.parametrize('bound', [(320, 320), (160, 160), (64, 48)])
    def test_area_gives_the_bilinear_shape_and_near_pixels(self, bound):
        image = self._textured(480, 640)
        bilinear = TransformImages(*bound, mode=ResizeMode.BOUND).encode({'cam': image})['cam']
        area = TransformImages(*bound, resample=Resample.AREA, mode=ResizeMode.BOUND).encode({'cam': image})['cam']
        assert area.shape == bilinear.shape and area.dtype == bilinear.dtype
        assert np.abs(area.astype(int) - bilinear.astype(int)).mean() < 2

    def test_area_scales_a_frame_that_is_not_contiguous(self):
        image = self._textured(480, 640)[:, ::-1]
        codec = TransformImages(64, 48, resample=Resample.AREA, mode=ResizeMode.BOUND)
        expected = codec.encode({'cam': np.ascontiguousarray(image)})['cam']
        np.testing.assert_array_equal(codec.encode({'cam': image})['cam'], expected)

    @pytest.mark.parametrize('mode', list(ResizeMode))
    def test_a_crop_cuts_each_frame_and_each_frame_of_a_stack_to_its_box_before_the_resize(self, mode: ResizeMode):
        box = CropBox(0.25, 0.1, 0.9, 1.0)
        frames = np.stack([self._textured(480, 640), self._textured(480, 640)[::-1]])
        other = self._textured(480, 640)
        codec = TransformImages(64, 48, mode=mode, crop=box, paths=[['stack'], ['cam']])

        encoded = codec.encode({'cam': frames[0], 'stack': frames, 'other': other})

        expected = [transform_frame(box.crop(frame), 64, 48, mode=mode) for frame in frames]
        np.testing.assert_array_equal(encoded['cam'], expected[0], strict=True)
        np.testing.assert_array_equal(encoded['stack'], np.stack(expected), strict=True)
        assert encoded['other'] is other

    @pytest.mark.parametrize('resample', list(Resample))
    def test_a_crop_publishes_version_3_and_survives_a_wire_round_trip(self, resample: Resample):
        codec = TransformImages(64, 48, mode=ResizeMode.PAD, resample=resample, crop=CropBox(0.25, 0.0, 0.75, 1.0))
        description = json.loads(json.dumps(codec.to_spec()))
        assert description[VERSION] == 3
        assert description[ARGS]['crop'] == [0.25, 0.0, 0.75, 1.0]

        restored = spec.from_spec(description)

        assert isinstance(restored, TransformImages)
        assert restored.to_spec() == description
        frame = self._textured(480, 640)
        np.testing.assert_array_equal(restored.encode({'cam': frame})['cam'], codec.encode({'cam': frame})['cam'])

    @pytest.mark.parametrize('version', [1, 2])
    def test_a_crop_in_a_spec_of_version_1_or_2_is_refused(self, version: int):
        description = component(
            TransformImages.WIRE_NAME, version=version, width=64, height=48, mode='pad', crop=[0.0, 0.0, 0.5, 1.0]
        )
        with pytest.raises(TypeError, match='crop'):
            spec.from_spec(description)

    @pytest.mark.parametrize('declared', _STACKS.values(), ids=_STACKS.keys())
    def test_each_call_gets_the_frames_that_encode_gives_for_its_input(self, declared: dict):
        inputs, calls = _drive(declared, steps=30)
        codec = TransformImages(320, 180, mode=ResizeMode.BOUND)
        assert calls
        for call in calls:
            expected = codec.encode({camera: inputs[call['step']][camera] for camera in _CAMERAS})
            for camera in _CAMERAS:
                np.testing.assert_array_equal(call[camera], expected[camera], strict=True)

    @pytest.mark.parametrize('stack', ['shrink_above_a_sampler', 'shrink_above_a_schedule'])
    def test_a_shrink_above_the_schedule_transforms_the_frames_once_for_each_call(
        self, stack: str, monkeypatch: pytest.MonkeyPatch
    ):
        transformed = []
        transform_frames = TransformImages.transform_frames
        monkeypatch.setattr(
            TransformImages,
            'transform_frames',
            lambda self, frames: transformed.append(len(frames)) or transform_frames(self, frames),
        )
        inputs, calls = _drive(_STACKS[stack], steps=30)
        assert 0 < len(calls) < len(inputs)
        assert transformed == [len(_CAMERAS)] * len(calls)

    def test_around_a_run_frames_transform_at_the_first_read_and_fail_at_their_step(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        class ReadNamed(Policy):
            """Command the fields that each input holds, and the values of the fields that it names under ``read``."""

            def run(self, runtime: Runtime):
                obs = yield
                while True:
                    held = [name for name in ('left', 'right', 'state') if name in obs]
                    obs = yield Step({'held': held} | {name: obs[name] for name in obs['read']}, obs[OBS.TIME_NS] + 1)

        transformed = []
        transform_frames = TransformImages.transform_frames
        monkeypatch.setattr(
            TransformImages,
            'transform_frames',
            lambda self, frames: transformed.append(len(frames)) or transform_frames(self, frames),
        )
        codec = TransformImages(4, 4, mode=ResizeMode.BOUND)
        frames = {'left': self._textured(8, 8), 'right': self._textured(16, 8)}
        runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
        run = start_policy(runtime, Sequential(codec, ReadNamed()))
        try:
            held = Step({'held': ['left', 'right', 'state'], 'state': 1}, 1)
            assert run.send({**frames, 'state': 1, 'read': ['state']}) == held
            assert transformed == []
            step = run.send({**frames, 'read': ['left', 'right', 'left']})
            assert step is not None and transformed == [2]
            for name, frame in frames.items():
                np.testing.assert_array_equal(step.commands[name], codec.encode({name: frame})[name], strict=True)
            with pytest.raises(ValueError, match='Expected HWC'):
                run.send({'left': np.zeros((0, 8, 3), np.uint8), 'read': []})
        finally:
            runtime.close()
            run.close()


class TestEncodeImages:
    @pytest.mark.parametrize('shape', [(8, 12, 3), (2, 8, 12, 3), (2, 3, 8, 12, 3), (0, 8, 12, 3)])
    def test_automatic_encoding_reaches_nested_images_and_preserves_dimensions(self, shape):
        image = np.full(shape, 140, dtype=np.uint8)
        obs = {'video': {'cameras': [image]}, 'frames': (image,), 'task': 'pick cube'}
        encoded = EncodeImages().encode(obs)

        assert isinstance(encoded['video']['cameras'][0], dict)
        assert isinstance(encoded['frames'], tuple)
        assert isinstance(encoded['frames'][0], dict)
        restored = serialization.deserialise(serialization.serialise(encoded))
        for decoded in (restored['video']['cameras'][0], restored['frames'][0]):
            assert decoded.shape == image.shape
            np.testing.assert_allclose(decoded, image, atol=2)
        assert restored['task'] == obs['task']
        assert obs['video']['cameras'][0] is image
        assert obs['frames'][0] is image

    @pytest.mark.parametrize(
        'value',
        [
            np.ones((8, 12, 3), dtype=np.float32),
            np.ones((8, 12, 3), dtype=np.uint16),
            np.ones((3, 8, 12), dtype=np.uint8),
            np.ones((8, 12, 4), dtype=np.uint8),
            np.ones((8, 12), dtype=np.uint8),
            np.ones(3, dtype=np.uint8),
            np.ones((0, 12, 3), dtype=np.uint8),
            b'image bytes',
        ],
        ids=['float', 'uint16', 'channels-first', 'rgba', 'grayscale', 'vector', 'empty-height', 'bytes'],
    )
    def test_automatic_encoding_preserves_values_outside_the_image_rule(self, value):
        assert EncodeImages().encode({'state': value})['state'] is value

    @pytest.mark.parametrize('paths, compressed', [(None, {'camera'}), ([['selected', 0]], {'selected'}), ([], set())])
    def test_selection_and_quality_survive_the_component_spec(self, paths, compressed):
        codec = EncodeImages(paths, quality=73)
        rebuilt = spec.from_spec(codec.to_spec())
        assert isinstance(rebuilt, EncodeImages)
        assert rebuilt.to_spec() == codec.to_spec()
        image = np.full((8, 12, 3), 140, dtype=np.uint8)
        selected = image.astype(np.float32)
        obs = {'camera': image, 'selected': [selected]}
        encoded = rebuilt.encode(obs)
        assert isinstance(encoded['camera'], dict) == ('camera' in compressed)
        assert isinstance(encoded['selected'][0], dict) == ('selected' in compressed)
        restored = serialization.deserialise(serialization.serialise(encoded))
        np.testing.assert_allclose(restored['camera'], image, atol=2)
        np.testing.assert_allclose(restored['selected'][0], selected, atol=2)
        assert obs['selected'][0] is selected
        assert rebuilt.decode(obs) is obs

    # rules-allow: hardcoded-keys — the frames of the JPEG marker are the bytes that each encoder writes.
    @pytest.mark.parametrize('shape', [(48, 64, 3), (2, 48, 64, 3)])
    def test_the_default_encoder_writes_the_jpeg_bytes_of_pillow(self, shape):
        image = np.random.default_rng(4).integers(0, 256, shape, dtype=np.uint8)
        encoded = EncodeImages(quality=80).encode({'camera': image, 'state': np.zeros(3)})
        frames = msgpack.unpackb(serialization.serialise(encoded))['camera'][b'frames']
        expected = []
        for frame in image.reshape(-1, *shape[-3:]):
            buffer = io.BytesIO()
            PilImage.fromarray(frame).save(buffer, format='JPEG', quality=80)
            expected.append(buffer.getvalue())
        assert frames == expected

    @pytest.mark.parametrize('paths', [None, [['camera'], ['nested', 0]]])
    def test_an_opencv_encoder_writes_jpeg_that_decodes_to_the_images(self, paths):
        rows, columns = np.mgrid[0:48, 0:64]
        camera = np.stack([rows * 4, columns * 3, rows + columns], axis=-1).astype(np.uint8)
        stack = np.stack([camera, camera[::-1]])
        obs = {'camera': camera, 'nested': [stack], 'task': 'pick cube'}
        encoded = EncodeImages(paths, encoder=JpegEncoder.OPENCV).encode(obs)
        restored = serialization.deserialise(serialization.serialise(encoded))
        assert restored['camera'].shape == camera.shape
        assert restored['nested'][0].shape == stack.shape
        np.testing.assert_allclose(restored['camera'], camera, atol=8)
        np.testing.assert_allclose(restored['nested'][0], stack, atol=8)
        assert restored['task'] == 'pick cube'
        assert obs['camera'] is camera and obs['nested'][0] is stack

    @pytest.mark.parametrize('encoder, version', [(JpegEncoder.PILLOW, 1), (JpegEncoder.OPENCV, 2)])
    def test_only_an_opencv_encoder_publishes_version_2(self, encoder, version):
        description = EncodeImages(quality=70, encoder=encoder).to_spec()
        assert description[VERSION] == version
        expected_args = {'quality': 70} if encoder is JpegEncoder.PILLOW else {'quality': 70, 'encoder': 'opencv'}
        assert description[ARGS] == expected_args
        restored = spec.from_spec(json.loads(json.dumps(description)))
        assert isinstance(restored, EncodeImages)
        assert restored.to_spec() == description

    @pytest.mark.parametrize('cpus', [1, 3])
    def test_an_opencv_encoder_encodes_the_images_on_a_thread_for_each_cpu(self, cpus, image_cpus, monkeypatch):
        image_cpus(cpus)
        cameras = ('a', 'b', 'c')
        check = _concurrency_check(cpus, len(cameras))
        opencv_jpeg = image_codecs.opencv_jpeg

        def checked_encode(frame, quality):
            check()
            return opencv_jpeg(frame, quality)

        monkeypatch.setattr(image_codecs, 'opencv_jpeg', checked_encode)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        encoded = EncodeImages(encoder=JpegEncoder.OPENCV).encode(dict.fromkeys(cameras, frame))
        restored = serialization.deserialise(serialization.serialise(encoded))
        assert {name: image.shape for name, image in restored.items()} == dict.fromkeys(cameras, frame.shape)

    @pytest.mark.parametrize('quality', [-1, 101, True, 1.5])
    def test_invalid_quality_is_rejected_before_encoding(self, quality):
        with pytest.raises(ValueError, match='JPEG quality'):
            EncodeImages(quality=quality)


class TestEncodeVideo:
    def test_each_path_is_one_stream_that_decodes_in_order_through_the_wire(self):
        codec = spec.from_spec(EncodeVideo([['cam'], ['nested', 0]], bitrate=2_000_000, fps=30).to_spec())
        assert isinstance(codec, EncodeVideo)
        decoders = {'cam': AnnexBDecoder(), 'nested': AnnexBDecoder()}
        for level in (40, 120, 200):
            image = np.full((48, 64, 3), level, dtype=np.uint8)
            obs = {'cam': image, 'nested': [255 - image], 'task': 'pick cube'}
            restored = serialization.deserialise(serialization.serialise(codec.encode(obs)))
            assert restored['task'] == 'pick cube'
            assert abs(decoders['cam'].decode(restored['cam']).mean() - level) < 4
            assert abs(decoders['nested'].decode(restored['nested'][0]).mean() - (255 - level)) < 4
            assert obs['cam'] is image
        assert codec.decode(obs) is obs

    def test_the_spec_keeps_the_paths_the_bit_rate_and_the_frame_rate(self):
        codec = EncodeVideo([['cam']], bitrate=500_000, fps=15)
        assert codec.to_spec()['args'] == {'paths': [['cam']], 'bitrate': 500_000, 'fps': 15}
        assert spec.from_spec(codec.to_spec()).to_spec() == codec.to_spec()

    @pytest.mark.parametrize(
        'value',
        [np.ones((2, 8, 12, 3), dtype=np.uint8), np.ones((8, 12, 4), dtype=np.uint8), b'image bytes'],
        ids=['stack', 'rgba', 'bytes'],
    )
    def test_a_path_that_selects_no_rgb_image_is_refused(self, value):
        with pytest.raises(ValueError, match='RGB image'):
            EncodeVideo([['cam']], bitrate=500_000, fps=15).encode({'cam': value})

    @pytest.mark.parametrize('name', ['bitrate', 'fps'])
    @pytest.mark.parametrize('value', [0, -1, 1.5, True])
    def test_a_bit_rate_or_frame_rate_that_is_not_a_positive_integer_is_refused(self, name, value):
        with pytest.raises(ValueError, match=f'{name} must be a positive integer'):
            EncodeVideo([['cam']], **{'bitrate': 500_000, 'fps': 15, name: value})


class _GatedEncode(Codec):
    """Encode the field ``n`` as ``seen`` when ``gate`` opens. ``started`` keeps each ``n`` whose encode started."""

    def __init__(self, gate: threading.Event):
        self._gate = gate
        self.started: list[int] = []

    def encode(self, data: Obs) -> Obs:
        self.started.append(data['n'])
        if not self._gate.wait(5):
            raise TimeoutError('the test did not open the gate')
        return {'seen': data['n']}


def _first_result(codec: Codec, data: Obs) -> Obs:
    """Encode ``data`` with ``codec`` until an encode returns a result, for about 5 s, and return that result."""
    for _ in range(5000):
        if encoded := codec.encode(data):
            return encoded
        time.sleep(0.001)
    raise AssertionError('no encode returned a result')


class _Clock:
    """A monotonic clock that stands at ``now`` until the test moves it."""

    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(time, 'monotonic', clock)
    return clock


class TestEncodeInBackground:
    def test_an_encode_does_not_wait_and_a_later_encode_returns_the_result_once(self, clock: _Clock):
        gate = threading.Event()
        inner = _GatedEncode(gate)
        codec = EncodeInBackground(inner, fps=1000)
        assert codec.encode({'n': 1}) == {}
        clock.now = 1.0
        assert codec.encode({'n': 2}) == {}, 'the encode of 1 runs'
        gate.set()
        assert _first_result(codec, {'n': 3}) == {'seen': 1}
        clock.now = 2.0
        assert _first_result(codec, {'n': 4}) == {'seen': 3}
        assert inner.started[:2] == [1, 3], 'an inner encode starts only when no other one runs'

    def test_the_inner_encode_starts_at_most_fps_times_a_second(self, clock: _Clock):
        gate = threading.Event()
        gate.set()
        inner = _GatedEncode(gate)
        codec = EncodeInBackground(inner, fps=2)
        assert _first_result(codec, {'n': 0}) == {'seen': 0}
        clock.now = 0.49
        assert codec.encode({'n': 1}) == {}
        clock.now = 0.5
        assert _first_result(codec, {'n': 2}) == {'seen': 2}
        assert inner.started == [0, 2]

    def test_a_late_start_keeps_the_start_times_on_their_grid_and_a_long_pause_gives_no_burst(self, clock: _Clock):
        gate = threading.Event()
        gate.set()
        inner = _GatedEncode(gate)
        codec = EncodeInBackground(inner, fps=4)
        assert _first_result(codec, {'n': 0}) == {'seen': 0}
        clock.now = 0.375
        assert _first_result(codec, {'n': 1}) == {'seen': 1}
        clock.now = 0.5
        assert _first_result(codec, {'n': 2}) == {'seen': 2}, 'the late start at 0.375 keeps the start at 0.5'
        clock.now = 2.0
        assert _first_result(codec, {'n': 3}) == {'seen': 3}
        clock.now = 2.125
        assert codec.encode({'n': 4}) == {}
        clock.now = 2.25
        assert _first_result(codec, {'n': 5}) == {'seen': 5}
        assert inner.started == [0, 1, 2, 3, 5]

    def test_the_thread_reads_only_the_fields_that_the_inner_codec_needs_and_computes_them(self):
        readers: list[threading.Thread] = []

        class _Unread(dict):
            def __getitem__(self, name: str) -> Any:
                assert name == 'cam', f'nothing reads {name}'
                readers.append(threading.current_thread())
                return super().__getitem__(name)

        class _OnAccess(Codec):
            def encode(self, data: Obs) -> Obs:
                return LazyDict({}, {'image': lambda: data['cam']})

        codec = EncodeInBackground(_OnAccess(), fps=1000)
        assert _first_result(codec, _Unread(cam=1, depth=2)) == {'image': 1}
        assert readers and threading.current_thread() not in readers

    def test_an_inner_encode_that_fails_raises_in_the_encode_that_takes_its_result(self):
        class _Fails(Codec):
            def encode(self, data: Obs) -> Obs:
                raise ValueError('no camera image')

        codec = EncodeInBackground(_Fails(), fps=1000)
        assert codec.encode({}) == {}
        with pytest.raises(ValueError, match='no camera image'):
            _first_result(codec, {})

    def test_the_images_survive_the_component_spec_and_decode_and_meta_are_those_of_the_inner_codec(self):
        inner = image_inference({'image': ('cam', (32, 24))}) | EncodeImages(quality=70)
        codec = EncodeInBackground(inner, fps=15)
        assert codec.to_spec()['args'] == {'codec': inner.to_spec(), 'fps': 15}
        rebuilt = spec.from_spec(codec.to_spec())
        assert isinstance(rebuilt, EncodeInBackground)
        assert rebuilt.to_spec() == codec.to_spec()
        image = np.full((48, 64, 3), 90, dtype=np.uint8)
        restored = serialization.deserialise(serialization.serialise(_first_result(rebuilt, {'cam': image})))
        assert restored.keys() == {'image'} and restored['image'].shape == (24, 32, 3)
        np.testing.assert_allclose(restored['image'], 90, atol=2)
        commands = [{'action': [1.0]}]
        assert rebuilt.decode(commands) == inner.decode(commands)
        assert rebuilt.meta == inner.meta

    def test_a_spec_that_wraps_a_processor_is_refused(self):
        with pytest.raises(ValueError, match='runs the encode of a codec'):
            EncodeInBackground.from_spec_args(codec=HoldLatestCommands(10.0).to_spec(), fps=10)

    @pytest.mark.parametrize('fps', [0, -1.0, math.inf, math.nan])
    def test_a_rate_that_is_not_finite_and_positive_is_refused(self, fps: float):
        with pytest.raises(ValueError, match='fps must be finite and positive'):
            EncodeInBackground(EncodeImages(), fps=fps)


_DEPTH_SIZE = (416, 234)
_EXTERIOR_DEPTH = keys.camera_output(keys.EXTERIOR_IMAGE, keys.DEPTH)
_EXTERIOR_DEPTH_2 = keys.camera_output(keys.EXTERIOR_IMAGE_2, keys.DEPTH)


def _sent_depths(encoded: dict) -> dict:
    """``encoded`` as the server reads it off the wire."""
    return serialization.deserialise(serialization.serialise(encoded))


def test_a_depth_image_at_its_size_reaches_the_server_with_each_value():
    rng = np.random.default_rng(0)
    depth = rng.integers(0, 65536, (_DEPTH_SIZE[1], _DEPTH_SIZE[0]), dtype=np.uint16)
    codec = EncodeDepth({'exterior_depth': (_EXTERIOR_DEPTH, _DEPTH_SIZE)})

    sent = _sent_depths(codec.encode({_EXTERIOR_DEPTH: depth, keys.EXTERIOR_IMAGE: np.zeros((2, 2, 3), np.uint8)}))

    assert list(sent) == ['exterior_depth']
    assert sent['exterior_depth'].dtype == np.uint16
    np.testing.assert_array_equal(sent['exterior_depth'], depth)


def test_a_fitted_depth_image_holds_only_measured_depths_and_zero():
    depth = np.arange(1, 8 * 16 + 1, dtype=np.uint16).reshape(8, 16) * 7

    fitted = image_codecs.fitted_depth(depth, 12, 12)

    assert fitted.shape == (12, 12) and fitted.dtype == np.uint16
    assert set(np.unique(fitted)) <= set(np.unique(depth)) | {0}


def test_a_fitted_depth_image_covers_the_pixels_of_the_fitted_image_of_its_camera():
    """A server that takes an image and a depth of one camera gets each depth on the pixel of its colour."""
    width, height = 224, 224
    image = np.full((_DEPTH_SIZE[1], _DEPTH_SIZE[0], 3), 255, dtype=np.uint8)
    depth = np.full((_DEPTH_SIZE[1], _DEPTH_SIZE[0]), 1000, dtype=np.uint16)

    image_pixels = transform_frame(image, width, height, mode=ResizeMode.PAD).any(axis=2)

    np.testing.assert_array_equal(image_codecs.fitted_depth(depth, width, height) > 0, image_pixels)


def test_a_depth_codec_states_its_depth_keys_as_needs():
    codec = EncodeDepth({
        'left': (_EXTERIOR_DEPTH, _DEPTH_SIZE),
        'right': (_EXTERIOR_DEPTH_2, _DEPTH_SIZE),
        'left_small': (_EXTERIOR_DEPTH, (64, 36)),
    })

    assert stated_needs(codec.meta) == Needs(observations=(_EXTERIOR_DEPTH, _EXTERIOR_DEPTH_2))
    assert list(codec.meta) == [policy_keys.NEEDS]


def test_a_depth_codec_from_its_wire_spec_encodes_as_the_codec():
    codec = EncodeDepth({'exterior_depth': (_EXTERIOR_DEPTH, (8, 6))})
    depth = np.arange(6 * 8, dtype=np.uint16).reshape(6, 8)

    built = spec.from_spec(json.loads(json.dumps(codec.to_spec())))

    assert isinstance(built, EncodeDepth)
    assert built.meta == codec.meta
    np.testing.assert_array_equal(
        _sent_depths(built.encode({_EXTERIOR_DEPTH: depth}))['exterior_depth'],
        _sent_depths(codec.encode({_EXTERIOR_DEPTH: depth}))['exterior_depth'],
    )


@pytest.mark.parametrize('depths', [{}, {'exterior_depth': (_EXTERIOR_DEPTH, (0, 6))}])
def test_a_depth_codec_needs_a_field_of_a_positive_size(depths: dict[str, tuple[str, tuple[int, int]]]):
    with pytest.raises(ValueError):
        EncodeDepth(depths)


def test_a_fitted_depth_image_takes_the_depth_nearest_to_the_centre_of_each_pixel():
    """An 8 by 8 depth fitted to 3 by 3 takes rows and columns 1, 4 and 6, as a colour image fits."""
    depth = (np.arange(8, dtype=np.uint16)[:, None] * 10 + np.arange(8, dtype=np.uint16) + 1).astype(np.uint16)

    fitted = image_codecs.fitted_depth(depth, 3, 3)

    np.testing.assert_array_equal(fitted, depth[np.ix_([1, 4, 6], [1, 4, 6])])
