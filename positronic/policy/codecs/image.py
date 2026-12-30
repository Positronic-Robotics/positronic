import math
import os
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import astuple
from enum import Enum
from functools import partial
from typing import Any, Self, TypeVar

import cv2
import numpy as np
from positronic_model_server.serialization import DEFAULT_JPEG_QUALITY, check_int_range, encode_jpeg, encode_png16
from positronic_model_server.spec import ARGS, NAME, VERSION
from positronic_model_server.tree import map_leaves, update_at

from positronic import telemetry, telemetry_keys
from positronic.dataset.transforms import image
from positronic.dataset.transforms.episode import EpisodeTransform
from positronic.dataset.transforms.image import CropBox, Resample, ResizeMode, fitted_size, zero_padded
from positronic.gui.video_stream import AnnexBEncoder
from positronic.policy.base import Obs, ProcessorGenerator
from positronic.policy.needs import observations_entry
from positronic.utils import check_finite_positive, check_positive_int

from .base import Codec, LiveRun
from .metadata import Metadata
from .observation import SelectObservationFields

# One pool for all image codecs: a new pool for each call costs about 2 ms of thread starts on a loaded Jetson.
_pool: ThreadPoolExecutor | None = None
_pool_lock = threading.Lock()


def _forget_pool() -> None:
    global _pool, _pool_lock
    _pool, _pool_lock = None, threading.Lock()


# A forked child has no threads of the pool, and a lock that another thread held at the fork stays held.
os.register_at_fork(after_in_child=_forget_pool)


_MIN_PARALLEL_PIXELS = 256 * 256
_MAX_WORKERS = 8

T = TypeVar('T')
R = TypeVar('R')


def _available_cpus() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1


def _map_on_threads(fn: Callable[[T], R], items: Sequence[T], pixels: int) -> list[R]:
    """``fn`` of each item, in order: on parallel threads when the items hold ``_MIN_PARALLEL_PIXELS`` or more."""
    global _pool
    workers = min(_MAX_WORKERS, _available_cpus())
    if min(len(items), workers) <= 1 or pixels < _MIN_PARALLEL_PIXELS:
        return [fn(item) for item in items]
    with _pool_lock:  # One check and one assignment; the executor starts its threads in `map`, not here.
        if _pool is None:
            _pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='image-codec')
        pool = _pool
    return list(pool.map(fn, items))


def opencv_jpeg(frame: np.ndarray, quality: int) -> bytes:
    """One contiguous uint8 RGB frame shaped ``(H, W, 3)`` as JPEG bytes, written by OpenCV."""
    ok, buffer = cv2.imencode('.jpg', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError(f'OpenCV cannot write a JPEG of a frame of shape {frame.shape}')
    return buffer.tobytes()


class JpegEncoder(Enum):
    """The library that writes the JPEG bytes."""

    PILLOW = 'pillow'
    OPENCV = 'opencv'


def _image_paths(paths: list[list[str | int]]) -> tuple[tuple[str | int, ...], ...]:
    if any(type(part) not in (str, int) for path in paths for part in path):
        raise ValueError('Image paths contain only mapping keys and list indices')
    return tuple(tuple(path) for path in paths)


class EncodeImages(Codec):
    """JPEG-encode uint8 RGB observations recursively, or restrict encoding to explicit paths.

    Automatic selection matches ``(..., H, W, 3)`` arrays with positive height and width. ``paths=[]``
    selects nothing. Decoded native results pass through unchanged. ``JpegEncoder.OPENCV`` encodes the
    images on parallel threads and publishes version 2.
    """

    WIRE_NAME = 'encode_images'
    WIRE_VERSION = 2
    PILLOW_VERSION = 1

    def __init__(
        self,
        paths: list[list[str | int]] | None = None,
        quality: int = DEFAULT_JPEG_QUALITY,
        encoder: JpegEncoder = JpegEncoder.PILLOW,
    ):
        check_int_range(quality, 0, 100, 'JPEG quality')
        self._paths = None if paths is None else _image_paths(paths)
        self._quality = quality
        self._encoder = encoder

    @classmethod
    def from_spec_args(cls, **args: Any) -> Self:
        if 'encoder' in args:
            args['encoder'] = JpegEncoder(args['encoder'])
        return cls(**args)

    @staticmethod
    def _is_image(value: Any) -> bool:
        return (
            isinstance(value, np.ndarray)
            and value.dtype == np.uint8
            and value.ndim >= 3
            and value.shape[-1] == 3
            and min(value.shape[-3:-1]) > 0
        )

    def _map_images(self, data: Any, transform: Callable[[np.ndarray], Any]) -> Any:
        if self._paths is None:
            return map_leaves(data, lambda value: transform(value) if self._is_image(value) else value)

        def transform_array(path: tuple[str | int, ...], value: Any) -> Any:
            if not isinstance(value, np.ndarray):
                raise ValueError(f'JPEG path {path!r} does not select an array')
            return transform(value)

        for path in self._paths:
            data = update_at(data, path, partial(transform_array, path))
        return data

    def _encode_image(self, image: np.ndarray) -> dict[bytes, Any]:
        if self._encoder is JpegEncoder.PILLOW:
            return encode_jpeg(image, self._quality)
        return encode_jpeg(image, self._quality, opencv_jpeg)

    def encode(self, data: Obs) -> Obs:
        images: list[np.ndarray] = []

        def collect(value: np.ndarray) -> np.ndarray:
            images.append(value)
            return value

        self._map_images(data, collect)
        # Pillow keeps the GIL for part of each encode, so its encodes on threads take longer than in turn.
        pixels = 0 if self._encoder is JpegEncoder.PILLOW else sum(image.size // 3 for image in images)
        encoded = iter(_map_on_threads(self._encode_image, images, pixels))
        return self._map_images(data, lambda _: next(encoded))

    def decode(self, data: Any) -> Any:
        return data

    def to_spec(self) -> dict[str, Any]:
        args: dict[str, Any] = {'quality': self._quality}
        if self._paths is not None:
            args['paths'] = [list(path) for path in self._paths]
        if self._encoder is JpegEncoder.PILLOW:
            return {NAME: self.WIRE_NAME, VERSION: self.PILLOW_VERSION, ARGS: args}
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: args | {'encoder': self._encoder.value}}


class EncodeVideo(Codec):
    """Inference: encode the RGB image at each path as H.264, one Annex B access unit for each image.

    Each path is one video stream. It starts with a key frame and sends a key frame once each second at ``fps``.
    Decoded results pass through unchanged.
    """

    WIRE_NAME = 'encode_video'

    def __init__(self, paths: list[list[str | int]], bitrate: int, fps: int):
        check_positive_int(bitrate, 'bitrate')
        check_positive_int(fps, 'fps')
        self._bitrate = bitrate
        self._fps = fps
        self._encoders = {path: AnnexBEncoder(fps, fps, bitrate) for path in _image_paths(paths)}

    def _encode_image(self, path: tuple[str | int, ...], value: Any) -> bytes:
        if not isinstance(value, np.ndarray) or value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] != 3:
            raise ValueError(f'Video path {list(path)!r} selects no uint8 RGB image of shape (H, W, 3)')
        return b''.join(unit.data for unit in self._encoders[path].encode(value))

    def encode(self, data: Obs) -> Obs:
        for path in self._encoders:
            data = update_at(data, path, partial(self._encode_image, path))
        return data

    def decode(self, data: Any) -> Any:
        return data

    @property
    def _encode_depends_on_previous(self) -> bool:
        return True

    def to_spec(self) -> dict[str, Any]:
        args = {'paths': [list(path) for path in self._encoders], 'bitrate': self._bitrate, 'fps': self._fps}
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: args}


class EncodeInBackground(Codec):
    """Inference: run the encode of ``codec`` on a thread of its own, at most ``fps`` times a second.

    An encode does not wait for the encode of ``codec``. When the thread is free and the rate lets it, the encode starts
    the encode of its input on the thread. It returns the newest result of the thread that no other encode returned,
    or nothing. Decode, the metadata and the training transform are those of ``codec``.
    """

    WIRE_NAME = 'encode_in_background'

    def __init__(self, codec: Codec, fps: float):
        check_finite_positive(fps, 'fps')
        self._codec = codec
        self._fps = fps
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix='encode-in-background')
        self._lock = threading.Lock()
        self._running: Future[Obs] | None = None
        self._next_start = -math.inf

    def _encode_in_full(self, data: Obs) -> Obs:
        """The encode of the codec, with every field that it computes on access already computed."""
        return dict(self._codec.encode(data))

    def encode(self, data: Obs) -> Obs:
        now = time.monotonic()
        # Two field reads and writes, and one submit to a free thread.
        with self._lock:
            finished = self._running if self._running is not None and self._running.done() else None
            if finished is not None:
                self._running = None
            if self._running is None and now >= self._next_start:
                self._running = self._thread.submit(self._encode_in_full, data)
                # A late start keeps the grid of start times, so it does not lower the rate
                on_grid = self._next_start + 1 / self._fps
                self._next_start = on_grid if on_grid > now else now + 1 / self._fps
        return {} if finished is None else finished.result()

    def decode(self, data: Any) -> Any:
        return self._codec.decode(data)

    @property
    def meta(self) -> dict:
        return self._codec.meta

    @property
    def training_encoder(self) -> EpisodeTransform:
        return self._codec.training_encoder

    @property
    def _encode_depends_on_previous(self) -> bool:
        return self._codec._encode_depends_on_previous

    def to_spec(self) -> dict[str, Any]:
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {'codec': self._codec.to_spec(), 'fps': self._fps},
        }

    @classmethod
    def from_spec_args(cls, **args: Any) -> Self:
        from positronic.policy.spec import from_spec  # noqa: PLC0415 - the spec module imports the codecs

        codec = from_spec(args.pop('codec'))
        if not isinstance(codec, Codec):
            raise ValueError(f'{cls.WIRE_NAME} runs the encode of a codec, not of {type(codec).__name__}')
        return cls(codec, **args)


class _TransformedOnRead(Mapping[str, Any]):
    """An input whose ``fields`` come from ``transform``, which runs at the first read of one of them."""

    def __init__(
        self, unchanged: Mapping[str, Any], fields: frozenset[str | int], transform: Callable[[], Mapping[str, Any]]
    ):
        self._unchanged = unchanged
        self._fields = fields
        self._transform = transform
        self._transformed: Mapping[str, Any] | None = None

    def __getitem__(self, name: str) -> Any:
        if name not in self._fields:
            return self._unchanged[name]
        # Two first reads at the same time both transform, and each gets the same values.
        if self._transformed is None:
            self._transformed = self._transform()
        return self._transformed[name]

    def __contains__(self, name: object) -> bool:
        return name in self._unchanged

    def __iter__(self) -> Iterator[str]:
        return iter(self._unchanged)

    def __len__(self) -> int:
        return len(self._unchanged)


class TransformImages(Codec):
    """Transform RGB images in nested observations, including temporal frame stacks.

    ``BOUND`` only shrinks to fit. ``PAD`` fits and pads to the exact size, preserving aspect ratio.
    ``STRETCH`` resizes to the exact size, allowing distortion. Width, height and mode are required.
    ``crop`` cuts each frame to its box before the resize.
    ``paths=None`` finds arrays automatically. Each explicit path must select an RGB image or a stack
    of equally sized frames in the input. All selections must be valid before resizing; use separate
    codecs when one transformation depends on another.
    Other values, field names and decoded results pass through unchanged. ``Resample.LINEAR`` publishes
    version 2, and ``crop`` publishes version 3. Around a run, the codec checks the selections of each input, and
    transforms the images at the first read of a field that holds one.
    """

    WIRE_NAME = 'transform_images'
    WIRE_VERSION = 3
    LINEAR_VERSION = 2
    BILINEAR_OR_AREA_VERSION = 1

    def __init__(
        self,
        width: int,
        height: int,
        *,
        mode: ResizeMode,
        resample: Resample = Resample.BILINEAR,
        paths: list[list[str | int]] | None = None,
        crop: CropBox | None = None,
    ):
        check_positive_int(width, 'width')
        check_positive_int(height, 'height')
        self._width = width
        self._height = height
        self._mode = mode
        self._resample = resample
        self._paths = None if paths is None else _image_paths(paths)
        self._crop = crop

    @classmethod
    def from_spec_args(cls, **args: Any) -> Self:
        args['resample'] = Resample(args.get('resample', Resample.BILINEAR.value))
        if 'mode' in args:
            args['mode'] = ResizeMode(args['mode'])
        if 'crop' in args:
            args['crop'] = CropBox(*args['crop'])
        return cls(**args)

    def transform_frame(self, frame: np.ndarray) -> np.ndarray:
        """``frame`` as ``encode`` transforms it. With no crop, a frame that the transform already made comes back as
        it is."""
        if self._crop is not None:
            frame = self._crop.crop(frame)
        return image.transform_frame(
            frame, width=self._width, height=self._height, mode=self._mode, resample=self._resample
        )

    def transform_frames(self, frames: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Each frame as ``encode`` transforms it, in order. Large frames are transformed on parallel threads."""
        pixels = sum(frame.shape[0] * frame.shape[1] for frame in frames if self._changes_frame(frame))
        return _map_on_threads(self.transform_frame, frames, pixels)

    def _changes_frame(self, frame: np.ndarray) -> bool:
        if self._crop is not None:
            return True
        height, width = frame.shape[:2]
        if self._mode is ResizeMode.BOUND:
            return height > self._height or width > self._width
        return (height, width) != (self._height, self._width)

    @staticmethod
    def _is_image(value: Any) -> bool:
        return isinstance(value, np.ndarray) and value.ndim in (3, 4) and value.shape[-1] == 3

    @classmethod
    def _holds_image(cls, value: Any) -> bool:
        if isinstance(value, Mapping):
            return any(cls._holds_image(item) for item in value.values())
        if isinstance(value, list | tuple):
            return any(cls._holds_image(item) for item in value)
        return cls._is_image(value)

    def _map_images(self, data: Any, transform: Callable[[np.ndarray], np.ndarray]) -> Any:
        def transform_value(value: Any) -> Any:
            value = np.asarray(value)
            if value.ndim not in (3, 4) or value.shape[-1] != 3 or min(value.shape[-3:-1]) < 1:
                raise ValueError(f'Expected HWC with 3 channels or a THWC frame stack, got {value.shape}')
            return transform(value)

        if self._paths is None:
            return map_leaves(data, lambda value: transform_value(value) if self._is_image(value) else value)
        for path in self._paths:
            data = update_at(data, path, transform_value)
        return data

    def _collect_frames(self, data: Any) -> tuple[Any, list[np.ndarray]]:
        """``data`` with its containers rebuilt as ``encode`` rebuilds them, and the frames that ``encode`` transforms.

        It raises the error of ``encode`` for a selection that is not an RGB image or a frame stack.
        """
        frames: list[np.ndarray] = []

        def collect(value: np.ndarray) -> np.ndarray:
            frames.extend([value] if value.ndim == 3 else value)
            return value

        return self._map_images(data, collect), frames

    def _replace_frames(self, data: Any, frames: Sequence[np.ndarray]) -> Any:
        scaled = iter(self.transform_frames(frames))

        def replace(value: np.ndarray) -> np.ndarray:
            return next(scaled) if value.ndim == 3 else np.stack([next(scaled) for _ in value])

        return self._map_images(data, replace)

    def encode(self, data):
        _, frames = self._collect_frames(data)
        return self._replace_frames(data, frames)

    def _encode_on_read(self, data: dict[str, Any]) -> Mapping[str, Any]:
        """``encode(data)``, with the frames transformed at the first read of a field that holds one."""
        unchanged, frames = self._collect_frames(data)
        if self._paths is None:
            fields = frozenset(name for name, value in data.items() if self._holds_image(value))
        else:
            fields = frozenset(path[0] for path in self._paths)
        return _TransformedOnRead(unchanged, fields, partial(self._replace_frames, data, frames))

    def _wrap_run(self, inner: LiveRun) -> ProcessorGenerator[Obs, Any]:
        """Send each input to ``inner`` as ``_encode_on_read`` gives it, and each step back as ``inner`` yields it."""
        encode = telemetry.traced(
            telemetry_keys.SPAN_POLICY_ENCODE, telemetry.Level.STEP, **{telemetry_keys.ATTR_CODEC: type(self).__name__}
        )(self._encode_on_read)

        @telemetry.traced(telemetry.component_name(self), telemetry.Level.STEP)
        def send(obs: Obs) -> Any:
            return inner.send(encode(dict(obs)))

        obs = yield
        while True:
            try:
                step = send(obs)
            except StopIteration as end:
                return end.value
            obs = yield step

    def decode(self, data):
        return data

    @property
    def training_encoder(self):
        raise NotImplementedError('Training recipes transform full-resolution signals with image.transform_frame')

    def to_spec(self):
        if self._crop is not None:
            version = self.WIRE_VERSION
        elif self._resample is Resample.LINEAR:
            version = self.LINEAR_VERSION
        else:
            version = self.BILINEAR_OR_AREA_VERSION
        return {
            NAME: self.WIRE_NAME,
            VERSION: version,
            ARGS: {
                'width': self._width,
                'height': self._height,
                'mode': self._mode.value,
                'resample': self._resample.value,
                'paths': None if self._paths is None else [list(path) for path in self._paths],
                **({} if self._crop is None else {'crop': list(astuple(self._crop))}),
            },
        }


def image_observation(images: dict[str, tuple[str, tuple[int, int]]], resample: Resample = Resample.BILINEAR) -> Codec:
    """Select camera fields and resize each image with padding. One transform resizes the cameras of one size.
    ``meta`` states the cameras as needs."""
    result: Codec = SelectObservationFields({name: source for name, (source, _) in images.items()})
    if images:
        result = Metadata(observations_entry(source for source, _ in images.values())) | result
    paths_by_size: dict[tuple[int, int], list[list[str | int]]] = defaultdict(list)
    for name, (_, (width, height)) in images.items():
        paths_by_size[width, height].append([name])
    for (width, height), paths in paths_by_size.items():
        result = result | TransformImages(width, height, mode=ResizeMode.PAD, resample=resample, paths=paths)
    return result


def opencv_png16(depth: np.ndarray) -> bytes:
    """One contiguous uint16 depth image shaped ``(H, W)`` as 16-bit PNG bytes, written by OpenCV."""
    ok, buffer = cv2.imencode('.png', depth)
    if not ok:
        raise ValueError(f'OpenCV cannot write a PNG of a depth image of shape {depth.shape}')
    return buffer.tobytes()


def fitted_depth(depth: np.ndarray, width: int, height: int) -> np.ndarray:
    """``depth`` scaled to fit ``width`` by ``height``, and padded with 0 (no depth).

    It fits as ``image_observation`` fits an image of the same camera, so each depth stays on its pixel. Each pixel
    takes the depth nearest to its centre, which keeps each value a depth that the camera measured: an average across
    an edge is a depth of no surface.
    """
    h, w = depth.shape
    tw, th = fitted_size(w, h, width, height)
    if (tw, th) != (w, h):
        depth = cv2.resize(np.ascontiguousarray(depth), (tw, th), interpolation=cv2.INTER_NEAREST_EXACT)
    return depth if (tw, th) == (width, height) else zero_padded(depth, width, height)


class EncodeDepth(Codec):
    """Select uint16 depth images, fit each to its size, and send each as a 16-bit PNG, which keeps each value.

    ``depths`` maps each output field to a depth key of the observation and a ``(width, height)``. The output holds
    only these fields. ``meta`` states the depth keys as needs.
    """

    WIRE_NAME = 'encode_depth'

    def __init__(self, depths: dict[str, tuple[str, tuple[int, int]]]):
        if not depths:
            raise ValueError('EncodeDepth needs at least one depth field')
        for field, (_, (width, height)) in depths.items():
            check_positive_int(width, f'{field} width')
            check_positive_int(height, f'{field} height')
        self._depths = dict(depths)

    @classmethod
    def from_spec_args(cls, **args: Any) -> Self:
        depths = args.pop('depths')
        return cls({field: (key, (width, height)) for field, (key, (width, height)) in depths.items()}, **args)

    def encode(self, data: Obs) -> dict:
        return {
            field: encode_png16(fitted_depth(np.asarray(data[key]), width, height), opencv_png16)
            for field, (key, (width, height)) in self._depths.items()
        }

    @property
    def meta(self) -> dict:
        return observations_entry(key for key, _ in self._depths.values())

    def to_spec(self) -> dict[str, Any]:
        depths = {field: [key, [width, height]] for field, (key, (width, height)) in self._depths.items()}
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: {'depths': depths}}
