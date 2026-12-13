import math
import os
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from typing import Any, Self

import numpy as np
from positronic_model_server.serialization import (
    DEFAULT_JPEG_QUALITY,
    JpegEncoding,
    check_int_range,
    encode_images,
    encode_jpeg,
)
from positronic_model_server.spec import ARGS, NAME, VERSION
from positronic_model_server.tree import map_leaves, update_at

from positronic.dataset.transforms import image
from positronic.dataset.transforms.episode import EpisodeTransform
from positronic.dataset.transforms.image import Resample, ResizeMode
from positronic.gui.video_stream import AnnexBEncoder
from positronic.utils import check_finite_positive, check_positive_int

from .base import Codec
from .observation import SelectObservationFields


class EncodeImages(Codec):
    """JPEG-encode uint8 RGB observations recursively, or restrict encoding to explicit paths.

    Automatic selection matches ``(..., H, W, 3)`` arrays with positive height and width. ``paths=[]``
    selects nothing. Decoded native results pass through unchanged.
    """

    WIRE_NAME = 'encode_images'

    def __init__(self, paths: list[list[str | int]] | None = None, quality: int = DEFAULT_JPEG_QUALITY):
        check_int_range(quality, 0, 100, 'JPEG quality')
        self._images = None if paths is None else tuple(JpegEncoding(tuple(path), quality) for path in paths)
        self._quality = quality

    def _encode_value(self, value: Any) -> Any:
        if (
            isinstance(value, np.ndarray)
            and value.dtype == np.uint8
            and value.ndim >= 3
            and value.shape[-1] == 3
            and min(value.shape[-3:-1]) > 0
        ):
            return encode_jpeg(value, self._quality)
        return value

    def encode(self, data: dict) -> dict:
        return map_leaves(data, self._encode_value) if self._images is None else encode_images(data, self._images)

    def decode(self, data: Any) -> Any:
        return data

    def to_spec(self) -> dict[str, Any]:
        args: dict[str, Any] = {'quality': self._quality}
        if self._images is not None:
            args['paths'] = [list(image.path) for image in self._images]
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: args}


class EncodeVideo(Codec):
    """Inference: encode the RGB image at each path as H.264, one Annex B access unit for each image.

    Each path is one video stream. It starts with a key frame and sends a key frame once each second at ``fps``.
    Decoded results pass through unchanged.
    """

    WIRE_NAME = 'encode_video'

    def __init__(self, paths: list[list[str | int]], bitrate: int, fps: int):
        check_positive_int(bitrate, 'bitrate')
        check_positive_int(fps, 'fps')
        if any(type(part) not in (str, int) for path in paths for part in path):
            raise ValueError('Image paths contain only mapping keys and list indices')
        self._bitrate = bitrate
        self._fps = fps
        self._encoders = {tuple(path): AnnexBEncoder(fps, fps, bitrate) for path in paths}

    def _encode_image(self, path: tuple[str | int, ...], value: Any) -> bytes:
        if not isinstance(value, np.ndarray) or value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] != 3:
            raise ValueError(f'Video path {list(path)!r} selects no uint8 RGB image of shape (H, W, 3)')
        return b''.join(unit.data for unit in self._encoders[path].encode(value))

    def encode(self, data: dict) -> dict:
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
        self._running: Future[dict] | None = None
        self._next_start = -math.inf

    def encode(self, data: dict) -> dict:
        now = time.monotonic()
        # Two field reads and writes, and one submit to a free thread.
        with self._lock:
            finished = self._running if self._running is not None and self._running.done() else None
            if finished is not None:
                self._running = None
            if self._running is None and now >= self._next_start:
                self._running = self._thread.submit(self._codec.encode, dict(data))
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


class TransformImages(Codec):
    """Transform RGB images in nested observations, including temporal frame stacks.

    ``BOUND`` only shrinks to fit. ``PAD`` fits and pads to the exact size, preserving aspect ratio.
    ``STRETCH`` resizes to the exact size, allowing distortion. Width, height and mode are required.
    ``paths=None`` finds arrays automatically. Each explicit path must select an RGB image or a stack
    of equally sized frames in the input. All selections must be valid before resizing; use separate
    codecs when one transformation depends on another.
    Other values, field names and decoded results pass through unchanged.
    """

    WIRE_NAME = 'transform_images'

    _MIN_PARALLEL_PIXELS = 256 * 256
    _MAX_WORKERS = 8

    def __init__(
        self,
        width: int,
        height: int,
        *,
        mode: ResizeMode,
        resample: Resample = Resample.BILINEAR,
        paths: list[list[str | int]] | None = None,
    ):
        check_positive_int(width, 'width')
        check_positive_int(height, 'height')
        if paths is not None and any(type(part) not in (str, int) for path in paths for part in path):
            raise ValueError('Image paths contain only mapping keys and list indices')
        self._width = width
        self._height = height
        self._mode = mode
        self._resample = resample
        self._paths = None if paths is None else tuple(tuple(path) for path in paths)

    @classmethod
    def from_spec_args(cls, **args: Any) -> Self:
        args['resample'] = Resample(args.get('resample', Resample.BILINEAR.value))
        if 'mode' in args:
            args['mode'] = ResizeMode(args['mode'])
        return cls(**args)

    def transform_frame(self, frame: np.ndarray) -> np.ndarray:
        """``frame`` as ``encode`` transforms it. A frame that the transform already made comes back as it is."""
        return image.transform_frame(
            frame, width=self._width, height=self._height, mode=self._mode, resample=self._resample
        )

    def transform_frames(self, frames: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Each frame as ``encode`` transforms it, in order. Large frames are transformed on parallel threads."""
        pixels = sum(frame.shape[0] * frame.shape[1] for frame in frames if self._needs_resize(frame))
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
        workers = min(len(frames), self._MAX_WORKERS, cpus)
        if workers <= 1 or pixels < self._MIN_PARALLEL_PIXELS:
            return [self.transform_frame(frame) for frame in frames]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self.transform_frame, frames))

    def _needs_resize(self, frame: np.ndarray) -> bool:
        height, width = frame.shape[:2]
        if self._mode is ResizeMode.BOUND:
            return height > self._height or width > self._width
        return (height, width) != (self._height, self._width)

    def _map_images(self, data: Any, transform: Callable[[np.ndarray], np.ndarray]) -> Any:
        def transform_value(value: Any) -> Any:
            value = np.asarray(value)
            if value.ndim not in (3, 4) or value.shape[-1] != 3 or min(value.shape[-3:-1]) < 1:
                raise ValueError(f'Expected HWC with 3 channels or a THWC frame stack, got {value.shape}')
            return transform(value)

        if self._paths is None:

            def transform_if_image(value: Any) -> Any:
                is_rgb_image = isinstance(value, np.ndarray) and value.ndim in (3, 4) and value.shape[-1] == 3
                return transform_value(value) if is_rgb_image else value

            return map_leaves(data, transform_if_image)
        for path in self._paths:
            data = update_at(data, path, transform_value)
        return data

    def encode(self, data):
        frames: list[np.ndarray] = []

        def collect(value: np.ndarray) -> np.ndarray:
            frames.extend([value] if value.ndim == 3 else value)
            return value

        self._map_images(data, collect)
        scaled = iter(self.transform_frames(frames))

        def replace(value: np.ndarray) -> np.ndarray:
            return next(scaled) if value.ndim == 3 else np.stack([next(scaled) for _ in value])

        return self._map_images(data, replace)

    def decode(self, data):
        return data

    @property
    def training_encoder(self):
        raise NotImplementedError('Training recipes transform full-resolution signals with image.transform_frame')

    def to_spec(self):
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {
                'width': self._width,
                'height': self._height,
                'mode': self._mode.value,
                'resample': self._resample.value,
                'paths': None if self._paths is None else [list(path) for path in self._paths],
            },
        }


def image_observation(images: dict[str, tuple[str, tuple[int, int]]], resample: Resample = Resample.BILINEAR) -> Codec:
    """Select camera fields and resize each image with padding."""
    result = SelectObservationFields({name: source for name, (source, _) in images.items()})
    for name, (_, (width, height)) in images.items():
        result = result | TransformImages(width, height, mode=ResizeMode.PAD, resample=resample, paths=[[name]])
    return result
