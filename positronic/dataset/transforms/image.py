from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from functools import partial

import cv2
import numpy as np
from PIL import Image as PilImage

from positronic.utils import check_rgb_frame
from positronic.utils.lazy import LazySequence

from ..signal import Signal
from .signals import Elementwise


class Resample(Enum):
    """Pixel interpolation: Pillow bilinear, OpenCV area averaging, or OpenCV bilinear with no antialiasing."""

    BILINEAR = 'bilinear'
    AREA = 'area'
    LINEAR = 'linear'


class ResizeMode(Enum):
    """How image dimensions relate to the requested size."""

    BOUND = 'bound'
    PAD = 'pad'
    STRETCH = 'stretch'


@dataclass(frozen=True)
class CropBox:
    """A box in fractions of a frame's width and height: 0 is the left or top edge, 1 the right or bottom edge."""

    left: float
    top: float
    right: float
    bottom: float

    def __post_init__(self):
        if not (0.0 <= self.left < self.right <= 1.0 and 0.0 <= self.top < self.bottom <= 1.0):
            raise ValueError(f'A crop box must lie inside the frame and hold an area, got {self}')

    def crop(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        rows = slice(round(self.top * height), round(self.bottom * height))
        columns = slice(round(self.left * width), round(self.right * width))
        return frame[rows, columns]


def transform_frame(
    img: np.ndarray, width: int, height: int, *, mode: ResizeMode, resample: Resample = Resample.BILINEAR
) -> np.ndarray:
    """Bound without enlarging, fit and zero-pad, or stretch to the exact requested size."""
    h, w = img.shape[:2]
    if mode is ResizeMode.PAD:
        tw, th = fitted_size(w, h, width, height)
    elif mode is ResizeMode.BOUND:
        scale = min(1.0, width / w, height / h)
        tw, th = int(w * scale), int(h * scale)
    elif mode is ResizeMode.STRETCH:
        tw, th = width, height
    else:
        raise ValueError(f'Unknown resize mode: {mode!r}')
    if (tw, th) == (w, h) and (mode is not ResizeMode.PAD or (w, h) == (width, height)):
        return img
    if resample is Resample.BILINEAR:
        resized = np.array(PilImage.fromarray(img).resize((tw, th), resample=PilImage.Resampling.BILINEAR))
    else:
        interpolation = cv2.INTER_AREA if resample is Resample.AREA else cv2.INTER_LINEAR
        resized = cv2.resize(np.ascontiguousarray(img), (tw, th), interpolation=interpolation)
    return zero_padded(resized, width, height) if mode is ResizeMode.PAD else resized


def fitted_size(w: int, h: int, width: int, height: int) -> tuple[int, int]:
    """The size of a ``w`` by ``h`` frame scaled to fit ``width`` by ``height`` with its aspect ratio."""
    ratio = max(w / width, h / height)
    return int(w / ratio), int(h / ratio)


def zero_padded(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """``frame`` in the centre of a ``width`` by ``height`` frame of zeros."""
    th, tw = frame.shape[:2]
    output = np.zeros((height, width, *frame.shape[2:]), dtype=frame.dtype)
    x, y = (width - tw) // 2, (height - th) // 2
    output[y : y + th, x : x + tw] = frame
    return output


def resize(
    width: int, height: int, signal: Signal[np.ndarray], interpolation: int = cv2.INTER_LINEAR
) -> Signal[np.ndarray]:
    """Return a Signal view with frames resized using OpenCV.

    Args:
        width: Target width (W).
        height: Target height (H).
        signal: Input image Signal with frames shaped (H, W, 3), dtype uint8.
        interpolation: OpenCV interpolation flag (e.g., cv2.INTER_LINEAR).
    """
    interp_flag = int(interpolation)

    def per_frame(img: np.ndarray) -> np.ndarray:
        check_rgb_frame(img)
        return cv2.resize(img, dsize=(width, height), interpolation=interp_flag)

    def fn(x: Sequence[np.ndarray]) -> Sequence[np.ndarray]:
        return LazySequence(x, per_frame)

    return Elementwise(signal, fn)


def resize_with_pad_per_frame(width: int, height: int, method: Resample, img: np.ndarray) -> np.ndarray:
    return transform_frame(img, width, height, mode=ResizeMode.PAD, resample=method)


def resize_with_pad(
    width: int, height: int, signal: Signal[np.ndarray], method: Resample = Resample.BILINEAR
) -> Signal[np.ndarray]:
    """Return a Signal view with frames resized and padded.

    Args:
        width: Target width (W).
        height: Target height (H).
        signal: Input image Signal with frames shaped (H, W, 3), dtype uint8.
        method: Pixel interpolation filter.
    """

    def fn(x: Sequence[np.ndarray]) -> Sequence[np.ndarray]:
        return LazySequence(x, partial(resize_with_pad_per_frame, width, height, method))

    return Elementwise(signal, fn)
