"""Wire serialization helpers for numpy arrays, images and standard Python types.

Supports:
- built-in scalars: `str`, `int`, `float`, `bool`, `None`
- containers: `dict` / `list` / `tuple` recursively composed of supported values
- numeric numpy values: `numpy.ndarray` and `numpy` scalar types
- images JPEG-encoded with ``encode_jpeg``
- depth images PNG-encoded with ``encode_png16``

Nothing here knows a domain type. A boundary that carries one writes its own msgpack hooks and
delegates to ``pack`` / ``unpack`` for the rest.
"""

import collections.abc as cabc
import functools
import io
from dataclasses import dataclass
from typing import Any

import msgpack
import numpy as np
from PIL import Image as PilImage

from .tree import update_at

# The envelope each encoded value travels in: a marker naming the type, and the fields carrying it.
_NDARRAY = b'__ndarray__'
_NPGENERIC = b'__npgeneric__'
_JPEG = b'__jpeg__'
_PNG16 = b'__png16__'
_DATA = b'data'
_DTYPE = b'dtype'
_SHAPE = b'shape'
_FRAMES = b'frames'
_NDIM = b'ndim'

DEFAULT_JPEG_QUALITY = 90


def check_int_range(value: object, lower: int, upper: int, name: str = 'value') -> None:
    """Raise ValueError unless value is a built-in int within the inclusive bounds."""
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f'{name} must be an integer between {lower} and {upper}, got {value!r}')


@dataclass(frozen=True)
class JpegEncoding:
    """An explicit mapping/list path to an RGB image; an empty path selects the whole value."""

    path: tuple[str | int, ...]
    quality: int = DEFAULT_JPEG_QUALITY

    def __post_init__(self) -> None:
        if any(type(part) not in (str, int) for part in self.path):
            raise ValueError('Image paths contain only mapping keys and list indices')
        check_int_range(self.quality, 0, 100, 'JPEG quality')

    def encode(self, value: Any) -> Any:
        """Copy the selected container path and encode its leaf, preserving unrelated values."""

        def encode(node: Any) -> Any:
            if not isinstance(node, np.ndarray):
                raise ValueError(f'JPEG path {self.path!r} does not select an array')
            return encode_jpeg(node, self.quality)

        return update_at(value, self.path, encode)


def encode_images(value: Any, encodings: cabc.Sequence[JpegEncoding]) -> Any:
    """Encode only the explicitly selected images, in observations or model results."""
    for encoding in encodings:
        value = encoding.encode(value)
    return value


def pillow_jpeg(frame: np.ndarray, quality: int) -> bytes:
    """One contiguous uint8 RGB frame shaped ``(H, W, 3)`` as JPEG bytes, written by Pillow."""
    buf = io.BytesIO()
    PilImage.fromarray(frame).save(buf, format='JPEG', quality=quality)
    return buf.getvalue()


def encode_jpeg(
    image: np.ndarray,
    quality: int = DEFAULT_JPEG_QUALITY,
    encode_frame: cabc.Callable[[np.ndarray, int], bytes] = pillow_jpeg,
) -> dict[bytes, Any]:
    """JPEG-encode RGB images shaped ``(..., H, W, 3)``, casting pixels to uint8.

    ``encode_frame`` writes each frame as a contiguous uint8 array. Nonempty 3D/4D inputs use the
    v1/v2 marker. Extra leading dimensions and empty batches carry their full shape. JPEG changes
    pixels; ordinary arrays passed to ``serialise`` stay lossless.
    """
    if image.ndim < 3 or image.shape[-1] != 3 or min(image.shape[-3:-1]) < 1:
        raise ValueError('JPEG images must have shape (..., H, W, 3) with positive height and width')
    check_int_range(quality, 0, 100, 'JPEG quality')
    frames = image.reshape((-1, *image.shape[-3:]))
    bufs = [encode_frame(np.ascontiguousarray(frame, dtype=np.uint8), quality) for frame in frames]
    if image.ndim > 4 or not bufs:
        return {_JPEG: True, _FRAMES: bufs, _SHAPE: image.shape}
    return {_JPEG: True, _FRAMES: bufs, _NDIM: int(image.ndim)}


def _decode_jpeg(marker: dict) -> np.ndarray:
    """Inverse of ``encode_jpeg``: decode per-frame JPEGs and restore the original shape."""
    if _SHAPE in marker and not marker[_FRAMES]:
        shape = tuple(marker[_SHAPE])
        if len(shape) < 4 or shape[-1] != 3 or min(shape[-3:-1]) < 1 or 0 not in shape[:-3]:
            raise ValueError('An empty JPEG batch must have an empty leading dimension')
        return np.empty(shape, dtype=np.uint8)
    frames = np.stack([np.asarray(PilImage.open(io.BytesIO(buf))) for buf in marker[_FRAMES]])
    if _SHAPE in marker:
        return frames.reshape(marker[_SHAPE])
    return frames if marker[_NDIM] == 4 else frames[0]


def pillow_png16(depth: np.ndarray) -> bytes:
    """One contiguous uint16 depth image shaped ``(H, W)`` as 16-bit PNG bytes, written by Pillow."""
    buf = io.BytesIO()
    PilImage.fromarray(depth).save(buf, format='PNG')
    return buf.getvalue()


def encode_png16(
    depth: np.ndarray, encode_frame: cabc.Callable[[np.ndarray], bytes] = pillow_png16
) -> dict[bytes, Any]:
    """A uint16 depth image shaped ``(H, W)`` as a 16-bit PNG, which keeps each value.

    ``encode_frame`` writes the image as a contiguous uint16 array.
    """
    if depth.ndim != 2 or depth.dtype != np.uint16 or min(depth.shape) < 1:
        raise ValueError(f'A PNG16 depth image is uint16 shaped (H, W), got {depth.dtype} {depth.shape}')
    return {_PNG16: True, _DATA: encode_frame(np.ascontiguousarray(depth))}


def pack(obj):
    """msgpack's ``default`` hook: one value in its wire form, or unchanged when msgpack handles it."""
    if isinstance(obj, cabc.Mapping):
        return dict(obj)
    if isinstance(obj, np.ndarray | np.generic) and obj.dtype.kind in ('V', 'O', 'c'):
        raise ValueError(f'Unsupported dtype: {obj.dtype}')
    if isinstance(obj, np.ndarray):
        return {_NDARRAY: True, _DATA: obj.tobytes(), _DTYPE: obj.dtype.str, _SHAPE: obj.shape}
    if isinstance(obj, np.generic):
        return {_NPGENERIC: True, _DATA: obj.item(), _DTYPE: obj.dtype.str}
    return obj


def unpack(obj):
    """msgpack's ``object_hook``: one decoded mapping restored to the value it encodes."""
    if _NDARRAY in obj:
        return np.ndarray(buffer=obj[_DATA], dtype=np.dtype(obj[_DTYPE]), shape=obj[_SHAPE])
    if _NPGENERIC in obj:
        return np.dtype(obj[_DTYPE]).type(obj[_DATA])
    if _JPEG in obj:
        return _decode_jpeg(obj)
    if _PNG16 in obj:
        return np.asarray(PilImage.open(io.BytesIO(obj[_DATA])), dtype=np.uint16)
    return obj


def serialise(obj: Any) -> bytes:
    packed = msgpack.packb(obj, default=pack)
    assert packed is not None
    return packed


deserialise = functools.partial(msgpack.unpackb, object_hook=unpack)

# Aliases for consistency
serialize = serialise
deserialize = deserialise
