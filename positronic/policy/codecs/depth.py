from typing import Any, Self

import cv2
import numpy as np
from positronic_model_server.serialization import encode_png16
from positronic_model_server.spec import ARGS, NAME, VERSION

from positronic.dataset.transforms.image import fitted_size, zero_padded
from positronic.policy.needs import Needs, needs_entry
from positronic.utils import check_positive_int

from .base import Codec


def opencv_png16(depth: np.ndarray) -> bytes:
    """One contiguous uint16 depth image shaped ``(H, W)`` as 16-bit PNG bytes, written by OpenCV."""
    ok, buffer = cv2.imencode('.png', depth)
    if not ok:
        raise ValueError(f'OpenCV cannot write a PNG of a depth image of shape {depth.shape}')
    return buffer.tobytes()


def fitted_depth(depth: np.ndarray, width: int, height: int) -> np.ndarray:
    """``depth`` scaled by the nearest pixel to fit ``width`` by ``height``, and padded with 0 (no depth).

    It fits as ``image_observation`` fits an image of the same camera, so each depth stays on its pixel. The nearest
    pixel keeps each value a depth that the camera measured: an average across an edge is a depth of no surface.
    """
    h, w = depth.shape
    tw, th = fitted_size(w, h, width, height)
    if (tw, th) != (w, h):
        depth = cv2.resize(np.ascontiguousarray(depth), (tw, th), interpolation=cv2.INTER_NEAREST)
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

    def encode(self, data: dict) -> dict:
        return {
            field: encode_png16(fitted_depth(np.asarray(data[key]), width, height), opencv_png16)
            for field, (key, (width, height)) in self._depths.items()
        }

    @property
    def meta(self) -> dict:
        return needs_entry(Needs(observations=tuple(dict.fromkeys(key for key, _ in self._depths.values()))))

    def to_spec(self) -> dict[str, Any]:
        depths = {field: [key, [width, height]] for field, (key, (width, height)) in self._depths.items()}
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: {'depths': depths}}
