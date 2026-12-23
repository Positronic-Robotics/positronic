"""Depth from the two rectified views of a stereo camera, for a policy server. ``STEREO_DEPTH.md`` shows the use."""

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# The names of the values in the meta that a camera of Positronic sends, `camera_meta.<camera>`.
# rules-allow: hardcoded-keys — this package cannot import the driver. A test of the driver reads its meta with them.
CAMERA_MATRIX = 'camera_matrix'
BASELINE = 'baseline'
RIGHT_SIZE = 'right_size'


@dataclass(frozen=True)
class StereoCamera:
    """The geometry of a rectified stereo pair, in pixels of a left view that is ``width`` pixels wide.

    ``infinity_disparity`` is the disparity of a point at an infinite distance: the cx of the left view less the cx of
    the right view. It is 0 where one pixel of both views looks in one direction.
    """

    width: int
    focal: float
    baseline_m: float
    infinity_disparity: float = 0.0

    @classmethod
    def from_zed_meta(cls, meta: Mapping[str, Any], *, width: int) -> Self:
        """The geometry of a ZED camera from its Positronic meta. ``width`` is that of the left view that the camera
        sends, before the client resizes it."""
        # The ZED SDK takes pixel (u, v) of a view at 1/s of the size from pixel (s * u, s * v) of the full view. A
        # centred resize takes it from s * u + (s - 1) / 2. The two views then lie (s - 1) / 2 pixels apart.
        shrink = width / meta[RIGHT_SIZE][0]
        return cls(
            width=width, focal=meta[CAMERA_MATRIX][0][0], baseline_m=meta[BASELINE], infinity_disparity=(1 - shrink) / 2
        )


# Gives the disparity, float (H, W) in pixels, of each pixel of the left view. Takes the left and the right view, two
# uint8 RGB images (H, W, 3) of one size.
StereoMatcher = Callable[[np.ndarray, np.ndarray], np.ndarray]


def stereo_depth(match: StereoMatcher, left: np.ndarray, right: np.ndarray, camera: StereoCamera) -> np.ndarray:
    """The depth along the optical axis in metres, float32 (H, W), of each pixel of ``left``. NaN where the match lies
    outside the right view, or where the disparity gives no point in front of the camera.

    The views are uint8 RGB images (H, W, 3), each shrunk by a centred resize or not at all. ``match`` gets both views
    at the size of the smaller one.
    """
    if left.shape[0] * right.shape[1] != right.shape[0] * left.shape[1]:
        raise ValueError(f'The views have different aspect ratios: left {left.shape}, right {right.shape}')
    size = min((view.shape[1], view.shape[0]) for view in (left, right))
    disparity = match(*(np.array(Image.fromarray(view).resize(size, Image.Resampling.BOX)) for view in (left, right)))
    in_right_view = disparity <= np.arange(size[0])
    parallax = disparity * (camera.width / size[0]) - camera.infinity_disparity
    depth = np.full(disparity.shape, np.nan, dtype=np.float32)
    np.divide(camera.focal * camera.baseline_m, parallax, out=depth, where=in_right_view & (parallax > 0))
    return np.array(Image.fromarray(depth).resize((left.shape[1], left.shape[0]), Image.Resampling.NEAREST))


# onnxruntime takes the first one that it has for each part of a model.
PROVIDERS = ('CUDAExecutionProvider', 'CPUExecutionProvider')


class OnnxStereoMatcher:
    """A ``StereoMatcher`` that runs an ONNX file of the FoundationStereo family. Needs the package ``onnxruntime``.

    ``providers`` are execution providers of onnxruntime in the order of preference, each a name or a name and its
    options. ``provider`` is the one that runs the model. The first call at each image size also prepares the model for
    that size.
    """

    # Each side of an input image is a multiple of this number.
    SIDE_MULTIPLE = 32
    # The mean and the standard deviation of the ImageNet colours. The model takes them as 0 and 1.
    COLOUR_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1) * 255
    COLOUR_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1) * 255

    def __init__(self, model: Path, providers: Sequence[str | tuple[str, dict[str, Any]]] = PROVIDERS):
        import onnxruntime  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        # Finds CUDA and cuDNN where pip installed them.
        onnxruntime.preload_dlls()
        installed = onnxruntime.get_available_providers()
        names = [provider if isinstance(provider, str) else provider[0] for provider in providers]
        self._session = onnxruntime.InferenceSession(
            str(model), providers=[p for p, name in zip(providers, names, strict=True) if name in installed]
        )
        self._left, self._right = (value.name for value in self._session.get_inputs())
        self.provider: str = self._session.get_providers()[0]
        if self.provider == 'CPUExecutionProvider':
            logger.warning('%s runs on the processor: onnxruntime started no GPU provider.', model.name)

    def __call__(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        height, width = left.shape[:2]
        rows, columns = self._padding(height), self._padding(width)
        inputs = {
            name: self._planes(np.pad(view, (rows, columns, (0, 0)), mode='edge'))
            for name, view in ((self._left, left), (self._right, right))
        }
        disparity = np.squeeze(self._session.run(None, inputs)[0])
        return disparity[rows[0] : rows[0] + height, columns[0] : columns[0] + width]

    def _padding(self, side: int) -> tuple[int, int]:
        missing = -side % self.SIDE_MULTIPLE
        return missing // 2, missing - missing // 2

    def _planes(self, image: np.ndarray) -> np.ndarray:
        """``image`` as one float32 batch (1, 3, H, W) in the colour scale of the model."""
        planes = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
        planes -= self.COLOUR_MEAN
        planes *= 1 / self.COLOUR_STD
        return planes
