"""The check for shifted rows on built pictures of both eyes of a ZED."""

from collections.abc import Callable

import cv2
import numpy as np
import pytest

from positronic.drivers.camera.tests.fakes import with_lost_blocks
from positronic.drivers.camera.zed_shifted_rows import unshifted_rows

HEIGHT, WIDTH = 720, 1280


def _scene() -> np.ndarray:
    """Both eyes side by side, one channel: soft shapes about 40 pixels wide, with levels from 0 to 255."""
    noise = np.random.default_rng(0).random((HEIGHT, 2 * WIDTH, 1), dtype=np.float32)
    shapes = cv2.GaussianBlur(noise, (0, 0), 20)
    levels = np.interp(shapes, (shapes.min(), shapes.max()), (0, 255))
    return levels.astype(np.uint8)[..., np.newaxis]


def _is_kept(frame: np.ndarray, before: np.ndarray) -> bool:
    rows = unshifted_rows(before[:, :WIDTH, 0], None)
    return unshifted_rows(frame[:, :WIDTH, 0], rows) is not None


@pytest.mark.parametrize('first_shifted_row', [100, 640])
@pytest.mark.parametrize('blocks', [1, 2, 3, 4])
def test_a_frame_that_lost_blocks_above_its_last_rows_is_found(blocks: int, first_shifted_row: int):
    scene = _scene()

    assert not _is_kept(with_lost_blocks(scene, first_shifted_row, blocks), before=scene)


@pytest.mark.parametrize(
    'change',
    [
        lambda scene: scene,
        lambda scene: np.roll(scene, 60, axis=1),
        lambda scene: np.roll(scene, 60, axis=0),
        lambda scene: (scene * 0.3).astype(np.uint8),
        lambda scene: cv2.convertScaleAbs(scene, alpha=1.5)[..., np.newaxis],
    ],
    ids=['still', 'moved sideways', 'moved down', 'darker', 'brighter'],
)
def test_a_frame_that_differs_by_a_fast_motion_or_a_change_of_the_light_is_kept(
    change: Callable[[np.ndarray], np.ndarray],
):
    scene = _scene()

    assert _is_kept(change(scene), before=scene)
