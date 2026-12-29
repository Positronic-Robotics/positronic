import numpy as np
import pytest

from positronic import keys
from positronic.drivers.camera import BASELINE, CAMERA_MATRIX


@pytest.fixture
def rig_obs() -> dict:
    """What the harness gives a policy on a rig whose ZED sends a 1280x720 left view and a 640x360 right view."""
    rng = np.random.default_rng(0)
    return {
        keys.EXTERIOR_IMAGE: rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8),
        keys.camera_output(keys.EXTERIOR_IMAGE, keys.RIGHT_VIEW): rng.integers(0, 256, (360, 640, 3), dtype=np.uint8),
        keys.camera_meta_of(keys.EXTERIOR_IMAGE): {
            CAMERA_MATRIX: [[731.5, 0.0, 640.0], [0.0, 731.5, 360.0], [0.0, 0.0, 1.0]],
            BASELINE: 0.12,
        },
        keys.JOINTS: np.linspace(-1.0, 1.0, 7),
        keys.GRIP: 0.25,
        keys.TASK: 'put the cup in the bowl',
    }
