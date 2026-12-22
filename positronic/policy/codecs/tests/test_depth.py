import json

import numpy as np
import pytest
from positronic_model_server import serialization

from positronic import keys
from positronic.dataset.transforms.image import ResizeMode, transform_frame
from positronic.policy import keys as policy_keys
from positronic.policy import spec
from positronic.policy.codecs import EncodeDepth
from positronic.policy.codecs.depth import fitted_depth
from positronic.policy.needs import Needs, stated_needs

_SIZE = (416, 234)
_EXTERIOR_DEPTH = keys.camera_output(keys.EXTERIOR_IMAGE, keys.DEPTH)
_EXTERIOR_DEPTH_2 = keys.camera_output(keys.EXTERIOR_IMAGE_2, keys.DEPTH)


def _sent(encoded: dict) -> dict:
    """``encoded`` as the server reads it off the wire."""
    return serialization.deserialise(serialization.serialise(encoded))


def test_a_depth_image_at_its_size_reaches_the_server_with_each_value():
    rng = np.random.default_rng(0)
    depth = rng.integers(0, 65536, (_SIZE[1], _SIZE[0]), dtype=np.uint16)
    codec = EncodeDepth({'exterior_depth': (_EXTERIOR_DEPTH, _SIZE)})

    sent = _sent(codec.encode({_EXTERIOR_DEPTH: depth, keys.EXTERIOR_IMAGE: np.zeros((2, 2, 3), np.uint8)}))

    assert list(sent) == ['exterior_depth']
    assert sent['exterior_depth'].dtype == np.uint16
    np.testing.assert_array_equal(sent['exterior_depth'], depth)


def test_a_fitted_depth_image_holds_only_measured_depths_and_zero():
    depth = np.arange(1, 8 * 16 + 1, dtype=np.uint16).reshape(8, 16) * 7

    fitted = fitted_depth(depth, 12, 12)

    assert fitted.shape == (12, 12) and fitted.dtype == np.uint16
    assert set(np.unique(fitted)) <= set(np.unique(depth)) | {0}


def test_a_fitted_depth_image_covers_the_pixels_of_the_fitted_image_of_its_camera():
    """A server that takes an image and a depth of one camera gets each depth on the pixel of its colour."""
    width, height = 224, 224
    image = np.full((_SIZE[1], _SIZE[0], 3), 255, dtype=np.uint8)
    depth = np.full((_SIZE[1], _SIZE[0]), 1000, dtype=np.uint16)

    image_pixels = transform_frame(image, width, height, mode=ResizeMode.PAD).any(axis=2)

    np.testing.assert_array_equal(fitted_depth(depth, width, height) > 0, image_pixels)


def test_a_depth_codec_states_its_depth_keys_as_needs():
    codec = EncodeDepth({
        'left': (_EXTERIOR_DEPTH, _SIZE),
        'right': (_EXTERIOR_DEPTH_2, _SIZE),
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
        _sent(built.encode({_EXTERIOR_DEPTH: depth}))['exterior_depth'],
        _sent(codec.encode({_EXTERIOR_DEPTH: depth}))['exterior_depth'],
    )


@pytest.mark.parametrize('depths', [{}, {'exterior_depth': (_EXTERIOR_DEPTH, (0, 6))}])
def test_a_depth_codec_needs_a_field_of_a_positive_size(depths: dict[str, tuple[str, tuple[int, int]]]):
    with pytest.raises(ValueError):
        EncodeDepth(depths)
