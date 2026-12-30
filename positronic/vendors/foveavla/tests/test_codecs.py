import cv2
import numpy as np
import pytest
from PIL import Image

from positronic import keys
from positronic.drivers.camera import BASELINE, CAMERA_MATRIX
from positronic.drivers.roboarm import command
from positronic.policy.codecs import ACTION
from positronic.policy.needs import stated_needs
from positronic.vendors.foveavla import codecs


def foveavla_resize_with_pad(image: np.ndarray, size: int) -> np.ndarray:
    """FoveaVLA's ``image_tools.resize_with_pad``: fit with Pillow's bilinear filter, then center on black."""
    height, width = image.shape[:2]
    ratio = max(width / size, height / size)
    fit_width, fit_height = int(width / ratio), int(height / ratio)
    fitted = np.asarray(Image.fromarray(image).resize((fit_width, fit_height), resample=Image.Resampling.BILINEAR))
    padded = np.zeros((size, size, 3), dtype=np.uint8)
    top, left = int((size - fit_height) / 2), int((size - fit_width) / 2)
    padded[top : top + fit_height, left : left + fit_width] = fitted
    return padded


def test_the_full_view_is_the_left_view_fit_into_224_with_bilinear_and_black_bands(rig_obs: dict):
    request = codecs.droid.instantiate().encode(rig_obs)

    view = request['observation/exterior_image_1_left']
    np.testing.assert_array_equal(view, foveavla_resize_with_pad(rig_obs[keys.EXTERIOR_IMAGE], 224))
    assert not view[:40].any() and not view[-40:].any()


def test_the_stereo_pair_is_both_views_at_640x360(rig_obs: dict):
    request = codecs.droid.instantiate().encode(rig_obs)

    left = cv2.resize(rig_obs[keys.EXTERIOR_IMAGE], (640, 360), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(request['observation/fast_foundation_left_rgb'], left)
    right = rig_obs[keys.camera_output(keys.EXTERIOR_IMAGE, keys.RIGHT_VIEW)]
    np.testing.assert_array_equal(request['observation/fast_foundation_right_rgb'], right)


def test_the_geometry_is_the_source_size_with_fx_in_its_pixels_and_the_baseline_in_metres(rig_obs: dict):
    request = codecs.droid.instantiate().encode(rig_obs)

    size = request['observation/fast_foundation_source_size']
    assert size.dtype == np.int32 and size.tolist() == [1280, 720]
    camera = rig_obs[keys.camera_meta_of(keys.EXTERIOR_IMAGE)]
    assert request['observation/fast_foundation_fx'] == np.float32(camera[CAMERA_MATRIX][0][0])
    assert request['observation/fast_foundation_baseline_m'] == np.float32(camera[BASELINE])


def test_the_codec_asks_for_the_right_view_and_the_meta_of_its_camera_by_their_keys():
    needs = stated_needs(codecs.droid.instantiate().meta()).observations

    camera = keys.EXTERIOR_IMAGE
    assert {camera, keys.camera_output(camera, keys.RIGHT_VIEW), keys.camera_meta_of(camera)} <= set(needs)


# A baseline in millimetres, a baseline shorter than any ZED's, and no focal length.
@pytest.mark.parametrize('baseline, fx', [(120.0, 731.5), (0.01, 731.5), (0.12, 0.0)])
def test_a_geometry_that_foveavla_refuses_fails_the_request(rig_obs: dict, baseline: float, fx: float):
    camera = rig_obs[keys.camera_meta_of(keys.EXTERIOR_IMAGE)]
    camera[BASELINE], camera[CAMERA_MATRIX][0][0] = baseline, fx

    with pytest.raises(ValueError, match='stereo geometry'):
        codecs.droid.instantiate().encode(rig_obs)


def test_the_state_is_the_joints_and_the_grip_and_the_prompt_is_the_task(rig_obs: dict):
    request = codecs.droid.instantiate().encode(rig_obs)

    np.testing.assert_array_equal(request['observation/joint_position'], rig_obs[keys.JOINTS])
    np.testing.assert_array_equal(request['observation/gripper_position'], [0.25])
    assert request['prompt'] == 'put the cup in the bowl'


def test_each_step_decodes_into_joint_targets_and_a_grip_closed_above_one_half():
    grips = np.array([0.0, 0.3, 0.5, 0.51, 0.7, 1.0, 0.49, 0.9] * 2)
    actions = np.column_stack([np.arange(16 * 7).reshape(16, 7) / 100, grips])

    commands = codecs.droid.instantiate().decode([{ACTION: action} for action in actions])

    assert len(commands) == 16
    for decoded, action in zip(commands, actions, strict=True):
        assert isinstance(decoded[keys.ROBOT_COMMAND], command.JointPosition)
        np.testing.assert_array_equal(decoded[keys.ROBOT_COMMAND].positions, action[:7])
    assert [decoded[keys.TARGET_GRIP] for decoded in commands] == [0, 0, 0, 1, 1, 1, 0, 1] * 2
