"""Tests for DreamZero observation and action codecs."""

import numpy as np
import pytest

from pimm.time import RECEIVED_WORLD
from positronic import keys
from positronic.dataset.episode import EpisodeContainer
from positronic.dataset.tests.utils import DummySignal
from positronic.dataset.vector import RECORDED_TIME
from positronic.drivers.recording import HARNESS_WORLD
from positronic.policy.codecs import ACTION
from positronic.policy.codecs.tests.stated_cameras import check_presets
from positronic.policy.needs import stated_needs
from positronic.vendors.dreamzero import codecs, roboarena
from positronic.vendors.dreamzero.codecs import DreamZeroActionCodec, DreamZeroObservationCodec


@pytest.mark.parametrize('timeline', [HARNESS_WORLD, RECEIVED_WORLD, RECORDED_TIME])
def test_training_actions_align_on_the_recording_clock(timeline):
    codec = DreamZeroActionCodec(keys.TARGET_JOINTS, keys.TARGET_GRIP, num_joints=2)
    episode = EpisodeContainer({
        keys.TARGET_JOINTS: DummySignal([100, 300], [[1, 2], [3, 4]], timelines=(timeline,)),
        keys.TARGET_GRIP: DummySignal([100, 200], [0.0, 1.0], timelines=(timeline,)),
    })
    action = codec.training_encoder(episode)[ACTION]
    assert list(action.timestamps(timeline)) == [100, 200, 300]
    np.testing.assert_array_equal(action.values(), [[1, 2, 0], [1, 2, 1], [3, 4, 1]])


def test_an_action_decodes_to_a_joint_target_and_a_grip():
    codec = DreamZeroActionCodec(keys.TARGET_JOINTS, keys.TARGET_GRIP, num_joints=2)

    decoded = codec.decode({ACTION: np.array([0.1, -0.2, 1.0], dtype=np.float32)})

    np.testing.assert_allclose(decoded[keys.ROBOT_COMMAND].positions, [0.1, -0.2])
    assert decoded[keys.TARGET_GRIP] == 1.0


@pytest.mark.parametrize(
    'action', [[0.1, -0.2], [0.1, -0.2, 1.0, 0.5], [np.nan, -0.2, 1.0]], ids=['short', 'long', 'not finite']
)
def test_an_action_that_is_not_two_finite_joints_and_a_grip_is_refused(action: list[float]):
    codec = DreamZeroActionCodec(keys.TARGET_JOINTS, keys.TARGET_GRIP, num_joints=2)

    with pytest.raises(ValueError):
        codec.decode({ACTION: np.array(action, dtype=np.float32)})


class TestDreamZeroObservationCodec:
    @pytest.fixture
    def sample_inputs(self):
        return {
            keys.JOINTS: np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]),
            keys.GRIP: np.array([0.5]),
            keys.WRIST_IMAGE: np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
            keys.EXTERIOR_IMAGE: np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
            keys.TASK: 'pick up the cube',
        }

    def test_encode_basic(self, sample_inputs):
        codec = DreamZeroObservationCodec()
        result = codec.encode(sample_inputs)

        assert 'observation/joint_position' in result
        assert 'observation/gripper_position' in result
        assert 'observation/wrist_image_left' in result
        assert 'observation/exterior_image_0_left' in result
        assert 'observation/exterior_image_1_left' in result
        assert 'prompt' in result

        assert result['observation/joint_position'].shape == (7,)
        assert result['observation/gripper_position'].shape == (1,)
        assert np.allclose(result['observation/joint_position'], sample_inputs[keys.JOINTS])
        assert result['prompt'] == 'pick up the cube'

    def test_encode_image_resize(self, sample_inputs):
        codec = DreamZeroObservationCodec()
        result = codec.encode(sample_inputs)

        assert result['observation/wrist_image_left'].shape == (176, 320, 3)
        assert result['observation/exterior_image_0_left'].shape == (176, 320, 3)
        assert result['observation/exterior_image_1_left'].shape == (176, 320, 3)

    def test_encode_missing_task(self, sample_inputs):
        del sample_inputs[keys.TASK]
        codec = DreamZeroObservationCodec()
        result = codec.encode(sample_inputs)

        assert 'prompt' not in result

    def test_encode_default_duplicates_exterior(self, sample_inputs):
        codec = DreamZeroObservationCodec()
        result = codec.encode(sample_inputs)

        # Default exterior_camera_2=None duplicates exterior_camera_1
        np.testing.assert_array_equal(
            result['observation/exterior_image_1_left'], result['observation/exterior_image_0_left']
        )

    def test_meta_states_each_camera_once_as_needs(self):
        codec = DreamZeroObservationCodec(exterior_camera_2=keys.EXTERIOR_IMAGE_2)

        assert stated_needs(DreamZeroObservationCodec().meta()).observations == (keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE)
        assert stated_needs(codec.meta()).observations == (keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2)

    def test_a_missing_camera_still_encodes_as_a_black_frame(self, sample_inputs):
        del sample_inputs[keys.WRIST_IMAGE]

        result = DreamZeroObservationCodec().encode(sample_inputs)

        assert not result[roboarena.WRIST_IMAGE].any()

    def test_custom_camera_keys(self, sample_inputs):
        sample_inputs['cam1'] = sample_inputs.pop(keys.WRIST_IMAGE)
        sample_inputs['cam2'] = sample_inputs.pop(keys.EXTERIOR_IMAGE)
        sample_inputs['cam3'] = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        codec = DreamZeroObservationCodec(wrist_camera='cam1', exterior_camera_1='cam2', exterior_camera_2='cam3')
        result = codec.encode(sample_inputs)

        assert result['observation/wrist_image_left'].shape == (176, 320, 3)
        assert result['observation/exterior_image_0_left'].shape == (176, 320, 3)
        assert result['observation/exterior_image_1_left'].shape == (176, 320, 3)

    def test_non_square_input_image(self, sample_inputs):
        sample_inputs[keys.WRIST_IMAGE] = np.random.randint(0, 255, (100, 200, 3), dtype=np.uint8)

        codec = DreamZeroObservationCodec()
        result = codec.encode(sample_inputs)

        assert result['observation/wrist_image_left'].shape == (176, 320, 3)


def test_each_preset_states_each_camera_that_its_encoding_reads():
    check_presets(codecs)
