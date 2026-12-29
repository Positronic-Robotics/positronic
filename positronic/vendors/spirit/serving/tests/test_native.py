"""Native pose and grip conversion; run in Spirit's environment without weights or a GPU."""

from importlib import import_module
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .. import keys

# Only Spirit's own environment, inside its serving image, has Spirit's Franka processor.
FrankaProcessor = pytest.importorskip('frankarobot.processing').FrankaProcessor

# A flange pose near DROID's reset pose: the gripper points down.
FLANGE = np.array([0.45, 0.05, 0.40, *Rotation.from_euler('xyz', [3.0, 0.1, -0.2]).as_quat()[[3, 0, 1, 2]]])


@pytest.fixture
def policy():
    native = import_module('..native', __package__)
    policy = native.Policy.__new__(native.Policy)
    policy._processor = FrankaProcessor()
    policy._executor = Mock()
    policy._executor.infer.return_value = np.zeros((16, 20), np.float32)
    policy.used_chunk_size = 16
    return policy


def observation(grip=0.25):
    return {
        **{name: np.full((240, 320, 3), i * 40, np.uint8) for i, name in enumerate(keys.CAMERAS)},
        keys.EE_POSE: FLANGE,
        keys.GRIP: grip,
        keys.TASK: 'Put the marker in the mug.',
    }


def test_zero_actions_hold_the_observed_flange_pose(policy):
    result = policy.predict(observation())
    assert result.shape == (16, 8)
    np.testing.assert_allclose(result[:, :3], np.tile(FLANGE[:3], (16, 1)), atol=1e-5)
    rotation = Rotation.from_quat(result[:, [4, 5, 6, 3]]) * Rotation.from_quat(FLANGE[[4, 5, 6, 3]]).inv()
    np.testing.assert_allclose(rotation.magnitude(), 0.0, atol=1e-5)


@pytest.mark.parametrize(('width', 'grip'), [(0.0, 1.0), (0.12, 0.0)])
def test_grip_target_is_one_when_the_predicted_width_closes(policy, width, grip):
    actions = np.zeros((16, 20), np.float32)
    actions[:, 6] = width
    policy._executor.infer.return_value = actions
    np.testing.assert_array_equal(policy.predict(observation())[:, 7], grip)


def test_executor_reads_the_open_width_and_the_task(policy):
    policy.predict(observation(grip=0.0))
    batch, task = policy._executor.infer.call_args.args
    assert task == 'Put the marker in the mug.'
    assert policy._executor.infer.call_args.kwargs == {'embodiment': keys.EMBODIMENT}
    assert batch['observation.state'][6] == pytest.approx(0.12)
    for i, name in enumerate(keys.CAMERAS):
        assert batch[name].shape == (3, 240, 320)
        np.testing.assert_allclose(batch[name], i * 40 / 255, atol=1e-6)


@pytest.mark.parametrize(('field', 'value'), [(keys.EE_POSE, np.zeros(6)), (keys.GRIP, 1.5), (keys.TASK, ' ')])
def test_invalid_observation_fails_before_inference(policy, field, value):
    with pytest.raises(ValueError):
        policy.predict({**observation(), field: value})
    policy._executor.infer.assert_not_called()
