import numpy as np
import pytest
import torch

from positronic import keys
from positronic.drivers.roboarm import command
from positronic.policy.codecs import ACTION
from positronic.policy.codecs.observation import TASK_FIELD
from positronic.vendors.lerobot_0_7 import server

_STATE = 'observation.state'
# The frames of the `trossen` cameras.
_FRAME = (480, 640, 3)


def _trossen_obs(task: str) -> dict:
    """An observation of a `trossen` rig: the left arm at 0.1 rad and closed, the right at 0.2 rad and half open."""
    obs = {keys.TASK: task}
    for arm, joint, grip in zip(keys.BIMANUAL_ARMS, (0.1, 0.2), (1.0, 0.5), strict=True):
        obs[keys.arm_signal(keys.JOINTS, arm)] = np.full(6, joint)
        obs[keys.arm_channel(keys.GRIP, arm)] = grip
    for camera in server.FINEART_VIEWS.values():
        obs[camera] = np.zeros(_FRAME, dtype=np.uint8)
    return obs


def test_the_fineart_pipeline_sends_the_state_and_the_views_of_a_fineart_checkpoint():
    encoded = server.fineart().codec.encode(_trossen_obs('pick up the cup'))
    np.testing.assert_allclose(encoded[_STATE], [*[0.1] * 6, 0.0, *[0.2] * 6, 0.02], rtol=1e-6)
    assert {name: encoded[name].shape for name in server.FINEART_VIEWS} == dict.fromkeys(
        server.FINEART_VIEWS, (360, 640, 3)
    )
    assert encoded[TASK_FIELD] == 'pick up the cup'


def test_the_fineart_pipeline_decodes_one_joint_command_and_grip_for_each_arm():
    left, right = (keys.arm_channel(ACTION, arm) for arm in keys.BIMANUAL_ARMS)
    chunk = [{left: np.array([*[0.3] * 6, 0.04]), right: np.array([*[0.4] * 6, 0.0])}]
    (step,) = server.fineart().codec.decode(chunk)
    for arm, joint, grip in zip(keys.BIMANUAL_ARMS, (0.3, 0.4), (0.0, 1.0), strict=True):
        arm_command = step[keys.arm_channel(keys.ROBOT_COMMAND, arm)]
        assert isinstance(arm_command, command.JointPosition)
        np.testing.assert_allclose(arm_command.positions, [joint] * 6)
        assert step[keys.arm_channel(keys.TARGET_GRIP, arm)] == pytest.approx(grip)


def test_the_fineart_vla_deployment_names_a_subtask_and_splits_each_action_between_the_arms():
    model = server.COMMANDS['fineart_vla'].kwargs['model']
    assert model.kwargs['repo_id'] == 'lerobot/FineART-VLA-subtask-midtrained'
    assert model.kwargs['arms'] == keys.BIMANUAL_ARMS
    assert model.kwargs['subtask_interval'] == 10.0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason='FineART-VLA needs a CUDA GPU, and a Hugging Face token with access to google/paligemma-3b-pt-224',
)
def test_fineart_vla_answers_a_trossen_observation_with_a_chunk_of_joint_commands():
    deployment = server.fineart()
    model = server.fineart_vla.instantiate()
    chunk = model(deployment.codec.encode(_trossen_obs('Pick & Place candle stick holders')), session_id='s')
    steps = deployment.codec.decode(chunk)
    assert len(steps) == 50
    for arm in keys.BIMANUAL_ARMS:
        assert isinstance(steps[0][keys.arm_channel(keys.ROBOT_COMMAND, arm)], command.JointPosition)
    model.close()
