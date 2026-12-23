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


def _model_arguments(model_config, monkeypatch, tmp_path) -> dict:
    """The arguments with which ``model_config`` builds its ``LerobotModel``, with no download."""
    built = {}

    class _Model:
        def __init__(self, checkpoint, device, **kwargs):
            built.update(kwargs, checkpoint=checkpoint)

        def warm_observation(self):
            return {}

    monkeypatch.setattr(server, 'snapshot_download', lambda repo_id, revision: str(tmp_path / repo_id / revision))
    monkeypatch.setattr(server, 'LerobotModel', _Model)
    monkeypatch.setattr(server, 'warmup', lambda model, obs: None)
    model_config.override(device='cpu').instantiate()
    return built


def test_fineart_vla_trusts_the_code_of_its_checkpoint_at_its_fixed_revision(monkeypatch, tmp_path):
    built = _model_arguments(server.fineart_vla, monkeypatch, tmp_path)
    assert built['trust_remote_code'] is True
    revision = 'b6cf4faf2630f971dd390bc32365e9d9c330da8e'
    assert built['checkpoint'] == tmp_path / 'lerobot/FineART-VLA-subtask-midtrained' / revision


def test_fineart_vla_loads_the_paligemma_tokenizer_at_a_fixed_revision(monkeypatch, tmp_path):
    pinned = 'google/paligemma-3b-pt-224@35e4f46485b4d07967e7e9935bc3786aad50687c'
    assert _model_arguments(server.fineart_vla, monkeypatch, tmp_path)['processor_overrides'] == {
        'fineart_vla_text_tokenizer': {'tokenizer_name': pinned},
        'action_tokenizer_processor': {'paligemma_tokenizer_name': pinned},
    }


def test_another_hub_checkpoint_runs_no_code_of_the_checkpoint(monkeypatch, tmp_path):
    model_config = server.hub_model.override(repo_id='org/model', revision='abc', arms=keys.BIMANUAL_ARMS)
    assert _model_arguments(model_config, monkeypatch, tmp_path)['trust_remote_code'] is False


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
