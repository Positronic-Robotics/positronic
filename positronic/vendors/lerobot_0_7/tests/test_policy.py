from pathlib import Path

import numpy as np
import pytest
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor.render_messages_processor import RenderRuntimeMessagesStep
from lerobot.utils.constants import ACTION as LEROBOT_ACTION
from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE, TASK

from positronic import keys
from positronic.policy import keys as policy_keys
from positronic.policy.codecs import ACTION
from positronic.policy.codecs.observation import TASK_FIELD
from positronic.vendors.lerobot_0_7 import policy as lerobot_policy
from positronic.vendors.lerobot_0_7.policy import LerobotModel

_CHUNK = 4
_ACTION_DIM = 4


@pytest.fixture(scope='module')
def act_checkpoint(tmp_path_factory) -> Path:
    """A small random ACT checkpoint that predicts chunks of ``_CHUNK`` actions."""
    config = ACTConfig(
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(3,)),
            OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(3,)),
        },
        output_features={LEROBOT_ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(_ACTION_DIM,))},
        chunk_size=_CHUNK,
        n_action_steps=_CHUNK,
        dim_model=16,
        n_heads=2,
        dim_feedforward=32,
        n_encoder_layers=1,
        n_decoder_layers=1,
        use_vae=False,
        pretrained_backbone_weights=None,
        device='cpu',
    )
    checkpoint = tmp_path_factory.mktemp('act')
    torch.manual_seed(0)
    ACTPolicy(config).save_pretrained(checkpoint)
    for processor in make_pre_post_processors(config):
        processor.save_pretrained(checkpoint)
    return checkpoint


def _obs(value: float, task: str = '') -> dict:
    return {OBS_STATE: np.full(3, value), OBS_ENV_STATE: np.zeros(3), TASK_FIELD: task}


def test_a_call_returns_the_whole_chunk_and_the_type_of_the_policy(act_checkpoint):
    model = LerobotModel(act_checkpoint, 'cpu', extra_meta={'device': 'cpu'})
    chunk = model(_obs(1.0), session_id='s')
    assert [step[ACTION].shape for step in chunk] == [(_ACTION_DIM,)] * _CHUNK
    assert model.meta() == {'device': 'cpu', policy_keys.TYPE: 'act'}
    model.close()


def test_the_warm_observation_has_the_inputs_of_the_policy(act_checkpoint):
    model = LerobotModel(act_checkpoint, 'cpu')
    obs = model.warm_observation()
    assert {name: value.shape for name, value in obs.items() if name != TASK_FIELD} == {
        OBS_STATE: (3,),
        OBS_ENV_STATE: (3,),
    }
    assert len(model(obs, session_id='warm')) == _CHUNK
    model.close()


def test_a_model_with_arms_returns_each_part_of_an_action_as_the_action_of_its_arm(act_checkpoint):
    whole = LerobotModel(act_checkpoint, 'cpu')(_obs(1.0), session_id='s')
    split = LerobotModel(act_checkpoint, 'cpu', arms=keys.BIMANUAL_ARMS)(_obs(1.0), session_id='s')
    left, right = (keys.arm_channel(ACTION, arm) for arm in keys.BIMANUAL_ARMS)
    for row, step in zip(whole, split, strict=True):
        np.testing.assert_allclose(step[left], row[ACTION][: _ACTION_DIM // 2], rtol=1e-6)
        np.testing.assert_allclose(step[right], row[ACTION][_ACTION_DIM // 2 :], rtol=1e-6)


def test_a_subtask_interval_needs_a_policy_that_generates_text(act_checkpoint):
    with pytest.raises(ValueError, match='cannot name subtasks'):
        LerobotModel(act_checkpoint, 'cpu', subtask_interval=10.0)


class _Clock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def subtasks(monkeypatch) -> tuple[list[str], list[str], _Clock]:
    """An ACT policy that names a new subtask at each question: the questions it got, the instructions that its
    actions followed, and the clock of the model."""
    questions: list[str] = []
    instructions: list[str] = []
    predict = ACTPolicy.predict_action_chunk

    def generate_text(_policy, batch):
        questions.append(batch['query_text'])
        return f'subtask {len(questions)}'

    def predict_action_chunk(policy, batch, **kwargs):
        instructions.append(batch[TASK][0])
        return predict(policy, batch, **kwargs)

    monkeypatch.setattr(ACTPolicy, 'supports_text_generation', lambda _policy: True)
    monkeypatch.setattr(ACTPolicy, 'generate_text', generate_text)
    monkeypatch.setattr(ACTPolicy, 'predict_action_chunk', predict_action_chunk)
    clock = _Clock()
    monkeypatch.setattr(lerobot_policy.time, 'monotonic', clock)
    return questions, instructions, clock


def test_the_actions_follow_the_subtask_that_the_policy_names_for_the_task(act_checkpoint, subtasks):
    questions, instructions, clock = subtasks
    model = LerobotModel(act_checkpoint, 'cpu', subtask_interval=10.0)
    model(_obs(1.0, 'set the table'), session_id='s')
    clock.now += 9.0
    model(_obs(1.0, 'set the table'), session_id='s')
    clock.now += 1.0
    model(_obs(1.0, 'set the table'), session_id='s')
    model(_obs(1.0, 'clear the table'), session_id='s')
    assert questions == ['set the table', 'set the table', 'clear the table']
    assert instructions == ['subtask 1', 'subtask 1', 'subtask 2', 'subtask 3']


def test_each_session_asks_for_its_own_subtask(act_checkpoint, subtasks):
    questions, instructions, _clock = subtasks
    model = LerobotModel(act_checkpoint, 'cpu', subtask_interval=10.0)
    model(_obs(1.0, 'set the table'), session_id='a')
    model(_obs(1.0, 'set the table'), session_id='b')
    model(_obs(1.0, 'set the table'), session_id='a')
    assert instructions == ['subtask 1', 'subtask 2', 'subtask 1']


def test_a_call_with_no_task_asks_for_no_subtask(act_checkpoint, subtasks):
    questions, instructions, _clock = subtasks
    model = LerobotModel(act_checkpoint, 'cpu', subtask_interval=10.0)
    model(_obs(1.0), session_id='s')
    assert (questions, instructions) == ([], [''])


def test_a_checkpoint_with_a_message_recipe_loads_its_processor():
    recipe = {'messages': [{'role': 'user', 'content': '${task}', 'stream': 'low_level', 'target': False}]}

    step = RenderRuntimeMessagesStep(recipe=recipe)

    assert step.get_config()['recipe']['messages'][0]['content'] == '${task}'
