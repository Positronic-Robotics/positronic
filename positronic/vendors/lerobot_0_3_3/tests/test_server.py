from unittest.mock import MagicMock

import configuronic as cfn
import numpy as np
import pytest
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from positronic_model_server import server_wire
from positronic_wire import wire

from positronic import keys
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.models import FRANKA_HAND_FRAME, GRIPPER_SITE, PANDA_HAND_FRAME, parse_ee_frames
from positronic.offboard.protocol import deserialise
from positronic.offboard.server import PolicyServer
from positronic.offboard.spec import PolicyDeployment
from positronic.policy import keys as policy_keys
from positronic.policy.codecs.observation import TASK_FIELD
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
from positronic.policy.sequential import Sequential
from positronic.vendors.lerobot_0_3_3 import server as lerobot_server
from positronic.vendors.lerobot_0_3_3.policy import LerobotModel, warm_observation

STATE_FEATURE = 'observation.state'
CAMERA_FEATURE = 'observation.images.left'


def _act_config() -> ACTConfig:
    return ACTConfig(
        input_features={
            STATE_FEATURE: PolicyFeature(type=FeatureType.STATE, shape=(8,)),
            CAMERA_FEATURE: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 320)),
        },
        output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
    )


def test_handshake_metadata_names_the_loaded_checkpoint(monkeypatch):
    """``checkpoint_path`` is in the metadata, since sampling keys on it."""
    monkeypatch.setattr('positronic.utils.checkpoints.list_checkpoints', lambda _path, prefix='': ['42'])
    monkeypatch.setattr(lerobot_server.pos3, 'download', lambda path: path)
    policy = MagicMock(spec=lerobot_server.ACTPolicy, config=_act_config())
    monkeypatch.setattr(lerobot_server.ACTPolicy, 'from_pretrained', lambda *_args, **_kwargs: policy)
    # A mock cannot answer an inference, but the warm observation is still built from the loaded policy,
    # so the load reaches no checkpoint on disk.
    monkeypatch.setattr(lerobot_server, 'warmup', lambda *_args, **_kwargs: None)
    model = lerobot_server.act_model(checkpoints_dir='s3://bucket/exp', device='cpu')
    assert model.meta() == {
        policy_keys.CHECKPOINT_ID: '42',
        'type': 'act',
        'checkpoint_path': 's3://bucket/exp/checkpoints/42/pretrained_model',
        'experiment_name': 'exp',
        'device': 'cpu',
    }
    model.close()


def test_act_sessions_reuse_full_chunk_prediction_without_resetting_the_model():
    policy = MagicMock()
    policy.to.return_value = policy
    policy.predict_action_chunk.return_value = torch.zeros((1, 2, 7))
    model = LerobotModel(policy, device='cpu')
    for session_id in ('first', 'second'):
        chunk = model({TASK_FIELD: 'stack'}, session_id=session_id)
        assert len(chunk) == 2
        assert all(step['action'].shape == (7,) for step in chunk)
        model.end_session(session_id)
    assert policy.predict_action_chunk.call_count == 2
    policy.reset.assert_not_called()
    policy.select_action.assert_not_called()
    model.close()


def _make_server(monkeypatch, checkpoint: str | None) -> tuple[PolicyServer, MagicMock]:
    """A server whose model build makes no backbone, and the mock that stands in for the model class."""
    build = MagicMock(
        side_effect=lambda _backbone, _device, extra_meta, arms: MagicMock(**{'meta.return_value': extra_meta})
    )
    monkeypatch.setattr(lerobot_server, 'LerobotModel', build)
    monkeypatch.setattr(lerobot_server.pos3, 'download', lambda path: path)
    monkeypatch.setattr(lerobot_server, 'warmup', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(lerobot_server.ACTPolicy, 'from_pretrained', lambda *_args, **_kwargs: MagicMock())
    model_cfg = lerobot_server.act_model.override(checkpoints_dir='s3://bucket/exp', checkpoint=checkpoint)
    return PolicyServer(
        model_cfg, PolicyDeployment(local=Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=15)))
    ), build


@pytest.mark.asyncio
async def test_lerobot_server_uses_configured_checkpoint(monkeypatch):
    monkeypatch.setattr('positronic.utils.checkpoints.list_checkpoints', lambda _path: ['41', '42'])
    server, _build = _make_server(monkeypatch, checkpoint='42')
    server._load()
    connection = MagicMock(
        spec=server_wire.ServerConnection,
        peer='test',
        query_params=[],
        served_address=server_wire.ServedHostPort('localhost', 8000),
    )
    connection.receive.side_effect = wire.PeerDisconnected('Session ended')
    await server._serve_session(connection)

    ready = deserialise(connection.send.await_args_list[0].args[0])
    assert ready['status'] == 'ready'
    assert ready['meta'][policy_keys.CHECKPOINT_ID] == '42'


def test_lerobot_server_rejects_missing_configured_checkpoint_at_startup(monkeypatch):
    monkeypatch.setattr('positronic.utils.checkpoints.list_checkpoints', lambda _path: ['41'])
    server, build = _make_server(monkeypatch, checkpoint='42')

    with pytest.raises(ValueError) as excinfo:
        server._load()

    assert 'Configured checkpoint not found: 42' in str(excinfo.value)
    assert "Available: ['41']" in str(excinfo.value)
    build.assert_not_called()


def test_warmup_observation_matches_the_features_the_policy_declares():
    obs = warm_observation(_act_config())

    assert obs[STATE_FEATURE].shape == (8,)
    # The model callable accepts channels-last images.
    assert obs[CAMERA_FEATURE].shape == (224, 320, 3)
    assert obs[TASK_FIELD] == ''


def _pipeline(name: str) -> cfn.Config:
    return lerobot_server.COMMANDS[name].kwargs['pipeline']


@pytest.mark.parametrize('name', ['serve', 'ee', 'joints', 'ee_traj', 'ee_flip'])
def test_a_pose_pipeline_that_states_no_frame_fails_to_build(name):
    with pytest.raises(TypeError, match='ee_frame'):
        _pipeline(name).instantiate()


@pytest.mark.parametrize('name', ['joints_traj', 'joints_ik', 'joints_ik_sim'])
def test_a_joint_pipeline_builds_with_no_frame(name):
    assert roboarm_keys.EE_FRAMES not in _pipeline(name).instantiate().meta()


@pytest.mark.parametrize(
    'name, offset', [('phail', FRANKA_HAND_FRAME), ('sim_stack', PANDA_HAND_FRAME), ('demo', PANDA_HAND_FRAME)]
)
def test_a_bound_checkpoint_states_the_frame_it_was_trained_in(name, offset):
    frame = parse_ee_frames(_pipeline(name).instantiate().meta()[roboarm_keys.EE_FRAMES])[keys.EE_POSE]
    assert (frame.site, frame.offset) == (GRIPPER_SITE, offset)


def test_a_model_with_arms_returns_each_part_of_an_action_as_the_action_of_its_arm():
    policy = MagicMock()
    policy.to.return_value = policy
    policy.predict_action_chunk.return_value = torch.arange(28, dtype=torch.float32).reshape(1, 2, 14)
    model = LerobotModel(policy, device='cpu', arms=keys.BIMANUAL_ARMS)
    chunk = model({TASK_FIELD: 'hand over'}, session_id='s')
    left, right = (keys.arm_channel('action', arm) for arm in keys.BIMANUAL_ARMS)
    np.testing.assert_array_equal(chunk[1][left], np.arange(14, 21))
    np.testing.assert_array_equal(chunk[1][right], np.arange(21, 28))
    model.close()


def test_the_trossen_pipeline_sends_joints_and_openings_and_decodes_one_command_per_arm():
    codec = lerobot_server.trossen_stationary().codec
    obs = {keys.TASK: 'hand over'}
    for arm, grip in zip(keys.BIMANUAL_ARMS, (1.0, 0.5), strict=True):
        obs[keys.arm_signal(keys.JOINTS, arm)] = np.full(6, 0.1 if arm == keys.LEFT_ARM else 0.2)
        obs[keys.arm_channel(keys.GRIP, arm)] = grip
    for camera in lerobot_server.TROSSEN_STATIONARY_VIEWS.values():
        obs[camera] = np.zeros((480, 640, 3), dtype=np.uint8)
    encoded = codec.encode(obs)
    np.testing.assert_allclose(encoded[STATE_FEATURE], [*[0.1] * 6, 0.0, *[0.2] * 6, 0.02], rtol=1e-6)
    assert {name: encoded[name].shape for name in lerobot_server.TROSSEN_STATIONARY_VIEWS} == dict.fromkeys(
        lerobot_server.TROSSEN_STATIONARY_VIEWS, (480, 640, 3)
    )

    left, right = (keys.arm_channel('action', arm) for arm in keys.BIMANUAL_ARMS)
    (step,) = codec.decode([{left: np.array([*[0.3] * 6, 0.04]), right: np.array([*[0.4] * 6, 0.0])}])
    for arm, joint, grip in zip(keys.BIMANUAL_ARMS, (0.3, 0.4), (0.0, 1.0), strict=True):
        arm_command = step[keys.arm_channel(keys.ROBOT_COMMAND, arm)]
        assert isinstance(arm_command, command.JointPosition)
        np.testing.assert_allclose(arm_command.positions, [joint] * 6)
        assert step[keys.arm_channel(keys.TARGET_GRIP, arm)] == pytest.approx(grip)
