import json

import numpy as np
import pytest
from positronic_model_server.spec import ARGS, NAME, VERSION

from positronic import keys as obs_keys
from positronic.dataset.episode import EpisodeContainer
from positronic.dataset.tests.utils import DummySignal
from positronic.geom import Rotation
from positronic.policy.codecs import ACTION, BinarizeGripInference, BinarizeGripTraining, FlipGrip, GripOpening
from positronic.policy.codecs.action import AbsoluteJointsAction, AbsolutePositionAction
from positronic.policy.codecs.observation import StateObservationCodec
from positronic.policy.spec import from_spec


def test_binarize_grip_inference():
    binarize = BinarizeGripInference()
    assert binarize._decode_single({obs_keys.TARGET_GRIP: 0.3}) == {obs_keys.TARGET_GRIP: 0.0}
    assert binarize._decode_single({obs_keys.TARGET_GRIP: 0.7}) == {obs_keys.TARGET_GRIP: 1.0}
    assert binarize._decode_single({obs_keys.TARGET_GRIP: 0.5}) == {obs_keys.TARGET_GRIP: 0.0}

    binarize_low = BinarizeGripInference(threshold=0.3)
    assert binarize_low._decode_single({obs_keys.TARGET_GRIP: 0.4}) == {obs_keys.TARGET_GRIP: 1.0}


@pytest.mark.parametrize(('grip', 'target'), [(0.9, 1.0), (0.81, 1.0), (0.8, 0.8), (0.3, 0.3), (0.0, 0.0)])
def test_binarize_grip_inference_close_only_closes_above_the_threshold_and_passes_a_grip_at_or_below_it(
    grip: float, target: float
):
    close_only = BinarizeGripInference(threshold=0.8, close_only=True)
    assert close_only.decode({obs_keys.TARGET_GRIP: grip}) == {obs_keys.TARGET_GRIP: target}


def test_binarize_grip_inference_publishes_version_1_with_the_threshold_and_the_key():
    spec = BinarizeGripInference(threshold=0.3).to_spec()
    assert spec == {NAME: 'binarize_grip_inference', VERSION: 1, ARGS: {'threshold': 0.3, 'key': obs_keys.TARGET_GRIP}}


def test_binarize_grip_inference_close_only_publishes_version_2():
    spec = BinarizeGripInference(threshold=0.8, close_only=True).to_spec()
    assert spec == {
        NAME: 'binarize_grip_inference',
        VERSION: 2,
        ARGS: {'threshold': 0.8, 'key': obs_keys.TARGET_GRIP, 'close_only': True},
    }


@pytest.mark.parametrize(
    'binarize',
    [BinarizeGripInference(threshold=0.3), BinarizeGripInference(threshold=0.8, close_only=True)],
    ids=['v1', 'v2'],
)
def test_a_client_builds_each_binarize_grip_inference_version_from_its_spec(binarize: BinarizeGripInference):
    rebuilt = from_spec(json.loads(json.dumps(binarize.to_spec())))
    assert isinstance(rebuilt, BinarizeGripInference)
    assert rebuilt.to_spec() == binarize.to_spec()
    for grip in (0.2, 0.5, 0.9):
        assert rebuilt.decode({obs_keys.TARGET_GRIP: grip}) == binarize.decode({obs_keys.TARGET_GRIP: grip})


def test_binarize_grip_inference_version_1_refuses_close_only():
    with pytest.raises(TypeError):
        from_spec({NAME: 'binarize_grip_inference', VERSION: 1, ARGS: {'close_only': True}})


def test_binarize_grip_training():
    ts = [1000, 2000]
    ep = EpisodeContainer({
        obs_keys.GRIP: DummySignal(ts, [0.3, 0.8]),
        obs_keys.TARGET_GRIP: DummySignal(ts, [0.7, 0.2]),
    })

    binarize = BinarizeGripTraining((obs_keys.GRIP, obs_keys.TARGET_GRIP))
    result = binarize.training_encoder(ep)
    grip_vals = [v for v, _ in result[obs_keys.GRIP]]
    tgt_vals = [v for v, _ in result[obs_keys.TARGET_GRIP]]
    np.testing.assert_array_equal(grip_vals, [0.0, 1.0])
    np.testing.assert_array_equal(tgt_vals, [1.0, 0.0])


def test_binarize_grip_training_respects_threshold():
    ts = [1000]
    ep = EpisodeContainer({obs_keys.GRIP: DummySignal(ts, [0.4]), obs_keys.TARGET_GRIP: DummySignal(ts, [0.4])})

    keys = (obs_keys.GRIP, obs_keys.TARGET_GRIP)
    default = BinarizeGripTraining(keys)
    result = default.training_encoder(ep)
    assert list(result[obs_keys.GRIP])[0][0] == pytest.approx(0.0)

    low = BinarizeGripTraining(keys, threshold=0.3)
    result = low.training_encoder(ep)
    assert list(result[obs_keys.GRIP])[0][0] == pytest.approx(1.0)


def test_binarize_grip_training_composed_with_action_codec():
    ts = [1000]
    joints = [np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7], dtype=np.float32)]

    ep = EpisodeContainer({
        obs_keys.TARGET_JOINTS: DummySignal(ts, joints),
        obs_keys.TARGET_GRIP: DummySignal(ts, [0.7]),
    })

    binarize = BinarizeGripTraining((obs_keys.GRIP, obs_keys.TARGET_GRIP))
    action = AbsoluteJointsAction(obs_keys.TARGET_JOINTS, obs_keys.TARGET_GRIP, num_joints=7)
    composed = binarize | action

    result = composed.training_encoder(ep)
    vec = list(result[ACTION])[0][0]
    assert vec[-1] == pytest.approx(1.0)


def test_flip_grip():
    flip = FlipGrip()

    obs = {obs_keys.GRIP: 0.2, 'other': 1.0}
    assert flip.encode(obs) == {obs_keys.GRIP: pytest.approx(0.8), 'other': 1.0}
    assert obs[obs_keys.GRIP] == 0.2  # the codec copies rather than mutates: the raw dict is the recording tap's input
    assert flip.encode({'other': 1.0}) == {'other': 1.0}

    assert flip._decode_single({obs_keys.TARGET_GRIP: 0.9}) == {obs_keys.TARGET_GRIP: pytest.approx(0.1)}
    assert flip._decode_single({'pose': 1.0}) == {'pose': 1.0}
    assert flip.decode([{obs_keys.TARGET_GRIP: 1.0}, {obs_keys.TARGET_GRIP: 0.25}]) == [
        {obs_keys.TARGET_GRIP: pytest.approx(0.0)},
        {obs_keys.TARGET_GRIP: pytest.approx(0.75)},
    ]


_LEFT, _RIGHT = (obs_keys.arm_channel(obs_keys.GRIP, arm) for arm in obs_keys.BIMANUAL_ARMS)
_TARGETS = [obs_keys.arm_channel(obs_keys.TARGET_GRIP, arm) for arm in obs_keys.BIMANUAL_ARMS]
_LEFT_COMMAND = obs_keys.arm_channel(obs_keys.ROBOT_COMMAND, obs_keys.LEFT_ARM)


def test_flip_grip_with_arms_flips_the_grip_of_each_arm():
    flip = FlipGrip(arms=obs_keys.BIMANUAL_ARMS)
    obs = {_LEFT: 0.2, _RIGHT: 1.0, obs_keys.GRIP: 0.3, obs_keys.TASK: 'fold'}
    assert flip.encode(obs) == {
        _LEFT: pytest.approx(0.8),
        _RIGHT: pytest.approx(0.0),
        obs_keys.GRIP: 0.3,
        obs_keys.TASK: 'fold',
    }
    assert obs[_LEFT] == 0.2

    decoded = flip._decode_single(dict(zip(_TARGETS, (0.9, 0.25), strict=True)))
    assert decoded == {_TARGETS[0]: pytest.approx(0.1), _TARGETS[1]: pytest.approx(0.75)}


def test_flip_grip_without_arms_leaves_the_channels_of_each_arm():
    flip = FlipGrip()
    assert flip.encode({_LEFT: 0.2, _RIGHT: 1.0}) == {_LEFT: 0.2, _RIGHT: 1.0}
    assert flip._decode_single({_TARGETS[0]: 0.9}) == {_TARGETS[0]: 0.9}


def test_flip_grip_without_arms_publishes_version_1_with_no_arguments():
    assert FlipGrip().to_spec() == {NAME: 'flip_grip', VERSION: 1}


def test_flip_grip_with_arms_publishes_version_2_with_the_arms():
    spec = FlipGrip(arms=obs_keys.BIMANUAL_ARMS).to_spec()
    assert spec == {NAME: 'flip_grip', VERSION: 2, ARGS: {'arms': ['left', 'right']}}


def test_flip_grip_with_a_commands_path_publishes_version_2_with_the_path():
    spec = FlipGrip(commands_path=('plan', 'commands')).to_spec()
    assert spec == {NAME: 'flip_grip', VERSION: 2, ARGS: {'commands_path': ['plan', 'commands']}}


def test_flip_grip_with_a_commands_path_flips_the_target_grips_of_each_command():
    flip = FlipGrip(arms=obs_keys.BIMANUAL_ARMS, commands_path=('plan', 'commands'))
    commands = [{_TARGETS[0]: 0.25, _TARGETS[1]: 1.0, _LEFT_COMMAND: 'kept'}]

    encoded = flip.encode({'plan': {'commands': commands, 'offset': 0.2}, _LEFT: 0.2, obs_keys.TASK: 'fold'})

    assert encoded == {
        'plan': {
            'commands': [{_TARGETS[0]: pytest.approx(0.75), _TARGETS[1]: pytest.approx(0.0), _LEFT_COMMAND: 'kept'}],
            'offset': 0.2,
        },
        _LEFT: pytest.approx(0.8),
        obs_keys.TASK: 'fold',
    }
    assert commands[0][_TARGETS[0]] == 0.25
    assert flip.encode({_LEFT: 0.2}) == {_LEFT: pytest.approx(0.8)}


@pytest.mark.parametrize('flip', [FlipGrip(), FlipGrip(arms=obs_keys.BIMANUAL_ARMS)], ids=['one_arm', 'two_arms'])
def test_flip_grip_without_a_commands_path_leaves_the_commands_alone(flip):
    commands = [{obs_keys.TARGET_GRIP: 0.25, _TARGETS[0]: 0.25}]
    assert flip.encode({'plan': {'commands': commands}}) == {'plan': {'commands': commands}}


@pytest.mark.parametrize(
    'flip',
    [
        FlipGrip(),
        FlipGrip(arms=obs_keys.BIMANUAL_ARMS),
        FlipGrip(commands_path=('plan', 'commands')),
        FlipGrip(arms=obs_keys.BIMANUAL_ARMS, commands_path=('plan', 0, 'commands')),
    ],
    ids=['v1', 'v2', 'v2_one_arm_commands', 'v2_two_arm_commands'],
)
def test_a_client_builds_each_flip_grip_version_from_its_spec(flip):
    rebuilt = from_spec(json.loads(json.dumps(flip.to_spec())))
    assert isinstance(rebuilt, FlipGrip)
    assert rebuilt.to_spec() == flip.to_spec()
    obs = {obs_keys.GRIP: 0.2, _LEFT: 0.2, _RIGHT: 0.6}
    assert rebuilt.encode(obs) == flip.encode(obs)


def test_flip_grip_version_1_refuses_arguments():
    with pytest.raises(TypeError):
        from_spec({NAME: 'flip_grip', VERSION: 1, ARGS: {'arms': ['left', 'right']}})


def test_an_unknown_flip_grip_version_is_refused():
    with pytest.raises(ValueError, match='Unsupported component .flip_grip. version 3; supported versions: \\[1, 2\\]'):
        from_spec({NAME: 'flip_grip', VERSION: 3})


def test_flip_grip_composed_with_obs_and_action():
    obs = StateObservationCodec(state={'observation.state': {obs_keys.GRIP: 1}})
    action = AbsolutePositionAction(obs_keys.TARGET_EE_POSE, obs_keys.TARGET_GRIP, Rotation.Representation.QUAT)
    composed = FlipGrip() | (obs & action)

    encoded = composed.encode({obs_keys.GRIP: 0.2})
    np.testing.assert_allclose(encoded['observation.state'], [0.8])

    vec = np.concatenate([[0.1, -0.2, 0.3], Rotation.identity.as_quat, [0.9]]).astype(np.float32)
    decoded = composed.decode({ACTION: vec})
    assert decoded[obs_keys.TARGET_GRIP] == pytest.approx(0.1)


def test_grip_opening_sends_the_grip_of_each_arm_as_an_opening_in_metres():
    opening = GripOpening(0.04, obs_keys.BIMANUAL_ARMS)
    obs = {_LEFT: 1.0, _RIGHT: 0.25, obs_keys.GRIP: 0.3, obs_keys.TASK: 'hand over'}
    encoded = opening.encode(obs)
    assert encoded[_LEFT] == pytest.approx(0.0)
    assert encoded[_RIGHT] == pytest.approx(0.03)
    assert encoded[obs_keys.GRIP] == 0.3
    assert obs[_LEFT] == 1.0


def test_grip_opening_turns_each_target_opening_into_a_grip_within_0_and_1():
    opening = GripOpening(0.04, obs_keys.BIMANUAL_ARMS)
    decoded = opening.decode([dict(zip(_TARGETS, (0.01, 0.045), strict=True)), {_TARGETS[0]: -0.001}])
    assert decoded == [{_TARGETS[0]: pytest.approx(0.75), _TARGETS[1]: 0.0}, {_TARGETS[0]: 1.0}]


def test_grip_opening_writes_the_recorded_grips_as_openings_for_training():
    ts = [1000, 2000]
    ep = EpisodeContainer({
        _LEFT: DummySignal(ts, [0.0, 1.0]),
        _TARGETS[0]: DummySignal(ts, [0.5, 1.0]),
        obs_keys.GRIP: DummySignal(ts, [0.3, 0.3]),
    })
    result = GripOpening(0.04, (obs_keys.LEFT_ARM,)).training_encoder(ep)
    np.testing.assert_allclose([v for v, _ in result[_LEFT]], [0.04, 0.0])
    np.testing.assert_allclose([v for v, _ in result[_TARGETS[0]]], [0.02, 0.0])
    np.testing.assert_allclose([v for v, _ in result[obs_keys.GRIP]], [0.3, 0.3])


def test_grip_opening_publishes_its_travel_and_arms():
    spec = GripOpening(0.04, obs_keys.BIMANUAL_ARMS).to_spec()
    assert spec == {NAME: 'grip_opening', VERSION: 1, ARGS: {'travel': 0.04, 'arms': list(obs_keys.BIMANUAL_ARMS)}}
