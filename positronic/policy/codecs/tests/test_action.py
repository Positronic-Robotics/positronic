import json
from typing import cast

import numpy as np
import pytest
from positronic_model_server import serialization
from positronic_model_server.spec import ARGS, NAME, component

import positronic.drivers.roboarm.command as cmd_module
from pimm.time import EMITTED_WORLD, RECEIVED_WORLD
from positronic import keys as obs_keys
from positronic.dataset.episode import EpisodeContainer
from positronic.dataset.tests.utils import DummySignal
from positronic.dataset.time import Time
from positronic.dataset.vector import RECORDED_TIME
from positronic.drivers.recording import HARNESS_WORLD
from positronic.drivers.roboarm.command import Impedance, JointDelta
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame
from positronic.geom import Rotation, Transform3D
from positronic.policy import keys as policy_keys
from positronic.policy.base import At, Step
from positronic.policy.codecs import (
    ACTION,
    CartesianDeltaAction,
    ChangeEEFrame,
    Codec,
    FlipGrip,
    JointPositionAction,
    PackFields,
    SelectObservationFields,
    SetControlMode,
    SplitActionChunk,
    StateObservationCodec,
)
from positronic.policy.codecs.action import (
    AbsoluteJointsAction,
    AbsolutePositionAction,
    IKJointsAction,
    JointDeltaAction,
)
from positronic.policy.spec import from_spec


def legacy_action(name, **args) -> Codec:
    codec = from_spec(component(name, **args))
    assert isinstance(codec, Codec)
    return codec


@pytest.mark.parametrize(
    'codec',
    [
        JointPositionAction('joints', 'grip'),
        CartesianDeltaAction(),
        AbsolutePositionAction('pose', 'grip'),
        AbsoluteJointsAction('joints', 'grip'),
        legacy_action('bimanual_joints_action'),
        legacy_action('bimanual_cartesian_action'),
        JointDeltaAction(),
    ],
)
def test_action_decoders_accept_empty_commands_without_dropping_step_outputs(codec):
    outputs = {'sample': object()}
    step = Step({}, At(123), outputs=outputs)
    assert codec.decode({}) == {}
    assert codec.decode([{}]) == [{}]
    assert codec.wrap(lambda obs: step)({}) == step


def test_joint_commands_encode_through_composition_without_changing_the_plan():
    codec = SelectObservationFields({'state': 'q'}) & JointPositionAction(
        'joints', 'grip', num_joints=2, commands_path=('plan', 'commands')
    )
    codec = from_spec(json.loads(json.dumps(codec.to_spec())))
    assert isinstance(codec, Codec)
    commands = [{obs_keys.ROBOT_COMMAND: cmd_module.JointPosition(np.array([0.1, 0.2])), obs_keys.TARGET_GRIP: 1.0}]
    plan = {'commands': commands, 'offset_sec': -0.02}
    encoded = codec.encode({'q': [0.3, 0.4], 'plan': plan, 'unselected': 'omit'})
    encoded = serialization.deserialise(serialization.serialise(encoded))
    assert set(encoded) == {'state', 'plan'}
    assert encoded['state'] == [0.3, 0.4]
    assert encoded['plan']['offset_sec'] == -0.02
    np.testing.assert_allclose(encoded['plan']['commands'][0]['joints'], [0.1, 0.2])
    np.testing.assert_array_equal(encoded['plan']['commands'][0]['grip'], [1.0])
    assert isinstance(commands[0][obs_keys.ROBOT_COMMAND], cmd_module.JointPosition)
    decoded = codec.decode(encoded['plan']['commands'])
    np.testing.assert_allclose(decoded[0][obs_keys.ROBOT_COMMAND].positions, [0.1, 0.2])
    assert decoded[0][obs_keys.TARGET_GRIP] == 1.0


def test_joint_command_path_can_select_inside_a_list_and_preserve_siblings():
    codec = JointPositionAction('joints', 'grip', num_joints=2, commands_path=('plans', 1, 'commands'))
    commands = [{obs_keys.ROBOT_COMMAND: cmd_module.JointPosition(np.array([1, 2])), obs_keys.TARGET_GRIP: 0.4}]
    plans = [{'untouched': True}, {'commands': commands}]
    encoded = codec.encode({'plans': plans})
    assert encoded['plans'][0] is plans[0]
    np.testing.assert_array_equal(encoded['plans'][1]['commands'][0]['joints'], [1, 2])
    assert plans[1]['commands'] is commands


def test_joint_command_encoding_distinguishes_empty_absent_and_malformed_input():
    codec = JointPositionAction('joints', 'grip', commands_path=('plan', 'commands'))
    assert codec.encode({}) == {}
    assert codec.encode({'plan': {'commands': []}}) == {'plan': {'commands': []}}
    with pytest.raises(KeyError):
        codec.encode({'plan': {}})
    with pytest.raises(ValueError, match='absolute joint targets'):
        codec.encode({'plan': {'commands': [{obs_keys.ROBOT_COMMAND: JointDelta(np.zeros(7))}]}})
    assert JointPositionAction('joints', 'grip').encode({'plan': {'commands': []}}) == {}


@pytest.mark.parametrize(
    'build',
    [
        lambda path: JointPositionAction('joints', 'grip', commands_path=path),
        lambda path: legacy_action('bimanual_joints_action', commands_path=path),
        lambda path: legacy_action('bimanual_cartesian_action', commands_path=path),
        lambda path: FlipGrip(commands_path=path),
        lambda path: ChangeEEFrame(EEFrame(site=GRIPPER_SITE), commands_path=path),
        lambda path: AbsoluteJointsAction('joints', 'grip', commands_path=path),
        lambda path: AbsolutePositionAction('pose', 'grip', commands_path=path),
        lambda path: CartesianDeltaAction(commands_path=path),
        lambda path: JointDeltaAction(commands_path=path),
    ],
    ids=[
        'one_arm',
        'two_arms',
        'two_arm_poses',
        'flip_grip',
        'change_ee_frame',
        'absolute_joints',
        'absolute_position',
        'cartesian_delta',
        'joint_delta',
    ],
)
@pytest.mark.parametrize('path', [[], (), ('plan', False), (0,), 'plan'])
def test_joint_command_encoding_requires_a_named_tuple_path(build, path):
    with pytest.raises(ValueError, match='commands_path'):
        build(path)


def test_joint_command_wire_path_rejects_a_string():
    with pytest.raises(ValueError, match='commands_path'):
        from_spec(component('joint_position_action', joints_key='joints', grip_key='grip', commands_path='plan'))


VECTOR_ACTION_CODECS = [
    (AbsoluteJointsAction, {'tgt_joints_key': 'joints', 'tgt_grip_key': 'grip', 'num_joints': 2}, [0.1, -0.2, 0.75]),
    (
        AbsolutePositionAction,
        {'tgt_ee_pose_key': 'pose', 'tgt_grip_key': 'grip'},
        [0.1, 0.2, 0.3, 0.5, 0.5, 0.5, 0.5, 1],
    ),
    (CartesianDeltaAction, {}, [0.01, -0.02, 0.03, 0.1, 0.0, -0.2, 0.5]),
    (JointDeltaAction, {'num_joints': 2}, [0.5, -0.25, 1.0]),
]


@pytest.mark.parametrize(('cls', 'args', 'action'), VECTOR_ACTION_CODECS, ids=lambda v: getattr(v, 'WIRE_NAME', ''))
def test_vector_action_codecs_encode_their_decoded_commands_back_to_the_model_action(cls, args, action):
    codec = from_spec(json.loads(json.dumps(cls(**args, commands_path=('plan', 'commands')).to_spec())))
    assert type(codec) is cls
    assert isinstance(codec, Codec)
    commands = codec.decode([{ACTION: np.asarray(action, dtype=np.float32)}])

    encoded = codec.encode({'plan': {'commands': commands, 'offset_sec': 0.1}, 'unselected': 'omit'})
    encoded = serialization.deserialise(serialization.serialise(encoded))

    assert set(encoded) == {'plan'}
    assert encoded['plan']['offset_sec'] == 0.1
    np.testing.assert_allclose(encoded['plan']['commands'][0][ACTION], action, rtol=1e-6, atol=1e-6)
    assert cls(**args).encode({'plan': {'commands': commands}}) == {}


@pytest.mark.parametrize(('cls', 'args', 'action'), VECTOR_ACTION_CODECS, ids=lambda v: getattr(v, 'WIRE_NAME', ''))
def test_vector_action_codecs_refuse_to_encode_another_command_type(cls, args, action):
    codec = cls(**args, commands_path=('plan', 'commands'))
    other = (
        cmd_module.CartesianPosition(Transform3D.identity)
        if cls is not AbsolutePositionAction
        else JointDelta(np.zeros(2))
    )
    with pytest.raises(ValueError, match=obs_keys.ROBOT_COMMAND):
        codec.encode({'plan': {'commands': [{obs_keys.ROBOT_COMMAND: other, obs_keys.TARGET_GRIP: 0.0}]}})


@pytest.mark.parametrize('positions', [False, True])
@pytest.mark.parametrize('timeline', [HARNESS_WORLD, RECEIVED_WORLD])
def test_training_rows_align_observations_and_commands_on_the_recording_clock(positions, timeline):
    pose = np.array([1, 2, 3, 0, 0, 0, 1], dtype=np.float32)
    target = obs_keys.TARGET_EE_POSE if positions else obs_keys.TARGET_JOINTS
    commands = [pose] * 3 if positions else [np.array([10]), np.array([20]), np.array([30])]
    episode = EpisodeContainer({
        obs_keys.JOINTS: DummySignal(
            [[90, 100, 1000], [190, 200, 2000], [290, 300, 3000]],
            [[1], [2], [3]],
            timelines=(EMITTED_WORLD, timeline, RECORDED_TIME),
        ),
        target: DummySignal(
            [[110, 110, 1000], [210, 210, 2000], [310, 310, 3000]],
            commands,
            timelines=(EMITTED_WORLD, timeline, RECORDED_TIME),
        ),
        obs_keys.TARGET_GRIP: DummySignal(
            [[110, 110, 1000], [210, 210, 2000], [310, 310, 3000]],
            [0.1, 0.2, 0.3],
            timelines=(EMITTED_WORLD, timeline, RECORDED_TIME),
        ),
    })
    observation = StateObservationCodec(state={'state': {obs_keys.JOINTS: 1}})
    action = (
        AbsolutePositionAction(target, obs_keys.TARGET_GRIP)
        if positions
        else AbsoluteJointsAction(target, obs_keys.TARGET_GRIP, num_joints=1)
    )
    encoded = (observation & action).training_encoder(episode)
    rows = encoded.time[[Time(**{timeline: ts}) for ts in (110, 160, 210, 260)]]
    np.testing.assert_array_equal(rows['state'], [[1], [1], [2], [2]])
    np.testing.assert_allclose(np.asarray(rows[ACTION])[:, -1], [0.1, 0.1, 0.2, 0.2])
    if not positions:
        np.testing.assert_array_equal(np.asarray(rows[ACTION])[:, 0], [10, 10, 20, 20])


@pytest.mark.parametrize('horizon', [0, 1, 40])
def test_packing_and_chunk_splitting_preserve_each_timestep(horizon):
    codec = SplitActionChunk() | PackFields(decode_layout={'joints': [0, 'q'], 'grip': [0, 'grip']}, squeeze_dims=1)
    codec = from_spec(json.loads(json.dumps(codec.to_spec())))
    assert isinstance(codec, Codec)
    joints = np.arange(horizon * 7, dtype=np.float32).reshape(1, horizon, 7)
    grip = np.arange(horizon, dtype=np.float64).reshape(1, horizon)
    native = ({'q': joints, 'grip': grip}, {'info': 'ignored'})
    decoded = codec.decode(serialization.deserialise(serialization.serialise(native)))
    assert len(decoded) == horizon
    for index, row in enumerate(decoded):
        np.testing.assert_array_equal(row['joints'], joints[0, index], strict=True)
        assert row['grip'] == grip[0, index]
        assert row['grip'].dtype == np.float64


@pytest.mark.parametrize('value', [{}, [], {'q': np.array(1)}, {'q': [[1, 2]]}, {1: np.ones((2, 3))}])
def test_chunk_splitting_requires_named_arrays_with_a_time_axis(value):
    with pytest.raises(ValueError):
        SplitActionChunk().decode(value)


def test_chunk_splitting_requires_equal_horizons():
    with pytest.raises(ValueError, match='share one horizon'):
        SplitActionChunk().decode({'q': np.ones((2, 7)), 'grip': np.ones((3, 1))})


def test_chunk_splitting_preserves_observations_and_training():
    codec = SplitActionChunk()
    observation = {'image': np.zeros((2, 3, 3), dtype=np.uint8)}
    episode = EpisodeContainer({}, meta={})
    assert codec.encode(observation) is observation
    assert codec.training_encoder(episode) is episode


@pytest.mark.parametrize('horizon', [0, 1, 40])
@pytest.mark.parametrize('wire_round_trip', [False, True])
def test_unpack_action_chunk_selects_fields_and_preserves_every_timestep(horizon, wire_round_trip):
    description = component(
        'unpack_action_chunk', fields={'joints': [0, 'robot.q'], 'grip': [0, 'robot/grip']}, squeeze_dims=1
    )
    codec = from_spec(json.loads(json.dumps(description)))
    assert isinstance(codec, Codec)
    joints = np.arange(horizon * 7, dtype=np.float32).reshape(1, horizon, 7)
    grip = np.arange(horizon, dtype=np.float64).reshape(1, horizon, 1)
    result = ({'robot.q': joints, 'robot/grip': grip, 'unused': np.zeros((2, 9))}, {'timing': 0.1})
    if wire_round_trip:
        result = serialization.deserialise(serialization.serialise(result))

    decoded = codec.decode(result)

    assert len(decoded) == horizon
    for index, action in enumerate(decoded):
        assert set(action) == {'joints', 'grip'}
        np.testing.assert_array_equal(action['joints'], joints[0, index])
        np.testing.assert_array_equal(action['grip'], grip[0, index])
        assert action['joints'].dtype == np.float32
        assert action['grip'].dtype == np.float64
    assert (
        codec.to_spec()
        == (
            SplitActionChunk()
            | PackFields(decode_layout={'joints': [0, 'robot.q'], 'grip': [0, 'robot/grip']}, squeeze_dims=1)
        ).to_spec()
    )


@pytest.mark.parametrize('squeeze_dims', [0, 2])
def test_unpack_action_chunk_accepts_a_root_array_and_keeps_trailing_dimensions(squeeze_dims):
    values = np.arange(24, dtype=np.float32).reshape(2, 3, 4).transpose(1, 0, 2)
    batched = values.reshape((1,) * squeeze_dims + values.shape)
    decoded = cast(
        Codec, from_spec(component('unpack_action_chunk', version=1, fields={ACTION: []}, squeeze_dims=squeeze_dims))
    ).decode(batched)

    assert len(decoded) == 3
    for action, expected in zip(decoded, values, strict=True):
        np.testing.assert_array_equal(action[ACTION], expected)
    scalar_steps = cast(
        Codec, from_spec(component('unpack_action_chunk', version=1, fields={'value': ['values']}))
    ).decode({'values': np.array([1, 2])})
    assert scalar_steps == [{'value': 1}, {'value': 2}]


@pytest.mark.parametrize('values', [np.zeros((2, 3, 7)), np.zeros((0, 3, 7)), np.zeros(1), [[1, 2, 3]]])
def test_unpack_action_chunk_requires_singleton_batch_dimensions_and_a_time_axis(values):
    with pytest.raises(ValueError, match='leading size-one dimensions|time axis'):
        cast(
            Codec, from_spec(component('unpack_action_chunk', version=1, fields={'value': []}, squeeze_dims=1))
        ).decode(values)


def test_unpack_action_chunk_requires_matching_horizons():
    codec = cast(
        Codec, from_spec(component('unpack_action_chunk', version=1, fields={'joints': ['q'], 'grip': ['grip']}))
    )
    with pytest.raises(ValueError, match='share one horizon'):
        codec.decode({'q': np.zeros((3, 7)), 'grip': np.zeros((2, 1))})


def test_unpack_action_chunk_owns_its_paths_and_requires_selected_fields():
    fields = {'value': [0, 'input']}
    codec = cast(Codec, from_spec(component('unpack_action_chunk', version=1, fields=fields)))
    fields['value'][1] = 'changed'
    description = codec.to_spec()
    description['seq'][1][ARGS]['decode_layout']['value'][1] = 'changed'

    assert codec.decode([{'input': np.array([5])}]) == [{'value': 5}]
    with pytest.raises(KeyError, match='input'):
        codec.decode([{'unselected': 1}])


@pytest.mark.parametrize('squeeze_dims', [-1, 1.5, True])
def test_unpack_action_chunk_rejects_invalid_dimensions(squeeze_dims):
    with pytest.raises(ValueError, match='squeeze_dims'):
        cast(
            Codec,
            from_spec(component('unpack_action_chunk', version=1, fields={'value': []}, squeeze_dims=squeeze_dims)),
        )


@pytest.mark.parametrize(
    'fields', [{}, {'value': 'q'}, {'value': {'q': 0}}, {'value': [False]}, {'value': [0.5]}, {1: ['q']}]
)
def test_unpack_action_chunk_rejects_invalid_field_paths(fields):
    with pytest.raises(ValueError):
        from_spec({'name': 'unpack_action_chunk', 'version': 1, ARGS: {'fields': fields}})


def test_unpack_action_chunk_preserves_observations_and_training_columns():
    codec = cast(Codec, from_spec(component('unpack_action_chunk', version=1, fields={'value': ['prediction']})))
    observation = {'image': np.zeros((2, 3, 3), dtype=np.uint8), 'state': np.zeros(7)}
    episode = EpisodeContainer({'value': DummySignal([0], [1])}, meta={'label': 'test'})

    assert codec.encode(observation) is observation
    assert codec.training_encoder(episode) is episode
    assert codec.meta() == {}


@pytest.mark.parametrize('num_joints', [6, 7])
def test_joint_position_action_preserves_values_and_does_not_threshold_grip(num_joints):
    codec = JointPositionAction('prediction.joints', 'prediction.grip', num_joints)
    restored = from_spec(json.loads(json.dumps(codec.to_spec())))
    assert isinstance(restored, JointPositionAction)
    positions = np.arange(num_joints, dtype=np.float32)
    decoded = restored.decode({'prediction.joints': positions, 'prediction.grip': np.array([0.25])})
    np.testing.assert_array_equal(decoded[obs_keys.ROBOT_COMMAND].positions, positions)
    assert decoded[obs_keys.ROBOT_COMMAND].positions.dtype == positions.dtype
    assert decoded[obs_keys.ROBOT_COMMAND].mode is None
    assert decoded[obs_keys.TARGET_GRIP] == 0.25


@pytest.mark.parametrize('joints, grip', [(np.zeros(6), [0]), (np.zeros(7), [0, 1])])
def test_joint_position_action_requires_the_configured_joint_count_and_one_grip(joints, grip):
    with pytest.raises(ValueError):
        JointPositionAction('q', 'g').decode({'q': joints, 'g': grip})


def test_cartesian_delta_action_uses_physical_units_and_live_pose():
    decoded = CartesianDeltaAction().decode({ACTION: [0.1, -0.2, 0.3, 0.0, 0.0, np.pi / 2, 0.25]})
    command = decoded[obs_keys.ROBOT_COMMAND]
    assert isinstance(command, cmd_module.CartesianDelta)
    assert command.mode is None
    assert decoded[obs_keys.TARGET_GRIP] == 0.25
    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    for position in ([1, 2, 3], [4, 5, 6]):
        current = Transform3D(translation=position, rotation=Rotation.from_rotvec(np.array([np.pi / 2, 0, 0])))
        target = command.apply(current)
        np.testing.assert_allclose(target.translation, np.asarray(position) + [0.1, -0.2, 0.3])
        np.testing.assert_allclose(
            target.rotation.as_rotation_matrix, turn @ current.rotation.as_rotation_matrix, atol=1e-12
        )


def test_cartesian_delta_action_spec_decodes_a_chunk_with_a_custom_key():
    decoder = (
        CartesianDeltaAction(action_key='prediction')
        | SplitActionChunk()
        | PackFields(decode_layout={'prediction': ['actions']})
    )
    restored = from_spec(json.loads(json.dumps(decoder.to_spec())))
    assert isinstance(restored, Codec)
    predictions = np.array([[3, -3, 1, 0, 0, 1, 0.25], [-3, 3, -1, 0, 1, 0, 0.75]], dtype=np.float32)
    original = predictions.copy()
    decoded = restored.decode({'actions': predictions})

    assert len(decoded) == 2
    for action, position, rotvec, grip in zip(
        decoded, [[3, -3, 1], [-3, 3, -1]], [[0, 0, 1], [0, 1, 0]], [0.25, 0.75], strict=True
    ):
        command = action[obs_keys.ROBOT_COMMAND]
        assert isinstance(command, cmd_module.CartesianDelta)
        np.testing.assert_allclose(command.delta.translation, position)
        np.testing.assert_allclose(
            command.delta.rotation.as_rotation_matrix, Rotation.from_rotvec(np.asarray(rotvec)).as_rotation_matrix
        )
        assert action[obs_keys.TARGET_GRIP] == grip
    np.testing.assert_array_equal(predictions, original)


@pytest.mark.parametrize('rotation_rep', list(Rotation.Representation))
def test_cartesian_delta_action_preserves_the_selected_rotation_format_through_json(rotation_rep):
    expected = Transform3D([0.1, -0.2, 0.3], Rotation.from_rotvec(np.array([0.3, -0.6, 0.8])))
    codec = CartesianDeltaAction(rotation_rep=rotation_rep.value)
    description = json.loads(json.dumps(codec.to_spec()))
    assert description[ARGS]['rotation_rep'] == rotation_rep.value
    restored = from_spec(description)
    assert isinstance(restored, CartesianDeltaAction)
    assert restored.to_spec() == description
    prediction = np.concatenate([expected.as_vector(rotation_rep), [0.25]])

    decoded = restored.decode({ACTION: prediction})

    command = decoded[obs_keys.ROBOT_COMMAND]
    assert isinstance(command, cmd_module.CartesianDelta)
    np.testing.assert_allclose(command.delta.as_matrix, expected.as_matrix, atol=1e-12)
    assert decoded[obs_keys.TARGET_GRIP] == 0.25


@pytest.mark.parametrize('rotation_rep', list(Rotation.Representation))
def test_cartesian_delta_action_requires_the_selected_rotation_width(rotation_rep):
    codec = CartesianDeltaAction(rotation_rep=rotation_rep.value)
    size = 4 + rotation_rep.size
    for action in (np.zeros(size - 1), np.zeros(size + 1), np.zeros((1, size)), np.zeros((size, 1))):
        with pytest.raises(ValueError, match='shape'):
            codec.decode({ACTION: action})


def test_cartesian_delta_action_rejects_an_unknown_rotation_format():
    with pytest.raises(ValueError):
        from_spec(component('cartesian_delta_action', rotation_rep='unknown'))


def test_absolute_position_action_encode_decode_quat():
    ts = [1000, 2000]
    q = [Rotation.identity for _ in ts]
    t = [np.array([0.1, -0.2, 0.3], dtype=np.float32) for _ in ts]
    g = [0.5, 0.6]

    pose = [np.concatenate([t[i], q[i].as_quat]).astype(np.float32) for i in range(len(ts))]

    ep = EpisodeContainer({obs_keys.TARGET_EE_POSE: DummySignal(ts, pose), obs_keys.TARGET_GRIP: DummySignal(ts, g)})

    act = AbsolutePositionAction(obs_keys.TARGET_EE_POSE, obs_keys.TARGET_GRIP, Rotation.Representation.QUAT)
    sig = act._encode_episode(ep)
    vec = list(sig)[0][0]
    assert vec.shape == (8,)  # 4 quat + 3 trans + 1 grip
    assert vec.dtype == np.float32

    decoded = act._decode_single({ACTION: vec})
    command = decoded[obs_keys.ROBOT_COMMAND]
    target_grip = decoded[obs_keys.TARGET_GRIP]
    assert isinstance(command, cmd_module.CartesianPosition)
    np.testing.assert_allclose(command.pose.translation, t[0], atol=1e-6)
    np.testing.assert_allclose(command.pose.rotation.as_quat, q[0].as_quat, atol=1e-6)
    assert np.isclose(target_grip, g[0])


@pytest.mark.parametrize('joints, grip', [([0.0] * 6 + [np.inf], [0.5]), ([0.0] * 7, [np.nan])], ids=['joint', 'grip'])
def test_joint_position_action_refuses_a_value_that_is_not_finite(joints: list[float], grip: list[float]):
    with pytest.raises(ValueError, match='finite'):
        JointPositionAction('q', 'g').decode({'q': np.array(joints), 'g': grip})


@pytest.mark.parametrize('index', [0, 7], ids=['joint', 'grip'])
def test_absolute_joints_action_refuses_a_value_that_is_not_finite(index: int):
    vector = np.zeros(8, dtype=np.float32)
    vector[index] = np.nan
    with pytest.raises(ValueError, match='finite'):
        AbsoluteJointsAction(obs_keys.TARGET_JOINTS, obs_keys.TARGET_GRIP, num_joints=7).decode({ACTION: vector})


def test_absolute_joints_action_encode_decode():
    ts = [1000, 2000]
    joints = [np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7], dtype=np.float32) for _ in ts]
    g = [0.5, 0.6]

    ep = EpisodeContainer({obs_keys.TARGET_JOINTS: DummySignal(ts, joints), obs_keys.TARGET_GRIP: DummySignal(ts, g)})

    act = AbsoluteJointsAction(obs_keys.TARGET_JOINTS, obs_keys.TARGET_GRIP, num_joints=7)
    sig = act._encode_episode(ep)
    vec = list(sig)[0][0]
    assert vec.shape == (8,)  # 7 joints + 1 grip
    assert vec.dtype == np.float32

    decoded = act._decode_single({ACTION: vec})
    command = decoded[obs_keys.ROBOT_COMMAND]
    target_grip = decoded[obs_keys.TARGET_GRIP]
    assert isinstance(command, cmd_module.JointPosition)
    np.testing.assert_allclose(command.positions, joints[0], atol=1e-6)
    assert np.isclose(target_grip, g[0])


@pytest.mark.parametrize('action', [AbsolutePositionAction, AbsoluteJointsAction])
def test_channel_suffix_names_the_action_command_and_grip(action):
    description = action(channel_suffix='hand.index').to_spec()
    assert description[ARGS]['channel_suffix'] == 'hand.index'
    codec = from_spec(description)
    assert isinstance(codec, Codec)
    commands = codec.decode({'action.hand.index': np.array([1, 2, 3, 1, 0, 0, 0, 0.5])})
    assert commands.keys() == {'robot_command.hand.index', 'target_grip.hand.index'}


@pytest.mark.parametrize(
    ('action', 'args', 'prediction'), VECTOR_ACTION_CODECS, ids=lambda v: getattr(v, 'WIRE_NAME', '')
)
@pytest.mark.parametrize('nested', [False, True])
def test_named_arm_fields_are_independent_in_commands_and_the_rtc_prefix(action, args, prediction, nested):
    left_arm, right_arm = (
        action(**args, channel_suffix=arm, commands_path=RTC_PREFIX_PATH) for arm in obs_keys.BIMANUAL_ARMS
    )
    if nested:
        left_arm = SelectObservationFields({}) & (PackFields() | left_arm)
    codec = left_arm & right_arm
    codec = from_spec(codec.to_spec())
    assert isinstance(codec, Codec)
    left, right = (obs_keys.arm_channel(ACTION, arm) for arm in obs_keys.BIMANUAL_ARMS)
    vector = np.array(prediction, dtype=np.float32)
    predictions = [{left: vector}, {right: vector}, {left: vector, right: vector}, {}]
    commands = codec.decode(predictions)
    assert set(commands[0]) == {LEFT_COMMAND, LEFT_GRIP}
    assert set(commands[1]) == {RIGHT_COMMAND, RIGHT_GRIP}
    prefix = {policy_keys.RTC.PREFIX_ACTIONS: commands}
    encoded_prefix = codec.encode({policy_keys.RTC.ACTION_PREFIX: prefix})[policy_keys.RTC.ACTION_PREFIX]
    for expected, encoded in zip(predictions, encoded_prefix[policy_keys.RTC.PREFIX_ACTIONS], strict=True):
        assert encoded.keys() == expected.keys()
        for key in expected:
            np.testing.assert_allclose(encoded[key], expected[key])


def test_named_joint_commands_keep_explicit_model_fields_in_sparse_prefixes():
    left, right = (
        JointPositionAction(f'q_{arm}', f'g_{arm}', 2, channel_suffix=arm, commands_path=('plan',))
        for arm in obs_keys.BIMANUAL_ARMS
    )
    codec = from_spec((left & right).to_spec())
    assert isinstance(codec, Codec)
    rows = [{'q_left': [1, 2], 'g_left': [0.25]}, {'q_right': [3, 4], 'g_right': [0.75]}, {}]
    commands = codec.decode(rows)
    assert [set(row) for row in commands] == [{LEFT_COMMAND, LEFT_GRIP}, {RIGHT_COMMAND, RIGHT_GRIP}, set()]
    for encoded, expected in zip(codec.encode({'plan': commands})['plan'], rows, strict=True):
        assert encoded.keys() == expected.keys()
        for key in expected:
            np.testing.assert_array_equal(encoded[key], expected[key])
    with pytest.raises(KeyError, match='g_left'):
        codec.decode({'q_left': [1, 2]})


def test_cartesian_delta_keeps_an_explicit_model_key_with_a_robot_channel_suffix():
    codec = from_spec(
        CartesianDeltaAction(action_key='delta', channel_suffix='hand.index', commands_path=('plan',)).to_spec()
    )
    assert isinstance(codec, Codec)
    delta = np.array([0.1, 0.2, 0.3, 0, 0, 0, 0.5], dtype=np.float32)
    commands = codec.decode({'delta': delta})
    assert set(commands) == {'robot_command.hand.index', 'target_grip.hand.index'}
    (row,) = codec.encode({'plan': [commands]})['plan']
    assert set(row) == {'delta'}
    np.testing.assert_allclose(row['delta'], delta)


def test_named_joint_actions_train_on_each_arms_recorded_target():
    times = [1000]
    episode = EpisodeContainer({
        LEFT_COMMAND + obs_keys.JOINT_TARGETS_SUFFIX: DummySignal(times, [np.array([1, 2])]),
        RIGHT_COMMAND + obs_keys.JOINT_TARGETS_SUFFIX: DummySignal(times, [np.array([3, 4])]),
        LEFT_GRIP: DummySignal(times, [0.25]),
        RIGHT_GRIP: DummySignal(times, [0.75]),
    })
    left, right = (AbsoluteJointsAction(channel_suffix=arm, num_joints=2) for arm in obs_keys.BIMANUAL_ARMS)
    encoded = (left & right).training_encoder(episode)
    for arm, expected in zip(obs_keys.BIMANUAL_ARMS, ([1, 2, 0.25], [3, 4, 0.75]), strict=True):
        action = list(encoded[obs_keys.arm_channel(ACTION, arm)])[0][0]
        np.testing.assert_array_equal(action, np.array(expected, dtype=np.float32), strict=True)


def test_bimanual_joints_action_splits_into_per_arm_joint_commands_and_grip_targets():
    vector = np.concatenate([np.arange(6), [1.0], np.arange(6, 12), [0.25]]).astype(np.float32)

    decoded = legacy_action('bimanual_joints_action').decode({ACTION: vector})

    left, right = (
        decoded[obs_keys.arm_channel(obs_keys.ROBOT_COMMAND, obs_keys.LEFT_ARM)],
        decoded[obs_keys.arm_channel(obs_keys.ROBOT_COMMAND, obs_keys.RIGHT_ARM)],
    )
    assert isinstance(left, cmd_module.JointPosition) and isinstance(right, cmd_module.JointPosition)
    np.testing.assert_array_equal(left.positions, np.arange(6))
    np.testing.assert_array_equal(right.positions, np.arange(6, 12))
    assert decoded[obs_keys.arm_channel(obs_keys.TARGET_GRIP, obs_keys.LEFT_ARM)] == pytest.approx(1.0)
    assert decoded[obs_keys.arm_channel(obs_keys.TARGET_GRIP, obs_keys.RIGHT_ARM)] == pytest.approx(0.25)


def test_bimanual_joints_action_of_the_wrong_width_is_refused():
    with pytest.raises(ValueError, match='14-D'):
        legacy_action('bimanual_joints_action').decode({ACTION: np.zeros(8, dtype=np.float32)})


LEFT_COMMAND, RIGHT_COMMAND = (obs_keys.arm_channel(obs_keys.ROBOT_COMMAND, arm) for arm in obs_keys.BIMANUAL_ARMS)
LEFT_GRIP, RIGHT_GRIP = (obs_keys.arm_channel(obs_keys.TARGET_GRIP, arm) for arm in obs_keys.BIMANUAL_ARMS)
RTC_PREFIX_PATH = (policy_keys.RTC.ACTION_PREFIX, policy_keys.RTC.PREFIX_ACTIONS)


def two_arm_command(left, left_grip, right, right_grip):
    return {
        LEFT_COMMAND: cmd_module.JointPosition(np.asarray(left, dtype=np.float32)),
        LEFT_GRIP: left_grip,
        RIGHT_COMMAND: cmd_module.JointPosition(np.asarray(right, dtype=np.float32)),
        RIGHT_GRIP: right_grip,
    }


@pytest.mark.parametrize('commands_path', [None, RTC_PREFIX_PATH])
def test_bimanual_joints_action_restores_from_its_wire_spec(commands_path):
    description = component('bimanual_joints_action', num_joints=2, commands_path=commands_path)

    restored = from_spec(description)

    assert isinstance(restored, Codec)
    assert restored.to_spec()[NAME] == description[NAME]
    assert from_spec(restored.to_spec()).to_spec() == restored.to_spec()
    decoded = restored.decode({ACTION: np.array([1, 2, 0.5, 3, 4, 0.0], dtype=np.float32)})
    np.testing.assert_array_equal(decoded[RIGHT_COMMAND].positions, [3, 4])


LEFT_POSE = Transform3D(np.array([0.3, 0.2, 0.4]), Rotation.from_quat([0.0, 1.0, 0.0, 0.0]))
RIGHT_POSE = Transform3D(np.array([0.3, -0.2, 0.5]), Rotation.identity)
TWO_ARM_POSE_ACTION = np.concatenate([
    LEFT_POSE.as_vector(Rotation.Representation.QUAT),
    [1.0],
    RIGHT_POSE.as_vector(Rotation.Representation.QUAT),
    [0.25],
]).astype(np.float32)


def test_bimanual_cartesian_action_splits_into_per_arm_pose_commands_and_grip_targets():
    decoded = legacy_action('bimanual_cartesian_action').decode({ACTION: TWO_ARM_POSE_ACTION})

    for channel, pose in ((LEFT_COMMAND, LEFT_POSE), (RIGHT_COMMAND, RIGHT_POSE)):
        assert isinstance(decoded[channel], cmd_module.CartesianPosition)
        np.testing.assert_allclose(decoded[channel].pose.translation, pose.translation, atol=1e-6)
        np.testing.assert_allclose(decoded[channel].pose.rotation.as_quat, pose.rotation.as_quat, atol=1e-6)
    assert decoded[LEFT_GRIP] == pytest.approx(1.0)
    assert decoded[RIGHT_GRIP] == pytest.approx(0.25)


def test_bimanual_cartesian_action_of_the_wrong_width_is_refused():
    with pytest.raises(ValueError, match='16-D'):
        legacy_action('bimanual_cartesian_action').decode({ACTION: np.zeros(8, dtype=np.float32)})


@pytest.mark.parametrize('commands_path', [None, RTC_PREFIX_PATH])
def test_bimanual_cartesian_action_restores_from_its_wire_spec_and_encodes_what_it_decodes(commands_path):
    description = component('bimanual_cartesian_action', commands_path=commands_path)

    restored = from_spec(description)

    assert isinstance(restored, Codec)
    assert restored.to_spec()[NAME] == description[NAME]
    assert from_spec(restored.to_spec()).to_spec() == restored.to_spec()
    decoded = restored.decode({ACTION: TWO_ARM_POSE_ACTION})
    encoded = legacy_action('bimanual_cartesian_action', commands_path=('plan',)).encode({'plan': [decoded]})
    np.testing.assert_allclose(encoded['plan'][0][ACTION], TWO_ARM_POSE_ACTION, atol=1e-6)


def test_bimanual_cartesian_action_refuses_to_encode_a_joint_target():
    commands = [two_arm_command([1, 2], 0.0, [3, 4], 1.0)]
    with pytest.raises(ValueError, match='absolute Cartesian targets'):
        legacy_action('bimanual_cartesian_action', commands_path=('plan',)).encode({'plan': commands})


def test_a_declared_two_arm_stack_decodes_a_chunk_into_commands_for_each_arm():
    stack = (
        FlipGrip(arms=obs_keys.BIMANUAL_ARMS)
        | legacy_action('bimanual_joints_action')
        | SplitActionChunk()
        | PackFields(decode_layout={ACTION: ['actions']})
    )
    restored = from_spec(json.loads(json.dumps(stack.to_spec())))
    assert isinstance(restored, Codec)
    chunk = np.stack([np.concatenate([np.full(6, step), [0.75], np.full(6, -step), [0.0]]) for step in range(3)])

    decoded = restored.decode({'actions': chunk.astype(np.float32)})

    assert len(decoded) == 3
    for step, action in enumerate(decoded):
        assert isinstance(action[LEFT_COMMAND], cmd_module.JointPosition)
        np.testing.assert_array_equal(action[LEFT_COMMAND].positions, np.full(6, step))
        np.testing.assert_array_equal(action[RIGHT_COMMAND].positions, np.full(6, -step))
        assert action[LEFT_GRIP] == pytest.approx(0.25)
        assert action[RIGHT_GRIP] == pytest.approx(1.0)


def test_bimanual_joints_action_encodes_the_executed_commands_as_model_actions():
    codec = legacy_action('bimanual_joints_action', num_joints=2, commands_path=RTC_PREFIX_PATH)
    commands = [two_arm_command([1, 2], 0.25, [3, 4], 1.0), two_arm_command([5, 6], 0.0, [7, 8], 0.5)]
    prefix = {policy_keys.RTC.PREFIX_ACTIONS: commands, policy_keys.RTC.CHUNK_OFFSET_SEC: 0.2}

    encoded = codec.encode({policy_keys.RTC.ACTION_PREFIX: prefix, 'unselected': 'omit'})
    encoded = serialization.deserialise(serialization.serialise(encoded))

    assert set(encoded) == {policy_keys.RTC.ACTION_PREFIX}
    assert encoded[policy_keys.RTC.ACTION_PREFIX][policy_keys.RTC.CHUNK_OFFSET_SEC] == 0.2
    actions = encoded[policy_keys.RTC.ACTION_PREFIX][policy_keys.RTC.PREFIX_ACTIONS]
    np.testing.assert_array_equal(actions[0][ACTION], [1, 2, 0.25, 3, 4, 1.0])
    np.testing.assert_array_equal(actions[1][ACTION], [5, 6, 0.0, 7, 8, 0.5])
    assert actions[0][ACTION].dtype == np.float32
    assert prefix[policy_keys.RTC.PREFIX_ACTIONS] is commands
    decoded = codec.decode(actions)
    for original, restored in zip(commands, decoded, strict=True):
        for channel in (LEFT_COMMAND, RIGHT_COMMAND):
            np.testing.assert_array_equal(restored[channel].positions, original[channel].positions)
        assert restored[LEFT_GRIP] == original[LEFT_GRIP]
        assert restored[RIGHT_GRIP] == original[RIGHT_GRIP]


@pytest.mark.parametrize(
    ('stack', 'predicted'),
    [
        (
            FlipGrip(commands_path=RTC_PREFIX_PATH)
            | JointPositionAction('joints', 'grip', num_joints=2, commands_path=RTC_PREFIX_PATH),
            [
                {'joints': np.array([1, 2], dtype=np.float32), 'grip': np.array([0.8], dtype=np.float32)},
                {'joints': np.array([3, 4], dtype=np.float32), 'grip': np.array([0.0], dtype=np.float32)},
            ],
        ),
        (
            FlipGrip(arms=obs_keys.BIMANUAL_ARMS, commands_path=RTC_PREFIX_PATH)
            | legacy_action('bimanual_joints_action', num_joints=2, commands_path=RTC_PREFIX_PATH),
            [
                {ACTION: np.array([1, 2, 0.8, 3, 4, 0.1], dtype=np.float32)},
                {ACTION: np.array([5, 6, 0.0, 7, 8, 1.0], dtype=np.float32)},
            ],
        ),
    ],
    ids=['one_arm', 'two_arms'],
)
def test_a_flip_grip_stack_sends_the_rtc_prefix_back_as_the_model_predicted_it(stack, predicted):
    played = [stack.decode(prediction) for prediction in predicted]
    grips = [dict(command) for command in played]

    encoded = stack.encode({policy_keys.RTC.ACTION_PREFIX: {policy_keys.RTC.PREFIX_ACTIONS: played}})

    sent = encoded[policy_keys.RTC.ACTION_PREFIX][policy_keys.RTC.PREFIX_ACTIONS]
    for model_values, prediction in zip(sent, predicted, strict=True):
        assert set(model_values) == set(prediction)
        for name, value in prediction.items():
            np.testing.assert_allclose(model_values[name], value, atol=1e-6)
    assert played == grips


def test_bimanual_command_encoding_distinguishes_empty_absent_and_malformed_input():
    codec = legacy_action('bimanual_joints_action', num_joints=2, commands_path=['plan', 'commands'])
    assert legacy_action('bimanual_joints_action').encode({'plan': {'commands': []}}) == {}
    assert codec.encode({}) == {}
    assert codec.encode({'plan': {'commands': []}}) == {'plan': {'commands': []}}
    with pytest.raises(KeyError):
        codec.encode({'plan': {'commands': [{LEFT_COMMAND: cmd_module.JointPosition(np.zeros(2)), LEFT_GRIP: 0.0}]}})
    delta = {**two_arm_command([0, 0], 0.0, [0, 0], 0.0), RIGHT_COMMAND: JointDelta(np.zeros(2))}
    with pytest.raises(ValueError, match='absolute joint targets'):
        codec.encode({'plan': {'commands': [delta]}})


IMPEDANCE = Impedance(kq=(40.0,) * 7, kqd=(4.0,) * 7, kx=(750.0,) * 6, kxd=(37.0,) * 6)


class TestSetControlMode:
    def test_wire_description_restores_the_control_mode(self):
        restored = from_spec(json.loads(json.dumps(SetControlMode(IMPEDANCE).to_spec())))
        assert isinstance(restored, SetControlMode)
        decoded = restored.decode({obs_keys.ROBOT_COMMAND: JointDelta(velocities=np.zeros(7))})
        assert decoded[obs_keys.ROBOT_COMMAND].mode == IMPEDANCE

    def test_rejects_a_command_as_the_control_mode(self):
        with pytest.raises(ValueError, match='control mode'):
            SetControlMode(cmd_module.to_wire(cmd_module.JointPosition(np.zeros(7))))

    def test_every_command_in_a_chunk_carries_the_mode(self):
        chunk = [
            {obs_keys.ROBOT_COMMAND: JointDelta(velocities=np.zeros(7))},
            {obs_keys.ROBOT_COMMAND: JointDelta(velocities=np.ones(7))},
            {obs_keys.TARGET_GRIP: 0.5},
        ]
        decoded = SetControlMode(IMPEDANCE).decode(chunk)
        assert isinstance(decoded, list)
        for action in decoded[:2]:
            assert isinstance(action, dict)
            assert action[obs_keys.ROBOT_COMMAND].mode == IMPEDANCE
        assert obs_keys.ROBOT_COMMAND not in decoded[2]

    def test_a_single_action_carries_the_mode(self):
        decoded = SetControlMode(IMPEDANCE).decode({obs_keys.ROBOT_COMMAND: JointDelta(velocities=np.zeros(7))})
        assert isinstance(decoded, dict)
        assert decoded[obs_keys.ROBOT_COMMAND].mode == IMPEDANCE

    def test_every_arm_channel_is_stamped(self):
        """A bimanual action names a channel per arm, and both execute under the mode."""
        action = {
            f'{obs_keys.ROBOT_COMMAND}.left': JointDelta(velocities=np.zeros(7)),
            f'{obs_keys.ROBOT_COMMAND}.right': JointDelta(velocities=np.ones(7)),
            obs_keys.TARGET_JOINTS: np.zeros(7),  # in the command family by name, but a vector
            obs_keys.TARGET_GRIP: 0.5,
        }
        decoded = SetControlMode(IMPEDANCE).decode(action)
        assert isinstance(decoded, dict)
        assert decoded[f'{obs_keys.ROBOT_COMMAND}.left'].mode == IMPEDANCE
        assert decoded[f'{obs_keys.ROBOT_COMMAND}.right'].mode == IMPEDANCE
        np.testing.assert_array_equal(decoded[obs_keys.TARGET_JOINTS], np.zeros(7))


def test_non_deliverable_codec_is_rejected():
    with pytest.raises(NotImplementedError, match='IKJointsAction'):
        IKJointsAction(solver_cls=None).to_spec()
