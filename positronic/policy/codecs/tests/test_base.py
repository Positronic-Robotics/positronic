import operator
from collections.abc import Callable
from unittest.mock import Mock

import numpy as np
import pytest
from positronic_model_server import serialization

from positronic import keys as obs_keys
from positronic.cfg.codecs import compose, image_observation
from positronic.dataset.episode import EpisodeContainer
from positronic.dataset.tests.utils import DummySignal
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame, parse_ee_frames
from positronic.geom import Rotation, Transform3D
from positronic.policy import PolicyEnd, spec
from positronic.policy.base import At, Capabilities, Obs, Processor, Runtime, Signature, Step, UnmetNeeds, prepare
from positronic.policy.codecs import (
    ACTION,
    LEROBOT_FEATURES,
    BinarizeGripInference,
    BinarizeGripTraining,
    ChangeEEFrame,
    Codec,
    EndCommand,
    FlipGrip,
    Metadata,
    PackFields,
    PolicyCommandError,
    RenameObservationFields,
    SelectObservationFields,
    SplitActionChunk,
)
from positronic.policy.codecs.action import AbsoluteJointsAction, AbsolutePositionAction
from positronic.policy.codecs.observation import StateObservationCodec
from positronic.policy.needs import Needs, needs_entry, stated_needs
from positronic.utils.lazy import LazyDict, OverlayMapping


class _TaggingCodec(Codec):
    def __init__(self, tag):
        self._tag = tag

    def encode(self, data):
        return {**data, f'encoded_by_{self._tag}': True}


def test_codec_composition():
    left = _TaggingCodec('left')
    right = _TaggingCodec('right')
    composed = left | right

    result = composed.encode({})
    assert result['encoded_by_left'] is True
    assert result['encoded_by_right'] is True


def test_composed_training_encoder_uses_parallel():
    """``metadata | (obs & action)`` training encoder produces only derived keys, no originals."""
    ts = [1000, 2000]
    joints = [np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7], dtype=np.float32) for _ in ts]
    grip = [0.5, 0.6]
    img = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in ts]

    ep = EpisodeContainer({
        obs_keys.JOINTS: DummySignal(ts, joints),
        obs_keys.GRIP: DummySignal(ts, grip),
        obs_keys.TARGET_JOINTS: DummySignal(ts, joints),
        obs_keys.TARGET_GRIP: DummySignal(ts, grip),
        obs_keys.WRIST_IMAGE: DummySignal(ts, img),
        obs_keys.EXTERIOR_IMAGE: DummySignal(ts, img),
        obs_keys.TASK: 'test',
    })

    obs = StateObservationCodec(
        state={'observation.state': {obs_keys.JOINTS: 7, obs_keys.GRIP: 1}}
    ) & image_observation(images={'observation.images.left': (obs_keys.WRIST_IMAGE, (4, 4))})
    action = AbsoluteJointsAction(obs_keys.TARGET_JOINTS, obs_keys.TARGET_GRIP, num_joints=7)
    metadata = Metadata({'action_fps': 15.0})
    composed = metadata | (obs & action)

    encoder = composed.training_encoder
    result = encoder(ep)

    assert 'observation.state' in result
    assert 'observation.images.left' in result

    # Action codec's derived key — must be accessible (reads target_grip from base episode)
    assert ACTION in result
    vec = list(result[ACTION])[0][0]
    assert vec.shape == (8,)
    np.testing.assert_allclose(vec[:7], joints[0], atol=1e-6)
    np.testing.assert_allclose(vec[7], grip[0], atol=1e-6)

    # Original episode keys should NOT appear (no Identity pass-through)
    assert obs_keys.TARGET_GRIP not in result
    assert obs_keys.TARGET_JOINTS not in result

    assert encoder.meta.get('action_fps') == 15.0
    assert LEROBOT_FEATURES in encoder.meta


def test_parallel_codec_encode_merges_outputs():
    """``obs & action`` encode produces only obs keys (action returns {})."""
    obs = StateObservationCodec(state={'observation.state': {'a': 1}})
    action = AbsolutePositionAction('x', 'y')
    composed = obs & action
    result = composed.encode({'a': 1.0})
    assert 'observation.state' in result
    assert set(result.keys()) == {'observation.state'}


def test_parallel_codec_decode_merges_outputs():
    """``obs & action`` decode produces only action-decoded keys (obs returns {})."""
    obs = StateObservationCodec(state={'observation.state': {'a': 1}})
    action = AbsolutePositionAction('x', 'y')
    composed = obs & action

    raw_action = np.zeros(8, dtype=np.float32)
    raw_action[:4] = Rotation.identity.as_quat  # valid quaternion
    raw_action[4:7] = [0.1, 0.2, 0.3]
    raw_action[7] = 0.5
    result = composed.decode({ACTION: raw_action})
    assert isinstance(result, dict)
    assert obs_keys.ROBOT_COMMAND in result
    assert obs_keys.TARGET_GRIP in result
    assert ACTION not in result


def test_parallel_merge_is_symmetric_for_nested_fields_and_timestep_lists():
    layouts = ({'prefix': ['left']}, {'prefix': ['right']})
    left, right = (PackFields(encode_layout=layout, decode_layout=layout) for layout in layouts)
    data = {
        'left': {'offset': 0.2, 'actions': [{'x': 1}, {}]},
        'right': {'offset': 0.2, 'actions': [{'y': 2}, {'y': 3}]},
    }
    for codec in (left & right, right & left):
        expected = {'prefix': {'offset': 0.2, 'actions': [{'x': 1, 'y': 2}, {'y': 3}]}}
        assert codec.encode(data) == codec.decode(data) == expected
    assert data['left']['actions'] == [{'x': 1}, {}]


def test_parallel_merge_accepts_exact_arrays_and_reports_the_conflicting_path():
    layouts = ({'steps': ['left']}, {'steps': ['right']})
    left, right = (PackFields(encode_layout=layout, decode_layout=layout) for layout in layouts)
    vector = np.array([1, 2], dtype=np.float32)
    data = {'left': [{'q': vector}], 'right': [{'q': vector.copy()}]}
    for codec in (left & right, right & left):
        for convert in (codec.encode, codec.decode):
            result = convert(data)
            assert isinstance(result, dict)
            np.testing.assert_array_equal(result['steps'][0]['q'], vector, strict=True)
            for different in (vector + 1, vector.astype(np.float64), vector.reshape(1, 2), vector.tolist()):
                with pytest.raises(ValueError, match=r"output\['steps'\]\[0\]\['q'\]"):
                    convert({**data, 'right': [{'q': different}]})


def test_parallel_decoders_see_the_original_grip_in_both_orders():
    binarize = BinarizeGripInference(key='grip')
    forward = PackFields()
    for codec in (binarize & forward, forward & binarize):
        inputs = {'grip': 0.7}
        with pytest.raises(ValueError, match='grip'):
            codec.decode(inputs)
        assert inputs == {'grip': 0.7}


@pytest.mark.parametrize('action', [AbsoluteJointsAction, AbsolutePositionAction])
def test_parallel_decoders_require_exactly_equal_targets_for_the_same_arm(action):
    left = action() | PackFields(decode_layout={ACTION: ['left']})
    right = action() | PackFields(decode_layout={ACTION: ['right']})
    vector = np.array([0.1, 0.2, 0.3, 1, 0, 0, 0, 0.5])
    different = vector.copy()
    different[0] += 1e-9
    for codec in (left & right, right & left):
        assert codec.decode({'left': vector, 'right': vector.copy()})[obs_keys.TARGET_GRIP] == 0.5
        with pytest.raises(ValueError, match=obs_keys.ROBOT_COMMAND):
            codec.decode({'left': vector, 'right': different})


def test_parallel_pose_decoders_require_the_same_quaternion_representation():
    left = AbsolutePositionAction() | PackFields(decode_layout={ACTION: ['left']})
    right = AbsolutePositionAction() | PackFields(decode_layout={ACTION: ['right']})
    pose = np.array([0.1, 0.2, 0.3, 1, 0, 0, 0, 0.5])
    opposite_sign = pose.copy()
    opposite_sign[3:7] *= -1
    for codec in (left & right, right & left):
        with pytest.raises(ValueError, match=obs_keys.ROBOT_COMMAND):
            codec.decode({'left': pose, 'right': opposite_sign})


@pytest.mark.parametrize('serialized', [False, True])
def test_parallel_codec_merges_packed_fields_from_a_model_reply(serialized):
    codec = PackFields(decode_layout={'joints': [0, 'joints']}, squeeze_dims=1) & PackFields(decode_layout={})
    joints = np.arange(21, dtype=np.float32).reshape(1, 3, 7)
    reply = ({'joints': joints}, {})
    if serialized:
        reply = serialization.deserialise(serialization.serialise(reply))

    decoded = codec.decode(reply)

    assert isinstance(decoded, dict)
    assert set(decoded) == {'joints'}
    np.testing.assert_array_equal(decoded['joints'], joints[0], strict=True)


@pytest.mark.parametrize('horizon', [0, 2])
def test_parallel_codec_merges_decoded_chunks_from_a_mapping(horizon):
    left = SplitActionChunk() | PackFields(decode_layout={'left': ['left']})
    right = SplitActionChunk() | PackFields(decode_layout={'right': ['right']})
    result = (left & right).decode({'left': np.arange(horizon), 'right': np.arange(horizon) + 10})

    assert result == [{'left': i, 'right': i + 10} for i in range(horizon)]


def test_parallel_codec_rejects_unequal_decoded_chunk_lengths():
    left = SplitActionChunk() | PackFields(decode_layout={'left': ['left']})
    right = SplitActionChunk() | PackFields(decode_layout={'right': ['right']})

    for codec in (left & right, right & left):
        with pytest.raises(ValueError, match='different lengths at output'):
            codec.decode({'left': np.arange(2), 'right': np.arange(3)})


@pytest.mark.parametrize('reverse', [False, True])
def test_parallel_codec_rejects_mixed_decoded_shapes(reverse):
    codecs = [SplitActionChunk(), PackFields(decode_layout={})]
    if reverse:
        codecs.reverse()

    with pytest.raises(ValueError, match='both mappings or both lists'):
        (codecs[0] & codecs[1]).decode({'joints': np.zeros((0, 7), dtype=np.float32)})


def test_sequential_into_parallel_training():
    """``binarize | (obs & action)`` — binarize modifies grip seen by both."""
    ts = [1000]
    joints = [np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7], dtype=np.float32)]

    ep = EpisodeContainer({
        obs_keys.JOINTS: DummySignal(ts, joints),
        obs_keys.GRIP: DummySignal(ts, [0.7]),
        obs_keys.TARGET_JOINTS: DummySignal(ts, joints),
        obs_keys.TARGET_GRIP: DummySignal(ts, [0.3]),
        obs_keys.WRIST_IMAGE: DummySignal(ts, [np.zeros((4, 4, 3), dtype=np.uint8)]),
        obs_keys.EXTERIOR_IMAGE: DummySignal(ts, [np.zeros((4, 4, 3), dtype=np.uint8)]),
    })

    obs = StateObservationCodec(
        state={'observation.state': {obs_keys.JOINTS: 7, obs_keys.GRIP: 1}}
    ) & image_observation(images={'observation.images.left': (obs_keys.WRIST_IMAGE, (4, 4))})
    action = AbsoluteJointsAction(obs_keys.TARGET_JOINTS, obs_keys.TARGET_GRIP, num_joints=7)
    binarize = BinarizeGripTraining((obs_keys.GRIP, obs_keys.TARGET_GRIP))
    composed = binarize | (obs & action)

    result = composed.training_encoder(ep)

    # Binarize runs first — grip (0.7 > 0.5 → 1.0), target_grip (0.3 ≤ 0.5 → 0.0)
    vec = list(result[ACTION])[0][0]
    assert vec[-1] == pytest.approx(0.0)

    state = list(result['observation.state'])[0][0]
    assert state[-1] == pytest.approx(1.0)


def test_compose_training_encoder_produces_only_derived_keys():
    ts = [1000, 2000]
    joints = [np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7], dtype=np.float32) for _ in ts]
    grip = [0.5, 0.6]
    img = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in ts]

    ep = EpisodeContainer({
        obs_keys.JOINTS: DummySignal(ts, joints),
        obs_keys.GRIP: DummySignal(ts, grip),
        obs_keys.TARGET_JOINTS: DummySignal(ts, joints),
        obs_keys.TARGET_GRIP: DummySignal(ts, grip),
        obs_keys.WRIST_IMAGE: DummySignal(ts, img),
        obs_keys.EXTERIOR_IMAGE: DummySignal(ts, img),
        obs_keys.TASK: 'test',
    })

    codec = compose(
        obs=StateObservationCodec(state={'observation.state': {obs_keys.JOINTS: 7, obs_keys.GRIP: 1}})
        & image_observation(images={'observation.images.left': (obs_keys.WRIST_IMAGE, (4, 4))}),
        action=AbsoluteJointsAction(obs_keys.TARGET_JOINTS, obs_keys.TARGET_GRIP, num_joints=7),
    )

    result = codec.training_encoder(ep)

    assert 'observation.state' in result
    assert ACTION in result

    # Original episode keys must NOT leak through — this fails if compose uses | instead of &
    assert obs_keys.TARGET_GRIP not in result
    assert obs_keys.TARGET_JOINTS not in result
    assert obs_keys.JOINTS not in result
    assert obs_keys.GRIP not in result


def test_operator_precedence():
    """``a | b & c`` binds as ``a | (b & c)`` — & has higher precedence than |."""
    a = _TaggingCodec('a')
    b = _TaggingCodec('b')
    c = _TaggingCodec('c')

    composed = a | b & c
    result = composed.encode({})
    # a encodes first (sequential |), then b & c both see a's output (parallel &)
    assert result['encoded_by_a'] is True
    assert result['encoded_by_b'] is True
    assert result['encoded_by_c'] is True


def test_wrapping_a_callable_selects_fields_without_reading_unused_images():
    obs = LazyDict({'position': 7}, {'image': lambda: pytest.fail('read an unused image')})
    select = SelectObservationFields({'q': 'position'})
    received = []
    select.wrap(received.append)(obs)
    assert received == [{'q': 7}]


def test_a_decoder_can_interpret_an_absent_prediction_from_a_function_or_a_run():
    class OnMissing(Codec):
        def decode(self, data: object):
            return {'missing': True} if data is None else data

    class Child(Processor):
        def run(self, runtime: Runtime, capabilities: Capabilities):
            yield
            yield None

    codec = OnMissing()
    assert codec.wrap(lambda obs: None)({}) == {'missing': True}
    with prepare(codec.run(Mock(spec=Runtime), Capabilities(), Child())) as run:
        assert run.send({}) == {'missing': True}

    assert (codec & codec).decode(None) == {'missing': True}
    with pytest.raises(ValueError, match='both mappings or both lists'):
        (codec & Metadata({})).decode(None)


def test_a_missing_prediction_is_distinct_from_an_empty_chunk():
    codec = SplitActionChunk() | PackFields(decode_layout={'joints': ['joints']})
    assert codec.decode(None) is None
    assert codec.decode({'joints': np.zeros((0, 7))}) == []


def test_a_pass_through_codec_keeps_a_lazy_mapping_around_a_run():
    class Child(Processor):
        def run(self, runtime: Runtime, capabilities: Capabilities):
            obs = yield
            yield Step({'move': obs['position']}, At(42))

    image = LazyDict({}, {'image': lambda: pytest.fail('read an unused image')})
    obs = OverlayMapping(image, add={'position': 7})
    codec = Metadata({})
    with prepare(codec.run(Mock(spec=Runtime), Capabilities(frozenset({'position', 'image'})), Child())) as wrapped:
        assert wrapped.send(obs) == Step({'move': 7}, At(42))


@pytest.mark.parametrize('declared', [False, True])
def test_a_custom_encoder_decides_whether_to_declare_its_sources(declared: bool):
    class Position(Codec):
        def capabilities(self, parent: Capabilities) -> Capabilities:
            return Capabilities(frozenset({'position'}))

        def encode(self, data: Obs) -> Obs:
            return {'position': data[obs_keys.JOINTS]}

    class DeclaredPosition(Position):
        def signature(self, parent: Capabilities, child: Signature | None) -> Signature:
            return Signature(required=(obs_keys.JOINTS,))

    class Child(Processor):
        def run(self, runtime: Runtime, capabilities: Capabilities):
            obs = yield Signature(required=('position',))
            yield Step({}, At(1), outputs=obs)

    position = DeclaredPosition() if declared else Position()
    codec = FlipGrip() | position
    with prepare(codec.run(Mock(spec=Runtime), Capabilities(frozenset({obs_keys.JOINTS})), Child())) as run:
        expected = Signature(required=(obs_keys.JOINTS,)) if declared else None
        assert run.signature == expected
        assert run.send({obs_keys.JOINTS: 7}) == Step({}, At(1), outputs={'position': 7})


def test_a_name_preserving_codec_passes_through_the_child_signature():
    codec = FlipGrip()
    child = Signature(required=(obs_keys.JOINTS,), optional=(obs_keys.GRIP,))
    parent = Capabilities(frozenset({obs_keys.JOINTS, obs_keys.GRIP}))
    assert codec.signature(parent, child) == child
    assert codec.signature(parent, None) is None


def test_a_frame_change_declares_poses_without_requesting_them():
    frame = EEFrame(site=GRIPPER_SITE)
    poses = (obs_keys.EE_POSE, obs_keys.TARGET_EE_POSE)
    codec = ChangeEEFrame(frame, poses)
    parent = Capabilities(frozenset({obs_keys.GRIP, *poses}))
    frames: dict[str, EEFrame] = dict.fromkeys(poses, frame)
    assert codec.signature(parent, None) == Signature(optional=parent.observations, ee_frames=frames)
    assert codec.signature(parent, Signature()) == Signature(ee_frames=frames)
    child = Signature(required=(obs_keys.GRIP,), optional=(obs_keys.EE_POSE,))
    assert codec.signature(parent, child) == Signature(child.required, child.optional, ee_frames=frames)


@pytest.mark.parametrize(
    'rename',
    [
        RenameObservationFields({obs_keys.EE_POSE: 'hand'}),
        SelectObservationFields({'hand': obs_keys.EE_POSE}),
        PackFields(encode_layout={'hand': [obs_keys.EE_POSE]}),
    ],
)
def test_renaming_a_pose_in_one_branch_preserves_the_command_frame(rename: Codec):
    frame = EEFrame(site=GRIPPER_SITE)
    parent = Capabilities(frozenset({obs_keys.EE_POSE}))
    child = Signature(required=('hand',), ee_frames={'hand': frame, obs_keys.TARGET_EE_POSE: frame})
    inputs = (rename & EndCommand()).signature(parent, child)
    assert inputs == Signature(
        required=(obs_keys.EE_POSE,), ee_frames={obs_keys.EE_POSE: frame, obs_keys.TARGET_EE_POSE: frame}
    )


@pytest.mark.parametrize(
    'codec',
    [
        SelectObservationFields({'position': obs_keys.JOINTS}),
        RenameObservationFields({obs_keys.GRIP: 'aperture'}),
        PackFields(encode_layout={'position': [obs_keys.JOINTS]}),
        StateObservationCodec({'state': {obs_keys.JOINTS: 7}}),
        AbsoluteJointsAction(),
        SelectObservationFields({'position': obs_keys.JOINTS}) & EndCommand(),
    ],
)
def test_a_codec_rejects_an_impossible_child_signature(codec: Codec):
    closed = []

    class Read(Processor):
        def run(self, runtime: Runtime, capabilities: Capabilities):
            try:
                yield Signature(required=(obs_keys.GRIP,))
            finally:
                closed.append(True)

    parent = Capabilities(frozenset({obs_keys.JOINTS, obs_keys.GRIP}))
    with pytest.raises(UnmetNeeds, match=obs_keys.GRIP), prepare(codec.run(Mock(spec=Runtime), parent, Read())):
        pytest.fail('A missing child input must fail during preparation')
    assert closed == [True]


def test_a_fixed_encoder_cannot_hide_a_missing_input_between_composed_codecs():
    class Read(Processor):
        def run(self, runtime: Runtime, capabilities: Capabilities):
            yield Signature(required=('state',))

    pack = PackFields(encode_layout={'state': {'grip': [obs_keys.GRIP]}})
    codec = PackFields(encode_layout={'position': [obs_keys.JOINTS]}) | pack
    parent = Capabilities(frozenset({obs_keys.JOINTS, obs_keys.GRIP}))
    with pytest.raises(UnmetNeeds, match=obs_keys.GRIP), prepare(codec.run(Mock(spec=Runtime), parent, Read())):
        pytest.fail('A missing intermediate field must fail during preparation')


def test_a_pack_layout_can_include_the_whole_input_and_require_one_of_its_fields():
    codec = PackFields(encode_layout={'all': [], 'position': [obs_keys.JOINTS], 'nested': {'q': [obs_keys.JOINTS]}})
    parent = Capabilities(frozenset({obs_keys.JOINTS, obs_keys.GRIP}))
    assert codec.signature(parent, None) == Signature(required=(obs_keys.JOINTS,), optional=(obs_keys.GRIP,))
    assert PackFields(encode_layout={}).signature(parent, None) == Signature()
    assert PackFields().signature(parent, None) is None


def test_a_parallel_codec_checks_required_names_after_combining_its_branches():
    pose = SelectObservationFields({'pose': obs_keys.EE_POSE}) | RenameObservationFields({'pose': 'position'})
    grip = SelectObservationFields({'aperture': obs_keys.GRIP}, optional=('aperture',))
    child = Signature(required=('position', 'aperture'))
    parent = Capabilities(frozenset({obs_keys.EE_POSE, obs_keys.GRIP}))
    assert (pose & grip).signature(parent, child) == Signature(required=(obs_keys.EE_POSE, obs_keys.GRIP))


def test_a_parallel_decoder_cannot_convert_a_command_pose_twice():
    frame = EEFrame(site=GRIPPER_SITE)
    codec = ChangeEEFrame(frame, (obs_keys.TARGET_EE_POSE,)) & EndCommand()
    with pytest.raises(ValueError, match=obs_keys.TARGET_EE_POSE):
        codec.signature(Capabilities(), Signature(ee_frames={obs_keys.TARGET_EE_POSE: frame}))


def test_swapping_pose_names_swaps_both_frames():
    codec = RenameObservationFields({'left': 'right', 'right': 'left'})
    left, right = EEFrame(site='a'), EEFrame(site='b')
    parent = Capabilities(frozenset({'left', 'right'}))
    child = Signature(required=('left', 'right'), ee_frames={'left': left, 'right': right})
    assert codec.signature(parent, child) == Signature(
        required=child.required, ee_frames={'left': right, 'right': left}
    )


def test_a_rename_requests_only_sources_for_the_names_the_child_can_receive():
    codec = RenameObservationFields({obs_keys.GRIP: 'aperture', obs_keys.JOINTS: 'position'})
    parent = Capabilities(frozenset({obs_keys.GRIP, 'position'}))
    child = Signature(required=('position',), optional=(obs_keys.GRIP,))
    assert codec.signature(parent, child) == Signature(required=('position',))
    child = Signature(required=('position',), optional=('aperture',))
    assert codec.signature(parent, child) == Signature(required=('position',), optional=(obs_keys.GRIP,))


def test_a_codec_translates_inputs_and_closes_its_child():
    closed = []

    class Read(Processor):
        def run(self, runtime: Runtime, capabilities: Capabilities):
            assert capabilities.observations == {'q', 'extra'}
            try:
                obs = yield Signature(required=('q',))
                yield Step({}, At(42), outputs=obs)
            finally:
                closed.append(True)

    codec: Processor = SelectObservationFields({'q': 'position', 'extra': 'optional'}, optional=('extra',))
    parent = Capabilities(frozenset({'position', 'optional'}))
    with prepare(codec.run(Mock(spec=Runtime), parent, Read())) as run:
        assert run.signature == Signature(required=('position',), optional=('optional',))
        assert run.send({'position': 7, 'optional': 8}) == Step({}, At(42), outputs={'q': 7})
    assert closed == [True]


class _DoublingCodec(Codec):
    def _decode_single(self, data):
        return {name: 2 * value for name, value in data.items()}


@pytest.mark.parametrize('commands', [{}, {'value': 1}])
def test_a_wrapped_run_preserves_outputs_and_timing_while_decoding_commands(commands):
    outputs = {'sample': object()}

    class Child(Processor):
        def run(self, runtime: Runtime, capabilities: Capabilities):
            yield
            yield Step(commands, At(123), outputs=outputs)
            return PolicyEnd.GIVE_UP

    with prepare(_DoublingCodec().run(Mock(spec=Runtime), Capabilities(), Child())) as wrapped:
        step = wrapped.send({})
        assert isinstance(step, Step)
        assert step == Step({name: value * 2 for name, value in commands.items()}, At(123), outputs=outputs)
        assert step.outputs is outputs
        with pytest.raises(StopIteration) as end:
            wrapped.send({})
        assert end.value.value is PolicyEnd.GIVE_UP


def test_steps_have_independent_default_outputs():
    first, second = Step({}, At(0)), Step({}, At(0))
    assert first.outputs == second.outputs == {}
    assert first.outputs is not second.outputs


def test_a_codec_can_produce_commands_from_an_empty_step(monkeypatch):
    outputs = {'sample': object()}
    codec = _DoublingCodec()
    decoded = []

    def decode(commands):
        decoded.append(commands)
        return {'value': 42}

    monkeypatch.setattr(codec, 'decode', decode)
    wrapped = codec.wrap(lambda obs: Step({}, At(123), outputs=outputs))
    assert wrapped({}) == Step({'value': 42}, At(123), outputs=outputs)
    assert decoded == [{}]


def _joints_codec() -> AbsoluteJointsAction:
    return AbsoluteJointsAction(obs_keys.TARGET_JOINTS, obs_keys.TARGET_GRIP, num_joints=7)


def test_a_command_of_the_wrong_size_raises_a_policy_command_error_with_the_codec_error_as_cause():
    wrapped = _joints_codec().wrap(lambda _obs: {ACTION: np.zeros(3)})

    with pytest.raises(PolicyCommandError, match='AbsoluteJointsAction') as raised:
        wrapped({})
    assert type(raised.value.__cause__) is ValueError


def test_a_command_with_no_action_field_raises_a_policy_command_error_with_the_key_error_as_cause():
    wrapped = _joints_codec().wrap(lambda _obs: {'other': np.zeros(8)})

    with pytest.raises(PolicyCommandError) as raised:
        wrapped({})
    assert isinstance(raised.value.__cause__, KeyError)


def test_a_mapping_where_a_pose_codec_expects_a_command_raises_a_policy_command_error_with_the_type_error_as_cause():
    codec = ChangeEEFrame(EEFrame(site=GRIPPER_SITE, offset=Transform3D(translation=np.array([0.0, 0.0, 0.1]))))
    mapping = {'type': 'joint_pos', 'positions': [0.0] * 7}
    wrapped = codec.wrap(lambda _obs: Step({obs_keys.ROBOT_COMMAND: mapping}, At(0)))

    with pytest.raises(PolicyCommandError, match='ChangeEEFrame') as raised:
        wrapped({})
    assert type(raised.value.__cause__) is TypeError


@pytest.mark.parametrize('error_type', [ValueError, TypeError])
def test_an_error_from_the_wrapped_policy_stays_the_error_it_raised(error_type):
    def policy(_obs):
        raise error_type('model failed')

    with pytest.raises(error_type, match='model failed') as raised:
        _joints_codec().wrap(policy)({})
    assert type(raised.value) is error_type


def test_a_command_the_codec_decodes_reaches_the_caller():
    [decoded] = _joints_codec().wrap(lambda _obs: [{ACTION: np.arange(8.0)}])({})

    assert decoded[obs_keys.TARGET_GRIP] == 7.0


class TestCodecComposition:
    """Codec composition preserves metadata and frame declarations."""

    def test_codec_and_stays_codec_only(self):
        """& only works between codecs, not layers."""
        c1 = Metadata({'action_fps': 10.0})
        c2 = Metadata({'action_fps': 5.0})
        composed = c1 & c2
        assert isinstance(composed, Codec)

    def test_agreeing_declarations_merge(self):
        assert (Metadata({'action_fps': 10.0}) | Metadata({'action_fps': 10.0})).meta()['action_fps'] == 10.0

    def test_disagreeing_declarations_have_no_merged_answer(self):
        composed = Metadata({'action_fps': 10.0}) & Metadata({'action_fps': 5.0})
        with pytest.raises(ValueError, match='action_fps'):
            _ = composed.meta()

    @pytest.mark.parametrize('compose', [operator.or_, operator.and_], ids=['|', '&'])
    def test_the_needs_of_both_codecs_join(self, compose: Callable[[Codec, Codec], Codec]):
        wrist = Metadata(needs_entry(Needs(observations=(obs_keys.WRIST_IMAGE, obs_keys.TASK))))
        exterior = Metadata(needs_entry(Needs(observations=(obs_keys.EXTERIOR_IMAGE, obs_keys.TASK))))
        assert stated_needs(compose(wrist, exterior).meta()) == Needs(
            observations=(obs_keys.WRIST_IMAGE, obs_keys.TASK, obs_keys.EXTERIOR_IMAGE)
        )

    def test_two_frame_codecs_refuse_to_advertise_one_frame(self):
        """Poses come out at the product of both transforms, which neither codec's declaration names."""
        a = EEFrame(
            site=GRIPPER_SITE, offset=Transform3D(np.array([0.0, 0.0, 0.05]), Rotation.from_euler([0.0, 0.0, 0.3]))
        )
        b = EEFrame(
            site=GRIPPER_SITE, offset=Transform3D(np.array([0.01, 0.0, 0.02]), Rotation.from_euler([0.0, 0.0, -0.4]))
        )
        with pytest.raises(ValueError, match=roboarm_keys.EE_FRAMES):
            _ = (ChangeEEFrame(a) | ChangeEEFrame(b)).meta()

    def test_the_same_frame_twice_is_still_two_moves(self):
        """The second move starts where the first left off, so the shared value names neither end of the pair."""
        a = EEFrame(
            site=GRIPPER_SITE, offset=Transform3D(np.array([0.0, 0.0, 0.05]), Rotation.from_euler([0.0, 0.0, 0.3]))
        )
        with pytest.raises(ValueError, match=roboarm_keys.EE_FRAMES):
            _ = (ChangeEEFrame(a) | ChangeEEFrame(a)).meta()

    def test_parallel_frame_codecs_keep_the_frame_they_share(self):
        """Both halves encode the same input, so one move happens and the shared declaration describes it."""
        a = Transform3D(np.array([0.0, 0.0, 0.05]), Rotation.from_euler([0.0, 0.0, 0.3]))
        frame_a = EEFrame(site=GRIPPER_SITE, offset=a)
        meta = (ChangeEEFrame(frame_a) & ChangeEEFrame(frame_a)).meta()
        frame = parse_ee_frames(meta[roboarm_keys.EE_FRAMES])[obs_keys.EE_POSE]
        np.testing.assert_allclose(frame.offset.as_matrix, a.as_matrix, atol=1e-12)

    def test_sequential_frame_codecs_over_different_keys_state_both(self):
        a = EEFrame(
            site=GRIPPER_SITE, offset=Transform3D(np.array([0.0, 0.0, 0.05]), Rotation.from_euler([0.0, 0.0, 0.3]))
        )
        composed = ChangeEEFrame(a, keys=('left',)) | ChangeEEFrame(a, keys=('right',))
        assert parse_ee_frames(composed.meta()[roboarm_keys.EE_FRAMES]).keys() == {'left', 'right'}


@pytest.mark.parametrize(
    'definition',
    [
        StateObservationCodec(state={'state': {'grip': 1}}) & AbsolutePositionAction('pose', 'grip'),
        FlipGrip() | (BinarizeGripInference() & AbsoluteJointsAction('joints', 'grip')),
    ],
)
def test_codec_specs_round_trip(definition):
    assert spec.from_spec(definition.to_spec()).to_spec() == definition.to_spec()
