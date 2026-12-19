"""Unversioned server contracts, exact component selection, and deprecation at connection time."""

import asyncio
import logging
import sys
import threading
from concurrent.futures import Future
from datetime import date
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from positronic_model_server import protocol
from positronic_model_server.spec import LATEST, component, sequence
from positronic_wire import wire

from positronic import keys
from positronic.drivers.roboarm import RobotStatus
from positronic.eval import InferenceCharge
from positronic.offboard import protocol as legacy_protocol
from positronic.offboard.client import InferenceClient, InferenceSession
from positronic.offboard.server import PolicyServer
from positronic.offboard.spec import PolicyDeployment
from positronic.policy import PolicyEnd, spec
from positronic.policy.base import Answer, Step
from positronic.policy.codecs import Codec, ResizeMode, TransformImages
from positronic.policy.compatibility import (
    V1_SERVER_DEFAULT_ACTION_FPS,
    PauseOnUnavailable,
    RTCScheduleV1,
    StampObservationTimes,
    from_v1_spec,
)
from positronic.policy.executor import Executor, WaitStatus
from positronic.policy.keys import ACTION_FPS
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
from positronic.policy.remote import RemotePolicy
from positronic.policy.sequential import Sequential
from positronic.utils import flatten_dict
from positronic.utils.versions import Deprecation, Version


@pytest.mark.parametrize('status', [RobotStatus.ERROR, RobotStatus.BUSY])
@pytest.mark.parametrize('channel', [keys.ROBOT_STATUS, 'robot_state.left.status', 'robot_state.right.status'])
def test_unavailability_withholds_commands_and_resumes_on_recovery(controlled_runtime, status, channel):
    runtime, now, _ = controlled_runtime
    inner = Mock(send=Mock(side_effect=lambda obs: Step(obs, 100_000_000)))
    run = runtime.start(spec.from_spec(PauseOnUnavailable().to_spec()), inner)
    try:
        obs = {keys.ROBOT_STATUS: RobotStatus.AVAILABLE, channel: status}
        assert run.send(obs) == Step({}, now[0] + 1_000_000)
        inner.send.assert_not_called()
        obs[channel] = RobotStatus.AVAILABLE
        assert run.send(obs) == Step(obs, 100_000_000)
        assert run.send({'value': 1}) == Step({'value': 1}, 100_000_000)
    finally:
        run.close()


def test_legacy_pause_returns_the_inner_run_result(controlled_runtime):
    runtime, _, _ = controlled_runtime

    def inner():
        yield
        return PolicyEnd.COMPLETE

    inner_run = inner()
    next(inner_run)
    run = runtime.start(PauseOnUnavailable(), inner_run)
    with pytest.raises(StopIteration) as end:
        run.send({})
    assert end.value.value is PolicyEnd.COMPLETE


@pytest.mark.parametrize('sizes', [[224, 224], {'camera': [320, 180]}])
def test_image_sizes_from_old_server_stacks_remain_descriptive_metadata(sizes):
    values = {'image_sizes': sizes}
    codec = spec.from_spec(component('metadata', version=1, values=values))
    assert isinstance(codec, Codec)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    observation = {'camera': frame}
    assert codec.meta == values
    assert codec.encode(observation) is observation


@pytest.fixture
def controlled_runtime(monkeypatch):
    now = [1_000_000_000]
    calls = []
    runtime = Executor(lambda: now[0], simulated=True, charge=InferenceCharge.NONE)

    def submit(function, obs):
        future = Future()
        calls.append((future, obs, function))
        return MagicMock(
            spec=Answer,
            done=future.done,
            result=future.result,
            cancel=future.cancel,
            elapsed_sec=0.0,
            execution_sec=0.0,
        )

    monkeypatch.setattr(runtime, 'submit', submit)
    yield runtime, now, calls
    runtime.close()


@pytest.mark.parametrize(
    'declared, handshake, answer',
    [
        pytest.param(
            {
                'seq': [
                    {'name': 'stop_on_fault'},
                    {
                        'seq': [
                            {'name': 'chunked_schedule'},
                            {'name': 'action_horizon', 'args': {'horizon_sec': 0.15}},
                            {'name': 'action_timestamp', 'args': {'fps': 10}},
                        ]
                    },
                ]
            },
            {},
            [{'value': i} for i in range(4)],
            id='declared-timing',
        ),
        pytest.param(
            {
                'seq': [
                    {'name': 'stop_on_fault'},
                    {'name': 'chunked_schedule'},
                    {'name': 'restrict_image_size', 'args': {'width': 32, 'height': 32}},
                ]
            },
            {'action_fps': 10, 'action_horizon_sec': 0.15},
            [{'value': 0, 'timestamp': 0.0}, {'value': 1, 'timestamp': 0.1}, {'timestamp': 0.15}],
            id='server-stamped',
        ),
    ],
)
def test_v1_timing_preserves_horizon_and_chunk_boundary(controlled_runtime, declared, handshake, answer):
    runtime, now, calls = controlled_runtime
    run = runtime.start(from_v1_spec(declared, handshake, spec.from_spec), MagicMock(return_value=answer))
    try:
        assert run.send({}).commands == {}
        future, obs, function = calls[0]
        future.set_result(function(obs))
        assert run.send({}) == Step({'value': 0}, 1_100_000_000)
        now[0] = 1_100_000_000
        assert run.send({}) == Step({'value': 1}, 1_150_000_000)
        assert len(calls) == 1
        now[0] = 1_150_000_000
        assert run.send({}).commands == {}
        assert len(calls) == 2
        assert calls[0][1]['obs_time_ns'] == 1_000_000_000
        assert calls[0][1]['wall_time_ns'] > 0
    finally:
        run.close()


def test_stamped_observation_times_return_what_the_inner_run_returned(controlled_runtime):
    runtime, _, _ = controlled_runtime

    def inner():
        yield
        return PolicyEnd.GIVE_UP

    child = inner()
    next(child)
    run = runtime.start(StampObservationTimes(), child)
    with pytest.raises(StopIteration) as end:
        run.send({})
    assert end.value.value is PolicyEnd.GIVE_UP


def test_v1_server_without_action_fps_runs_at_the_default_rate_and_warns(caplog):
    with caplog.at_level(logging.WARNING, logger='positronic.policy.compatibility'):
        stack = from_v1_spec({'seq': [{'name': 'stop_on_fault'}, {'name': 'chunked_schedule'}]}, {}, spec.from_spec)
    assert flatten_dict(stack.meta())[ACTION_FPS] == V1_SERVER_DEFAULT_ACTION_FPS
    assert 'Rebuild the server on current positronic' in caplog.text


def test_v1_stack_rejects_an_rtc_schedule():
    rtc = RTCScheduleV1(fps=15, call_after_sec=0.8, latency_estimate=0.0).to_spec()
    with pytest.raises(ValueError, match='over protocol v2'):
        from_v1_spec({'seq': [{'name': 'stop_on_fault'}, rtc]}, {ACTION_FPS: 15.0}, spec.from_spec)


def test_v1_fault_pauses_and_keeps_the_pending_answer(controlled_runtime):
    runtime, now, calls = controlled_runtime
    stack = from_v1_spec(
        {'seq': [{'name': 'stop_on_fault'}, {'name': 'chunked_schedule'}]}, {'action_fps': 10}, spec.from_spec
    )
    run = runtime.start(stack, MagicMock(return_value=[{'value': 'kept', 'timestamp': 0}, {'timestamp': 0.1}]))
    try:
        run.send({'image': np.array([1])})
        assert len(calls) == 1
        now[0] += 100_000_000
        assert run.send({keys.ROBOT_STATUS: RobotStatus.ERROR, 'image': np.array([2])}).commands == {}
        future, obs, function = calls[0]
        future.set_result(function(obs))
        now[0] += 100_000_000
        assert run.send({'image': np.array([3])}).commands == {'value': 'kept'}
        assert len(calls) == 1
        now[0] += 100_000_000
        run.send({'image': np.array([4])})
        assert len(calls) == 2
        np.testing.assert_array_equal(calls[1][1]['image'], [4])
    finally:
        run.close()


def test_v1_ticks_that_send_nothing_encode_no_image(controlled_runtime, monkeypatch):
    runtime, now, calls = controlled_runtime
    encoded = []
    monkeypatch.setattr(TransformImages, 'encode', lambda self, data: encoded.append(data) or data)
    stack = from_v1_spec(
        {
            'seq': [
                {'name': 'chunked_schedule'},
                {'name': 'restrict_image_size', 'args': {'width': 32, 'height': 32}},
                {'name': 'action_timestamp', 'args': {'fps': 10}},
            ]
        },
        {},
        spec.from_spec,
    )
    run = runtime.start(stack, MagicMock(return_value=[{'value': 1}]))
    try:
        for _ in range(3):
            now[0] += 5_000_000
            assert run.send({'image': np.zeros((4, 4, 3), np.uint8)}).commands == {}
        assert len(calls) == 1 and encoded == []
        future, obs, function = calls[0]
        future.set_result(function(obs))
        assert len(encoded) == 1
    finally:
        run.close()


def test_v1_codec_above_a_layer_checks_every_tick_and_transforms_for_the_call(
    controlled_runtime: tuple[Executor, list[int], list], monkeypatch: pytest.MonkeyPatch
):
    runtime, now, calls = controlled_runtime
    transformed = []
    transform_frames = TransformImages.transform_frames
    monkeypatch.setattr(
        TransformImages,
        'transform_frames',
        lambda self, frames: transformed.append(len(frames)) or transform_frames(self, frames),
    )
    stack = from_v1_spec(
        {
            'seq': [
                {'name': 'restrict_image_size', 'args': {'width': 32, 'height': 32}},
                {'name': 'chunked_schedule'},
                {'name': 'action_timestamp', 'args': {'fps': 10}},
            ]
        },
        {},
        spec.from_spec,
    )
    run = runtime.start(stack, MagicMock(return_value=[{'value': 1}]))
    try:
        for _ in range(3):
            now[0] += 5_000_000
            run.send({'image': np.zeros((4, 4, 3), np.uint8)})
        assert len(calls) == 1 and transformed == []
        future, obs, function = calls[0]
        future.set_result(function(obs))
        assert transformed == [1]
        now[0] += 5_000_000
        with pytest.raises(ValueError, match='Expected HWC'):
            run.send({'image': np.zeros((0, 4, 3), np.uint8)})
    finally:
        run.close()


def test_v1_single_action_answer_holds_for_one_period(controlled_runtime):
    runtime, now, calls = controlled_runtime
    stack = from_v1_spec(
        {'seq': [{'name': 'chunked_schedule'}, {'name': 'action_timestamp', 'args': {'fps': 10}}]}, {}, spec.from_spec
    )
    run = runtime.start(stack, MagicMock(return_value={'value': 1}))
    try:
        run.send({})
        future, obs, function = calls[0]
        future.set_result(function(obs))
        assert run.send({}) == Step({'value': 1}, 1_100_000_000)
        now[0] += 50_000_000
        run.send({})
        assert len(calls) == 1
        now[0] += 50_000_000
        run.send({})
        assert len(calls) == 2
    finally:
        run.close()


@pytest.mark.parametrize('answer', [None, []], ids=['absent', 'no-rows'])
def test_v1_answer_without_rows_sends_no_commands_and_asks_again(controlled_runtime, answer):
    runtime, now, calls = controlled_runtime
    stack = from_v1_spec(
        {'seq': [{'name': 'chunked_schedule'}, {'name': 'action_timestamp', 'args': {'fps': 10}}]}, {}, spec.from_spec
    )
    run = runtime.start(stack, MagicMock(return_value=answer))
    try:
        run.send({})
        future, obs, function = calls[0]
        future.set_result(function(obs))
        assert run.send({}).commands == {}
        now[0] += 1
        run.send({})
        assert len(calls) == 2
    finally:
        run.close()


@pytest.mark.parametrize('transport', ['websocket', 'grpc'])
@pytest.mark.parametrize('scheduled', [True, False], ids=['scheduled-chunk', 'codec-only'])
def test_new_client_runs_an_unversioned_server(start_server, make_mock_model, monkeypatch, transport, scheduled):
    observations = []
    disconnected = threading.Event()
    first_sent = threading.Event()
    declared = (
        {'seq': [{'name': 'stop_on_fault'}, {'name': 'chunked_schedule'}]}
        if scheduled
        else {'name': 'binarize_grip_training', 'args': {'keys': []}}
    )
    actions = (
        [{'value': 10, 'timestamp': 0}, {'value': 20, 'timestamp': 0.1}, {'timestamp': 0.2}]
        if scheduled
        else {'value': 10}
    )

    async def v1_session(server, conn):
        await conn.send(
            legacy_protocol.serialise({'status': 'ready', 'meta': {'local_stack': declared, 'action_fps': 10}})
        )
        try:
            while True:
                observation = legacy_protocol.deserialise(await conn.receive())
                assert 'session_id' not in observation
                observations.append(observation)
                await asyncio.to_thread(first_sent.wait, 5)  # the first send returns before the answer lands
                await conn.send(legacy_protocol.serialise({'result': actions}))
        except wire.PeerDisconnected:
            disconnected.set()

    monkeypatch.setattr(PolicyServer, '_serve_session', v1_session)
    served = start_server(
        make_mock_model([], {}),
        PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
        grpc=transport == 'grpc',
    )
    address = served.ws()[1] if transport == 'websocket' else served.grpc()[1]
    now = [1_000_000_000]
    runtime = Executor(lambda: now[0], simulated=True, charge=InferenceCharge.NONE)
    run = runtime.start(RemotePolicy(transport, address))
    try:
        first = run.send({'image': np.array([1, 2])})
        first_sent.set()
        assert isinstance(first, Step) and first.commands == {}
        assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
        assert run.send({'image': np.array([1, 2])}) == Step({'value': 10}, 1_100_000_000)
        if scheduled:
            now[0] = 1_100_000_000
            assert run.send({}) == Step({'value': 20}, 1_200_000_000)
        assert len(observations) == 1
        assert observations[0]['obs_time_ns'] == 1_000_000_000
        np.testing.assert_array_equal(observations[0]['image'], [1, 2])
    finally:
        runtime.close()
        run.close()
    assert disconnected.wait(5)
    assert len(observations) == 1  # V1 closes the transport without an end-session request.


@pytest.mark.parametrize('version', [4, 99])
def test_unknown_protocol_closes_before_any_request(start_server, make_mock_model, monkeypatch, version):
    monkeypatch.setattr(legacy_protocol, 'CURRENT_VERSION', version)
    model = make_mock_model([], {})
    served = start_server(
        model, PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)))
    )
    with pytest.raises(ValueError, match=f'Unsupported policy protocol version {version}'):
        InferenceClient(*served.ws()).new_session()
    model.assert_not_called()


def test_component_versions_are_independent_and_exact():
    stack = spec.from_spec({
        'seq': [
            {'name': 'chunked_schedule', 'version': 2, 'args': {'fps': 10}},
            {'name': 'restrict_image_size', 'version': 1, 'args': {'width': 32, 'height': 32}},
        ]
    })
    assert stack.to_spec() == sequence(
        TrajectoryPlayer().to_spec(),
        ChunkedSchedule(fps=10).to_spec(),
        TransformImages(32, 32, mode=ResizeMode.BOUND).to_spec(),
    )
    for version in (1, 99):
        with pytest.raises(ValueError, match=f'Unsupported.*version {version}'):
            spec.from_spec({'name': 'chunked_schedule', 'version': version, 'args': {'fps': 10}})


@pytest.mark.parametrize(
    'timing',
    [{'name': 'action_timestamp', 'args': {'fps': 10}}, {'name': 'action_horizon', 'args': {'horizon_sec': 0.1}}],
)
@pytest.mark.parametrize('group', [None, 'seq', 'par'])
def test_v2_stack_rejects_v1_timing_codecs(timing, group):
    codec = {group: [timing, {'name': 'flip_grip'}]} if group else timing
    with pytest.raises(ValueError, match=f"Unknown local-stack entry '{timing['name']}'"):
        spec.from_spec({'seq': [{'name': 'chunked_schedule', 'version': 2, 'args': {'fps': 10}}, codec]})


def test_deprecated_component_warns_once_per_stack_and_removed_one_fails(monkeypatch):
    current = spec.COMPONENTS['flip_grip'][1].implementation
    notice = Deprecation(date(2020, 1, 1), date(2020, 7, 1), 'Serve flip_grip v2 instead.')
    monkeypatch.setitem(spec.COMPONENTS, 'flip_grip', {1: Version(current, notice)})
    with pytest.warns(FutureWarning, match='flip_grip.*2020-07-01') as warnings:
        spec.from_spec(sequence(component('flip_grip', version=LATEST), component('flip_grip', version=1)))
    assert len(warnings) == 1
    monkeypatch.setitem(spec.COMPONENTS, 'flip_grip', {1: Version(None, notice, removed_on=date(2020, 7, 1))})
    with pytest.raises(ValueError, match='has been removed.*flip_grip v2'):
        spec.from_spec({'name': 'flip_grip'})


PLUGIN_MODULE = 'positronic_test_plugin'
PLUGIN_SOURCE = """
from positronic_model_server.spec import component

from positronic.policy.codecs import Codec


class Shift(Codec):
    WIRE_NAME = 'test_shift'

    def __init__(self, offset):
        self.offset = offset

    def to_spec(self):
        return component(self.WIRE_NAME, version=self.WIRE_VERSION, offset=self.offset)


class Misnamed(Codec):
    WIRE_NAME = 'another_name'


def not_a_component():
    return Shift(1)
"""


@pytest.fixture
def install_plugin(tmp_path, monkeypatch):
    """Install a package that declares the given ``positronic.policy.components`` entry points."""

    def install(entries: dict[str, str]) -> None:
        (tmp_path / f'{PLUGIN_MODULE}.py').write_text(PLUGIN_SOURCE)
        dist_info = tmp_path / f'{PLUGIN_MODULE}-0.1.dist-info'
        dist_info.mkdir()
        (dist_info / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: {PLUGIN_MODULE}\nVersion: 0.1\n')
        lines = [f'{name} = {PLUGIN_MODULE}:{target}' for name, target in entries.items()]
        (dist_info / 'entry_points.txt').write_text(f'[{spec.COMPONENT_ENTRY_POINTS}]\n' + '\n'.join(lines) + '\n')
        monkeypatch.syspath_prepend(str(tmp_path))

    yield install
    sys.modules.pop(PLUGIN_MODULE, None)


def test_a_component_that_an_installed_package_declares_resolves(install_plugin):
    install_plugin({'test_shift': 'Shift'})
    codec = spec.from_spec(sequence(component('test_shift', offset=2), component('flip_grip')))
    assert isinstance(codec, Codec)
    declared = component('test_shift', version=1, offset=3)
    assert spec.from_spec(declared).to_spec() == declared


def test_an_unknown_component_lists_installed_names_and_imports_no_package(install_plugin):
    install_plugin({'test_shift': 'Shift'})
    with pytest.raises(ValueError, match=r"Unknown local-stack entry 'missing'.*'flip_grip'.*'test_shift'"):
        spec.from_spec(component('missing'))
    assert PLUGIN_MODULE not in sys.modules


def test_an_invalid_declaration_of_a_name_the_stack_does_not_use_is_ignored(install_plugin):
    install_plugin({'flip_grip': 'Shift', 'test_misnamed': 'Misnamed', 'test_shift': 'Shift'})
    declared = component('test_shift', version=1, offset=3)
    assert spec.from_spec(declared).to_spec() == declared


@pytest.mark.parametrize(
    ('entries', 'name', 'error'),
    [
        ({'flip_grip': 'Shift'}, 'flip_grip', "Component 'flip_grip' has 2 declarations"),
        ({'test_shift': 'not_a_component'}, 'test_shift', 'not a Processor or Codec class'),
        ({'test_shift': 'Misnamed'}, 'test_shift', "whose WIRE_NAME is 'another_name'"),
    ],
)
def test_an_invalid_installed_component_fails(install_plugin, entries, name, error):
    install_plugin(entries)
    with pytest.raises((ValueError, TypeError), match=error):
        spec.from_spec(component(name))


def test_deprecated_protocol_warns_and_keeps_raw_observations(monkeypatch):
    notice = Deprecation(date(2020, 1, 1), date(2020, 7, 1), 'Upgrade the server to protocol v2.')
    monkeypatch.setitem(legacy_protocol.VERSIONS, 1, Version(protocol.ProtocolVersion.V1, notice))
    conn = MagicMock(spec=wire.ClientConnection)
    conn.recv.side_effect = [
        legacy_protocol.serialise({'status': 'ready', 'meta': {}}),
        legacy_protocol.serialise({'result': []}),
    ]
    with pytest.warns(FutureWarning, match='policy protocol v1.*2020-07-01'):
        session = InferenceSession(conn)
    assert session.session_id is None
    session.infer({'value': 42})
    session.close()
    assert legacy_protocol.deserialise(conn.send.call_args.args[0]) == {'value': 42}
    assert conn.send.call_count == 1
    conn.close.assert_called_once()
