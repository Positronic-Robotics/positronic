"""Unversioned server contracts, exact component selection, and deprecation at connection time."""

import contextlib
import sys
from collections.abc import Callable
from concurrent.futures import Future
from datetime import date
from typing import Any
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from positronic_model_server import protocol, server_wire
from positronic_model_server.spec import LATEST, component, sequence
from positronic_wire import wire

from positronic import keys
from positronic.drivers.roboarm import RobotStatus
from positronic.eval import InferenceCharge
from positronic.offboard import protocol as legacy_protocol
from positronic.offboard.client import InferenceClient, InferenceSession
from positronic.offboard.server import PolicyServer
from positronic.offboard.spec import PolicyDeployment
from positronic.offboard.tests.conftest import StartServer
from positronic.policy import PolicyEnd, spec
from positronic.policy.base import Answer, At, Capabilities, Step, prepare
from positronic.policy.codecs import Codec, PolicyCommandError, ResizeMode, TransformImages
from positronic.policy.compatibility import PauseOnUnavailable
from positronic.policy.executor import Executor
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
from positronic.policy.sequential import Sequential
from positronic.policy.tests.fakes import ScriptedPolicy
from positronic.utils.versions import Deprecation, Version


@pytest.mark.parametrize('status', [RobotStatus.ERROR, RobotStatus.BUSY])
@pytest.mark.parametrize('channel', [keys.ROBOT_STATUS, 'robot_state.left.status', 'robot_state.right.status'])
def test_unavailability_withholds_commands_and_resumes_on_recovery(controlled_runtime, status, channel):
    runtime, now, _ = controlled_runtime
    inner = ScriptedPolicy(send=Mock(side_effect=lambda obs: Step(obs, At(100_000_000))))
    policy = spec.from_spec(PauseOnUnavailable().to_spec())
    assert isinstance(policy, PauseOnUnavailable)
    with prepare(policy.run(runtime, Capabilities(), inner)) as run:
        obs = {keys.ROBOT_STATUS: RobotStatus.AVAILABLE, channel: status, **runtime.start_resumption()}
        assert run.send(obs) == Step({}, At(now[0] + 1_000_000))
        inner.send.assert_not_called()
        obs[channel] = RobotStatus.AVAILABLE
        assert run.send(obs) == Step(obs, At(100_000_000))
        value = {'value': 1, **runtime.start_resumption()}
        assert run.send(value) == Step(value, At(100_000_000))


def test_legacy_pause_returns_the_inner_run_result(controlled_runtime):
    runtime, _, _ = controlled_runtime

    child = ScriptedPolicy(Mock(side_effect=StopIteration(PolicyEnd.COMPLETE)))
    with prepare(PauseOnUnavailable().run(runtime, Capabilities(), child)) as run:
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
    assert codec.meta() == values
    assert codec.encode(observation) is observation


@pytest.fixture
def controlled_runtime(monkeypatch):
    now = [1_000_000_000]
    calls = []
    runtime = Executor(lambda: now[0], simulated=True, charge=InferenceCharge.ZERO)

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


def _serve_scripted_sessions(
    start_server: StartServer,
    make_mock_model: Callable[..., MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    transport: str,
    ready: dict[str, Any],
) -> tuple[MagicMock, tuple[wire.ClientWire[Any], wire.HostPortAddress], list[list[dict[str, Any]]]]:
    """Serve sessions that send ``ready``, then acknowledge each end-session request.

    Return the model, the client wire and address, and the messages that each session receives.
    """
    sessions: list[list[dict[str, Any]]] = []

    async def scripted_session(server: PolicyServer, conn: server_wire.ServerConnection) -> None:
        received: list[dict[str, Any]] = []
        sessions.append(received)
        await conn.send(legacy_protocol.serialise(ready))
        with contextlib.suppress(wire.PeerDisconnected):
            while True:
                message = legacy_protocol.deserialise(await conn.receive())
                received.append(message)
                if message.get(protocol.END_SESSION):
                    await conn.send(legacy_protocol.serialise(message))

    monkeypatch.setattr(PolicyServer, '_serve_session', scripted_session)
    model = make_mock_model([], {})
    served = start_server(
        model,
        PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
        grpc=transport == 'grpc',
    )
    return model, served.ws() if transport == 'websocket' else served.grpc(), sessions


@pytest.mark.parametrize('transport', ['websocket', 'grpc'])
def test_a_server_that_announces_no_protocol_version_fails_once_with_the_rebuild_error(
    start_server: StartServer,
    make_mock_model: Callable[..., MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    transport: str,
):
    ready = {protocol.STATUS: protocol.ServerStatus.READY, protocol.META: {}}
    model, dial, sessions = _serve_scripted_sessions(start_server, make_mock_model, monkeypatch, transport, ready)
    with pytest.raises(PolicyCommandError, match=r'speaks protocol v1.*Rebuild the server on positronic >= 0\.3\.0'):
        InferenceClient(*dial).new_session()
    assert len(sessions) == 1
    model.assert_not_called()


@pytest.mark.parametrize('transport', ['websocket', 'grpc'])
def test_a_v2_server_opens_a_session_and_acknowledges_its_end(
    start_server: StartServer,
    make_mock_model: Callable[..., MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    transport: str,
):
    ready = {
        protocol.STATUS: protocol.ServerStatus.READY,
        protocol.PROTOCOL_VERSION: protocol.ProtocolVersion.V2.value,
        protocol.SESSION_ID: 'v2-session',
        protocol.META: {},
    }
    _, dial, sessions = _serve_scripted_sessions(start_server, make_mock_model, monkeypatch, transport, ready)
    session = InferenceClient(*dial).new_session()
    assert session.protocol_version is protocol.ProtocolVersion.V2
    assert session.session_id == 'v2-session'
    session.close()
    assert sessions == [[{protocol.SESSION_ID: 'v2-session', protocol.END_SESSION: True}]]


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


def test_a_deprecated_protocol_warns_and_keeps_its_session(monkeypatch: pytest.MonkeyPatch):
    notice = Deprecation(date(2020, 1, 1), date(2020, 7, 1), 'Upgrade the server to protocol v3.')
    monkeypatch.setitem(legacy_protocol.VERSIONS, 2, Version(protocol.ProtocolVersion.V2, notice))
    end = {protocol.SESSION_ID: 's', protocol.END_SESSION: True}
    conn = MagicMock(spec=wire.ClientConnection)
    conn.recv.side_effect = [
        legacy_protocol.serialise({
            protocol.STATUS: protocol.ServerStatus.READY,
            protocol.PROTOCOL_VERSION: protocol.ProtocolVersion.V2.value,
            protocol.SESSION_ID: 's',
            protocol.META: {},
        }),
        legacy_protocol.serialise({protocol.RESULT: []}),
        legacy_protocol.serialise(end),
    ]
    with pytest.warns(FutureWarning, match='policy protocol v2.*2020-07-01'):
        session = InferenceSession(conn)
    session.infer({'value': 42})
    session.close()
    sent = [legacy_protocol.deserialise(call.args[0]) for call in conn.send.call_args_list]
    assert sent == [{protocol.SESSION_ID: 's', protocol.OBSERVATION: {'value': 42}}, end]
    conn.close.assert_called_once()
