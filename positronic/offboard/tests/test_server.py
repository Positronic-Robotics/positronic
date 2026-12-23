import asyncio
import errno
import logging
import math
import os
import pathlib
import pickle
import signal
import socket
import stat
import threading
import time
import urllib.parse
from collections import deque
from collections.abc import Callable, Coroutine, Generator
from concurrent.futures import ThreadPoolExecutor
from types import FrameType, SimpleNamespace
from typing import Any, Self
from unittest.mock import MagicMock, patch

import configuronic as cfn
import pytest
from platform_client.policy_container import AUTH_TOKEN_ENV
from positronic_model_server import grpc_wire, protocol, server_wire, websocket_wire
from positronic_model_server import keys as offboard_keys
from positronic_model_server.spec import ARGS, SEQ
from positronic_wire import registry, wire
from positronic_wire import websocket as client_websocket
from positronic_wire.grpc import GrpcClientWire
from positronic_wire.websocket import WebsocketClientConnection
from websockets.client import ClientProtocol
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK, InvalidStatus
from websockets.frames import Frame, Opcode
from websockets.http11 import Response
from websockets.protocol import State
from websockets.sync.client import connect, unix_connect
from websockets.uri import parse_uri

from positronic.offboard import server as offboard_server
from positronic.offboard.client import (
    DOWNLINK_MS,
    UPLINK_MS,
    ConnectRetries,
    InferenceClient,
    InferenceSession,
    PolicyServerError,
)
from positronic.offboard.protocol import deserialise, serialise
from positronic.offboard.server import AUTH_HEADER, PolicyServer, bearer
from positronic.offboard.server_utils import warmup
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.offboard.tests.conftest import Served, StartServer
from positronic.policy import Codec
from positronic.policy import keys as policy_keys
from positronic.policy.base import Obs
from positronic.policy.codecs import EncodeImages
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
from positronic.policy.sequential import Sequential

# Short enough for a quick test, long enough that a loaded box reaches the first poll.
_A_MOMENT_IDLE = 0.5


def _bound_port(bound: websocket_wire.WebsocketWire) -> int:
    """The port a wire bound. A wire serving a socket bound none, and no test here asks one for a port."""
    served = bound.served_address
    assert isinstance(served, server_wire.ServedHostPort), 'the wire bound a socket, not a port'
    return served.port


class _FailingWire(server_wire.Wire):
    """Serves for ``after`` seconds, then raises."""

    def __init__(self, after: float):
        self._after = after
        self.stopped = False

    @property
    def served_address(self) -> server_wire.ServedHostPort:
        return server_wire.ServedHostPort('localhost', 0)

    async def start(
        self,
        session: server_wire.SessionHandler,
        keepalive: server_wire.KeepaliveHandler,
        authorized: server_wire.Authorized,
        *,
        accept_arguments: bool = True,
    ) -> None:
        pass

    async def serve(self) -> None:
        await asyncio.sleep(self._after)
        raise RuntimeError(f'the {self._after}s wire fell over')

    async def stop(self) -> None:
        self.stopped = True


class _UnbindableWire(server_wire.Wire):
    """A wire whose port is taken."""

    @property
    def served_address(self) -> server_wire.ServedHostPort:
        raise AssertionError('it never bound')

    async def start(
        self,
        session: server_wire.SessionHandler,
        keepalive: server_wire.KeepaliveHandler,
        authorized: server_wire.Authorized,
        *,
        accept_arguments: bool = True,
    ) -> None:
        raise OSError('that port is taken')

    async def serve(self) -> None:
        raise AssertionError('it never served')

    async def stop(self) -> None:
        pass


def test_a_server_with_no_wire_refuses_to_serve(make_mock_model):
    """A server that binds nothing answers nobody, so it raises instead of reporting itself ready."""
    server = PolicyServer(
        lambda: make_mock_model([], {}),
        PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
    )
    with pytest.raises(ValueError, match='at least one wire'):
        server.serve([], on_ready=lambda: pytest.fail('it reported ready with no wire bound'))


def test_a_wire_that_cannot_bind_stops_the_ones_that_did(make_mock_model):
    """A wire binds when it starts, and a startup that gives up frees the port an earlier wire took."""
    server = PolicyServer(
        lambda: make_mock_model([], {}),
        PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
    )
    bound = _FailingWire(_A_MOMENT_IDLE)
    with pytest.raises(OSError, match='that port is taken'):
        server.serve([bound, _UnbindableWire()])
    assert bound.stopped, 'the wire that had bound was left holding its port'


def _rebind_and_release(host: str, port: int) -> None:
    """Bind ``host`` on ``port`` and let it go again. It raises while anything else holds the port."""
    for sock in websocket_wire._listening_sockets(host, port):
        sock.close()


def test_a_websocket_wire_releases_its_port_when_startup_rolls_back(make_mock_model):
    """A ``WebsocketWire`` binds a real socket when it starts, and a startup that rolls back frees it."""
    server = PolicyServer(
        lambda: make_mock_model([], {}),
        PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
    )
    bound = websocket_wire.WebsocketWire(server_wire.ServedHostPort('localhost', 0))
    with pytest.raises(OSError, match='that port is taken'):
        server.serve([bound, _UnbindableWire()])
    # A leaked listener holds the port, and a fresh bind to it raises.
    _rebind_and_release('localhost', _bound_port(bound))


def test_a_websocket_wire_served_once_still_releases_its_port_on_a_later_rollback(make_mock_model):
    """A wire that served and stopped starts again with a fresh socket, and a rollback before it serves frees it."""
    server = PolicyServer(
        lambda: make_mock_model([], {}),
        PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
    )
    bound = websocket_wire.WebsocketWire(server_wire.ServedHostPort('localhost', 0))
    serving = threading.Thread(target=server.serve, args=([bound],))
    serving.start()
    time.sleep(_A_MOMENT_IDLE)
    server.shutdown()
    serving.join(timeout=10.0)
    assert not serving.is_alive(), 'the first serve did not end'
    with pytest.raises(OSError, match='that port is taken'):
        server.serve([bound, _UnbindableWire()])
    _rebind_and_release('localhost', _bound_port(bound))


def test_a_host_with_two_addresses_binds_each_of_them_on_one_port(monkeypatch):
    """A dual-stack host answers on both families, so a client reaches it at either address."""

    def both_loopbacks(host, port, *_args, **_kwargs):
        return [
            (socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, '', ('::1', port, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, '', ('127.0.0.1', port)),
        ]

    monkeypatch.setattr(websocket_wire, 'socket', SimpleNamespace(**(vars(socket) | {'getaddrinfo': both_loopbacks})))
    sockets = websocket_wire._listening_sockets('dual-stack.test', 0)
    try:
        assert [sock.getsockname()[0] for sock in sockets] == ['::1', '127.0.0.1']
        assert len({sock.getsockname()[1] for sock in sockets}) == 1, 'the two addresses took different ports'
    finally:
        for sock in sockets:
            sock.close()


def test_an_address_resolved_twice_binds_once(monkeypatch):
    """A second bind on the same address fails the whole set, so a repeated answer counts once."""

    def loopback_twice(host, port, *_args, **_kwargs):
        entry = (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, '', ('127.0.0.1', port))
        return [entry, entry]

    monkeypatch.setattr(websocket_wire, 'socket', SimpleNamespace(**(vars(socket) | {'getaddrinfo': loopback_twice})))
    sockets = websocket_wire._listening_sockets('twice.test', 0)
    try:
        assert [sock.getsockname()[0] for sock in sockets] == ['127.0.0.1']
    finally:
        for sock in sockets:
            sock.close()


def _loopback_then_ipv6_loopback(host, port, *_args, **_kwargs):
    return [
        (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, '', ('127.0.0.1', port)),
        (socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, '', ('::1', port, 0, 0)),
    ]


def _take_the_ipv6_port_before_each_bind(monkeypatch, times: int) -> list[socket.socket]:
    """Make another socket hold the IPv6 port before each of the next ``times`` binds to it. Returns the holders."""
    holders: list[socket.socket] = []
    real_socket = socket.socket

    class Contested(real_socket):
        def bind(self, address, /) -> None:
            if self.family == socket.AF_INET6 and isinstance(address, tuple) and address[1] and len(holders) < times:
                holder = real_socket(socket.AF_INET6, socket.SOCK_STREAM)
                holder.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                holder.bind(('::1', address[1]))
                holder.listen()
                holders.append(holder)
            super().bind(address)

    monkeypatch.setattr(
        websocket_wire,
        'socket',
        SimpleNamespace(**(vars(socket) | {'getaddrinfo': _loopback_then_ipv6_loopback, 'socket': Contested})),
    )
    return holders


def test_a_port_taken_on_a_later_address_draws_a_new_port_for_the_whole_set(monkeypatch):
    holders = _take_the_ipv6_port_before_each_bind(monkeypatch, times=2)
    try:
        sockets = websocket_wire._listening_sockets('dual-stack.test', 0)
    finally:
        taken = {holder.getsockname()[1] for holder in holders}
        for holder in holders:
            holder.close()
    try:
        assert [sock.getsockname()[0] for sock in sockets] == ['127.0.0.1', '::1']
        ports = {sock.getsockname()[1] for sock in sockets}
        assert len(ports) == 1, 'the two addresses took different ports'
        assert not ports & taken, 'the set bound a port another socket held'
    finally:
        for sock in sockets:
            sock.close()


def test_a_named_port_taken_on_a_later_address_is_refused(monkeypatch):
    """A caller that names the port gets that port or an error, never another one."""
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    holders = _take_the_ipv6_port_before_each_bind(monkeypatch, times=1)
    try:
        with pytest.raises(OSError) as refusal:
            websocket_wire._listening_sockets('dual-stack.test', port)
        assert refusal.value.errno == errno.EADDRINUSE
    finally:
        for holder in holders:
            holder.close()


def test_a_host_with_one_address_binds_one_socket_and_names_the_port_it_took():
    bound = websocket_wire.WebsocketWire(server_wire.ServedHostPort('127.0.0.1', 0))
    asyncio.run(bound.start(MagicMock(), MagicMock(), lambda _headers: True))
    try:
        assert len(bound._sockets) == 1
        assert _bound_port(bound) == bound._sockets[0].getsockname()[1] != 0
    finally:
        asyncio.run(bound.stop())
    _rebind_and_release('127.0.0.1', _bound_port(bound))


def test_a_failing_wire_reaches_the_caller_and_the_rest_are_logged(make_mock_model, caplog):
    """No wire ends in silence: one failure raises out of ``serve``, and ``serve`` logs every other one."""
    server = PolicyServer(
        lambda: make_mock_model([], {}),
        PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
    )
    with caplog.at_level(logging.ERROR, logger='positronic.offboard.server'):
        with pytest.raises(RuntimeError, match='the 0.05s wire fell over'):
            server.serve([_FailingWire(0.05), _FailingWire(0.1)])
    assert any('the 0.1s wire fell over' in record.getMessage() for record in caplog.records)


def test_an_idle_server_stops_itself(make_mock_model):
    """The idle watchdog ends every wire, and ``serve`` returns with no ``shutdown`` call."""
    server = PolicyServer(
        lambda: make_mock_model([], {}),
        PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
        idle_timeout_min=_A_MOMENT_IDLE / 60,
    )
    serving = threading.Thread(
        target=server.serve, args=([websocket_wire.WebsocketWire(server_wire.ServedHostPort('localhost', 0))],)
    )
    serving.start()
    serving.join(timeout=_A_MOMENT_IDLE * 20)
    assert not serving.is_alive(), 'the idle watchdog left the server running'


@pytest.fixture
def ending() -> Generator[list[str], None, None]:
    """What ends in turn. SIGTERM adds ``terminated``, and then raises ``SystemExit`` as the end of this process."""
    events: list[str] = []

    def terminate(signum: int, _frame: FrameType | None) -> None:
        events.append('terminated')
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield events
    finally:
        signal.signal(signal.SIGTERM, previous)


@pytest.mark.timeout(30.0)
@pytest.mark.parametrize(
    'served, client',
    [(websocket_wire.WebsocketWire, client_websocket.WebsocketClientWire), (grpc_wire.GrpcWire, GrpcClientWire)],
)
def test_sigterm_closes_the_model_before_it_reaches_the_process(
    make_mock_model: Callable[..., MagicMock],
    ending: list[str],
    served: Callable[[server_wire.ServedHostPort], server_wire.Wire],
    client: Callable[[], wire.ClientWire[wire.HostPortAddress]],
):
    """A model can own a child process, which lives on when SIGTERM ends the server before the model closes."""
    model = make_mock_model([], {})
    model.close.side_effect = lambda: ending.append('closed')
    server = PolicyServer(
        lambda: model, PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)))
    )
    bound = served(server_wire.ServedHostPort('127.0.0.1', 0))

    def terminate_with_a_session_open():
        address = bound.served_address
        assert isinstance(address, server_wire.ServedHostPort)
        InferenceClient(client(), wire.HostPortAddress('127.0.0.1', address.port, wire.SESSION_PATH, '')).new_session()
        os.kill(os.getpid(), signal.SIGTERM)

    with pytest.raises(SystemExit):
        server.serve([bound], on_ready=threading.Thread(target=terminate_with_a_session_open, daemon=True).start)

    assert ending == ['closed', 'terminated']


@pytest.mark.timeout(30.0)
def test_sigterm_during_the_load_closes_the_loaded_model(make_mock_model: Callable[..., MagicMock], ending: list[str]):
    model = make_mock_model([], {})
    model.close.side_effect = lambda: ending.append('closed')

    def load() -> Model:
        os.kill(os.getpid(), signal.SIGTERM)
        return model

    server = PolicyServer(
        load, PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)))
    )
    with pytest.raises(SystemExit):
        server.serve([websocket_wire.WebsocketWire(server_wire.ServedHostPort('127.0.0.1', 0))])

    assert ending == ['closed', 'terminated']


@pytest.mark.timeout(30.0)
def test_sigterm_before_the_event_loop_starts_is_not_lost(
    make_mock_model: Callable[..., MagicMock], ending: list[str], monkeypatch: pytest.MonkeyPatch
):
    model = make_mock_model([], {})
    model.close.side_effect = lambda: ending.append('closed')
    run = asyncio.run

    def run_after_sigterm(main: Coroutine[Any, Any, None]) -> None:
        signal.raise_signal(signal.SIGTERM)
        run(main)

    monkeypatch.setattr(offboard_server, 'asyncio', SimpleNamespace(**(vars(asyncio) | {'run': run_after_sigterm})))
    server = PolicyServer(
        lambda: model, PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)))
    )
    with pytest.raises(SystemExit):
        server.serve([websocket_wire.WebsocketWire(server_wire.ServedHostPort('127.0.0.1', 0))])

    assert ending == ['closed', 'terminated']


@pytest.fixture
def stub_server(start_server, make_mock_model) -> tuple[str, int, PolicyServer, MagicMock]:
    meta = {'model_name': 'stub', 'type': 'stub', policy_keys.CHECKPOINT_ID: 'stub'}
    policy = make_mock_model([{'action': [1, 2, 3]}], meta)
    host, port, server, *_ = start_server(
        policy, PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)))
    )
    return host, port, server, policy


def test_full_inference_cycle(stub_server):
    host, port, _server, policy = stub_server
    client = InferenceClient(
        client_websocket.WebsocketClientWire(), wire.HostPortAddress(host, port, wire.SESSION_PATH, '')
    )
    session = client.new_session()
    try:
        assert session.metadata['model_name'] == 'stub'
        assert session.metadata['type'] == 'stub'
        assert (
            session.metadata[offboard_keys.LOCAL_STACK]
            == Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)).to_spec()
        )
        assert policy_keys.POSITRONIC_VERSION in session.metadata

        obs = {'image': 'test'}
        result = session.infer(obs)
        assert result == [{'action': [1, 2, 3]}]
        policy.assert_called_with(obs, session_id=session.session_id)
    finally:
        session.close()


def test_a_deployment_asks_for_jpeg_frames_unless_it_says_otherwise(stub_server):
    host, port, *_ = stub_server
    client = InferenceClient(
        client_websocket.WebsocketClientWire(), wire.HostPortAddress(host, port, wire.SESSION_PATH, '')
    )
    session = client.new_session()
    try:
        assert session.metadata[policy_keys.COMPRESS_IMAGES] is True
    finally:
        session.close()


def test_the_server_negotiates_no_deflate_with_a_client_that_offers_it(stub_server):
    """A stock websockets client offers permessage-deflate, and the session still opens uncompressed."""
    host, port, *_ = stub_server
    with connect(f'ws://{host}:{port}{wire.SESSION_PATH}') as ws:
        assert ws.protocol.extensions == []
        assert deserialise(ws.recv(timeout=10))[protocol.STATUS] == protocol.ServerStatus.READY


def test_no_codec(stub_server):
    host, port, _server, _policy = stub_server
    client = InferenceClient(
        client_websocket.WebsocketClientWire(), wire.HostPortAddress(host, port, wire.SESSION_PATH, '')
    )
    session = client.new_session()
    try:
        result = session.infer({'obs': 'data'})
        assert result == [{'action': [1, 2, 3]}]
    finally:
        session.close()


def test_a_session_route_that_names_a_checkpoint_is_refused(stub_server):
    """A route that names a checkpoint opens no session: the server serves one checkpoint."""
    host, port, *_ = stub_server
    with pytest.raises(InvalidStatus):
        connect(f'ws://{host}:{port}{wire.SESSION_PATH}/other').close()


def test_a_client_that_leaves_mid_inference_is_a_lost_peer_not_an_error(stub_server, caplog):
    """The answer meets a closed socket; the wire reports a lost peer, and the server logs no error."""
    host, port, _server, policy = stub_server
    finished = threading.Event()
    ended = threading.Event()

    def infer(obs, *, session_id):
        time.sleep(0.3)
        finished.set()
        return [{'action': [1, 2, 3]}]

    def end_session(session_id):
        assert finished.is_set()
        ended.set()

    policy.side_effect = infer
    policy.end_session.side_effect = end_session
    ws = connect(f'ws://{host}:{port}/api/v1/session')
    while (ready := deserialise(ws.recv(timeout=10))).get(protocol.STATUS) != protocol.ServerStatus.READY:
        pass
    with caplog.at_level(logging.INFO, logger='positronic.offboard.server'):
        ws.send(serialise({protocol.SESSION_ID: ready[protocol.SESSION_ID], protocol.OBSERVATION: {'image': 'test'}}))
        ws.close()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not any('Client disconnected' in r.getMessage() for r in caplog.records):
            time.sleep(0.05)
    assert any('Client disconnected' in r.getMessage() for r in caplog.records)
    assert ended.wait(timeout=5)
    policy.end_session.assert_called_once_with(ready[protocol.SESSION_ID])
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []


class _IdentityCodec(Codec):
    def encode(self, data):
        return data

    def _decode_single(self, data):
        return data

    @property
    def meta(self):
        return {'codec': 'identity'}


@pytest.fixture
def codec_server(start_server, make_mock_model) -> tuple[str, int, MagicMock]:
    policy = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub', 'type': 'stub'})
    host, port, *_ = start_server(
        policy,
        PolicyDeployment(
            Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)), codec=_IdentityCodec()
        ),
    )
    return host, port, policy


def test_codec_wrapping(codec_server):
    host, port, _policy = codec_server
    client = InferenceClient(
        client_websocket.WebsocketClientWire(), wire.HostPortAddress(host, port, wire.SESSION_PATH, '')
    )
    session = client.new_session()
    try:
        assert session.metadata['codec'] == 'identity'
        result = session.infer({'obs': 'data'})
        assert result == [{'action': [1, 2, 3]}]
    finally:
        session.close()


def test_the_served_timing_stamps_the_receipt_and_the_send_so_the_client_splits_the_wire_time(stub_server):
    host, port, _server, _policy = stub_server
    session = InferenceClient(
        client_websocket.WebsocketClientWire(), wire.HostPortAddress(host, port, wire.SESSION_PATH, '')
    ).new_session()
    try:
        before_ns = time.time_ns()
        session.infer({'image': 'test'})
        after_ns = time.time_ns()
        served = session.served_timing
        assert before_ns <= served[protocol.TIMING_RECEIVED_NS] <= served[protocol.TIMING_SENT_NS] <= after_ns
        assert session.wire_timing[UPLINK_MS] >= 0
        assert session.wire_timing[DOWNLINK_MS] >= 0
    finally:
        session.close()


def test_a_failed_inference_leaves_no_served_timing_behind(stub_server):
    """The timing block belongs to the answer it arrived with; a failed round trip has none."""
    host, port, _server, policy = stub_server
    policy.side_effect = [[{'action': [1, 2, 3]}], RuntimeError('shape mismatch'), [{'action': [1, 2, 3]}]]
    session = InferenceClient(
        client_websocket.WebsocketClientWire(), wire.HostPortAddress(host, port, wire.SESSION_PATH, '')
    ).new_session()
    try:
        session.infer({'image': 'test'})
        assert protocol.TIMING_SERVED in session.served_timing
        with pytest.raises(RuntimeError, match='shape mismatch'):
            session.infer({'image': 'test'})
        assert session.served_timing == {}
        session.infer({'image': 'test'})
        with pytest.raises(TypeError):
            session.infer({'image': object()})
        assert session.served_timing == {}
    finally:
        session.close()


def test_a_failed_inference_names_the_type_of_its_error(stub_server):
    host, port, _server, policy = stub_server
    policy.side_effect = [TimeoutError(), RuntimeError('shape mismatch')]
    session = InferenceClient(
        client_websocket.WebsocketClientWire(), wire.HostPortAddress(host, port, wire.SESSION_PATH, '')
    ).new_session()
    try:
        with pytest.raises(RuntimeError, match='^Server error: TimeoutError: $'):
            session.infer({'image': 'test'})
        with pytest.raises(RuntimeError, match='^Server error: RuntimeError: shape mismatch$'):
            session.infer({'image': 'test'})
    finally:
        session.close()


def test_a_server_s_error_answer_holds_the_answer_of_the_server(
    stub_server: tuple[str, int, PolicyServer, MagicMock],
) -> None:
    host, port, _server, policy = stub_server
    policy.side_effect = [RuntimeError('shape mismatch')]
    session = InferenceClient(
        client_websocket.WebsocketClientWire(), wire.HostPortAddress(host, port, wire.SESSION_PATH, '')
    ).new_session()
    try:
        with pytest.raises(PolicyServerError) as answered:
            session.infer({'image': 'test'})
    finally:
        session.close()
    assert answered.value.answer == 'RuntimeError: shape mismatch'
    assert str(answered.value) == 'Server error: RuntimeError: shape mismatch'


def test_a_server_s_error_answer_survives_a_pickle_round_trip():
    copied = pickle.loads(pickle.dumps(PolicyServerError('RuntimeError: shape mismatch')))
    assert type(copied) is PolicyServerError
    assert copied.answer == 'RuntimeError: shape mismatch'
    assert str(copied) == 'Server error: RuntimeError: shape mismatch'


def test_warmup_calls_the_model_without_closing_it(make_mock_model):
    policy = make_mock_model([{'action': [1, 2, 3]}], {})
    obs = {'obs': 'zeros'}

    warmup(policy, obs)

    session_id = policy.call_args.kwargs['session_id']
    policy.assert_called_once_with(obs, session_id=session_id)
    policy.end_session.assert_called_once_with(session_id)
    policy.close.assert_not_called()


def test_warmup_failure_propagates_without_closing_the_model(make_mock_model):
    policy = make_mock_model([], {})
    policy.side_effect = RuntimeError('shape mismatch')

    with pytest.raises(RuntimeError, match='shape mismatch'):
        warmup(policy, {})

    policy.end_session.assert_called_once_with(policy.call_args.kwargs['session_id'])
    policy.close.assert_not_called()


def test_local_stack_declared_in_handshake(start_server, make_mock_model):
    stub = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub', 'type': 'stub'})
    pipeline = PolicyDeployment(
        Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)), codec=_IdentityCodec()
    )
    host, port, *_ = start_server(stub, pipeline)
    client = InferenceClient(
        client_websocket.WebsocketClientWire(), wire.HostPortAddress(host, port, wire.SESSION_PATH, '')
    )
    session = client.new_session()
    try:
        assert (
            session.metadata[offboard_keys.LOCAL_STACK]
            == Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)).to_spec()
        )
    finally:
        session.close()


@pytest.fixture
def unix_stub_server(start_server, socket_path, make_mock_model) -> tuple[Served, MagicMock]:
    policy = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub'})
    served = start_server(
        policy,
        PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
        uds=socket_path,
    )
    return served, policy


def test_a_pipeline_served_over_a_unix_socket(unix_stub_server, socket_path):
    served, policy = unix_stub_server
    client = InferenceClient(*served.unix())

    session = client.new_session()
    try:
        assert session.metadata['model_name'] == 'stub'
        assert (
            session.metadata[offboard_keys.LOCAL_STACK]
            == Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)).to_spec()
        )
        assert session.metadata[offboard_keys.UDS] == socket_path
        assert offboard_keys.HOST not in session.metadata
        assert offboard_keys.PORT not in session.metadata

        obs = {'image': 'test'}
        assert session.infer(obs) == [{'action': [1, 2, 3]}]
        policy.assert_called_with(obs, session_id=session.session_id)
    finally:
        session.close()


def test_session_end_leaves_time_to_read_the_ack(unix_stub_server, socket_path):
    _served, model = unix_stub_server
    with unix_connect(socket_path, uri=f'ws://localhost{wire.SESSION_PATH}') as conn:
        ready = deserialise(conn.recv(timeout=5))
        message = {protocol.SESSION_ID: ready[protocol.SESSION_ID], protocol.END_SESSION: True}
        conn.send(serialise(message))
        assert deserialise(conn.recv(timeout=5)) == message
        model.end_session.assert_called_once_with(ready[protocol.SESSION_ID])
        assert conn.ping().wait(5), 'The server closed before the client could read the acknowledgement'


# ``unix_connect`` reads in a thread and answers a close at once. When the server closed the socket first, that answer
# fails, and the client drops the frames that it read with the close.
class _SansIOClient:
    """The sans-I/O ``websockets`` client on a Unix socket. It reads only in ``recv``, and it sends no close reply."""

    def __init__(self, socket_path: pathlib.Path, query: str = ''):
        self._protocol = ClientProtocol(parse_uri(f'ws://localhost{wire.SESSION_PATH}{query}'))
        self._messages: deque[bytes] = deque()
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._socket.settimeout(5)
        self._socket.connect(str(socket_path))
        self._protocol.send_request(self._protocol.connect())
        self._flush()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self._socket.close()

    def _flush(self) -> None:
        self._socket.sendall(b''.join(self._protocol.data_to_send()))

    def send(self, message: bytes) -> None:
        self._protocol.send_binary(message)
        self._flush()

    def recv(self) -> bytes:
        while not self._messages:
            if self._protocol.state is State.CLOSED:
                raise self._protocol.close_exc
            if data := self._socket.recv(4096):
                self._protocol.receive_data(data)
            else:
                self._protocol.receive_eof()
            self._messages.extend(
                bytes(event.data)
                for event in self._protocol.events_received()
                if isinstance(event, Frame) and event.opcode is Opcode.BINARY
            )
        return self._messages.popleft()


def test_the_server_closes_an_ended_session_after_the_ack(unix_stub_server, socket_path, monkeypatch):
    monkeypatch.setattr(websocket_wire.WebsocketWire, 'CLOSE_TIMEOUT_SEC', 0.05)
    _served, model = unix_stub_server
    with _SansIOClient(pathlib.Path(socket_path)) as client:
        ready = deserialise(client.recv())
        message = {protocol.SESSION_ID: ready[protocol.SESSION_ID], protocol.END_SESSION: True}
        client.send(serialise(message))
        assert deserialise(client.recv()) == message
        model.end_session.assert_called_once_with(ready[protocol.SESSION_ID])
        with pytest.raises(ConnectionClosedOK):
            client.recv()


def test_a_refused_session_leaves_time_to_read_the_error(unix_stub_server, socket_path):
    with unix_connect(socket_path, uri=f'ws://localhost{wire.SESSION_PATH}?scale=1') as conn:
        assert deserialise(conn.recv(timeout=5))[protocol.STATUS] == protocol.ServerStatus.ERROR
        assert conn.ping().wait(5), 'The server closed before the client could read the error'


def test_the_server_closes_a_refused_session_after_the_error(unix_stub_server, socket_path, monkeypatch):
    monkeypatch.setattr(websocket_wire.WebsocketWire, 'CLOSE_TIMEOUT_SEC', 0.05)
    with _SansIOClient(pathlib.Path(socket_path), '?scale=1') as client:
        assert deserialise(client.recv())[protocol.STATUS] == protocol.ServerStatus.ERROR
        with pytest.raises(ConnectionClosedError) as closed:
            client.recv()
        assert closed.value.rcvd is not None and closed.value.rcvd.code == 1008


def test_a_probe_over_a_socket_answers_for_the_server_that_bound_it(unix_stub_server):
    """A coordinator preflights an endpoint with ``probe`` alone, and a socket answers it like a port."""
    served, _policy = unix_stub_server
    client_wire, address = served.unix()

    assert client_wire.probe(address, None, 5.0) is None


def test_a_probe_of_a_socket_nothing_has_bound_is_no_answer(socket_path):
    """A path no server has bound yet can still become one, so the probe says to wait rather than refuse."""
    client_wire = registry.client_wire('websocket_unix')
    address = wire.UnixSocketAddress(pathlib.Path(socket_path), wire.SESSION_PATH, '')

    assert client_wire.probe(address, None, 1.0) is wire.Refusal.SILENT


def test_a_socket_path_that_reads_as_a_url_is_dialled_as_the_filename_it_is(start_server, socket_path, make_mock_model):
    """The socket is a path the wire hands to the kernel, so the spellings a URL would have to escape
    — a space, a percent, the route marker itself — reach it unchanged."""
    odd = pathlib.Path(socket_path).parent / 'a b%c' / 'api' / 'v1'
    odd.mkdir(parents=True)
    uds = str(odd / 's.sock')
    policy = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub'})
    served = start_server(
        policy, PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))), uds=uds
    )

    client = InferenceClient(*served.unix())

    assert str(served.uds) == uds
    session = client.new_session()
    try:
        assert session.infer({'obs': 'data'}) == [{'action': [1, 2, 3]}]
    finally:
        session.close()


def _dial_socket(uds: str, **settings) -> InferenceClient:
    """A client for a socket no server need have bound yet, as a co-located one is built."""
    client_wire = registry.client_wire('websocket_unix')
    address = wire.UnixSocketAddress(pathlib.Path(uds), wire.SESSION_PATH, '')
    return InferenceClient(client_wire, address, **settings)


@pytest.mark.timeout(60.0)
def test_a_client_waits_for_a_socket_the_server_has_not_bound_yet(start_server, socket_path, make_mock_model):
    """``serve`` binds only once the model has loaded, so a co-located client starting beside its
    server finds no socket at all for that interval."""
    policy = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub'})
    pipeline = PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)))
    late = threading.Timer(1.5, lambda: start_server(policy, pipeline, uds=socket_path))
    late.start()

    try:
        session = _dial_socket(socket_path, connect_deadline=30.0).new_session()
    finally:
        late.join()
    try:
        assert session.metadata['model_name'] == 'stub'
        assert session.infer({'obs': 'data'}) == [{'action': [1, 2, 3]}]
    finally:
        session.close()


@pytest.mark.timeout(60.0)
def test_a_client_waits_for_a_server_restarting_over_the_socket_it_left(start_server, socket_path, make_mock_model):
    """A bound path whose server has gone refuses the dial, and the successor binds over it. The wait
    covers that restart as it covers a first start."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as gone:
        gone.bind(socket_path)
    policy = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub'})
    pipeline = PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)))
    late = threading.Timer(1.5, lambda: start_server(policy, pipeline, uds=socket_path))
    late.start()

    try:
        session = _dial_socket(socket_path, connect_deadline=30.0).new_session()
    finally:
        late.join()
    try:
        assert session.infer({'obs': 'data'}) == [{'action': [1, 2, 3]}]
    finally:
        session.close()


def test_a_dial_this_process_broke_fails_at_once_over_a_live_socket(unix_stub_server, socket_path):
    """A descriptor limit is this process's own, so no server appearing clears it. The socket is live
    and the path says so, which is exactly when reading the path alone would wait out the deadline."""
    started = time.monotonic()

    with patch('positronic_wire.websocket.unix_connect') as dial:
        dial.side_effect = OSError(errno.EMFILE, 'Too many open files')
        with pytest.raises(wire.ConnectRefused) as refusal:
            _dial_socket(socket_path, connect_deadline=30.0).new_session()

    assert refusal.value.refusal is wire.Refusal.FINAL
    assert 'Too many open files' in str(refusal.value)
    assert time.monotonic() - started < 5.0


def test_a_dial_at_a_path_holding_something_that_is_not_a_socket_fails_at_once(socket_path):
    """No waiting clears a wrong path. Which errno says so differs by platform, so this asserts the
    connect deadline goes unspent."""
    pathlib.Path(socket_path).write_text('not a socket')
    started = time.monotonic()

    with pytest.raises(wire.ConnectRefused) as refusal:
        _dial_socket(socket_path, connect_deadline=30.0).new_session()

    assert refusal.value.refusal is wire.Refusal.FINAL
    assert time.monotonic() - started < 5.0


def test_a_server_binds_over_the_socket_an_earlier_run_left(start_server, socket_path, make_mock_model):
    policy = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub'})
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stale:
        stale.bind(socket_path)

    served = start_server(
        policy,
        PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
        uds=socket_path,
    )

    session = InferenceClient(*served.unix()).new_session()
    session.close()


def test_a_path_that_is_not_a_socket_is_refused_and_left_alone(socket_path):
    """A wrong ``uds`` is refused, and the file it names stays as it was."""
    path = pathlib.Path(socket_path)
    path.write_text('not a socket')

    with pytest.raises(OSError) as refusal:
        websocket_wire.claim_socket_path(path)

    assert refusal.value.errno == errno.EADDRINUSE
    assert path.read_text() == 'not a socket'


@pytest.mark.timeout(30.0)
def test_a_second_claim_on_one_path_is_refused_and_the_first_goes_on_serving(socket_path):
    """The bind is the claim, so two servers starting on one absent path cannot both pass it."""
    held = websocket_wire.claim_socket_path(pathlib.Path(socket_path))
    try:
        with pytest.raises(OSError) as refusal:
            websocket_wire.claim_socket_path(pathlib.Path(socket_path))
        assert refusal.value.errno == errno.EADDRINUSE
        assert socket_path in str(refusal.value)

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(socket_path)
        assert held.accept()[0].close() is None
    finally:
        held.close()


def test_a_claimed_socket_keeps_the_mode_the_umask_gives(socket_path):
    """A restrictive umask is the deployment's choice, and widening it would open the socket to every
    local account that can reach the directory."""
    previous = os.umask(0o077)
    try:
        sock = websocket_wire.claim_socket_path(pathlib.Path(socket_path))
    finally:
        os.umask(previous)
    try:
        assert stat.S_IMODE(os.stat(socket_path).st_mode) & 0o077 == 0
    finally:
        sock.close()


@pytest.mark.timeout(30.0)
def test_a_server_refuses_a_socket_a_live_server_listens_on(socket_path, make_mock_model):
    """``asyncio.create_unix_server`` unlinks the file it finds, so only a refusal here keeps the
    address with the server that owns it."""
    policy = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub'})
    server = PolicyServer(
        lambda: policy, PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)))
    )

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as live:
        live.bind(socket_path)
        live.listen()

        with pytest.raises(OSError) as refusal:
            server.serve([websocket_wire.WebsocketWire(websocket_wire.ServedUnixSocket(pathlib.Path(socket_path)))])
        assert refusal.value.errno == errno.EADDRINUSE
        assert socket_path in str(refusal.value)

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(socket_path)
        assert live.accept()[0].close() is None


def test_a_server_refuses_a_relative_socket_path():
    """A relative path is resolved against the directory the server was started from, so the path an
    operator wrote and the path a client dials would part company on the next start."""
    with pytest.raises(ValueError, match='relative socket path'):
        websocket_wire.WebsocketWire(websocket_wire.ServedUnixSocket(pathlib.Path('policy.sock')))


_INFER = 'infer'


class _ScriptedModel(Model):
    """A model returning the same untimestamped chunk on every call."""

    def __call__(self, obs, *, session_id: str):
        return [{'a': 1.0}, {'a': 2.0}, {'a': 3.0}]


def _tunable_pipe(paths: tuple[str, ...] = (), record_stats: bool = True, plan_key: str = policy_keys.PLAN):
    return PolicyDeployment(
        Sequential(
            TrajectoryPlayer(plan_key=plan_key, record_stats=record_stats),
            ChunkedSchedule(fps=10),
            EncodeImages(paths=[[key] for key in paths]),
        )
    )


def _param_session(host: str, port: int, query: list[tuple[str, str]]) -> InferenceSession:
    uri = f'ws://{host}:{port}/api/v1/session?' + urllib.parse.urlencode(query)
    return InferenceSession(WebsocketClientConnection(connect(uri)))


@pytest.fixture
def param_server(start_server, make_mock_model) -> Generator[tuple[str, int], None, None]:
    stub = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub', 'type': 'stub'})
    host, port, *_ = start_server(stub, cfn.Config(_tunable_pipe))
    yield host, port


def test_session_params_override_declared_local_stack(param_server):
    host, port = param_server
    session = _param_session(host, port, [('paths', '["camera"]')])
    try:
        stack = session.metadata['local_stack']['seq'][-1]
        assert stack['name'] == 'encode_images'
        assert stack['args']['paths'] == [['camera']]
    finally:
        session.close()


def test_session_params_coerce_json_values(param_server):
    host, port = param_server
    session = _param_session(host, port, [('record_stats', 'false')])
    try:
        assert session.metadata['local_stack']['seq'][0]['args']['record_stats'] is False
    finally:
        session.close()


def _fps_pipe(fps: float = 10.0):
    return PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=fps)))


def test_session_param_retunes_the_client_schedule(start_server):
    host, port, *_ = start_server(_ScriptedModel(), cfn.Config(_fps_pipe))

    default_session = _param_session(host, port, [])
    tuned_session = _param_session(host, port, [('fps', '5')])
    try:
        assert default_session.metadata[offboard_keys.LOCAL_STACK][SEQ][1][ARGS]['fps'] == 10
        assert tuned_session.metadata[offboard_keys.LOCAL_STACK][SEQ][1][ARGS]['fps'] == 5
        assert default_session.infer({}) == tuned_session.infer({})
    finally:
        default_session.close()
        tuned_session.close()


def test_the_model_is_built_once_and_serves_every_session(make_mock_model):
    policy = make_mock_model([{'action': [1, 2, 3]}], {policy_keys.CHECKPOINT_ID: '100'})
    build = MagicMock(return_value=policy)
    server = PolicyServer(build, cfn.Config(_fps_pipe))
    ws = websocket_wire.WebsocketWire(server_wire.ServedHostPort('localhost', 0))
    ready = threading.Event()
    serving = threading.Thread(target=server.serve, args=([ws], ready.set), daemon=True)
    serving.start()
    try:
        assert ready.wait(timeout=10.0)
        port = _bound_port(ws)
        for query in ([], [('fps', '5')]):
            session = _param_session('localhost', port, query)
            try:
                assert session.metadata[policy_keys.CHECKPOINT_ID] == '100'
            finally:
                session.close()
        build.assert_called_once_with()
    finally:
        server.shutdown()
        serving.join(timeout=10.0)


class _GatedModel(Model):
    """Holds each call until the test releases it, and counts the most calls that were in at once."""

    def __init__(self):
        self._entered = threading.Condition()
        self._in = 0
        self.most_at_once = 0
        self.release = threading.Event()

    def __call__(self, obs: Obs, *, session_id: str):
        with self._entered:
            self._in += 1
            self.most_at_once = max(self.most_at_once, self._in)
            self._entered.notify_all()
        try:
            assert self.release.wait(timeout=10.0), 'the test did not release the call'
        finally:
            with self._entered:
                self._in -= 1
        return [{'a': 1.0}]

    def reaches(self, calls_at_once: int, timeout: float) -> bool:
        with self._entered:
            return self._entered.wait_for(lambda: self.most_at_once >= calls_at_once, timeout)


class _IndependentGatedModel(_GatedModel):
    independent_sessions = True


@pytest.mark.parametrize(('model_type', 'most_at_once'), [(_GatedModel, 1), (_IndependentGatedModel, 2)])
def test_only_a_model_with_independent_sessions_runs_the_calls_of_two_sessions_at_once(
    start_server: StartServer, model_type: type[_GatedModel], most_at_once: int
):
    model = model_type()
    host, port, *_ = start_server(model, _fps_pipe())
    client = InferenceClient(
        client_websocket.WebsocketClientWire(), wire.HostPortAddress(host, port, wire.SESSION_PATH, '')
    )
    sessions = [client.new_session(), client.new_session()]
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(session.infer, {}) for session in sessions]
            try:
                assert model.reaches(most_at_once, timeout=10.0)
                assert not model.reaches(most_at_once + 1, timeout=_A_MOMENT_IDLE)
            finally:
                model.release.set()
            answers = [call.result(timeout=10.0) for call in calls]
    finally:
        for session in sessions:
            session.close()
    assert answers == [[{'a': 1.0}], [{'a': 1.0}]]


def test_unknown_session_param_rejected(param_server):
    host, port = param_server
    with pytest.raises(RuntimeError, match='nonexistent'):
        _param_session(host, port, [('nonexistent', '1')])


def _codec_valued_pipe(codec: Codec):
    return PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)), codec)


class _Shift(Codec):
    """Adds ``by`` to the observation and takes it from the action. ``meta`` states ``by`` under ``name``."""

    def __init__(self, name: str, by: float):
        self._name, self._by = name, by

    def encode(self, data: dict[str, Any]) -> dict[str, Any]:
        return {'x': data['x'] + self._by}

    def _decode_single(self, data: dict[str, Any]) -> dict[str, Any]:
        return {'x': data['x'] - self._by}

    @property
    def meta(self) -> dict[str, Any]:
        return {self._name: self._by}


class _Double(Codec):
    def encode(self, data: dict[str, Any]) -> dict[str, Any]:
        return {'x': data['x'] * 2}

    def _decode_single(self, data: dict[str, Any]) -> dict[str, Any]:
        return {'x': data['x'] * 2}


class _EchoModel(Model):
    """Answers each observation with itself, and keeps it in ``received``."""

    def __init__(self):
        self.received: list[Obs] = []

    def __call__(self, obs: Obs, *, session_id: str):
        self.received.append(obs)
        return [obs]


def _model_input_pipe(by: float = 1.0):
    return PolicyDeployment(
        Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)),
        _Double(),
        model_input=_Shift('shift', by),
    )


@pytest.mark.parametrize(('query', 'by'), [([], 1.0), ([('by', '5')], 5.0)], ids=['launched', 'session'])
def test_the_model_input_runs_inside_the_codec_and_takes_a_session_param(
    start_server: StartServer, query: list[tuple[str, str]], by: float
):
    model = _EchoModel()
    host, port, *_ = start_server(model, cfn.Config(_model_input_pipe))
    session = _param_session(host, port, query)
    try:
        assert session.metadata['shift'] == by
        assert session.infer({'x': 3.0}) == [{'x': 12.0}]
    finally:
        session.close()
    assert model.received == [{'x': 6.0 + by}]


def test_a_codec_and_a_model_input_that_disagree_on_metadata_are_refused():
    local = ChunkedSchedule(fps=10)

    with pytest.raises(ValueError, match='disagree on metadata'):
        PolicyDeployment(local, _Shift('shift', 1.0), model_input=_Shift('shift', 2.0))


def test_import_string_session_params_rejected(param_server, start_server, make_mock_model):
    host, port = param_server
    with pytest.raises(RuntimeError, match='import syntax'):
        _param_session(host, port, [('record_stats', '"@os.system"')])
    # Nested values are refused too, and the error names the position inside the value.
    with pytest.raises(RuntimeError, match=r'paths\[0\]'):
        _param_session(host, port, [('paths', '["@os.getcwd"]')])
    # The relative form is no safer: leading dots walk up the module tree from the key's current
    # value, and `codec` holds a config, so they resolve.
    pipe = cfn.Config(_codec_valued_pipe, codec=cfn.Config(_IdentityCodec))
    host, port, *_ = start_server(make_mock_model([], {}), pipe)
    with pytest.raises(RuntimeError, match='import syntax'):
        _param_session(host, port, [('codec', '".....os.system"')])


def test_dotted_param_is_data_where_it_could_not_import(param_server):
    """A leading-dot value stays a plain string on a key that gives imports no base to resolve
    against — so ordinary path-ish values are usable as data."""
    host, port = param_server
    session = _param_session(host, port, [('plan_key', '"./data"')])
    try:
        assert session.metadata['local_stack']['seq'][0]['args']['plan_key'] == './data'
    finally:
        session.close()


def test_a_session_param_cannot_reach_the_model(param_server):
    """The pipeline config holds no model, so a key that names one is an unknown key."""
    host, port = param_server
    with pytest.raises(RuntimeError, match='model'):
        _param_session(host, port, [('model.checkpoint', '"other"')])


def test_plain_pipe_server_rejects_session_params(start_server, make_mock_model):
    stub = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub', 'type': 'stub'})
    host, port, *_ = start_server(stub, _tunable_pipe())
    with pytest.raises(RuntimeError, match='config-launched'):
        _param_session(host, port, [('record_stats', 'false')])


def test_duplicate_session_param_keys_rejected(param_server):
    host, port = param_server
    with pytest.raises(RuntimeError, match='[Dd]uplicate'):
        _param_session(host, port, [('record_stats', 'false'), ('record_stats', 'true')])


_TOKEN = 'test-secret-token'

# The deployed endpoint the ``endpoint`` marker's tests address. Unset, those tests serve their own server
# and prove its behaviour; set, the same assertions run through whatever ingress fronts that deployment,
# which is the only place the two can disagree.
ENDPOINT_HOST_ENV = 'POSITRONIC_ENDPOINT_HOST'
ENDPOINT_PORT_ENV = 'POSITRONIC_ENDPOINT_PORT'
ENDPOINT_WIRE_ENV = 'POSITRONIC_ENDPOINT_WIRE'
_LIVE_HOST = os.environ.get(ENDPOINT_HOST_ENV)


@pytest.fixture
def authed_endpoint(start_server, make_mock_model) -> tuple[tuple[wire.ClientWire, wire.SessionAddress], str]:
    """An authenticated server's wire and session address, and the token gating it."""
    if _LIVE_HOST:
        address = wire.HostPortAddress(_LIVE_HOST, int(os.environ[ENDPOINT_PORT_ENV]), wire.SESSION_PATH, '')
        return (registry.client_wire(os.environ[ENDPOINT_WIRE_ENV]), address), os.environ[AUTH_TOKEN_ENV]
    policy = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub'})
    served = start_server(
        policy,
        PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
        auth_token=_TOKEN,
    )
    return served.ws(), _TOKEN


@pytest.mark.endpoint
@pytest.mark.parametrize(
    'make_header',
    [
        pytest.param(lambda token: None, id='absent'),
        pytest.param(lambda token: bearer(f'not-{token}'), id='wrong-token'),
        pytest.param(lambda token: token, id='no-bearer-prefix'),
    ],
)
def test_auth_rejects_requests_without_the_token(authed_endpoint, make_header, monkeypatch):
    # A 403 buys retries for a backend that may be merely cold. This one is refusing, so those attempts and
    # the waits between them are dead time; `TestNewSessionRetriesRefusedConnects` tests the budget.
    monkeypatch.setattr(ConnectRetries, 'MAX_FORBIDDEN_ATTEMPTS', 1)
    endpoint, token = authed_endpoint
    header = make_header(token)
    client = InferenceClient(*endpoint, headers=None if header is None else {AUTH_HEADER: header})
    with pytest.raises(wire.ConnectRefused) as refused:
        client.new_session()
    assert refused.value.refusal is wire.Refusal.FORBIDDEN


@pytest.mark.endpoint
def test_auth_accepts_the_token(authed_endpoint):
    endpoint, token = authed_endpoint
    client = InferenceClient(*endpoint, headers={AUTH_HEADER: bearer(token)})
    session = client.new_session()
    try:
        # Reaching the handshake metadata means the upgrade completed and the server's first frame arrived.
        # An ingress that drops ``Upgrade`` never gets that far: it answers the handshake with a plain 200.
        assert policy_keys.POSITRONIC_VERSION in session.metadata
    finally:
        session.close()


# A managed ingress closes a connection it has read nothing from — Nebius' does after ~90s, shorter than one
# cold inference. Nothing crosses the wire while a session waits for actions except the client's keepalive
# pings, so idling past that window and still getting a pong is those pings doing their job.
_IDLE_WINDOW_SEC = 120.0


@pytest.mark.endpoint
@pytest.mark.skipif(not _LIVE_HOST, reason=f'no ingress to idle against; set {ENDPOINT_HOST_ENV}')
def test_session_outlives_an_idle_ingress_window(authed_endpoint):
    endpoint, token = authed_endpoint
    session = InferenceClient(*endpoint, headers={AUTH_HEADER: bearer(token)}).new_session()
    try:
        time.sleep(_IDLE_WINDOW_SEC)
        conn = session._conn
        assert isinstance(conn, WebsocketClientConnection), "the idle window is the websocket wire's"
        assert conn._websocket.ping().wait(timeout=30.0)
    finally:
        session.close()


def test_server_without_a_token_serves_open(stub_server):
    host, port, _server, _policy = stub_server
    session = InferenceClient(
        client_websocket.WebsocketClientWire(), wire.HostPortAddress(host, port, wire.SESSION_PATH, '')
    ).new_session()
    session.close()


@pytest.mark.parametrize(
    'token',
    [
        pytest.param('', id='empty'),
        pytest.param('tökén', id='non-ascii'),
        # What a secret read from a file that ends in one looks like.
        pytest.param('a-token\n', id='trailing-newline'),
        pytest.param('a token', id='space'),
    ],
)
def test_a_token_that_could_never_gate_fails_closed_at_startup(make_mock_model, token):
    with pytest.raises(ValueError, match='ASCII'):
        PolicyServer(
            lambda: make_mock_model([], {}),
            PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
            auth_token=token,
        )


def test_a_non_ascii_authorization_header_is_refused_rather_than_crashing(start_server, make_mock_model):
    """HTTP header bytes are latin-1 decoded before the token comparison."""
    policy = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub', 'type': 'stub'})
    host, port, *_ = start_server(
        policy,
        PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
        auth_token=_TOKEN,
    )
    with socket.create_connection((host, port), timeout=5.0) as sock:
        sock.sendall(
            b'POST /api/v1/keepalive HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n'
            b'Authorization: Bearer t\xf6ken\r\nConnection: close\r\n\r\n'
        )
        status = sock.recv(64).split(b' ')[1]
    assert status == b'401'


@pytest.mark.parametrize('wire_of', [Served.ws, Served.grpc], ids=['websocket', 'grpc'])
def test_a_warm_up_session_opens_as_a_normal_session(start_server, make_mock_model, wire_of):
    policy = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub'})
    served = start_server(
        policy, PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))), grpc=True
    )
    client = InferenceClient(*wire_of(served), headers={wire.SESSION_PURPOSE_HEADER: wire.WARM_UP_PURPOSE})
    session = client.new_session()
    assert policy_keys.POSITRONIC_VERSION in session.metadata
    session.close()


def test_shutdown_closes_the_loaded_model(start_server, make_mock_model):
    model = make_mock_model([], {})
    closed = threading.Event()
    model.close.side_effect = closed.set
    served = start_server(
        model, PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)))
    )
    session = InferenceClient(*served.ws()).new_session()
    session.close()
    model.close.assert_not_called()
    served.server.shutdown()
    assert closed.wait(timeout=5)
    model.close.assert_called_once()


class _HeldBuild:
    """Holds the model's build until the test releases it."""

    def __init__(self, policy: Model):
        self._policy = policy
        self.loading = threading.Event()
        self.release = threading.Event()

    def __call__(self) -> Model:
        self.loading.set()
        assert self.release.wait(timeout=10.0), 'the test never released the load'
        return self._policy


def test_a_shutdown_during_the_load_ends_the_server_once_it_loads(make_mock_model):
    source = _HeldBuild(make_mock_model([], {}))
    server = PolicyServer(
        source, PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)))
    )
    wire_ = websocket_wire.WebsocketWire(server_wire.ServedHostPort('localhost', 0))
    serving = threading.Thread(target=server.serve, args=([wire_],), daemon=True)
    serving.start()
    assert source.loading.wait(timeout=5.0)

    server.shutdown()
    source.release.set()

    serving.join(timeout=10.0)
    assert not serving.is_alive(), 'the shutdown asked for during the load was lost'


def _ws_client(host: str, port: int) -> InferenceClient:
    return InferenceClient(
        client_websocket.WebsocketClientWire(), wire.HostPortAddress(host, port, wire.SESSION_PATH, '')
    )


class TestKeepalive:
    def test_it_answers_the_seconds_the_idle_timeout_leaves(self, start_server, make_mock_model):
        policy = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub'})
        served = start_server(
            policy,
            PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
            idle_timeout_min=2,
        )
        assert InferenceClient(*served.ws()).keepalive() == 120

    def test_a_server_with_no_idle_timeout_answers_none(self, stub_server):
        host, port, *_ = stub_server
        assert _ws_client(host, port).keepalive() is None

    def test_an_infinite_idle_timeout_answers_none(self, start_server, make_mock_model):
        policy = make_mock_model([{'action': [1, 2, 3]}], {'model_name': 'stub'})
        served = start_server(
            policy,
            PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
            idle_timeout_min=math.inf,
        )
        assert InferenceClient(*served.ws()).keepalive() is None

    def test_it_holds_off_the_idle_timeout_as_a_session_does(self, make_mock_model):
        server = PolicyServer(
            lambda: make_mock_model([], {}),
            PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
            idle_timeout_min=_A_MOMENT_IDLE / 60,
        )
        wire_ = websocket_wire.WebsocketWire(server_wire.ServedHostPort('localhost', 0))
        ready = threading.Event()
        serving = threading.Thread(target=server.serve, args=([wire_], ready.set), daemon=True)
        serving.start()
        assert ready.wait(timeout=10.0)
        client = _ws_client('localhost', _bound_port(wire_))

        held_until = time.monotonic() + _A_MOMENT_IDLE * 4
        while time.monotonic() < held_until:
            client.keepalive()
            time.sleep(_A_MOMENT_IDLE / 5)
        assert serving.is_alive(), 'the idle timeout stopped a server that kept answering keepalive calls'

        serving.join(timeout=_A_MOMENT_IDLE * 20)
        assert not serving.is_alive(), 'the server outlived its idle timeout once the keepalive calls stopped'

    def test_it_answers_only_once_the_model_has_loaded(self, make_mock_model, socket_path):
        source = _HeldBuild(make_mock_model([], {}))
        server = PolicyServer(
            source, PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)))
        )
        wire_ = websocket_wire.WebsocketWire(websocket_wire.ServedUnixSocket(pathlib.Path(socket_path)))
        ready = threading.Event()
        serving = threading.Thread(target=server.serve, args=([wire_], ready.set), daemon=True)
        serving.start()
        try:
            assert source.loading.wait(timeout=5.0)
            client = InferenceClient(
                client_websocket.WebsocketUnixClientWire(),
                wire.UnixSocketAddress(pathlib.Path(socket_path), wire.SESSION_PATH, ''),
            )
            with pytest.raises(wire.ConnectRefused):
                client.keepalive()
            source.release.set()
            assert ready.wait(timeout=10.0)
            assert client.keepalive() is None
        finally:
            source.release.set()
            server.shutdown()
            serving.join(timeout=10.0)

    def test_it_answers_over_a_unix_socket(self, unix_stub_server):
        served, _policy = unix_stub_server
        assert InferenceClient(*served.unix()).keepalive() is None

    def test_it_takes_the_token_that_gates_the_session(self, authed_endpoint):
        endpoint, token = authed_endpoint
        with pytest.raises(wire.ConnectRefused) as refused:
            InferenceClient(*endpoint).keepalive()
        assert refused.value.refusal is wire.Refusal.FORBIDDEN
        InferenceClient(*endpoint, headers={AUTH_HEADER: bearer(token)}).keepalive()

    def test_a_404_where_a_session_server_answers_is_a_server_without_the_call(self, stub_server, monkeypatch):
        host, port, *_ = stub_server
        monkeypatch.setattr(wire, 'KEEPALIVE_PATH', f'{wire.API_PATH}/no-such-call')
        with pytest.raises(wire.KeepaliveUnsupported):
            _ws_client(host, port).keepalive()

    @pytest.mark.parametrize(
        ('raised', 'refusal'),
        [
            (InvalidStatus(Response(404, 'Not Found', Headers())), wire.Refusal.FINAL),
            (InvalidStatus(Response(503, 'Service Unavailable', Headers())), wire.Refusal.COLD),
            (TimeoutError('timed out while waiting for handshake response'), wire.Refusal.SILENT),
        ],
    )
    def test_a_404_where_no_session_server_answers_refuses_as_the_probe_reads_it(
        self, stub_server, monkeypatch, raised, refusal
    ):
        """An address that serves something else answers 404 to the call and no upgrade to the probe."""
        host, port, *_ = stub_server
        monkeypatch.setattr(wire, 'KEEPALIVE_PATH', f'{wire.API_PATH}/no-such-call')

        def upgrade_refused(*_args, sock: socket.socket, **_settings):
            sock.close()
            raise raised

        monkeypatch.setattr(client_websocket, 'connect', upgrade_refused)
        with pytest.raises(wire.ConnectRefused) as refused:
            _ws_client(host, port).keepalive()
        assert refused.value.refusal is refusal
