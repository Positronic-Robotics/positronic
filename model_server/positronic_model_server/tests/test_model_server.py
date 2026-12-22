"""Native model lifecycle over independently installed transports, without Positronic."""

import asyncio
import logging
import os
import signal
import socket
import threading
import time
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from dataclasses import dataclass, field
from http import HTTPStatus
from http.client import HTTPConnection
from importlib.util import find_spec
from pathlib import Path
from types import FrameType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from positronic_model_server import gpu, keys, protocol, serialization, server_wire, spec
from positronic_model_server import server as server_module
from positronic_model_server.server import Model, ModelServer, PreparationCancelled, Session
from positronic_wire import wire

TRANSPORTS = []
if find_spec('uvicorn') is not None and find_spec('websockets') is not None:
    from positronic_model_server.websocket_wire import WebsocketWire
    from positronic_wire.websocket import WebsocketClientWire

    TRANSPORTS.append(pytest.param((WebsocketWire, WebsocketClientWire), id='websocket'))
if find_spec('grpc') is not None:
    from positronic_model_server.grpc_wire import GrpcWire
    from positronic_wire.grpc import GrpcClientWire

    TRANSPORTS.append(pytest.param((GrpcWire, GrpcClientWire), id='grpc'))


class Probe(Model):
    def __init__(self):
        super().__init__(parameters={'scale': 1}, metadata={'checkpoint': 'fake'})
        self.calls = []
        self.loading = threading.Event()
        self.load_release = threading.Event()
        self.preparing = threading.Event()
        self.prepare_release = threading.Event()
        self.inferring = threading.Event()
        self.infer_release = threading.Event()
        self.cleaned = threading.Event()
        self.cancelled: list[threading.Event] = []
        for gate in (self.load_release, self.prepare_release, self.infer_release):
            gate.set()

    def record(self, operation: str) -> None:
        self.calls.append((operation, os.getpid(), threading.get_ident()))

    def load(self) -> Model:
        self.record('load')
        self.loading.set()
        assert self.load_release.wait(10)
        return self

    def close(self) -> None:
        self.record('close_model')

    def prepare_session(self, params: dict[str, Any]) -> Session:
        cancelled = self.preparation_cancelled
        self.record('prepare')
        self.cancelled.append(cancelled)
        self.preparing.set()
        assert self.prepare_release.wait(10)
        if not isinstance(params['scale'], int):
            raise ValueError('scale must be an integer')
        return ProbeSession(self, params['scale'])


class ProbeSession(Session):
    def __init__(self, probe: Probe, scale: int, *, max_in_flight: int = 1):
        super().__init__(spec.component('chunked_schedule', version=2, fps=20), max_in_flight=max_in_flight)
        self._probe = probe
        self._scale = scale
        self._count = 0

    def infer(self, observation):
        self._probe.record('infer')
        self._probe.inferring.set()
        assert self._probe.infer_release.wait(10)
        if observation.get('fail'):
            raise ValueError('model rejected observation')
        self._count += 1
        return {'count': self._count, 'scaled': self._scale * observation.get('value', 1), 'native': observation}

    def close(self):
        self._probe.record('close_session')
        self._probe.cleaned.set()


@dataclass
class Peer:
    connection: wire.ClientConnection
    session_id: str
    metadata: dict
    max_in_flight: int

    def infer(self, observation: Any) -> dict:
        self.connection.send(
            serialization.serialise({protocol.SESSION_ID: self.session_id, protocol.OBSERVATION: observation})
        )
        return serialization.deserialise(self.connection.recv(timeout=5))

    def close(self) -> None:
        message = {protocol.SESSION_ID: self.session_id, protocol.END_SESSION: True}
        with suppress(wire.PeerDisconnected):
            self.connection.send(serialization.serialise(message))
        assert serialization.deserialise(self.connection.recv(timeout=5)) == message
        self.connection.close()


@dataclass
class Running:
    probe: Probe
    server: ModelServer
    transport: server_wire.Wire
    client_wire: wire.ClientWire
    ready: threading.Event
    thread: threading.Thread
    errors: list[BaseException]
    connections: list[wire.ClientConnection] = field(default_factory=list)

    def connect(self, query: str = '', headers: dict[str, str] | None = None) -> wire.ClientConnection:
        address = self.transport.served_address
        assert isinstance(address, server_wire.ServedHostPort)
        connection = self.client_wire.dial(
            wire.HostPortAddress(address.host, address.port, wire.SESSION_PATH, query), headers=headers, open_timeout=5
        )
        self.connections.append(connection)
        return connection

    def session(self, query: str = '', headers: dict[str, str] | None = None) -> Peer:
        connection = self.connect(query, headers)
        while True:
            message = serialization.deserialise(connection.recv(timeout=5))
            if protocol.ERROR in message:
                raise RuntimeError(message[protocol.ERROR])
            if message[protocol.STATUS] == protocol.ServerStatus.READY:
                assert message[protocol.PROTOCOL_VERSION] == protocol.ProtocolVersion.V3
                return Peer(
                    connection, message[protocol.SESSION_ID], message[protocol.META], message[protocol.MAX_IN_FLIGHT]
                )
            assert message[protocol.STATUS] == protocol.ServerStatus.WAITING


@pytest.fixture(params=TRANSPORTS)
def transport_types(request):
    return request.param


@pytest.fixture
def start(transport_types):
    servers: list[Running] = []

    def launch(probe: Probe | None = None, *, wait: bool = True, **kwargs) -> Running:
        probe = Probe() if probe is None else probe
        transport_type, client_type = transport_types
        transport = transport_type(server_wire.ServedHostPort('127.0.0.1', 0))
        server = ModelServer(probe.load, **kwargs)
        server.WAITING_INTERVAL_SEC = 0.02
        ready = threading.Event()
        errors: list[BaseException] = []

        def run():
            try:
                server.serve([transport], ready.set)
            except BaseException as error:
                errors.append(error)

        thread = threading.Thread(target=run, daemon=True)
        running = Running(probe, server, transport, client_type(), ready, thread, errors)
        servers.append(running)
        thread.start()
        if wait:
            assert ready.wait(5), errors
        return running

    yield launch
    for running in servers:
        for gate in (running.probe.load_release, running.probe.prepare_release, running.probe.infer_release):
            gate.set()
        for connection in running.connections:
            connection.close()
        running.server.shutdown()
        running.thread.join(10)
        assert not running.thread.is_alive(), 'Server failed to stop'
        assert not running.errors


@pytest.mark.parametrize('limit', [None, 0, -1, True, 2.5, '2'])
def test_session_requires_positive_integer_capacity(limit):
    with pytest.raises(ValueError, match='max_in_flight'):
        ProbeSession(Probe(), 1, max_in_flight=limit)


@pytest.mark.parametrize('limit', [1, 20])
def test_capacity_is_a_separate_handshake_field(start, limit):
    class LimitedProbe(Probe):
        def prepare_session(self, params):
            return ProbeSession(self, params['scale'], max_in_flight=limit)

    peer = start(LimitedProbe()).session()
    assert peer.max_in_flight == limit
    assert protocol.MAX_IN_FLIGHT not in peer.metadata
    peer.close()


def test_arguments_are_confirmed_in_the_opening_headers_before_model_preparation(start):
    conn = start(Probe()).connect(headers={wire.SESSION_ARGUMENTS_HEADER: '1'})
    assert conn.response_headers(timeout=5)[wire.SESSION_ARGUMENTS_HEADER] == '1'
    conn.send(serialization.serialise({protocol.ARGS: [], protocol.KWARGS: {}}))
    while True:
        message = serialization.deserialise(conn.recv(timeout=5))
        if message[protocol.STATUS] == protocol.ServerStatus.READY:
            break
        assert message[protocol.STATUS] == protocol.ServerStatus.WAITING


def test_invalid_query_is_reported_after_the_confirmed_argument_frame(start):
    conn = start().connect(query='unknown=1', headers={wire.SESSION_ARGUMENTS_HEADER: '1'})
    assert conn.response_headers(timeout=5)[wire.SESSION_ARGUMENTS_HEADER] == '1'
    # gRPC can report the frame as unsent when the server ends the call just after it reads that frame.
    with suppress(wire.PeerDisconnected):
        conn.send(serialization.serialise({protocol.ARGS: ['target'], protocol.KWARGS: {}}))
    assert 'Unknown session parameters' in serialization.deserialise(conn.recv(timeout=5))[protocol.ERROR]


def test_server_bounds_the_wait_for_an_argument_frame(start):
    conn = start(argument_timeout_sec=0.1).connect(headers={wire.SESSION_ARGUMENTS_HEADER: '1'})
    assert 'Timed out waiting for session arguments' in serialization.deserialise(conn.recv(timeout=5))[protocol.ERROR]


def test_sessions_keep_parameters_history_and_native_results(start):
    running = start()
    first = running.session('scale=3')
    second = running.session()
    assert first.metadata[keys.SESSION_PARAMS] == {'scale': 3}
    assert first.metadata[keys.EFFECTIVE_PARAMS] == {'scale': 3}
    assert second.metadata[keys.SESSION_PARAMS] == {}
    assert second.metadata[keys.EFFECTIVE_PARAMS] == {'scale': 1}
    assert first.max_in_flight == second.max_in_flight == 1
    assert first.session_id != second.session_id
    native = {'value': 2, 'robot_command': {'vendor': 'opaque'}, b'__cmd__': 'opaque', 'array': np.arange(6)}
    answer = first.infer(native)
    assert answer[protocol.RESULT]['scaled'] == 6
    np.testing.assert_array_equal(answer[protocol.RESULT]['native']['array'], native['array'])
    assert answer[protocol.RESULT]['native'][b'__cmd__'] == 'opaque'
    assert first.infer({})[protocol.RESULT]['count'] == 2
    assert second.infer({})[protocol.RESULT]['count'] == 1
    first.close()
    second.close()
    running.server.shutdown()
    running.thread.join(5)
    operations, processes, threads = zip(*running.probe.calls, strict=True)
    assert operations.count('load') == operations.count('close_model') == 1
    assert operations.count('close_session') == 2
    assert set(processes) == {os.getpid()}
    assert len(set(threads)) == 1


def test_the_handshake_names_each_card_that_the_server_sees(
    start: Callable[..., Running], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    nvidia_smi = tmp_path / 'nvidia-smi'
    nvidia_smi.write_text('#!/bin/sh\necho "0, GPU-aaaa0000, NVIDIA RTX PRO 6000 Blackwell Server Edition"\n')
    nvidia_smi.chmod(0o755)
    monkeypatch.setenv('PATH', f'{tmp_path}{os.pathsep}{os.environ["PATH"]}')
    monkeypatch.delenv(gpu.CUDA_VISIBLE_DEVICES, raising=False)
    peer = start().session()
    assert peer.metadata[keys.GPUS] == ['NVIDIA RTX PRO 6000 Blackwell Server Edition']
    peer.close()


def test_the_handshake_states_no_cards_where_the_server_cannot_tell(
    start: Callable[..., Running], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv('PATH', str(tmp_path))
    peer = start().session()
    assert keys.GPUS in peer.metadata
    assert peer.metadata[keys.GPUS] is None
    peer.close()


@pytest.mark.parametrize('query', ['unknown=1', 'scale=1&scale=2', 'scale=NaN', 'scale="wrong"'])
def test_invalid_session_parameters_are_refused(start, query):
    running = start()
    with pytest.raises(RuntimeError):
        running.session(query)
    assert running.session().infer({})[protocol.RESULT]['scaled'] == 1


def test_inference_error_keeps_the_session_usable(start):
    peer = start().session()
    assert 'model rejected' in peer.infer({'fail': True})[protocol.ERROR]
    assert peer.infer({})[protocol.RESULT]['count'] == 1
    peer.close()


def test_an_answer_times_its_encode_and_stamps_its_receipt_and_its_send(start):
    peer = start().session()
    before_ns = time.time_ns()
    timing = peer.infer({})[protocol.TIMING]
    after_ns = time.time_ns()
    assert before_ns <= timing[protocol.TIMING_RECEIVED_NS] <= timing[protocol.TIMING_SENT_NS] <= after_ns
    assert timing[protocol.TIMING_ENCODE] >= 0
    peer.close()


def test_a_wrong_session_id_closes_only_the_requesting_session(start):
    running = start()
    first, second = running.session(), running.session()
    with suppress(wire.PeerDisconnected):
        first.connection.send(
            serialization.serialise({protocol.SESSION_ID: second.session_id, protocol.OBSERVATION: {}})
        )
    message = serialization.deserialise(first.connection.recv(timeout=5))
    assert message[protocol.STATUS] == protocol.ServerStatus.ERROR
    assert 'session ID' in message[protocol.ERROR]
    assert second.infer({})[protocol.RESULT]['count'] == 1
    second.close()


def test_shared_warmup_precedes_binding_and_shutdown_is_not_lost(start):
    probe = Probe()
    probe.load_release.clear()
    running = start(probe, wait=False)
    assert probe.loading.wait(5)
    assert not running.ready.is_set()
    with pytest.raises(AssertionError, match='not started'):
        _ = running.transport.served_address
    running.server.shutdown()
    probe.load_release.set()
    running.thread.join(5)
    assert not running.thread.is_alive()
    assert [name for name, *_ in probe.calls] == ['load', 'close_model']


def test_shutdown_before_the_event_loop_starts_is_not_lost(start, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    run = asyncio.run

    def delayed_run(coro):
        entered.set()
        assert release.wait(5)
        return run(coro)

    monkeypatch.setattr(server_module, 'asyncio', SimpleNamespace(**(vars(asyncio) | {'run': delayed_run})))
    running = start(wait=False)
    try:
        assert entered.wait(5)
        running.server.shutdown()
    finally:
        release.set()
    running.thread.join(5)

    assert not running.thread.is_alive()
    assert not running.ready.is_set()
    assert [name for name, *_ in running.probe.calls] == ['load', 'close_model']


@pytest.fixture
def terminable() -> Generator[Probe, None, None]:
    """A model whose record also shows when SIGTERM reaches the handler of this process, which raises ``SystemExit``."""
    probe = Probe()

    def terminate(signum: int, _frame: FrameType | None) -> None:
        probe.record('terminated')
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield probe
    finally:
        signal.signal(signal.SIGTERM, previous)


@pytest.mark.timeout(30.0)
def test_sigterm_closes_the_session_and_the_model_before_it_reaches_the_process(
    transport_types: tuple[Callable[[server_wire.ServedAddress], server_wire.Wire], Callable[[], wire.ClientWire]],
    terminable: Probe,
):
    transport_type, client_type = transport_types
    transport = transport_type(server_wire.ServedHostPort('127.0.0.1', 0))
    server = ModelServer(terminable.load)
    ready = threading.Event()
    running = Running(terminable, server, transport, client_type(), ready, threading.current_thread(), [])

    def terminate_with_a_session_open() -> None:
        running.session().infer({})
        os.kill(os.getpid(), signal.SIGTERM)

    with pytest.raises(SystemExit):
        server.serve([transport], on_ready=threading.Thread(target=terminate_with_a_session_open, daemon=True).start)

    assert [name for name, *_ in terminable.calls][-3:] == ['close_session', 'close_model', 'terminated']


@pytest.mark.timeout(30.0)
def test_sigterm_during_the_load_closes_the_loaded_model(
    transport_types: tuple[Callable[[server_wire.ServedAddress], server_wire.Wire], Callable[[], wire.ClientWire]],
    terminable: Probe,
):
    transport_type, _ = transport_types

    def load() -> Model:
        os.kill(os.getpid(), signal.SIGTERM)
        return terminable.load()

    with pytest.raises(SystemExit):
        ModelServer(load).serve([transport_type(server_wire.ServedHostPort('127.0.0.1', 0))])

    assert [name for name, *_ in terminable.calls] == ['load', 'close_model', 'terminated']


@pytest.mark.timeout(30.0)
def test_sigterm_reaches_the_process_when_the_model_fails_to_close(
    transport_types: tuple[Callable[[server_wire.ServedAddress], server_wire.Wire], Callable[[], wire.ClientWire]],
    terminable: Probe,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    transport_type, _ = transport_types

    def load() -> Model:
        os.kill(os.getpid(), signal.SIGTERM)
        return terminable.load()

    def close() -> None:
        raise RuntimeError('the model did not close')

    monkeypatch.setattr(terminable, 'close', close)
    with pytest.raises(SystemExit):
        ModelServer(load).serve([transport_type(server_wire.ServedHostPort('127.0.0.1', 0))])

    assert [name for name, *_ in terminable.calls] == ['load', 'terminated']
    # The default handler ends the process before Python prints the error.
    assert 'the model did not close' in caplog.text


def test_a_server_can_serve_again_after_shutdown(transport_types):
    probe = Probe()
    server = ModelServer(probe.load)
    transport_type, _ = transport_types

    def ready():
        probe.record('ready')
        server.shutdown()
        server.shutdown()

    for _ in range(2):
        server.serve([transport_type(server_wire.ServedHostPort('127.0.0.1', 0))], ready)

    assert [name for name, *_ in probe.calls] == ['load', 'ready', 'close_model'] * 2


def test_partial_listener_startup_releases_all_ports_and_model(transport_types, monkeypatch):
    transport_type, _ = transport_types
    listeners = [transport_type(server_wire.ServedHostPort('127.0.0.1', 0)) for _ in range(2)]
    start = listeners[1].start

    async def failing_start(*args):
        await start(*args)
        raise RuntimeError('listener startup failed')

    monkeypatch.setattr(listeners[1], 'start', failing_start)
    probe = Probe()
    with pytest.raises(RuntimeError, match='listener startup failed'):
        ModelServer(probe.load).serve(listeners)
    assert [name for name, *_ in probe.calls] == ['load', 'close_model']
    for listener in listeners:
        address = listener.served_address
        with socket.socket() as reclaimed:
            reclaimed.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            reclaimed.bind((address.host, address.port))


def test_waiting_keeps_preparation_alive_and_keepalive_answers(start):
    probe = Probe()
    probe.prepare_release.clear()
    running = start(probe, idle_timeout_min=1)
    connection = running.connect()
    for _ in range(3):
        assert serialization.deserialise(connection.recv(timeout=2))[protocol.STATUS] == protocol.ServerStatus.WAITING
    assert probe.preparing.wait(5)
    address = running.transport.served_address
    assert isinstance(address, server_wire.ServedHostPort)
    assert (
        running.client_wire.keepalive(
            wire.HostPortAddress(address.host, address.port, wire.SESSION_PATH, ''), headers=None, timeout=5
        )
        == 60
    )
    probe.prepare_release.set()
    while True:
        message = serialization.deserialise(connection.recv(timeout=5))
        if message[protocol.STATUS] == protocol.ServerStatus.READY:
            break
    peer = Peer(connection, message[protocol.SESSION_ID], message[protocol.META], message[protocol.MAX_IN_FLIGHT])
    assert peer.infer({})[protocol.RESULT]['count'] == 1
    peer.close()


def test_shutdown_waits_for_inference_before_session_and_model_cleanup(start):
    probe = Probe()
    running = start(probe)
    peer = running.session()
    probe.infer_release.clear()
    peer.connection.send(serialization.serialise({protocol.SESSION_ID: peer.session_id, protocol.OBSERVATION: {}}))
    assert probe.inferring.wait(5)
    running.server.shutdown()
    assert not probe.cleaned.wait(0.05)
    probe.infer_release.set()
    running.thread.join(10)
    assert not running.thread.is_alive()
    assert [name for name, *_ in probe.calls][-3:] == ['infer', 'close_session', 'close_model']


def test_an_operation_outlasts_every_cancellation_of_its_caller():
    server = ModelServer(Probe().load)
    release = threading.Event()

    async def scenario() -> None:
        call = asyncio.create_task(server._call(lambda: release.wait(5)))
        for _ in range(2):
            await asyncio.sleep(0.05)
            call.cancel()
        await asyncio.sleep(0.05)
        assert not call.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await call

    with ThreadPoolExecutor(1) as worker:
        server._worker = worker
        asyncio.run(scenario())


def test_disconnect_during_preparation_cancels_it_and_releases_the_prepared_session(start):
    probe = Probe()
    probe.prepare_release.clear()
    running = start(probe)
    # No waiting status falls due within the test, so only the receive can find that the opener left.
    running.server.WAITING_INTERVAL_SEC = 30
    connection = running.connect()
    assert probe.preparing.wait(5)
    # A gRPC close waits for the server to end the stream, which it does once the preparation ends.
    closing_thread = threading.Thread(target=connection.close)
    closing_thread.start()
    assert probe.cancelled[0].wait(1)
    probe.prepare_release.set()
    assert probe.cleaned.wait(5)
    closing_thread.join(5)


def test_a_session_prepared_after_its_opener_closed_the_connection_is_released(start, monkeypatch):
    if find_spec('grpc') is not None:
        # A gRPC client closes its channel this long after its half-close, and the server then cancels the session.
        monkeypatch.setattr('positronic_wire.grpc._CLOSE_TIMEOUT_SEC', 0.1)
    probe = Probe()
    probe.prepare_release.clear()
    running = start(probe)
    connection = running.connect()
    assert probe.preparing.wait(5)
    connection.close()
    probe.prepare_release.set()
    assert probe.cleaned.wait(5)


class PersonWait(Probe):
    """A preparation that waits for an event outside the server, as one that waits for a person does."""

    def prepare_session(self, params: dict[str, Any]) -> Session:
        cancelled = self.preparation_cancelled
        self.record('prepare')
        self.cancelled.append(cancelled)
        self.preparing.set()
        while not self.prepare_release.wait(0.01):
            if cancelled.is_set():
                raise PreparationCancelled('the opener left')
        return ProbeSession(self, params['scale'])


def test_a_cancelled_preparation_frees_the_worker_for_the_next_session(start):
    probe = PersonWait()
    probe.prepare_release.clear()
    running = start(probe)
    first = running.connect()
    assert probe.preparing.wait(5)
    first.close()
    assert probe.cancelled[0].wait(5)
    probe.preparing.clear()
    connection = running.connect()
    assert probe.preparing.wait(5)
    probe.prepare_release.set()
    message = serialization.deserialise(connection.recv(timeout=5))
    while message[protocol.STATUS] == protocol.ServerStatus.WAITING:
        message = serialization.deserialise(connection.recv(timeout=5))
    assert message[protocol.STATUS] == protocol.ServerStatus.READY
    assert not probe.cancelled[1].is_set()
    assert not probe.cleaned.is_set()


def wait_for_log(caplog, message: str) -> None:
    deadline = time.monotonic() + 5
    while not any(message in record.getMessage() for record in caplog.records):
        assert time.monotonic() < deadline, f'no log record with {message!r}'
        time.sleep(0.01)


def test_a_preparation_whose_opener_left_before_it_began_does_not_run(start, caplog):
    caplog.set_level(logging.INFO, logger='positronic_model_server.server')
    probe = Probe()
    probe.prepare_release.clear()
    running = start(probe)
    first = running.connect()
    assert probe.preparing.wait(5)
    second = running.connect()
    assert serialization.deserialise(second.recv(timeout=5))[protocol.STATUS] == protocol.ServerStatus.WAITING
    # A gRPC close waits for the server to end the stream, which it does once the worker is free.
    closing_thread = threading.Thread(target=second.close)
    closing_thread.start()
    wait_for_log(caplog, 'Cancelled the preparation of a session')
    probe.prepare_release.set()
    closing_thread.join(5)
    while serialization.deserialise(first.recv(timeout=5))[protocol.STATUS] != protocol.ServerStatus.READY:
        pass
    assert [name for name, *_ in probe.calls].count('prepare') == 1


class FailingWhenCancelled(PersonWait):
    """A preparation that fails with an error of its own once the server cancels it."""

    def prepare_session(self, params: dict[str, Any]) -> Session:
        cancelled = self.preparation_cancelled
        self.record('prepare')
        self.cancelled.append(cancelled)
        self.preparing.set()
        assert cancelled.wait(5)
        raise RuntimeError('the preparation broke')


@pytest.mark.parametrize(
    ('probe_type', 'logged_as_error'), [(PersonWait, False), (FailingWhenCancelled, True)], ids=['cancelled', 'failed']
)
def test_only_a_failure_of_a_preparation_with_no_opener_is_an_error(start, caplog, probe_type, logged_as_error):
    caplog.set_level(logging.INFO, logger='positronic_model_server.server')
    probe = probe_type()
    probe.prepare_release.clear()
    running = start(probe)
    connection = running.connect()
    assert probe.preparing.wait(5)
    connection.close()
    wait_for_log(caplog, 'Session disconnected')
    errors = [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert [record.getMessage() for record in errors] == (
        ['A preparation failed after its opener left'] if logged_as_error else []
    )


def test_a_message_sent_before_ready_is_the_first_request(start):
    probe = Probe()
    probe.prepare_release.clear()
    running = start(probe)
    connection = running.connect()
    assert probe.preparing.wait(5)
    connection.send(serialization.serialise({protocol.SESSION_ID: 'not-this-session', protocol.OBSERVATION: 1}))
    probe.prepare_release.set()
    message = serialization.deserialise(connection.recv(timeout=5))
    while message[protocol.STATUS] == protocol.ServerStatus.WAITING:
        message = serialization.deserialise(connection.recv(timeout=5))
    assert message[protocol.STATUS] == protocol.ServerStatus.READY
    answer = serialization.deserialise(connection.recv(timeout=5))
    assert 'does not belong' in answer[protocol.ERROR]


def test_shutdown_cancels_a_preparation(start):
    probe = PersonWait()
    probe.prepare_release.clear()
    running = start(probe)
    running.connect()
    assert probe.preparing.wait(5)
    running.server.shutdown()
    running.thread.join(5)
    assert not running.thread.is_alive()
    assert probe.cancelled[0].is_set()
    assert [name for name, *_ in probe.calls] == ['load', 'prepare', 'close_model']


def test_sessions_serialize_inference_and_keep_independent_state(start):
    running = start()
    peers = [running.session(f'scale={value}') for value in range(1, 5)]
    with ThreadPoolExecutor(max_workers=4) as clients:
        answers = list(clients.map(lambda peer: peer.infer({}), peers))
    assert [answer[protocol.RESULT]['scaled'] for answer in answers] == [1, 2, 3, 4]
    assert all(answer[protocol.RESULT]['count'] == 1 for answer in answers)
    assert len({thread for _, _, thread in running.probe.calls}) == 1


def test_result_encoding_keeps_model_buffers_exclusive_and_keepalive_available(start, monkeypatch):
    running = start()
    first, second = running.session(), running.session()
    encoding = threading.Event()
    release = running.probe.infer_release

    def encode(value, encodings):
        release.clear()
        encoding.set()
        assert release.wait(10)
        return value

    monkeypatch.setattr(serialization, 'encode_images', encode)
    first.connection.send(serialization.serialise({protocol.SESSION_ID: first.session_id, protocol.OBSERVATION: {}}))
    assert encoding.wait(5)
    second.connection.send(serialization.serialise({protocol.SESSION_ID: second.session_id, protocol.OBSERVATION: {}}))
    address = running.transport.served_address
    assert isinstance(address, server_wire.ServedHostPort)
    running.client_wire.keepalive(
        wire.HostPortAddress(address.host, address.port, wire.SESSION_PATH, ''), headers=None, timeout=5
    )
    assert [name for name, *_ in running.probe.calls].count('infer') == 1
    monkeypatch.undo()
    release.set()
    for peer in (first, second):
        assert protocol.RESULT in serialization.deserialise(peer.connection.recv(timeout=5))
        peer.close()


def test_authentication_gates_sessions(start):
    running = start(auth_token='secret')
    with pytest.raises(wire.ConnectRefused):
        running.session()
    address = running.transport.served_address
    assert isinstance(address, server_wire.ServedHostPort)
    endpoint = wire.HostPortAddress(address.host, address.port, wire.SESSION_PATH, '')
    with pytest.raises(wire.ConnectRefused):
        running.client_wire.keepalive(endpoint, headers=None, timeout=5)
    assert (
        running.client_wire.keepalive(endpoint, headers={protocol.AUTH_HEADER: protocol.bearer('secret')}, timeout=5)
        is None
    )
    peer = running.session(headers={protocol.AUTH_HEADER: protocol.bearer('secret')})
    assert peer.infer({})[protocol.RESULT]['count'] == 1
    peer.close()


WARM_UP = {wire.SESSION_PURPOSE_HEADER: wire.WARM_UP_PURPOSE}


def test_the_session_purpose_reaches_only_the_preparation_of_its_own_session(start):
    class PurposeProbe(Probe):
        def __init__(self):
            super().__init__()
            self.purposes: list[str | None] = []

        def prepare_session(self, params):
            self.purposes.append(self.session_purpose)
            return super().prepare_session(params)

    probe = PurposeProbe()
    running = start(probe)
    for headers in (WARM_UP, None, {wire.SESSION_PURPOSE_HEADER: 'other'}):
        running.session(headers=headers).close()
    assert probe.purposes == [wire.WARM_UP_PURPOSE, None, 'other']
    assert probe.session_purpose is None


def test_a_model_that_ignores_the_session_purpose_opens_a_normal_session_for_a_warm_up(start):
    peer = start().session(headers=WARM_UP)
    assert peer.metadata[keys.SESSION_PARAMS] == {}
    assert peer.infer({})[protocol.RESULT]['count'] == 1
    peer.close()


@pytest.mark.parametrize(
    'path,method,token,status',
    [
        (wire.KEEPALIVE_PATH, 'POST', 'secret', HTTPStatus.OK),
        (wire.KEEPALIVE_PATH, 'POST', 'wrong', HTTPStatus.UNAUTHORIZED),
        (wire.KEEPALIVE_PATH, 'GET', 'secret', HTTPStatus.METHOD_NOT_ALLOWED),
        ('/missing', 'POST', 'secret', HTTPStatus.NOT_FOUND),
    ],
)
def test_http_routes_preserve_status_and_do_not_prepare_sessions(start, transport_types, path, method, token, status):
    _, client_type = transport_types
    if client_type.NAME != 'websocket':
        pytest.skip('HTTP routes belong to the WebSocket transport')
    running = start(auth_token='secret')
    address = running.transport.served_address
    assert isinstance(address, server_wire.ServedHostPort)
    with closing(HTTPConnection(address.host, address.port, timeout=5)) as connection:
        connection.request(method, path, headers={protocol.AUTH_HEADER: protocol.bearer(token)})
        response = connection.getresponse()
        assert response.status == status
        if status == HTTPStatus.METHOD_NOT_ALLOWED:
            assert response.getheader('Allow') == 'POST'
        if status == HTTPStatus.OK:
            assert response.getheader('Content-Type') == 'application/json'
    assert [name for name, *_ in running.probe.calls] == ['load']
    endpoint = wire.HostPortAddress(address.host, address.port, wire.SESSION_PATH, '')
    assert running.client_wire.probe(endpoint, headers=None, open_timeout=5) is None


def test_idle_expiry_closes_the_model(start):
    running = start(idle_timeout_min=0.05 / 60)
    running.thread.join(5)
    assert not running.thread.is_alive()
    assert [name for name, *_ in running.probe.calls] == ['load', 'close_model']


def test_shutdown_releases_the_listening_port(start):
    running = start()
    address = running.transport.served_address
    assert isinstance(address, server_wire.ServedHostPort)
    running.server.shutdown()
    running.thread.join(5)
    assert not running.thread.is_alive()
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((address.host, address.port))
