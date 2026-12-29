import base64
import hashlib
import os
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import MagicMock

import pytest
from positronic_model_server import grpc_wire, server_wire, websocket_wire
from positronic_model_server.serialization import serialize
from positronic_wire import wire
from positronic_wire.grpc import GrpcClientWire
from positronic_wire.websocket import WebsocketClientWire, WebsocketUnixClientWire
from websockets.sync.server import ServerConnection, serve

from positronic.offboard.server import PolicyServer
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
from positronic.policy.sequential import Sequential
from positronic.policy.tests.conftest import statics as statics


class Served(NamedTuple):
    """A running server, and the addresses its wires took."""

    host: str
    port: int
    server: PolicyServer
    grpc_port: int | None
    uds: Path | None = None

    def ws(self, query: str = '') -> tuple[wire.ClientWire[Any], wire.HostPortAddress]:
        """The websocket wire, and this server's session on it: ``InferenceClient(*served.ws())``."""
        return WebsocketClientWire(), wire.HostPortAddress(self.host, self.port, wire.SESSION_PATH, query)

    def grpc(self, query: str = '') -> tuple[wire.ClientWire[Any], wire.HostPortAddress]:
        """The gRPC wire, and this server's session on it."""
        assert self.grpc_port is not None, 'the server serves no gRPC wire'
        return GrpcClientWire(), wire.HostPortAddress(self.host, self.grpc_port, wire.SESSION_PATH, query)

    def unix(self, query: str = '') -> tuple[wire.ClientWire[Any], wire.UnixSocketAddress]:
        """The socket wire, and this server's session on the socket it bound."""
        assert self.uds is not None, 'the server bound no socket'
        return WebsocketUnixClientWire(), wire.UnixSocketAddress(self.uds, wire.SESSION_PATH, query)


StartServer = Callable[..., Served]


@pytest.fixture
def start_server() -> Generator[StartServer, None, None]:
    """Factory serving a model through a pipeline on daemon threads; teardown stops and joins every server.

    Each wire asks for port 0, and servers started in parallel never draw the same port. ``grpc=True``
    serves the gRPC wire beside the websocket one. ``uds`` binds the websocket wire to that socket path
    instead, as a socket-bound websocket wire does; the port it reports is then 0.
    """
    running: list[tuple[PolicyServer, threading.Thread]] = []

    def start(model: Model, pipeline, *, grpc: bool = False, uds: str | None = None, **server_kwargs) -> Served:
        host = server_kwargs.pop('host', '127.0.0.1')
        server = PolicyServer(lambda: model, pipeline, **server_kwargs)
        binds: server_wire.ServedAddress = (
            server_wire.ServedHostPort(host, 0) if uds is None else websocket_wire.ServedUnixSocket(Path(uds))
        )
        wires: list[server_wire.Wire] = [websocket_wire.WebsocketWire(binds)]
        if grpc:
            wires.append(grpc_wire.GrpcWire(server_wire.ServedHostPort(host, 0)))
        ready = threading.Event()
        thread = threading.Thread(target=server.serve, args=(wires, ready.set), daemon=True)
        thread.start()
        running.append((server, thread))
        if not ready.wait(timeout=10.0):
            raise RuntimeError('Server failed to start')
        served = wires[0].served_address
        bound = served.port if isinstance(served, server_wire.ServedHostPort) else 0
        grpc_served = wires[1].served_address if grpc else None
        return Served(
            host,
            bound,
            server,
            grpc_served.port if isinstance(grpc_served, server_wire.ServedHostPort) else None,
            served.uds if isinstance(served, websocket_wire.ServedUnixSocket) else None,
        )

    yield start
    for server, thread in running:
        server.shutdown()
        thread.join(timeout=10.0)
        assert not thread.is_alive(), 'the server did not stop when asked'


@pytest.fixture
def socket_path() -> Generator[str, None, None]:
    """A path for a Unix socket, short enough for the 104-byte limit that ``tmp_path`` can pass."""
    with tempfile.TemporaryDirectory(dir='/tmp') as directory:
        yield os.path.join(directory, 's.sock')


@pytest.fixture
def make_mock_model():
    def make(action, meta):
        model = MagicMock(spec=Model)
        model.independent_sessions = Model.independent_sessions
        model.return_value = action
        model.meta.return_value = meta
        model.usage.return_value = None
        return model

    return make


@pytest.fixture
def mock_model(make_mock_model) -> MagicMock:
    """Callable model with independently configurable results and metadata."""
    return make_mock_model({'action_data': [1, 2, 3]}, {'model_name': 'test_model'})


@pytest.fixture
def inference_server(start_server: StartServer, mock_model: MagicMock) -> tuple[str, int]:
    """A served single-policy pipeline.

    Returns:
        tuple[str, int]: (host, port)
    """
    host, port, *_ = start_server(
        mock_model, PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)))
    )
    return host, port


@pytest.fixture
def never_accepting_port() -> Generator[int, None, None]:
    """A port that listens and never accepts, so no handshake on it ever gets an answer."""
    with socket.create_server(('localhost', 0)) as listener:
        yield listener.getsockname()[1]


@pytest.fixture
def silent_websocket_port() -> Generator[int, None, None]:
    """A port whose websocket server opens each connection and then sends nothing."""
    stop = threading.Event()

    def stay_silent(connection: ServerConnection) -> None:
        stop.wait()

    with serve(stay_silent, 'localhost', 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield server.socket.getsockname()[1]
        stop.set()
        server.shutdown()
    thread.join(timeout=10.0)


# The GUID a server appends to the client's key to compute Sec-WebSocket-Accept (RFC 6455, section 1.3).
_WEBSOCKET_ACCEPT_GUID = b'258EAFA5-E914-47DA-95CA-C5AB0DC85B11'


# How often the quiet peer's accept loop wakes to check whether the test has ended.
_ACCEPT_POLL_S = 0.1


def _binary_frame(payload: bytes) -> bytes:
    """``payload`` as one unmasked binary websocket frame, as a server sends it (RFC 6455, section 5.2)."""
    if len(payload) < 126:
        return bytes([0x82, len(payload)]) + payload
    if len(payload) < 1 << 16:
        return bytes([0x82, 126]) + len(payload).to_bytes(2, 'big') + payload
    return bytes([0x82, 127]) + len(payload).to_bytes(8, 'big') + payload


def _accept_and_go_quiet(
    listener: socket.socket, held: list[socket.socket], stop: threading.Event, first: bytes | None = None
) -> None:
    """Answer each upgrade with 101 and the message ``first``, if any. Then read nothing and send nothing, as a peer
    cut off after the upgrade."""
    while not stop.is_set():
        try:
            peer, _ = listener.accept()
        except TimeoutError:
            continue
        held.append(peer)
        peer.settimeout(None)
        request = b''
        while b'\r\n\r\n' not in request and (chunk := peer.recv(4096)):
            request += chunk
        if b'\r\n\r\n' not in request:
            continue
        key = next(
            line.split(b':', 1)[1].strip()
            for line in request.split(b'\r\n')
            if line.lower().startswith(b'sec-websocket-key:')
        )
        accept = base64.b64encode(hashlib.sha1(key + _WEBSOCKET_ACCEPT_GUID).digest())
        peer.sendall(
            b'HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
            b'Sec-WebSocket-Accept: ' + accept + b'\r\n\r\n'
        )
        if first is not None:
            peer.sendall(_binary_frame(first))


# The config that the quiet roboarena peer announces.
ROBOARENA_ANNOUNCEMENT = {'resolution': [180, 320]}


def _quiet_peer(first: bytes | None = None) -> Generator[int, None, None]:
    held: list[socket.socket] = []
    stop = threading.Event()
    with socket.create_server(('localhost', 0)) as listener:
        # macOS refuses a shutdown of a listening socket, so the loop wakes on a timeout to read `stop`.
        listener.settimeout(_ACCEPT_POLL_S)
        thread = threading.Thread(target=_accept_and_go_quiet, args=(listener, held, stop, first), daemon=True)
        thread.start()
        yield listener.getsockname()[1]
        stop.set()
        thread.join(timeout=10.0)
    assert not thread.is_alive(), 'the quiet peer did not stop when asked'
    for peer in held:
        peer.close()


@pytest.fixture
def unanswering_websocket_port() -> Generator[int, None, None]:
    """A port that completes each websocket upgrade and then answers nothing, not even a close."""
    yield from _quiet_peer()


@pytest.fixture
def unanswering_after_announcing_port() -> Generator[int, None, None]:
    """A port that completes each websocket upgrade, sends ``ROBOARENA_ANNOUNCEMENT``, and then answers nothing, not
    even a close, as a roboarena server whose machine went away."""
    yield from _quiet_peer(serialize(ROBOARENA_ANNOUNCEMENT))


class FakeClock:
    """``time`` as the client modules see it, on a clock that moves only when they sleep or a fake peer answers."""

    time_ns = staticmethod(time.time_ns)

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def answer(self, after: float, timeout: float | None) -> bool:
        """Wait for a peer that answers ``after`` seconds from now. False when ``timeout`` ends the wait first."""
        if timeout is not None and after > timeout:
            self.now += timeout
            return False
        self.now += after
        return True

    def connection(self, *answers: tuple[float, bytes | Exception], send_s: float = 0.0) -> wire.ClientConnection:
        """A connection whose peer sends each of ``answers`` after its delay, counted from the previous one, and
        takes ``send_s`` seconds to read each message sent to it."""
        return _ConnectionOnAFakeClock(self, list(answers), send_s)


class _ConnectionOnAFakeClock(wire.ClientConnection):
    def __init__(self, clock: FakeClock, answers: list[tuple[float, bytes | Exception]], send_s: float):
        self._clock = clock
        self._answers = answers
        self._send_s = send_s

    def send(self, message: bytes, timeout: float | None = None) -> None:
        if not self._clock.answer(self._send_s, timeout):
            raise TimeoutError('the peer read nothing within the timeout')

    def recv(self, timeout: float | None = None) -> bytes:
        after, answer = self._answers[0]
        if not self._clock.answer(after, timeout):
            assert timeout is not None
            self._answers[0] = (after - timeout, answer)
            raise TimeoutError('no message within the timeout')
        self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def close(self, timeout: float | None = None) -> str:
        return 'closed'


@pytest.fixture
def fake_clock(monkeypatch) -> FakeClock:
    """A ``FakeClock`` that both client modules read in place of ``time``."""
    clock = FakeClock()
    monkeypatch.setattr('positronic.offboard.client.time', clock)
    monkeypatch.setattr('positronic.offboard.roboarena.time', clock)
    return clock
