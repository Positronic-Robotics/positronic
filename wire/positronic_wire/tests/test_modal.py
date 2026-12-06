"""The client side of a Modal Server with sticky sessions."""

import atexit
import gc
import http.client
import json
import logging
import pickle
import socket
import ssl
import threading
import time
import types
import weakref
from collections.abc import Iterator, Mapping
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from positronic_wire import modal, websocket, wire

_ADDRESS = wire.HostPortAddress('app-server.eu-west.modal.direct', 443, wire.SESSION_PATH, '')
_CREDENTIALS = {'Modal-Key': 'KEY', 'Modal-Secret': 'SECRET'}
# The session calls to the real edge, before a test puts a fake edge in their place.
_EDGE_POST = modal.ModalClientWire._post


def _plain(headers: Mapping[str, str]) -> dict[str, str]:
    """Plain copies of ``headers``' values, so a fake holds no reference to a caller's value."""
    return {name: str(value) for name, value in headers.items()}


class FakeEdge:
    """The Modal edge's session calls. A start answers the next token, unless ``refuse`` names a status first."""

    def __init__(self) -> None:
        self.starts: list[Mapping[str, str]] = []
        self.ended: list[str] = []
        self.end_headers: list[Mapping[str, str]] = []
        self.refuse: list[int] = []
        # A start blocks until this is set, as a start on a cold app waits for a container.
        self.container_free = threading.Event()
        self.container_free.set()
        # A terminate blocks until this is set, as an edge that is slow to answer holds it.
        self.terminate_free = threading.Event()
        self.terminate_free.set()
        # Each path here drops its next call with no answer.
        self.unanswered: list[str] = []
        self._issued = 0

    def post(
        self, root: wire.HostPortAddress, path: str, headers: Mapping[str, str], timeout: float
    ) -> tuple[int, bytes]:
        if path in self.unanswered:
            self.unanswered.remove(path)
            raise http.client.RemoteDisconnected('Remote end closed connection without response')
        if path == modal.TERMINATE_PATH:
            self.terminate_free.wait()
            self.ended.append(headers[modal.SESSION_TOKEN_HEADER])
            self.end_headers.append(_plain(headers))
            return HTTPStatus.OK, b''
        assert path == modal.START_PATH
        self.starts.append({**_plain(headers), 'host': root.host})
        if self.refuse:
            return self.refuse.pop(0), b''
        self.container_free.wait()
        self._issued += 1
        return HTTPStatus.OK, json.dumps({modal.START_ANSWER_TOKEN: f'token-{self._issued}'}).encode()


class FakeConnection(wire.ClientConnection):
    def __init__(self, token: str):
        self.token = token
        self.dropped = False
        self.send_timeouts: list[float | None] = []

    def send(self, message: bytes, timeout: float | None = None) -> None:
        self.send_timeouts.append(timeout)
        if self.dropped:
            raise wire.PeerDisconnected('dropped')

    def recv(self, timeout: float | None = None) -> bytes:
        if self.dropped:
            raise wire.PeerDisconnected('dropped')
        return b'frame'

    def close(self, timeout: float | None = None) -> str:
        return 'closed'


class FakeWire(wire.ClientWire[wire.HostPortAddress]):
    """A websocket member that records the token on each call. ``ended`` tokens are refused as the edge refuses a
    session that has ended (404); ``refusals`` refuse the next dials."""

    NAME = 'websocket_tls'
    ADDRESS = wire.HostPortAddress

    def __init__(self) -> None:
        self.dialled: list[str] = []
        self.dial_headers: list[Mapping[str, str]] = []
        self.called: list[str] = []
        self.ended: set[str] = set()
        self.refusals: list[wire.Refusal] = []
        self.connections: list[FakeConnection] = []

    @staticmethod
    def _token(headers: Mapping[str, str] | None) -> str:
        assert headers is not None
        return headers[modal.SESSION_HEADER].removeprefix('Bearer ')

    def session_url(self, address: wire.HostPortAddress) -> str:
        return f'wss://{address.host}{address.path}'

    def dial(self, address: wire.HostPortAddress, headers: Mapping[str, str] | None, open_timeout: float):
        token = self._token(headers)
        self.dialled.append(token)
        self.dial_headers.append(dict(headers or {}))
        if self.refusals:
            raise wire.ConnectRefused(self.refusals.pop(0), 'refused')
        if token in self.ended:
            raise wire.ConnectRefused(wire.Refusal.FINAL, '404')
        self.connections.append(FakeConnection(token))
        return self.connections[-1]

    def keepalive(self, address: wire.HostPortAddress, headers: Mapping[str, str] | None, timeout: float) -> int:
        token = self._token(headers)
        self.called.append(token)
        assert headers is not None and headers[modal.IDLE_TIMEOUT_HEADER] == str(modal.IDLE_TIMEOUT)
        if token in self.ended:
            raise wire.ConnectRefused(wire.Refusal.FINAL, '404')
        return 60

    def probe(self, address: wire.HostPortAddress, headers: Mapping[str, str] | None, open_timeout: float):
        token = self._token(headers)
        self.called.append(token)
        return wire.Refusal.FINAL if token in self.ended else None


@pytest.fixture
def edge() -> Iterator[FakeEdge]:
    fake = FakeEdge()
    with patch.object(modal.ModalClientWire, '_post', staticmethod(fake.post)):
        yield fake
        fake.container_free.set()
        fake.terminate_free.set()


@pytest.fixture
def inner() -> FakeWire:
    return FakeWire()


@pytest.fixture
def slept(monkeypatch) -> list[float]:
    """The seconds of each sleep of ``modal``. Each sleep returns at once."""
    sleeps: list[float] = []
    # Only ``modal`` sleeps here. A patch of ``time.sleep`` would also take the sleeps of each other thread in the
    # process, such as a thread that an earlier test left running.
    monkeypatch.setattr(
        modal, 'time', types.SimpleNamespace(monotonic=time.monotonic, time=time.time, sleep=sleeps.append)
    )
    return sleeps


def _wire(inner: wire.ClientWire[wire.HostPortAddress]) -> modal.ModalClientWire:
    """A wire whose sessions end with the test, while the fake edge answers, and not at the process exit."""
    client_wire = modal.ModalClientWire(inner)
    atexit.unregister(client_wire.end_all)
    return client_wire


@pytest.fixture
def modal_wire(edge: FakeEdge, inner: FakeWire) -> Iterator[modal.ModalClientWire]:
    client_wire = _wire(inner)
    yield client_wire
    client_wire.end_all()


def _drop(conn: wire.ClientConnection) -> None:
    """Drop the connection under ``conn``, and close it as a caller does after the drop."""
    assert isinstance(conn, modal.ModalClientConnection)
    inner_conn = conn._inner
    assert isinstance(inner_conn, FakeConnection)
    inner_conn.dropped = True
    with pytest.raises(wire.PeerDisconnected):
        conn.recv(1.0)
    conn.close()


def test_a_dial_starts_a_session_with_the_credentials_and_dials_its_token(modal_wire, edge, inner):
    conn = modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert conn.recv(1.0) == b'frame'
    assert len(edge.starts) == 1
    assert edge.starts[0]['Modal-Key'] == 'KEY'
    assert edge.starts[0][modal.IDLE_TIMEOUT_HEADER] == str(modal.IDLE_TIMEOUT)
    assert inner.dialled == ['token-1']


def test_a_bearer_token_opens_the_session_start_and_end_and_the_dial_carries_only_the_session_token(
    modal_wire, edge, inner
):
    proxy_token = {'Authorization': 'Bearer wk-id.ws-secret'}

    modal_wire.dial(_ADDRESS, proxy_token, 5.0).close()
    modal_wire._wait_for_ends()

    assert edge.starts[0]['Authorization'] == 'Bearer wk-id.ws-secret'
    assert edge.end_headers[0]['Authorization'] == 'Bearer wk-id.ws-secret'
    assert inner.dial_headers == [{modal.SESSION_HEADER: 'Bearer token-1'}]


def test_a_send_gives_its_timeout_to_the_wire_under_it(modal_wire, inner):
    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0).send(b'observation', timeout=2.5)
    assert inner.connections[-1].send_timeouts == [2.5]


def test_a_closed_connection_ends_its_session(modal_wire, edge):
    conn = modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)
    conn.close()
    conn.close()

    modal_wire._wait_for_ends()
    assert edge.ended == ['token-1']


def test_a_close_does_not_wait_for_the_edge_to_end_its_session(modal_wire, edge):
    conn = modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)
    edge.terminate_free.clear()
    started = time.monotonic()

    conn.close()

    assert time.monotonic() - started < 1.0, 'the close waited for the terminate'
    edge.terminate_free.set()
    modal_wire._wait_for_ends()
    assert edge.ended == ['token-1']


def test_a_dial_raises_cold_while_the_start_waits_and_the_next_dial_continues_the_same_start(modal_wire, edge, inner):
    edge.container_free.clear()

    with pytest.raises(wire.ConnectRefused) as refused:
        modal_wire.dial(_ADDRESS, _CREDENTIALS, 0.05)
    assert refused.value.refusal is wire.Refusal.COLD
    with pytest.raises(wire.ConnectRefused):
        modal_wire.dial(_ADDRESS, _CREDENTIALS, 0.05)
    edge.container_free.set()
    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert len(edge.starts) == 1
    assert inner.dialled == ['token-1']


@pytest.mark.usefixtures('slept')
@pytest.mark.parametrize('status', [HTTPStatus.GATEWAY_TIMEOUT, HTTPStatus.TOO_MANY_REQUESTS])
def test_a_start_the_edge_answers_with_a_5xx_or_a_429_continues_under_the_same_key(modal_wire, edge, status):
    edge.refuse = [status]

    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    keys = [start[modal.IDEMPOTENCY_KEY_HEADER] for start in edge.starts]
    stamps = [start[modal.TIMESTAMP_HEADER] for start in edge.starts]
    assert len(keys) == 2 and keys[0] == keys[1] and stamps[0] == stamps[1]


@pytest.mark.parametrize('status', [HTTPStatus.SERVICE_UNAVAILABLE, HTTPStatus.TOO_MANY_REQUESTS])
def test_a_start_the_edge_refuses_at_once_pauses_twice_as_long_after_each_refusal_up_to_30_seconds(
    modal_wire, edge, slept, status
):
    edge.refuse = [status] * 7

    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert slept == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]


@pytest.mark.parametrize(
    ('status', 'refusal'),
    [
        (HTTPStatus.UNAUTHORIZED, wire.Refusal.FORBIDDEN),
        (HTTPStatus.FORBIDDEN, wire.Refusal.FORBIDDEN),
        (HTTPStatus.NOT_FOUND, wire.Refusal.FINAL),
    ],
)
def test_a_start_the_edge_refuses_surfaces_its_refusal_on_the_dial(modal_wire, edge, status, refusal):
    edge.refuse = [status]

    with pytest.raises(wire.ConnectRefused) as refused:
        modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert refused.value.refusal is refusal


def test_a_dial_after_a_refused_start_starts_again(modal_wire, edge, inner):
    edge.refuse = [HTTPStatus.UNAUTHORIZED]
    with pytest.raises(wire.ConnectRefused):
        modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert len(edge.starts) == 2
    assert inner.dialled == ['token-1']


def test_a_reconnect_after_a_drop_dials_the_same_session(modal_wire, edge, inner):
    _drop(modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0))

    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert inner.dialled == ['token-1', 'token-1']
    assert len(edge.starts) == 1
    modal_wire._wait_for_ends()
    assert edge.ended == []


def test_a_dropped_session_waits_for_a_dial_on_its_own_address(modal_wire, edge, inner):
    other_query = wire.HostPortAddress(_ADDRESS.host, _ADDRESS.port, wire.SESSION_PATH, 'fps=10')
    _drop(modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0))

    modal_wire.dial(other_query, _CREDENTIALS, 5.0)
    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert inner.dialled == ['token-1', 'token-2', 'token-1']


def test_a_reconnect_refused_for_a_while_keeps_its_session_for_its_own_address(modal_wire, edge, inner):
    other_query = wire.HostPortAddress(_ADDRESS.host, _ADDRESS.port, wire.SESSION_PATH, 'fps=10')
    _drop(modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0))
    inner.refusals = [wire.Refusal.COLD]
    with pytest.raises(wire.ConnectRefused):
        modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    modal_wire.dial(other_query, _CREDENTIALS, 5.0)
    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert inner.dialled == ['token-1', 'token-1', 'token-2', 'token-1']


def test_sessions_under_other_credentials_are_kept_apart(modal_wire, edge, inner):
    other_credentials = {'Modal-Key': 'OTHER', 'Modal-Secret': 'OTHER'}
    modal_wire.keepalive(_ADDRESS, _CREDENTIALS, 5.0)

    conn = modal_wire.dial(_ADDRESS, other_credentials, 5.0)
    conn.close()

    assert inner.dialled == ['token-2']
    assert [start['Modal-Key'] for start in edge.starts] == ['KEY', 'OTHER']
    modal_wire._wait_for_ends()
    assert edge.ended == ['token-2']


@pytest.mark.parametrize('header', [wire.SESSION_PURPOSE_HEADER, wire.SESSION_PURPOSE_HEADER.title()])
def test_a_warm_up_dial_takes_the_session_of_its_credentials(modal_wire, edge, inner, header):
    modal_wire.keepalive(_ADDRESS, _CREDENTIALS, 5.0)

    modal_wire.dial(_ADDRESS, {**_CREDENTIALS, header: wire.WARM_UP_PURPOSE}, 5.0)

    assert inner.dialled == ['token-1']
    assert len(edge.starts) == 1


def test_a_warm_up_dial_starts_its_session_without_the_purpose(modal_wire, edge):
    modal_wire.dial(_ADDRESS, {**_CREDENTIALS, wire.SESSION_PURPOSE_HEADER: wire.WARM_UP_PURPOSE}, 5.0).close()

    modal_wire._wait_for_ends()
    assert edge.starts[0]['Modal-Key'] == 'KEY'
    assert wire.SESSION_PURPOSE_HEADER not in edge.starts[0]
    assert edge.ended == ['token-1']


def test_a_timed_out_connection_is_not_a_drop_and_ends_its_session(modal_wire, edge):
    conn = modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)
    conn.close()

    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    modal_wire._wait_for_ends()
    assert edge.ended == ['token-1']
    assert len(edge.starts) == 2


class FakeTimer:
    """Stands in for ``threading.Timer``: ``fire`` runs the call the wire scheduled, and no time passes."""

    made: list['FakeTimer'] = []

    def __init__(self, interval: float, function, args=()) -> None:
        self.interval, self.function, self.args = interval, function, args
        self.daemon = False
        FakeTimer.made.append(self)

    def start(self) -> None:
        pass

    def cancel(self) -> None:
        pass

    def fire(self) -> None:
        self.function(*self.args)


# The ``threading`` of ``modal``, which schedules each timer as a ``FakeTimer``.
_FAKE_TIMER_THREADING = SimpleNamespace(Timer=FakeTimer, Thread=threading.Thread, Condition=threading.Condition)


class _KeptThreads:
    """The ``threading`` of ``modal``, which schedules each timer as a ``FakeTimer`` and keeps each thread it starts."""

    Timer = FakeTimer
    Condition = threading.Condition

    def __init__(self) -> None:
        self.started: list[threading.Thread] = []

    def Thread(self, *args, **kwargs) -> threading.Thread:
        thread = threading.Thread(*args, **kwargs)
        self.started.append(thread)
        return thread

    def join(self) -> None:
        """Wait for each thread to exit: a running thread holds its endpoint, and the endpoint its credentials."""
        for thread in self.started:
            thread.join(5.0)
            assert not thread.is_alive()


@pytest.fixture
def kept_threads(monkeypatch) -> _KeptThreads:
    monkeypatch.setattr(FakeTimer, 'made', [])
    threads = _KeptThreads()
    monkeypatch.setattr(modal, 'threading', threads)
    return threads


def test_a_dropped_session_no_dial_takes_ends_after_the_idle_timeout(modal_wire, edge, inner, monkeypatch):
    monkeypatch.setattr(FakeTimer, 'made', [])
    monkeypatch.setattr(modal, 'threading', _FAKE_TIMER_THREADING)
    _drop(modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0))
    timer = FakeTimer.made[-1]

    timer.fire()

    assert timer.interval == modal.IDLE_TIMEOUT
    assert edge.ended == ['token-1']
    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)
    assert inner.dialled == ['token-1', 'token-2']


def test_a_wire_given_an_idle_timeout_starts_and_parks_its_sessions_with_it(edge, inner, monkeypatch):
    monkeypatch.setattr(FakeTimer, 'made', [])
    monkeypatch.setattr(modal, 'threading', _FAKE_TIMER_THREADING)
    client_wire = modal.ModalClientWire(inner, idle_timeout=30)
    atexit.unregister(client_wire.end_all)

    _drop(client_wire.dial(_ADDRESS, _CREDENTIALS, 5.0))

    assert edge.starts[0][modal.IDLE_TIMEOUT_HEADER] == '30'
    assert FakeTimer.made[-1].interval == 30
    client_wire.end_all()


def test_a_dropped_session_a_dial_took_is_not_ended_by_its_timer(modal_wire, edge, monkeypatch):
    monkeypatch.setattr(FakeTimer, 'made', [])
    monkeypatch.setattr(modal, 'threading', _FAKE_TIMER_THREADING)
    _drop(modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0))
    parked = FakeTimer.made[-1]
    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    parked.fire()

    modal_wire._wait_for_ends()
    assert edge.ended == []


def test_a_dial_on_a_session_that_has_ended_waits_for_a_new_one(modal_wire, edge, inner):
    _drop(modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0))
    inner.ended.add('token-1')

    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert inner.dialled == ['token-1', 'token-1', 'token-2']
    modal_wire._wait_for_ends()
    assert edge.ended == ['token-1']


def test_a_dial_refused_for_a_while_keeps_its_session_for_the_next_dial(modal_wire, edge, inner):
    inner.refusals = [wire.Refusal.COLD]
    with pytest.raises(wire.ConnectRefused):
        modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert inner.dialled == ['token-1', 'token-1']
    modal_wire._wait_for_ends()
    assert edge.ended == []


def test_a_dial_refused_for_good_on_a_new_session_ends_it_and_surfaces(modal_wire, edge, inner):
    inner.refusals = [wire.Refusal.FINAL]

    with pytest.raises(wire.ConnectRefused) as refused:
        modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert refused.value.refusal is wire.Refusal.FINAL
    modal_wire._wait_for_ends()
    assert edge.ended == ['token-1']


def test_a_keepalive_starts_the_spare_and_the_next_dial_takes_it(modal_wire, edge, inner):
    assert modal_wire.keepalive(_ADDRESS, _CREDENTIALS, 5.0) == 60
    assert modal_wire.keepalive(_ADDRESS, _CREDENTIALS, 5.0) == 60

    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert inner.called == ['token-1', 'token-1']
    assert inner.dialled == ['token-1']
    assert len(edge.starts) == 1


def test_a_keepalive_during_a_session_reaches_its_container(modal_wire, edge, inner):
    modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    modal_wire.keepalive(_ADDRESS, _CREDENTIALS, 5.0)

    assert inner.called == ['token-1']
    assert len(edge.starts) == 1


def test_a_keepalive_on_a_spare_that_has_ended_runs_again_on_a_new_one(modal_wire, edge, inner):
    modal_wire.keepalive(_ADDRESS, _CREDENTIALS, 5.0)
    inner.ended.add('token-1')

    assert modal_wire.keepalive(_ADDRESS, _CREDENTIALS, 5.0) == 60

    assert inner.called == ['token-1', 'token-1', 'token-2']


def test_a_keepalive_raises_cold_while_the_spare_starts(modal_wire, edge):
    edge.container_free.clear()

    with pytest.raises(wire.ConnectRefused) as refused:
        modal_wire.keepalive(_ADDRESS, _CREDENTIALS, 0.05)

    assert refused.value.refusal is wire.Refusal.COLD


def test_a_probe_is_unsupported_and_starts_no_session(modal_wire, edge):
    with pytest.raises(wire.ProbeUnsupported):
        modal_wire.probe(_ADDRESS, _CREDENTIALS, 5.0)

    assert edge.starts == []


@pytest.mark.usefixtures('slept')
def test_a_start_the_edge_drops_before_its_answer_continues_under_the_same_key(modal_wire, edge):
    answer = edge.post

    def drop_first(
        root: wire.HostPortAddress, path: str, headers: Mapping[str, str], timeout: float
    ) -> tuple[int, bytes]:
        if len(edge.starts) == 0:
            edge.starts.append(dict(headers))
            raise http.client.RemoteDisconnected('Remote end closed connection without response')
        return answer(root, path, headers, timeout)

    with patch.object(modal.ModalClientWire, '_post', staticmethod(drop_first)):
        modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert [start[modal.IDEMPOTENCY_KEY_HEADER] for start in edge.starts[:1]] == [
        edge.starts[1][modal.IDEMPOTENCY_KEY_HEADER]
    ]


@pytest.mark.parametrize(
    'reason',
    [socket.gaierror(socket.EAI_NONAME, 'Name or service not known'), ssl.SSLCertVerificationError('unknown issuer')],
)
def test_a_start_no_retry_reaches_surfaces_at_once_as_final(modal_wire, reason):
    def unreachable(
        root: wire.HostPortAddress, path: str, headers: Mapping[str, str], timeout: float
    ) -> tuple[int, bytes]:
        raise reason

    with (
        patch.object(modal.ModalClientWire, '_post', staticmethod(unreachable)),
        pytest.raises(wire.ConnectRefused) as refused,
    ):
        modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert refused.value.refusal is wire.Refusal.FINAL


def _hanging_lookup(*_args, **_kwargs):
    time.sleep(3.0)
    raise socket.gaierror(socket.EAI_AGAIN, 'Temporary failure in name resolution')


def test_a_start_whose_name_lookup_hangs_ends_at_its_start_deadline(inner, monkeypatch):
    monkeypatch.setattr(websocket, 'socket', SimpleNamespace(**(vars(socket) | {'getaddrinfo': _hanging_lookup})))
    client_wire = modal.ModalClientWire(inner, start_deadline=0.3)
    atexit.unregister(client_wire.end_all)
    started = time.monotonic()

    with pytest.raises(wire.ConnectRefused) as refused:
        client_wire.dial(_ADDRESS, _CREDENTIALS, 2.5)

    assert refused.value.refusal is wire.Refusal.SILENT
    assert time.monotonic() - started < 2.0, 'the start deadline did not cover the name lookup'


def test_a_terminate_whose_name_lookup_hangs_returns_within_its_timeout(modal_wire, edge, monkeypatch, caplog):
    conn = modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)
    monkeypatch.setattr(websocket, 'socket', SimpleNamespace(**(vars(socket) | {'getaddrinfo': _hanging_lookup})))
    monkeypatch.setattr(modal, 'TERMINATE_TIMEOUT', 0.3)
    started = time.monotonic()

    with patch.object(modal.ModalClientWire, '_post', _EDGE_POST):
        assert conn.close() == 'closed'
        modal_wire.end_all()

    assert time.monotonic() - started < 2.0, 'the terminate timeout did not cover the name lookup'
    assert f'{_ADDRESS.host} did not resolve in time' in caplog.text


def test_a_terminate_the_edge_drops_is_logged_and_not_raised(modal_wire, edge, caplog):
    conn = modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    def dropped(root: wire.HostPortAddress, path: str, headers: Mapping[str, str], timeout: float) -> tuple[int, bytes]:
        raise http.client.RemoteDisconnected('Remote end closed connection without response')

    with patch.object(modal.ModalClientWire, '_post', staticmethod(dropped)):
        assert conn.close() == 'closed'
        modal_wire.end_all()

    assert 'Remote end closed connection without response' in caplog.text


def test_ending_all_sessions_ends_the_spare_and_a_dropped_session(modal_wire, edge):
    _drop(modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0))
    modal_wire.keepalive(_ADDRESS, _CREDENTIALS, 5.0)

    modal_wire.end_all()

    assert sorted(edge.ended) == ['token-1', 'token-2']


def test_each_server_holds_its_own_sessions(modal_wire, edge, inner):
    other = wire.HostPortAddress('other-server.eu-west.modal.direct', 443, wire.SESSION_PATH, '')
    modal_wire.keepalive(_ADDRESS, _CREDENTIALS, 5.0)

    modal_wire.dial(other, _CREDENTIALS, 5.0)

    assert inner.dialled == ['token-2']
    assert edge.starts[1]['host'] == other.host


def test_a_pickled_wire_holds_no_sessions(modal_wire, edge):
    modal_wire.keepalive(_ADDRESS, _CREDENTIALS, 5.0)

    copy = pickle.loads(pickle.dumps(_wire(websocket.WebsocketTlsClientWire())))
    atexit.unregister(copy.end_all)

    assert isinstance(copy, modal.ModalClientWire)
    assert copy._endpoints == {}


@pytest.mark.parametrize('answer', [b'{}', b'not json', b'{"token": ""}', b'{"token": "a b"}', b'{"token": 7}'])
def test_a_start_answer_without_a_token_a_header_holds_is_final(modal_wire, answer):
    with (
        patch.object(
            modal.ModalClientWire, '_post', staticmethod(lambda root, path, headers, timeout: (HTTPStatus.OK, answer))
        ),
        pytest.raises(wire.ConnectRefused) as refused,
    ):
        modal_wire.dial(_ADDRESS, _CREDENTIALS, 5.0)

    assert refused.value.refusal is wire.Refusal.FINAL


class _Secret(str):
    """A credential value a weak reference can follow, to show when the wire lets it go."""


def _credentials() -> tuple[dict[str, str], weakref.ref[_Secret]]:
    secret = _Secret('SECRET')
    return {'Modal-Key': 'KEY', 'Modal-Secret': secret}, weakref.ref(secret)


def _close(modal_wire: modal.ModalClientWire, edge: FakeEdge, credentials: Mapping[str, str]) -> None:
    modal_wire.dial(_ADDRESS, credentials, 5.0).close()


def _drop_and_time_out(modal_wire: modal.ModalClientWire, edge: FakeEdge, credentials: Mapping[str, str]) -> None:
    _drop(modal_wire.dial(_ADDRESS, credentials, 5.0))
    FakeTimer.made[-1].fire()


def _spare_times_out(modal_wire: modal.ModalClientWire, edge: FakeEdge, credentials: Mapping[str, str]) -> None:
    modal_wire.keepalive(_ADDRESS, credentials, 5.0)
    FakeTimer.made[-1].fire()


def _end_all(modal_wire: modal.ModalClientWire, edge: FakeEdge, credentials: Mapping[str, str]) -> None:
    _drop(modal_wire.dial(_ADDRESS, credentials, 5.0))
    modal_wire.keepalive(_ADDRESS, credentials, 5.0)
    modal_wire.end_all()


def _redial_an_ended_session(modal_wire: modal.ModalClientWire, edge: FakeEdge, credentials: Mapping[str, str]) -> None:
    _drop(modal_wire.dial(_ADDRESS, credentials, 5.0))
    inner = modal_wire._inner
    assert isinstance(inner, FakeWire)
    inner.ended.add('token-1')
    modal_wire.dial(_ADDRESS, credentials, 5.0).close()


def _start_unanswered(modal_wire: modal.ModalClientWire, edge: FakeEdge, credentials: Mapping[str, str]) -> None:
    edge.unanswered = [modal.START_PATH]
    no_pause = types.SimpleNamespace(monotonic=time.monotonic, time=time.time, sleep=lambda seconds: None)
    with patch.object(modal, 'time', no_pause):
        modal_wire.dial(_ADDRESS, credentials, 5.0).close()


def _terminate_unanswered(modal_wire: modal.ModalClientWire, edge: FakeEdge, credentials: Mapping[str, str]) -> None:
    edge.unanswered = [modal.TERMINATE_PATH]
    modal_wire.dial(_ADDRESS, credentials, 5.0).close()


def _start_refused(modal_wire: modal.ModalClientWire, edge: FakeEdge, credentials: Mapping[str, str]) -> None:
    edge.refuse = [HTTPStatus.UNAUTHORIZED]
    with pytest.raises(wire.ConnectRefused):
        modal_wire.dial(_ADDRESS, credentials, 5.0)


@pytest.mark.parametrize(
    'last_session_ends',
    [
        _close,
        _drop_and_time_out,
        _spare_times_out,
        _end_all,
        _redial_an_ended_session,
        _start_unanswered,
        _terminate_unanswered,
        _start_refused,
    ],
)
def test_an_endpoint_keeps_no_credentials_after_its_last_session_ends(
    modal_wire, edge, kept_threads, caplog, last_session_ends
):
    # A handler that keeps each log record must not keep the credentials.
    caplog.set_level(logging.INFO, logger=modal.__name__)
    credentials, secret = _credentials()

    last_session_ends(modal_wire, edge, credentials)

    modal_wire._wait_for_ends()
    kept_threads.join()
    del credentials
    FakeTimer.made.clear()
    gc.collect()
    assert secret() is None


def test_a_spare_no_call_uses_ends_after_the_idle_timeout(modal_wire, edge, inner, monkeypatch):
    monkeypatch.setattr(FakeTimer, 'made', [])
    monkeypatch.setattr(modal, 'threading', _FAKE_TIMER_THREADING)
    modal_wire.keepalive(_ADDRESS, _CREDENTIALS, 5.0)
    timer = FakeTimer.made[-1]

    timer.fire()

    assert timer.interval == modal.IDLE_TIMEOUT
    assert edge.ended == ['token-1']
    modal_wire.keepalive(_ADDRESS, _CREDENTIALS, 5.0)
    assert inner.called == ['token-1', 'token-2']


def _hold(modal_wire: modal.ModalClientWire, edge: FakeEdge, credentials: Mapping[str, str]) -> None:
    modal_wire.dial(_ADDRESS, credentials, 5.0)


def _park(modal_wire: modal.ModalClientWire, edge: FakeEdge, credentials: Mapping[str, str]) -> None:
    dropped, closed = modal_wire.dial(_ADDRESS, credentials, 5.0), modal_wire.dial(_ADDRESS, credentials, 5.0)
    _drop(dropped)
    closed.close()


def _keep_a_spare(modal_wire: modal.ModalClientWire, edge: FakeEdge, credentials: Mapping[str, str]) -> None:
    modal_wire.keepalive(_ADDRESS, credentials, 5.0)


def _keep_a_spare_past_its_first_timeout(
    modal_wire: modal.ModalClientWire, edge: FakeEdge, credentials: Mapping[str, str]
) -> None:
    modal_wire.keepalive(_ADDRESS, credentials, 5.0)
    first = FakeTimer.made[-1]
    modal_wire.keepalive(_ADDRESS, credentials, 5.0)
    first.fire()


def _start_on_a_cold_app(modal_wire: modal.ModalClientWire, edge: FakeEdge, credentials: Mapping[str, str]) -> None:
    edge.container_free.clear()
    with pytest.raises(wire.ConnectRefused):
        modal_wire.dial(_ADDRESS, credentials, 0.05)


@pytest.mark.parametrize(
    'session', [_hold, _park, _keep_a_spare, _keep_a_spare_past_its_first_timeout, _start_on_a_cold_app]
)
def test_an_endpoint_with_a_live_session_or_a_running_start_keeps_its_credentials(
    modal_wire, edge, monkeypatch, session
):
    monkeypatch.setattr(FakeTimer, 'made', [])
    monkeypatch.setattr(modal, 'threading', _FAKE_TIMER_THREADING)

    credentials, secret = _credentials()

    session(modal_wire, edge, credentials)

    modal_wire._wait_for_ends()
    del credentials
    gc.collect()
    assert secret() is not None
    assert 'token-1' not in edge.ended


def _keepalive_waits(inner: FakeWire) -> tuple[threading.Event, threading.Event]:
    """Make the next keepalive on ``inner`` wait: the first event says it runs, and the second lets it answer."""
    running, answer = threading.Event(), threading.Event()
    keepalive = inner.keepalive

    def waiting(address: wire.HostPortAddress, headers: Mapping[str, str] | None, timeout: float) -> int:
        running.set()
        answer.wait(5.0)
        return keepalive(address, headers, timeout)

    inner.keepalive = waiting  # type: ignore[method-assign]
    return running, answer


def test_a_session_a_call_in_flight_starts_after_the_last_session_ends_is_ended(
    modal_wire, edge, inner, kept_threads, caplog
):
    # A handler that keeps each log record must not keep the credentials.
    caplog.set_level(logging.INFO, logger=modal.__name__)
    credentials, secret = _credentials()
    conn = modal_wire.dial(_ADDRESS, credentials, 5.0)
    running, answer = _keepalive_waits(inner)
    keepalive = threading.Thread(target=modal_wire.keepalive, args=(_ADDRESS, credentials, 5.0))
    del credentials
    keepalive.start()
    assert running.wait(5.0)

    conn.close()
    modal_wire._wait_for_ends()
    inner.ended.add('token-1')
    answer.set()
    keepalive.join(5.0)
    modal_wire.end_all()
    kept_threads.join()
    FakeTimer.made.clear()
    gc.collect()

    assert inner.called == ['token-1', 'token-2']
    assert edge.ended == ['token-1', 'token-2']
    assert secret() is None
