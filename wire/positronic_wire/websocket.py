"""The client side of the websocket wire."""

import abc
import errno
import json
import math
import os
import queue
import socket
import ssl
import stat
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from functools import partial
from http import HTTPStatus
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import Any, ClassVar, Generic

from positronic_wire import wire
from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidMessage, InvalidStatus, ProxyError
from websockets.proxy import Proxy, get_proxy, parse_proxy, prepare_connect_request
from websockets.sync.client import connect, connect_socks_proxy, read_connect_response, unix_connect
from websockets.sync.connection import Connection
from websockets.sync.utils import Deadline
from websockets.uri import WebSocketURI, parse_uri


class _Deadlines:
    """Shuts ``sock`` down once a guarded call passes its deadline, which ends a read or a write blocked on it.

    One thread watches the deadlines of all calls until ``close``. It wakes for the earliest deadline that it saw, and
    not for each call: a thread that starts and ends within a call costs tens of ms when other threads hold the GIL.
    """

    def __init__(self, sock: socket.socket):
        self._sock = sock
        self._changed = threading.Condition()
        self._guarded: dict[threading.Event, float] = {}
        self._wakes_at = math.inf
        self._closed = False
        threading.Thread(target=self._watch, name='websocket-deadlines', daemon=True).start()

    @contextmanager
    def within(self, timeout: float | None) -> Iterator[threading.Event]:
        """Guard the block for ``timeout`` seconds. The event says whether the shutdown came. With ``None`` nothing
        shuts the socket down."""
        expired = threading.Event()
        if timeout is None:
            yield expired
            return
        deadline = time.monotonic() + timeout
        with self._changed:  # One dict write, atomic with the comparison to the wake time of the thread.
            self._guarded[expired] = deadline
            if deadline < self._wakes_at:
                self._wakes_at = deadline
                self._changed.notify()
        try:
            yield expired
        finally:
            # One dict removal. The lock waits out a shutdown already running, so none runs after this returns.
            with self._changed:
                self._guarded.pop(expired, None)

    def close(self) -> None:
        """End the thread. Call it when no guarded call runs."""
        with self._changed:  # One field write.
            self._closed = True
            self._changed.notify()

    def _watch(self) -> None:
        # Under the lock: a pass over one entry for each thread inside a guarded call, and a client sends from one
        # thread. The shutdown does not block, and the wait releases the lock.
        with self._changed:
            while not self._closed:
                now = time.monotonic()
                if now < self._wakes_at:
                    self._changed.wait(None if self._wakes_at == math.inf else self._wakes_at - now)
                    continue
                passed = [expired for expired, deadline in self._guarded.items() if deadline <= now]
                for expired in passed:
                    del self._guarded[expired]
                    expired.set()
                if passed:
                    self._shut_down()
                self._wakes_at = min(self._guarded.values(), default=math.inf)

    def _shut_down(self) -> None:
        try:
            # The plain socket's call: `ssl.SSLSocket.shutdown` also drops its TLS state, which a read uses.
            socket.socket.shutdown(self._sock, socket.SHUT_RDWR)
        except OSError as e:
            # The peer or a close ended the connection first, and with it the read or the write.
            if e.errno not in (errno.ENOTCONN, errno.EBADF):
                raise


class WebsocketClientConnection(wire.ClientConnection):
    """A client's end of one websocket session. With ``ping_every``, it pings the server at that interval, waits for
    no pong, and stops at its close."""

    def __init__(self, websocket: Connection, ping_every: float | None = None):
        self._websocket = websocket
        self._closed = threading.Event()
        self._deadlines = _Deadlines(websocket.socket)
        if ping_every is not None:
            threading.Thread(target=self._ping, args=(ping_every,), name='websocket-ping', daemon=True).start()

    def _ping(self, every: float) -> None:
        while not self._closed.wait(every):
            try:
                self._websocket.ping()
            except ConnectionClosed:
                return

    def response_headers(self, timeout: float) -> Mapping[str, str]:
        response = self._websocket.response
        assert response is not None, 'The WebSocket handshake has not completed'
        return {key.lower(): value for key, value in response.headers.raw_items()}

    def send(self, message: bytes, timeout: float | None = None) -> None:
        # The socket blocks, so a write to a peer that reads nothing waits until the kernel gives up on the
        # connection, many minutes later.
        with self._deadlines.within(timeout) as expired:
            try:
                self._websocket.send(message)
            except ConnectionClosed as e:
                if expired.is_set():
                    raise TimeoutError(f'The peer took no more of the message within {timeout}s') from e
                raise wire.PeerDisconnected(str(e)) from e
        if expired.is_set():
            raise TimeoutError(f'The peer took the message only after {timeout}s')

    def recv(self, timeout: float | None = None) -> bytes:
        try:
            message = self._websocket.recv(timeout=timeout)
        except ConnectionClosed as e:
            raise wire.PeerDisconnected(str(e)) from e
        assert isinstance(message, bytes), f'A frame is bytes, and this one is {type(message).__name__}'
        return message

    def close(self, timeout: float | None = None) -> str:
        self._closed.set()
        state_before_close = self._websocket.state.name
        bound = self._websocket.close_timeout
        if timeout is not None and (bound is None or timeout < bound):
            self._websocket.close_timeout = timeout
        self._websocket.close()
        self._deadlines.close()
        # A close that times out still reaches CLOSED locally; only the close code says the server answered.
        return f'state {state_before_close} -> {self._websocket.state.name}, close code {self._websocket.close_code}'


def _status_refusal(status_code: int) -> wire.Refusal:
    """What a non-101 answer to the upgrade says about the server."""
    if status_code == HTTPStatus.FORBIDDEN:
        return wire.Refusal.FORBIDDEN
    if status_code >= HTTPStatus.INTERNAL_SERVER_ERROR or status_code == HTTPStatus.TOO_MANY_REQUESTS:
        return wire.Refusal.COLD
    return wire.Refusal.FINAL


# The resolver's authoritative answers that the host has no address. A resolver that timed out answers
# ``EAI_AGAIN``, which a later lookup can clear: a name can start resolving, where a misspelt one never does.
_NO_SUCH_HOST_ERRNOS = (socket.EAI_NONAME, socket.EAI_NODATA)


def refusal_of(raised: OSError | InvalidHandshake | ConnectionClosed) -> wire.Refusal:
    """What a handshake that did not open says about the server."""
    if isinstance(raised, InvalidStatus):
        return _status_refusal(raised.response.status_code)
    if isinstance(raised, ssl.SSLCertVerificationError):
        return wire.Refusal.FINAL
    if isinstance(raised, socket.gaierror) and raised.errno in _NO_SUCH_HOST_ERRNOS:
        return wire.Refusal.FINAL
    if isinstance(raised, socket.gaierror) and raised.errno == socket.EAI_AGAIN:
        return wire.Refusal.UNRESOLVED
    if isinstance(raised, ProxyError):
        # The proxy refused the tunnel, or answered in something that is not HTTP: no server answered.
        return wire.Refusal.SILENT
    if isinstance(raised, InvalidHandshake) and not isinstance(raised, InvalidMessage):
        # An answer that is not a valid upgrade: a backend that is not ready.
        return wire.Refusal.COLD
    # A refused connect, a timed-out one, a reset TLS handshake, a connection that closed before an answer.
    return wire.Refusal.SILENT


def _seconds_until(deadline: float) -> float:
    """Raises ``TimeoutError`` once ``deadline`` has passed, as a socket that timed out does."""
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError('the call spent its timeout')
    return left


class _WebsocketWire(wire.ClientWire[wire.AddressT], Generic[wire.AddressT]):
    """What every websocket member shares: one session per connection, and how a refused one reads."""

    # The URL scheme this wire writes for a session.
    SCHEME: ClassVar[str]
    # A proxy closes a connection it has read nothing from, often after 60 s, and one inference sends nothing until it
    # answers. Pings at this interval keep a session open.
    PING_INTERVAL_S: ClassVar[float] = 20.0

    def _refusal(self, raised: OSError | InvalidHandshake | ConnectionClosed, address: wire.AddressT) -> wire.Refusal:
        """What a handshake that did not open says about the server, in this wire's terms."""
        return refusal_of(raised)

    @abc.abstractmethod
    def _connect(self, address: wire.AddressT, **settings) -> Connection:
        """One opened websocket on ``address``, however this wire reaches it, or on the ``sock`` a caller opened."""

    @abc.abstractmethod
    def _open_socket(self, address: wire.AddressT, timeout: float) -> socket.socket:
        """A socket connected to the server on ``address``, before any TLS. ``timeout`` covers every step."""

    @abc.abstractmethod
    def _api_connection(self, address: wire.AddressT, deadline: float) -> HTTPConnection:
        """An unopened connection to the server's HTTP API, which opens its socket before ``deadline``."""

    # The most of the keepalive answer's body the call reads: a JSON object of one key fits in it many times.
    _MAX_KEEPALIVE_BODY_BYTES = 16 * 1024

    @staticmethod
    def _alive_seconds(body: bytes, where: str) -> int | None:
        """The seconds the keepalive answer in ``body`` carries.

        Raises ``wire.ConnectRefused`` with ``FINAL`` where ``body`` is not that answer: something other than a
        server answered 200.
        """
        try:
            alive = json.loads(body)[wire.ALIVE_SECONDS]
        except (ValueError, LookupError, TypeError, RecursionError) as e:
            raise wire.ConnectRefused(wire.Refusal.FINAL, f'{where} answers 200 without the keepalive answer') from e
        if alive is None or (isinstance(alive, int) and not isinstance(alive, bool)):
            return alive
        raise wire.ConnectRefused(wire.Refusal.FINAL, f'{where} answers 200 with {wire.ALIVE_SECONDS} {alive!r}')

    def keepalive(self, address: wire.AddressT, headers: Mapping[str, str] | None, timeout: float) -> int | None:
        """``POST`` to ``wire.KEEPALIVE_PATH`` on the HTTP API beside the session route.

        ``timeout`` bounds the whole call: the name lookup, every address and every read. ``http.client`` caps
        the head of the answer, and the call reads at most ``_MAX_KEEPALIVE_BODY_BYTES`` of its body.
        """
        deadline = time.monotonic() + timeout
        where = f'{wire.KEEPALIVE_PATH} on {self.session_url(address)}'
        connection = self._api_connection(address, deadline)
        try:
            status, body = post_within(
                connection, wire.KEEPALIVE_PATH, headers, deadline, self._MAX_KEEPALIVE_BODY_BYTES
            )
        except HTTPException as e:
            # The connection opened, and no answer the call can read came before the close or the deadline.
            raise wire.ConnectRefused(wire.Refusal.SILENT, f'{e} (calling {where})') from e
        except (OSError, ProxyError) as e:
            raise wire.ConnectRefused(self._refusal(e, address), f'{e} (calling {where})') from e
        finally:
            connection.close()
        if status == HTTPStatus.OK:
            return self._alive_seconds(body, where)
        if status == HTTPStatus.NOT_FOUND:
            # A server without the call answers 404, and so does an address that serves something else.
            refusal = self.probe(address, headers, max(0.0, deadline - time.monotonic()))
            if refusal is None:
                raise wire.KeepaliveUnsupported(f'{where} answers 404; this server serves sessions but not keepalive')
            raise wire.ConnectRefused(refusal, f'{where} answers 404, and no session server answers there')
        # An HTTP route refuses a credential with 401, where the upgrade beside it refuses with 403.
        refusal = wire.Refusal.FORBIDDEN if status == HTTPStatus.UNAUTHORIZED else _status_refusal(status)
        raise wire.ConnectRefused(refusal, f'{where} answers {status}')

    def dial(
        self, address: wire.AddressT, headers: Mapping[str, str] | None, open_timeout: float
    ) -> WebsocketClientConnection:
        """A client's end of one session on ``address``. Raises ``wire.ConnectRefused`` when it does not open."""
        url = self.session_url(address)
        try:
            # The connection pings on its own timer: the library's keepalive closes a session on a late pong, or
            # pings with no pause after one. Some servers answer a ping only when they read their next message.
            websocket = self._connect(
                address,
                open_timeout=open_timeout,
                additional_headers=headers,
                ping_interval=None,
                max_size=wire.MAX_MESSAGE_BYTES,
                # Deflate costs ~100 ms of sender CPU on three raw 640x400 frames; compress_images makes them small.
                compression=None,
            )
        except (OSError, InvalidHandshake, ConnectionClosed) as e:
            raise wire.ConnectRefused(self._refusal(e, address), f'{e} (connecting to {url})') from e
        return WebsocketClientConnection(websocket, ping_every=self.PING_INTERVAL_S)

    def probe(
        self, address: wire.AddressT, headers: Mapping[str, str] | None, open_timeout: float
    ) -> wire.Refusal | None:
        """A handshake on the server's root, which no server upgrades.

        The server refuses that upgrade with 403, and nothing else answers 403 there: an edge that refuses a
        credential answers 401. So 403 is the server, and every other status reads as ``dial`` reads it.
        ``open_timeout`` bounds the whole call, the name lookup included.
        """
        root = address.at_root()
        deadline = time.monotonic() + open_timeout
        try:
            # websockets closes `sock` where the handshake fails, and caps the answer it reads. The probe does not
            # wait for the server's close.
            sock = self._open_socket(root, open_timeout)
            websocket = self._connect(
                root,
                sock=sock,
                open_timeout=max(0.0, deadline - time.monotonic()),
                additional_headers=headers,
                close_timeout=0,
            )
        except InvalidStatus as e:
            if e.response.status_code == HTTPStatus.FORBIDDEN:
                return None
            return _status_refusal(e.response.status_code)
        except (OSError, InvalidHandshake, ConnectionClosed) as e:
            return self._refusal(e, root)
        websocket.close()
        return None


def _addresses(host: str, port: int, deadline: float) -> list[tuple[Any, ...]]:
    """The addresses ``host`` resolves to, before ``deadline``.

    ``getaddrinfo`` takes no timeout. A lookup past the deadline ends in its own thread, which the resolver
    configuration bounds (``timeout`` x ``attempts`` per nameserver), and nothing reads its answer.
    """
    found: queue.SimpleQueue[list[tuple[Any, ...]] | OSError] = queue.SimpleQueue()

    def look_up() -> None:
        try:
            found.put(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))
        except OSError as failed:
            found.put(failed)

    threading.Thread(target=look_up, name='wire-lookup', daemon=True).start()
    try:
        addresses = found.get(timeout=_seconds_until(deadline))
    except queue.Empty:
        raise TimeoutError(f'{host} did not resolve in time') from None
    if isinstance(addresses, OSError):
        raise addresses
    return addresses


def connected_socket(host: str, port: int, timeout: float) -> socket.socket:
    """A TCP socket connected to ``host:port``. ``timeout`` covers the name lookup and every address it tries.

    FOOTGUN: ``socket.create_connection`` arms its timeout once per address, and gives the lookup none.
    """
    deadline = time.monotonic() + timeout
    failure = OSError(f'{host} resolves to no address')
    for family, kind, proto, _name, address in _addresses(host, port, deadline):
        sock = socket.socket(family, kind, proto)
        try:
            sock.settimeout(_seconds_until(deadline))
            sock.connect(address)
        except OSError as e:
            sock.close()
            failure = e
        else:
            return sock
    raise failure


def _http_tunnel(proxy: Proxy, uri: WebSocketURI, timeout: float) -> socket.socket:
    """A CONNECT tunnel to the server of ``uri`` through the HTTP ``proxy``, open within ``timeout`` seconds.

    FOOTGUN: ``connect_http_proxy`` arms its timeout once per address of the proxy, so this opens the socket to the
    proxy with ``connected_socket`` and does the rest of its exchange.
    """
    deadline = Deadline(timeout)
    sock = connected_socket(proxy.host, proxy.port, timeout)
    try:
        if proxy.scheme == 'https':
            sock.settimeout(deadline.timeout())
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=proxy.host)
        sock.sendall(prepare_connect_request(proxy, uri))
        read_connect_response(sock, deadline)
    except BaseException:
        sock.close()
        raise
    return sock


def connected_socket_to(url: str, timeout: float) -> socket.socket:
    """A TCP socket to the server of the websocket ``url``, as ``connect`` opens one: through the proxy that the
    environment names for ``url``, which resolves the server's name, else ``connected_socket``.

    ``timeout`` covers every step through an HTTP proxy. A SOCKS proxy gets the bound that ``connect`` gives it.
    """
    uri = parse_uri(url)
    if (named := get_proxy(uri)) is None:
        return connected_socket(uri.host, uri.port, timeout)
    proxy = parse_proxy(named)
    if proxy.scheme.startswith('socks'):
        return connect_socks_proxy(proxy, uri, Deadline(timeout))
    return _http_tunnel(proxy, uri, timeout)


class _HTTPConnectionOn(HTTPConnection):
    """An HTTP connection on the socket ``open_socket`` opens with the seconds left before ``deadline``.

    ``netloc`` names the server in the ``Host`` header, and nothing resolves it.
    """

    def __init__(self, netloc: str, open_socket: Callable[[float], socket.socket], deadline: float):
        super().__init__(netloc)
        self._open_socket = open_socket
        self._deadline = deadline

    def connect(self) -> None:
        self.sock = self._open_socket(_seconds_until(self._deadline))


def _tls_on(open_socket: Callable[[float], socket.socket], host: str, timeout: float) -> socket.socket:
    """A TLS socket to the edge named ``host``, on the socket that ``open_socket`` opens in the seconds it gets.
    ``timeout`` covers the open and the TLS handshake."""
    deadline = time.monotonic() + timeout
    sock = open_socket(timeout)
    try:
        sock.settimeout(_seconds_until(deadline))
        # No context named: the socket verifies the edge against the system's own roots.
        return ssl.create_default_context().wrap_socket(sock, server_hostname=host)
    except BaseException:
        sock.close()
        raise


def tls_socket(host: str, port: int, timeout: float) -> socket.socket:
    """A TLS socket to the edge on ``host:port``. ``timeout`` covers the name lookup, the connect and the TLS
    handshake."""
    return _tls_on(partial(connected_socket, host, port), host, timeout)


def https_connection(address: wire.HostPortAddress, default_port: int, deadline: float) -> HTTPConnection:
    """An unopened HTTPS connection to the edge on ``address``, which opens its socket before ``deadline``."""
    return _HTTPConnectionOn(
        wire.netloc(address, default_port), partial(tls_socket, address.host, address.port), deadline
    )


def post_within(
    connection: HTTPConnection, path: str, headers: Mapping[str, str] | None, deadline: float, max_body_bytes: int
) -> tuple[int, bytes]:
    """The status of a ``POST`` on ``path`` over ``connection`` before ``deadline``, and up to ``max_body_bytes`` of
    the body of a 2xx answer.

    A socket timeout bounds each read, so a peer that sends one byte at a time can hold a read past any
    deadline. ``_Deadlines`` shuts the socket down at the deadline instead.
    """
    connection.connect()
    left = max(0.0, deadline - time.monotonic())
    with closing(_Deadlines(connection.sock)) as deadlines, deadlines.within(left):
        connection.request('POST', path, headers=dict(headers or {}))
        # Closed here: the answer holds the socket open past the connection's own close.
        with connection.getresponse() as answer:
            succeeded = HTTPStatus.OK <= answer.status < HTTPStatus.MULTIPLE_CHOICES
            return answer.status, answer.read(max_body_bytes) if succeeded else b''


class WebsocketClientWire(_WebsocketWire[wire.HostPortAddress]):
    """The client side of the websocket wire, which the server's HTTP port carries beside its API."""

    NAME = 'websocket'
    ADDRESS = wire.HostPortAddress
    DEFAULT_PORT = 80
    # The URL scheme this wire writes for a session; ``_api_connection`` says how the API is reached.
    SCHEME = 'ws'

    def handshake_url(self, address: wire.HostPortAddress) -> str:
        """The URL the upgrade asks for, which this wire also dials."""
        query = f'?{address.query}' if address.query else ''
        return f'{self.SCHEME}://{wire.netloc(address, self.DEFAULT_PORT)}{address.path}{query}'

    def session_url(self, address: wire.HostPortAddress) -> str:
        return self.handshake_url(address)

    def _connect(self, address: wire.HostPortAddress, **settings) -> Connection:
        return connect(self.handshake_url(address), **settings)

    def _open_socket(self, address: wire.HostPortAddress, timeout: float) -> socket.socket:
        return connected_socket_to(self.handshake_url(address), timeout)

    def _api_connection(self, address: wire.HostPortAddress, deadline: float) -> HTTPConnection:
        return _HTTPConnectionOn(wire.netloc(address, self.DEFAULT_PORT), partial(self._open_socket, address), deadline)


class WebsocketTlsClientWire(WebsocketClientWire):
    """The websocket wire over TLS: the same session behind an edge that terminates it."""

    NAME = 'websocket_tls'
    DEFAULT_PORT = 443
    SCHEME = 'wss'

    def _api_connection(self, address: wire.HostPortAddress, deadline: float) -> HTTPConnection:
        opened = partial(self._open_socket, address)
        return _HTTPConnectionOn(
            wire.netloc(address, self.DEFAULT_PORT), partial(_tls_on, opened, address.host), deadline
        )


class WebsocketUnixClientWire(_WebsocketWire[wire.UnixSocketAddress]):
    """The websocket wire over a Unix socket: the same session, reached on a path instead of a port.

    A socket is same-machine by construction, so there is no TLS member beside this one.
    """

    NAME = 'websocket_unix'
    ADDRESS = wire.UnixSocketAddress
    SCHEME = 'ws'
    # A socket names no authority, so the handshake and the API carry this in place of one. The server
    # reads the route and ignores it, and no name is resolved: the connection is already open.
    STANDS_FOR_THE_SERVER = 'localhost'

    def handshake_url(self, address: wire.UnixSocketAddress) -> str:
        """The URL the upgrade asks for, under the name that stands in for the socket."""
        query = f'?{address.query}' if address.query else ''
        return f'{self.SCHEME}://{self.STANDS_FOR_THE_SERVER}{address.path}{query}'

    def session_url(self, address: wire.UnixSocketAddress) -> str:
        """The socket and the route on it, as this wire names one session."""
        query = f'?{address.query}' if address.query else ''
        return f'{self.SCHEME}+unix://{address.uds}{address.path}{query}'

    def _open_socket(self, address: wire.UnixSocketAddress, timeout: float) -> socket.socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout)
            sock.connect(str(address.uds))
        except BaseException:
            sock.close()
            raise
        return sock

    def _api_connection(self, address: wire.UnixSocketAddress, deadline: float) -> HTTPConnection:
        """The HTTP API answers on the session's own socket, beside the sessions."""
        return _HTTPConnectionOn(self.STANDS_FOR_THE_SERVER, partial(self._open_socket, address), deadline)

    @staticmethod
    def _a_retry_can_reach_it(uds: Path, raised: OSError) -> bool:
        """Whether a failed dial can still come good, or is settled.

        A connection-level failure means the dial reached a live socket and the server behind it was
        not ready: it accepted and closed, reset the connection, broke the pipe, or never finished the
        handshake. A co-located server that is starting or restarting raises each of them in turn.

        A refusal is the exception, and reads the path: a path holding something that is not a socket
        is refused in the same words as a socket nobody listens on. An absent path can still become
        one. Every other ``OSError`` is this process's own — a descriptor limit, a refused permission —
        and no retry reaches it.
        """
        if isinstance(raised, ConnectionRefusedError | FileNotFoundError):
            try:
                return stat.S_ISSOCK(os.stat(uds).st_mode)
            except FileNotFoundError:
                return True
            except OSError:
                return False
        return isinstance(raised, ConnectionError | TimeoutError)

    def _refusal(
        self, raised: OSError | InvalidHandshake | ConnectionClosed, address: wire.UnixSocketAddress
    ) -> wire.Refusal:
        """A dial a retry can still reach is silent; one it cannot is final.

        The base wire reads any ``OSError`` as silent, which is right for a port a backend will answer on
        and wrong for a path: a path holding something that is not a socket, a refused permission and a
        spent descriptor limit never change, so retrying one spends the whole connect deadline on an
        answer that is already final.
        """
        if isinstance(raised, OSError) and not isinstance(raised, InvalidHandshake | ConnectionClosed):
            reachable = self._a_retry_can_reach_it(address.uds, raised)
            return wire.Refusal.SILENT if reachable else wire.Refusal.FINAL
        return super()._refusal(raised, address)

    def _connect(self, address: wire.UnixSocketAddress, **settings) -> Connection:
        # The handshake asks for the route and the query under a name that stands in for the socket. A socket the
        # caller opened takes the place of the path.
        path = str(address.uds) if settings.get('sock') is None else None
        return unix_connect(path, uri=self.handshake_url(address), **settings)
