"""The client side of a Modal Server with sticky sessions (``@app.server`` with ``@modal.sessioned``)."""

import atexit
import contextlib
import dataclasses
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from functools import partial
from http import HTTPStatus
from http.client import HTTPException
from typing import NamedTuple

from positronic_wire import wire
from positronic_wire.websocket import https_connection, post_within, refusal_of

_logger = logging.getLogger(__name__)

START_PATH = '/_modal/sessions/start'
TERMINATE_PATH = '/_modal/sessions/terminate'
SESSION_HEADER = 'Modal-Authorization'
# A session's idle timeout. A call outside a session carries it too: the edge forwards only the session id.
IDLE_TIMEOUT_HEADER = 'x-modal-server-session-idle-timeout'
IDEMPOTENCY_KEY_HEADER = 'x-idempotency-key'
TIMESTAMP_HEADER = 'x-modal-timestamp'
SESSION_TOKEN_HEADER = 'x-modal-server-session-token'
# The key of the token in the JSON answer to a session start.
START_ANSWER_TOKEN = 'token'
# The default seconds a session lives after its last request, an open websocket included. Short, so a session that
# no connection takes frees its container soon.
IDLE_TIMEOUT = 120
# The edge answers a start that waited this long with a 5xx; the start then continues under its key.
START_REQUEST_TIMEOUT = 330.0
# The default most wall-clock time one start may take, its continues included, before the next dial starts another.
START_DEADLINE = 900.0
TERMINATE_TIMEOUT = 60.0
# The most of an answer to a session call that the client reads: a token in a JSON object fits in it many times.
MAX_ANSWER_BYTES = 16 * 1024


class _Parked(NamedTuple):
    """A dropped connection's session: the full address it dialled, and the timer that ends it."""

    address: wire.HostPortAddress
    timer: threading.Timer


@dataclasses.dataclass
class _Endpoint:
    """The Modal sessions this process holds on one endpoint. The wire keeps it while a session, a start or a call
    can use its credentials."""

    root: wire.HostPortAddress
    # The credentials every start and terminate on this endpoint carries; a request in a session carries a token.
    headers: Mapping[str, str] | None
    # The wire's key for this endpoint: the root and the credentials.
    key: tuple[wire.HostPortAddress, frozenset[tuple[str, str]]]
    # The sessions that open connections hold, oldest first.
    held: dict[str, None] = dataclasses.field(default_factory=dict)
    # A session that no connection holds. The next dial takes it.
    spare: str | None = None
    # Ends the spare after ``idle_timeout`` with no call on it, as Modal does.
    spare_timer: threading.Timer | None = None
    # The sessions of connections that dropped, each until the next dial on its address takes it or its timer ends it.
    parked: dict[str, _Parked] = dataclasses.field(default_factory=dict)
    starting: bool = False
    # Why the last start placed no session. The next wait for a start raises it.
    start_failure: wire.ConnectRefused | None = None
    # The dials and keepalives that run on this endpoint.
    calls: int = 0

    @property
    def idle(self) -> bool:
        return not (self.held or self.spare or self.parked or self.starting or self.calls)


class ModalClientConnection(wire.ClientConnection):
    """A client's end of one session on a Modal Server, and the Modal session it dialled with.

    ``release`` runs once, on ``close``, with whether the server dropped the connection.
    """

    def __init__(self, inner: wire.ClientConnection, release: Callable[[bool], None]):
        self._inner = inner
        self._release: Callable[[bool], None] | None = release
        self._dropped = False

    def send(self, message: bytes, timeout: float | None = None) -> None:
        try:
            self._inner.send(message, timeout)
        except wire.PeerDisconnected:
            self._dropped = True
            raise

    def recv(self, timeout: float | None = None) -> bytes:
        try:
            return self._inner.recv(timeout)
        except wire.PeerDisconnected:
            self._dropped = True
            raise

    def close(self, timeout: float | None = None) -> str:
        try:
            return self._inner.close(timeout)
        finally:
            release, self._release = self._release, None
            if release is not None:
                release(self._dropped)


class ModalClientWire(wire.ClientWire[wire.HostPortAddress]):
    """A TLS websocket session on a Modal Server with sticky sessions.

    ``dial`` takes a session for the connection, and dials ``inner`` with its token. A session comes from a
    dropped connection on the address, then the spare, then a new start. A start waits until a container takes it,
    minutes on a cold app, so it runs in its own thread. A dial waits for it up to ``open_timeout``, and raises
    ``COLD`` while it still waits. The next dial waits for the same start. The edge answers a start that waits past
    its own limit with a 5xx, and the start continues under the same idempotency key, so it places one session.

    A normal close ends the connection's session on a thread of its own, so its container takes the next one and the
    close does not wait for the edge's answer. A dropped connection keeps
    its session for ``idle_timeout``, so a reconnect reaches the same container. ``keepalive`` carries the token
    of a held session or of the spare, and starts the spare when there is none: on a cold app that wakes the
    container the next dial takes. A spare that no call uses for ``idle_timeout`` ends, as Modal ends it. ``probe``
    raises ``wire.ProbeUnsupported``. The wire ends every session it holds when the process exits. It drops an
    endpoint's credentials when the last session on the endpoint ends and no start or call runs on it.

    A pickled wire holds none of these sessions.
    """

    NAME = 'modal_websocket_tls'
    ADDRESS = wire.HostPortAddress
    DEFAULT_PORT = 443

    def __init__(
        self,
        inner: wire.ClientWire[wire.HostPortAddress],
        idle_timeout: int = IDLE_TIMEOUT,
        start_deadline: float = START_DEADLINE,
    ):
        self._inner = inner
        self._idle_timeout = idle_timeout
        self._start_deadline = start_deadline
        # Keyed by the server and the credentials, so a session never serves another caller's credentials.
        self._endpoints: dict[tuple[wire.HostPortAddress, frozenset[tuple[str, str]]], _Endpoint] = {}
        self._changed = threading.Condition()
        # The threads that end a session after a close or a failed dial; ``end_all`` waits for them.
        self._ending: list[threading.Thread] = []
        atexit.register(self.end_all)

    def __reduce__(self) -> tuple[type['ModalClientWire'], tuple[wire.ClientWire[wire.HostPortAddress], int, float]]:
        # The sessions belong to this process, and a lock does not pickle.
        return ModalClientWire, (self._inner, self._idle_timeout, self._start_deadline)

    def session_url(self, address: wire.HostPortAddress) -> str:
        return self._inner.session_url(address)

    def dial(
        self, address: wire.HostPortAddress, headers: Mapping[str, str] | None, open_timeout: float
    ) -> ModalClientConnection:
        """A client's end of one session on ``address``, on a Modal session of its own.

        A session that the wire already holds can have ended at its idle timeout. The edge answers its dial with
        404, a ``FINAL`` refusal, and the dial then waits for a new session in the same call.
        """
        deadline = time.monotonic() + open_timeout
        with self._calling(address, headers) as endpoint:
            with self._changed:  # take one parked session or the spare, so no other dial takes it; a few dict steps
                token = next((t for t, parked in reversed(endpoint.parked.items()) if parked.address == address), None)
                if token is not None:
                    endpoint.parked.pop(token).timer.cancel()
                    keep = partial(self._park, endpoint, address)
                else:
                    token = endpoint.spare
                    self._drop_spare(endpoint)
                    keep = partial(self._keep_as_spare, endpoint)
            if token is not None:
                try:
                    return self._dial_on(endpoint, address, token, deadline, keep)
                except wire.ConnectRefused as refused:
                    if refused.refusal is not wire.Refusal.FINAL:
                        raise
                    # The text alone: a kept log record would keep the traceback, and its frames the credentials.
                    _logger.info('The Modal session this dial took has ended (%s); waiting for a new one', str(refused))
            token = self._wait_for_spare(endpoint, deadline, take=True)
            return self._dial_on(endpoint, address, token, deadline, partial(self._keep_as_spare, endpoint))

    def keepalive(self, address: wire.HostPortAddress, headers: Mapping[str, str] | None, timeout: float) -> int | None:
        """The keepalive of ``inner`` on a Modal session's container.

        The session is the newest that a connection holds, or else the spare, which this starts where there is
        none. Raises ``COLD`` while the spare still waits for a container. A keepalive that names a session which has
        ended (a ``FINAL`` refusal) drops it, and runs once more on the next. A keepalive on a session that this one
        waited for surfaces its refusal.
        """
        deadline = time.monotonic() + timeout
        with self._calling(address, headers) as endpoint:
            with self._changed:
                token = next(reversed(endpoint.held), None) or endpoint.spare
            if token is not None:
                try:
                    return self._keepalive_on(endpoint, address, token, deadline)
                except wire.ConnectRefused as refused:
                    if refused.refusal is not wire.Refusal.FINAL:
                        raise
                    _logger.info(
                        'The Modal session this keepalive named has ended (%s); waiting for a new one', str(refused)
                    )
                with self._changed:  # clear the spare only while it is the ended session; one compare
                    if endpoint.spare == token:
                        self._drop_spare(endpoint)
            token = self._wait_for_spare(endpoint, deadline, take=False)
            return self._keepalive_on(endpoint, address, token, deadline)

    def _keepalive_on(
        self, endpoint: _Endpoint, address: wire.HostPortAddress, token: str, deadline: float
    ) -> int | None:
        """``inner``'s keepalive with ``token``. A keepalive on the spare gives it another ``idle_timeout``."""
        seconds = self._inner.keepalive(address, self._call_headers(token), max(0.0, deadline - time.monotonic()))
        with self._changed:  # renew the spare's timer only while it is still the spare; one compare and one record
            timer = self._record_spare(endpoint, token) if endpoint.spare == token else None
        if timer is not None:
            timer.start()
        return seconds

    def probe(
        self, address: wire.HostPortAddress, headers: Mapping[str, str] | None, open_timeout: float
    ) -> wire.Refusal | None:
        """Raises ``wire.ProbeUnsupported``."""
        raise wire.ProbeUnsupported(f'{self.NAME} carries no probe; ask keepalive whether the server is up')

    def end_all(self) -> None:
        """End every Modal session this wire holds, and wait for the ends that already run."""
        with self._changed:  # take every session at once, so no call parks one after; bounded by the open sessions
            ending = []
            for endpoint in list(self._endpoints.values()):
                for parked in endpoint.parked.values():
                    parked.timer.cancel()
                tokens = [*endpoint.held, *endpoint.parked, *([endpoint.spare] if endpoint.spare else [])]
                ending += [(endpoint, token) for token in tokens]
                endpoint.held, endpoint.parked = {}, {}
                self._drop_spare(endpoint)
                self._forget_if_idle(endpoint)
        for endpoint, token in ending:
            self._terminate(endpoint, token)
        self._wait_for_ends()

    def _end_later(self, endpoint: _Endpoint, token: str) -> None:
        """End the session on a thread of its own, so the caller does not wait up to ``TERMINATE_TIMEOUT``."""
        thread = threading.Thread(target=self._terminate, args=(endpoint, token), name='modal-session-end', daemon=True)
        with self._changed:
            self._ending = [ending for ending in self._ending if ending.is_alive()] + [thread]
            thread.start()

    def _wait_for_ends(self) -> None:
        """Wait for every session end that ``_end_later`` started."""
        with self._changed:
            ending, self._ending = self._ending, []
        for thread in ending:
            thread.join()

    @contextlib.contextmanager
    def _calling(self, address: wire.HostPortAddress, headers: Mapping[str, str] | None) -> Iterator[_Endpoint]:
        """The sessions on ``address``'s server under the credentials ``headers``, less the session purpose, kept
        while the call runs."""
        root = address.at_root()
        # A warm-up takes the session that the episodes after it take.
        credentials = {
            name: value for name, value in (headers or {}).items() if name.lower() != wire.SESSION_PURPOSE_HEADER
        }
        key = (root, frozenset(credentials.items()))
        with self._changed:  # find or add the endpoint and count the call, so no drop runs between; one keyed lookup
            endpoint = self._endpoints.get(key)
            if endpoint is None:
                endpoint = _Endpoint(root, credentials or None, key)
                self._endpoints[key] = endpoint
            endpoint.calls += 1
        try:
            yield endpoint
        finally:
            with self._changed:  # end the call and drop an idle endpoint, so no call takes it between; one keyed delete
                endpoint.calls -= 1
                self._forget_if_idle(endpoint)

    def _forget_if_idle(self, endpoint: _Endpoint) -> None:
        """Drop ``endpoint`` and its credentials where nothing can use them. The caller holds the lock."""
        if endpoint.idle and self._endpoints.get(endpoint.key) is endpoint:
            del self._endpoints[endpoint.key]

    def _dial_on(
        self,
        endpoint: _Endpoint,
        address: wire.HostPortAddress,
        token: str,
        deadline: float,
        keep: Callable[[str], None],
    ) -> ModalClientConnection:
        """``inner``'s dial with ``token``. A ``FINAL`` refusal ends the session; ``keep`` takes it back after any
        other failure."""
        try:
            conn = self._inner.dial(address, {SESSION_HEADER: f'Bearer {token}'}, max(0.0, deadline - time.monotonic()))
        except BaseException as failed:
            if isinstance(failed, wire.ConnectRefused) and failed.refusal is wire.Refusal.FINAL:
                self._end_later(endpoint, token)
            else:
                keep(token)
            raise
        with self._changed:
            endpoint.held[token] = None
        return ModalClientConnection(conn, partial(self._release, endpoint, address, token))

    def _release(self, endpoint: _Endpoint, address: wire.HostPortAddress, token: str, dropped: bool) -> None:
        """Park the session of a dropped connection on ``address``, and end that of a closed one."""
        # Atomic: the session moves from held to parked with no moment where the endpoint looks idle.
        with self._changed:
            endpoint.held.pop(token, None)
            timer = self._record_parked(endpoint, address, token) if dropped else None
            self._forget_if_idle(endpoint)
        if timer is not None:
            timer.start()
        else:
            self._end_later(endpoint, token)

    def _park(self, endpoint: _Endpoint, address: wire.HostPortAddress, token: str) -> None:
        """Keep ``token`` for the next dial on ``address``, until ``idle_timeout`` passes."""
        with self._changed:  # one dict write and one timer record; the timer starts after the release
            timer = self._record_parked(endpoint, address, token)
        timer.start()

    def _record_parked(self, endpoint: _Endpoint, address: wire.HostPortAddress, token: str) -> threading.Timer:
        """Record ``token`` as parked, with the timer that ends it. The caller holds the lock, and starts the timer
        after it releases the lock."""
        timer = threading.Timer(self._idle_timeout, self._end_parked, (endpoint, token))
        timer.daemon = True
        endpoint.parked[token] = _Parked(address, timer)
        return timer

    def _end_parked(self, endpoint: _Endpoint, token: str) -> None:
        with self._changed:  # end the session only while it is parked, and drop an idle endpoint; one keyed pop
            if endpoint.parked.pop(token, None) is None:
                return
            self._forget_if_idle(endpoint)
        self._terminate(endpoint, token)

    @staticmethod
    def _drop_spare(endpoint: _Endpoint) -> None:
        """Clear the spare and cancel its timer. The caller holds the lock."""
        if endpoint.spare_timer is not None:
            endpoint.spare_timer.cancel()
        endpoint.spare, endpoint.spare_timer = None, None

    def _record_spare(self, endpoint: _Endpoint, token: str) -> threading.Timer:
        """Record ``token`` as the spare, with the timer that ends it after ``idle_timeout``. The caller holds the
        lock, and starts the timer after it releases the lock. A timer cancelled before its start never fires."""
        self._drop_spare(endpoint)
        timer = threading.Timer(self._idle_timeout, lambda: self._end_spare(endpoint, timer))
        timer.daemon = True
        endpoint.spare, endpoint.spare_timer = token, timer
        return timer

    def _end_spare(self, endpoint: _Endpoint, timer: threading.Timer) -> None:
        with self._changed:  # end the spare only while this timer is current, and drop an idle endpoint; one compare
            token = endpoint.spare
            if endpoint.spare_timer is not timer or token is None:
                return
            self._drop_spare(endpoint)
            self._forget_if_idle(endpoint)
        self._terminate(endpoint, token)

    def _keep_as_spare(self, endpoint: _Endpoint, token: str) -> None:
        """Keep ``token`` as the spare, or end it where there is one already."""
        with self._changed:  # keep the session only where no spare is, and wake the waiters; one compare and one record
            timer = self._record_spare(endpoint, token) if endpoint.spare is None else None
            self._changed.notify_all()
        if timer is not None:
            timer.start()
        else:
            self._end_later(endpoint, token)

    def _call_headers(self, token: str) -> dict[str, str]:
        return {SESSION_HEADER: f'Bearer {token}', IDLE_TIMEOUT_HEADER: str(self._idle_timeout)}

    def _wait_for_spare(self, endpoint: _Endpoint, deadline: float, *, take: bool) -> str:
        """The spare's token, which this starts where no start runs, waiting up to the ``time.monotonic()`` instant
        ``deadline``. ``take`` removes it from the spare.

        Raises ``ConnectRefused``: ``COLD`` while the start still waits for a container, and the start's own refusal
        where it placed no session.
        """
        with self._changed:
            while endpoint.spare is None:
                if endpoint.start_failure is not None:
                    failure, endpoint.start_failure = endpoint.start_failure, None
                    raise failure
                if not endpoint.starting:
                    endpoint.starting = True
                    threading.Thread(
                        target=self._start, args=(endpoint,), name='modal-session-start', daemon=True
                    ).start()
                left = deadline - time.monotonic()
                if left <= 0:
                    raise wire.ConnectRefused(
                        wire.Refusal.COLD,
                        f'The Modal session start on {endpoint.root.host} still waits for a container',
                    )
                self._changed.wait(left)
            token = endpoint.spare
            if take:
                self._drop_spare(endpoint)
            return token

    def _start(self, endpoint: _Endpoint) -> None:
        """Start a session for the spare. Runs in its own thread, and continues the start under one key until a
        container takes it or ``start_deadline`` passes."""
        token: str | None = None
        failure: wire.ConnectRefused | None = None
        try:
            token = self._start_session(endpoint)
        except wire.ConnectRefused as refused:
            failure = refused
        except Exception as e:
            failure = wire.ConnectRefused(
                wire.Refusal.SILENT, f'The Modal session start on {endpoint.root.host} failed: {e}'
            )
            failure.__cause__ = e
        extra: str | None = None
        timer: threading.Timer | None = None
        with self._changed:  # record the start's result and wake the waiters in one step; a few field writes
            endpoint.starting = False
            endpoint.start_failure = failure
            if token is not None and endpoint.spare is None:
                timer = self._record_spare(endpoint, token)
            else:
                extra = token
            self._forget_if_idle(endpoint)
            self._changed.notify_all()
        if timer is not None:
            timer.start()
        if extra is not None:
            self._terminate(endpoint, extra)

    @staticmethod
    def _session_token(answer: bytes) -> str:
        """The token in the answer to a session start.

        Raises ``wire.ConnectRefused`` with ``FINAL`` where the answer carries none. The token goes into a header, so it
        is one run of visible ASCII characters.
        """
        try:
            token = json.loads(answer)[START_ANSWER_TOKEN]
        except (ValueError, LookupError, TypeError, RecursionError) as e:
            raise wire.ConnectRefused(wire.Refusal.FINAL, 'Modal answered a session start without a token') from e
        if not isinstance(token, str) or not token or not all('!' <= c <= '~' for c in token):
            raise wire.ConnectRefused(wire.Refusal.FINAL, 'Modal answered a session start with a token no header holds')
        return token

    def _start_session(self, endpoint: _Endpoint) -> str:
        """The token of a new session. A 5xx, a 429 and a lost answer continue the start under the same key."""
        key, stamp = str(uuid.uuid4()), str(time.time())
        deadline = time.monotonic() + self._start_deadline
        pauses = wire.retry_pauses()
        last = 'no answer yet'
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise wire.ConnectRefused(
                    wire.Refusal.SILENT,
                    f'No container took the Modal session start on {endpoint.root.host} in time (last: {last})',
                )
            headers = {
                **(endpoint.headers or {}),
                IDLE_TIMEOUT_HEADER: str(self._idle_timeout),
                IDEMPOTENCY_KEY_HEADER: key,
                TIMESTAMP_HEADER: stamp,
            }
            try:
                status, answer = self._post(endpoint.root, START_PATH, headers, min(left, START_REQUEST_TIMEOUT))
            except (OSError, HTTPException) as failed:
                if isinstance(failed, OSError) and refusal_of(failed) is wire.Refusal.FINAL:
                    raise wire.ConnectRefused(
                        wire.Refusal.FINAL, f'The Modal session start on {endpoint.root.host} failed: {failed}'
                    ) from failed
                _logger.info('A Modal session start got no answer (%s); asking again under the same key', str(failed))
                last = str(failed)
            else:
                if HTTPStatus.OK <= status < HTTPStatus.MULTIPLE_CHOICES:
                    return self._session_token(answer)
                # The edge answers a start it rate-limits with 429, and the start continues as after a 5xx.
                if status < HTTPStatus.INTERNAL_SERVER_ERROR and status != HTTPStatus.TOO_MANY_REQUESTS:
                    forbidden = status in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN)
                    raise wire.ConnectRefused(
                        wire.Refusal.FORBIDDEN if forbidden else wire.Refusal.FINAL,
                        f'Modal refused a session start on {endpoint.root.host} with {status}',
                    )
                last = f'answered {status}'
            time.sleep(min(next(pauses), max(0.0, deadline - time.monotonic())))

    def _terminate(self, endpoint: _Endpoint, token: str) -> None:
        """End the session, so its container takes the next one. A session that already ended answers 404.

        A session that this call does not end ends at its idle timeout, so a failure is logged and not raised.
        """
        headers = {**(endpoint.headers or {}), SESSION_TOKEN_HEADER: token}
        try:
            status, _ = self._post(endpoint.root, TERMINATE_PATH, headers, TERMINATE_TIMEOUT)
        except (OSError, HTTPException) as lost:
            _logger.error('Modal session terminate got no answer (%s); the session ends at its idle timeout', str(lost))
            return
        if not HTTPStatus.OK <= status < HTTPStatus.MULTIPLE_CHOICES and status != HTTPStatus.NOT_FOUND:
            _logger.error('Modal session terminate answered %s; the session ends at its idle timeout', status)

    @classmethod
    def _post(
        cls, root: wire.HostPortAddress, path: str, headers: Mapping[str, str], timeout: float
    ) -> tuple[int, bytes]:
        """The status of a ``POST`` on ``path`` at the edge on ``root``, and the body of a 2xx answer.

        ``timeout`` bounds the whole call: the name lookup, the TLS handshake and every read. A session call carries
        the endpoint's credentials, so it follows no redirect: a 3xx is a refusal.
        """
        deadline = time.monotonic() + timeout
        connection = https_connection(root, cls.DEFAULT_PORT, deadline)
        try:
            return post_within(connection, path, headers, deadline, MAX_ANSWER_BYTES)
        finally:
            connection.close()
