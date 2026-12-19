import logging
import math
import time
from collections import deque
from collections.abc import Callable, Mapping
from contextlib import suppress
from enum import Enum
from threading import Condition, Lock, local
from typing import Any, NamedTuple, TypeVar

from positronic_model_server import protocol, serialization
from positronic_wire import wire
from positronic_wire.wire import ClientWire

from positronic import telemetry, telemetry_keys
from positronic.offboard import protocol as legacy_protocol
from positronic.utils import check_finite_positive, check_positive_int
from positronic.utils.opening import opening_cancellation
from positronic.utils.versions import Version, resolve_version

from .protocol import deserialise, serialise, typed_commands

logger = logging.getLogger(__name__)

# A first ``infer`` can include the backend's own startup cost, such as a JAX compilation. Bound the send and the
# answer of each ``infer`` together, generously enough to outlast that (still surfacing a stalled/half-open
# connection), and let callers override per use.
DEFAULT_INFER_TIMEOUT = 180.0
# One transport handshake, whichever the wire makes, and the retries until a cold backend answers.
DEFAULT_OPEN_TIMEOUT = 10.0
DEFAULT_CONNECT_DEADLINE = 900.0
# How long one session opening retries a host name the resolver has no answer for, inside the connect deadline.
DEFAULT_UNRESOLVED_HOST_DEADLINE = 300.0
# How often a pause between connect attempts asks the caller's cancel.
CANCEL_POLL_S = 0.1
# A server that declares this limit consumes live observations once. A new connection needs a new run.
LIVE_FRAME_TIMEOUT_S = 'live_frame_timeout_s'
# How long ``infer`` retries to rebuild a connection that dropped before its first answer.
# FOOTGUN: the arm holds its last setpoint throughout, and an attended trial (``timeout_sec=None``) has no
# episode deadline behind this one to end that stall.
DEFAULT_RECONNECT_DEADLINE = 45.0
# How long a session opening waits for each status update from a server that loads its model.
STATUS_UPDATE_TIMEOUT_S = 30.0


def time_left(deadline: float) -> float:
    """The seconds left before the ``time.monotonic()`` instant ``deadline``, and 0 once it has passed."""
    return max(0.0, deadline - time.monotonic())


class SessionOpeningCancelled(Exception):
    """The caller discarded the opening before receiving the session. The last refused attempt is the cause."""


# What ``wire_timing`` reports: the send, and the wait that follows it. The link and the receiver
# cost the two minus ``served_ms``, because the server's own span sits inside the second one.
SEND_MS = 'send_ms'
RECV_MS = 'recv_ms'
# From the start of the send to the server's read of the request, and from the server's send to the receipt here. Only
# a server that stamps the two gives them, and only for a call sent with no other call in flight: a server reads a
# request after it answers the one before. Each one holds the offset between the two clocks; their sum does not.
UPLINK_MS = 'uplink_ms'
DOWNLINK_MS = 'downlink_ms'


def server_compute_ms(served: Mapping[str, float]) -> float | None:
    """The time a server worked on one call, from its timing: its span less the wait for its inference slot, plus
    the encode that follows the span. ``None`` for a server that reports no span.

    A server may count the wait inside another phase, as ``infer_ms``, so only the span and the wait decide.
    """
    if protocol.TIMING_SERVED not in served:
        return None
    return (
        served[protocol.TIMING_SERVED]
        - served.get(protocol.TIMING_QUEUED, 0.0)
        + served.get(protocol.TIMING_ENCODE, 0.0)
    )


class Dial(NamedTuple):
    """The dial that opened a connection: the URL it dialed, and its milliseconds."""

    endpoint: str
    connect_ms: float


class Reply(NamedTuple):
    """What one inference returned, and the bytes of the answer as the wire carried it."""

    result: Any
    received: bytes


def connection_attrs(dial: Dial | None, new_connection: bool) -> dict[str, Any]:
    """The ``wire.send`` attributes of a send on the connection that ``dial`` opened.

    Only the first send on the connection carries the dial.
    """
    attrs: dict[str, Any] = {telemetry_keys.ATTR_WIRE_NEW_CONNECTION: new_connection}
    if new_connection and dial is not None:
        attrs[telemetry_keys.ATTR_WIRE_ENDPOINT] = dial.endpoint
        attrs[telemetry_keys.ATTR_WIRE_CONNECT_MS] = dial.connect_ms
    return attrs


class InferenceSession:
    """One connection using the protocol declared by its server. Finish inference before closing it.

    ``reopen`` returns a new session on the same server. A connection that drops before the server's first
    answer reconnects through it once unless the server requires single-use live frames. ``ready_by`` is the
    ``time.monotonic()`` instant past which the status handshake waits for no further update. ``dial`` is the
    dial that opened ``conn``, which the first send records.
    """

    def __init__(
        self,
        conn: wire.ClientConnection,
        infer_timeout: float = DEFAULT_INFER_TIMEOUT,
        *,
        ready_by: float = math.inf,
        reopen: Callable[[], 'InferenceSession'] | None = None,
        dial: Dial | None = None,
    ):
        self._conn = conn
        self._dial = dial
        self._sent_on_conn = False
        self._infer_timeout = infer_timeout
        self._reopen = reopen
        ready = self._handshake(ready_by)
        self._protocol = resolve_version(
            {**legacy_protocol.VERSIONS, protocol.ProtocolVersion.V3.value: Version(protocol.ProtocolVersion.V3)},
            ready.get(protocol.PROTOCOL_VERSION, 1),
            'policy protocol',
        )
        self._metadata = ready[protocol.META]
        if LIVE_FRAME_TIMEOUT_S in self._metadata:
            limit = self._metadata[LIVE_FRAME_TIMEOUT_S]
            check_finite_positive(limit, LIVE_FRAME_TIMEOUT_S)
            self._infer_timeout = min(infer_timeout, limit)
            self._reopen = None
        self._max_in_flight = check_positive_int(ready.get(protocol.MAX_IN_FLIGHT, 1), protocol.MAX_IN_FLIGHT)
        self._session_id = None if self._protocol is protocol.ProtocolVersion.V1 else ready[protocol.SESSION_ID]
        self._usage: dict[str, Any] | None = None
        self._closed = False
        self._closing = False
        self._answered = False
        self._startup = Lock()
        self._send_lock = Lock()
        self._responses = Condition()
        self._pending: deque[object] = deque()
        self._timings = local()
        self.served_timing = self.wire_timing = {}
        self.sent_alone = None

    @property
    def sent_alone(self) -> bool | None:
        """Whether this thread's latest call went with no earlier call in flight; ``None`` before it sends."""
        return self._timings.alone

    @sent_alone.setter
    def sent_alone(self, value: bool | None) -> None:
        self._timings.alone = value

    @property
    def served_timing(self) -> Mapping[str, float]:
        """Server timings of this thread's latest call."""
        return self._timings.served

    @served_timing.setter
    def served_timing(self, value: Mapping[str, float]) -> None:
        self._timings.served = value

    @property
    def wire_timing(self) -> Mapping[str, float]:
        """Send, response-wait and one-way timings of this thread's latest call."""
        return self._timings.wire

    @wire_timing.setter
    def wire_timing(self, value: Mapping[str, float]) -> None:
        self._timings.wire = value

    def _handshake(self, ready_by: float, timeout_per_message: float = STATUS_UPDATE_TIMEOUT_S) -> dict[str, Any]:
        """Receive status updates until server is ready.

        The server must send an update at least every ``timeout_per_message`` seconds. No wait for an update
        lasts past ``ready_by``, so a server that reports loading for ever, or says nothing, is left there.
        """
        while True:
            wait = min(timeout_per_message, time_left(ready_by))
            try:
                raw = self._conn.recv(timeout=wait)
                response = serialization.deserialise(raw)
            except TimeoutError:
                if wait < timeout_per_message:
                    raise TimeoutError('Server was not ready in the time left to connect') from None
                raise TimeoutError(
                    f'Server did not send status update within {timeout_per_message}s. '
                    f'Server may have crashed or model loading is taking too long without progress updates.'
                ) from None
            if protocol.ERROR in response:
                raise RuntimeError(f'Server error: {response[protocol.ERROR]}')
            try:
                status = protocol.ServerStatus(response.get(protocol.STATUS))
            except ValueError:
                raise RuntimeError(f'Unexpected server response: {response}') from None

            if status is protocol.ServerStatus.READY:
                return deserialise(raw) if response.get(protocol.PROTOCOL_VERSION, 1) in (1, 2) else response
            if status is protocol.ServerStatus.ERROR:
                raise RuntimeError('Server error: Unknown error')

            message = response.get(legacy_protocol.MESSAGE, status)
            logger.info(f'Server status: [{status}] {message}')
            if time_left(ready_by) <= 0:
                raise TimeoutError('Server was not ready in the time left to connect')

    @property
    def protocol_version(self) -> protocol.ProtocolVersion:
        return self._protocol

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    @property
    def usage(self) -> dict[str, Any] | None:
        """The server's running totals from the latest answer that carries them; ``None`` before one does."""
        return self._usage

    @property
    def max_in_flight(self) -> int:
        """Server-declared client capacity, including completed answers not yet read."""
        return self._max_in_flight

    def infer(self, obs: dict[str, Any]) -> Any:
        """Send an observation and receive native v3 data, or typed robot commands for legacy versions.

        ``obs`` must be wire-serializable: plain-data containers and scalars, plus numeric numpy
        arrays/scalars, and no arbitrary Python objects. The result is whatever the server's session
        returned — canonically a list of action dicts, but a bare dict or ``None`` too.

        Concurrent calls consume replies in actual send order, independent of observation timestamps.
        The first answer establishes the session before further sends, so a startup reconnect cannot
        lose queued observations.
        """
        return self.infer_reply(obs).result

    def infer_reply(self, obs: dict[str, Any]) -> Reply:
        """``infer``, with the bytes of the answer that carried its result."""
        self.served_timing = self.wire_timing = {}
        self.sent_alone = None
        with self._startup:
            if not self._answered:
                return self._first_call(obs)
        return self._round_trip(obs)

    def _first_call(self, obs: dict[str, Any]) -> Reply:
        if self._closed:
            raise wire.PeerDisconnected('The inference session is closed')
        try:
            return self._round_trip(obs)
        except wire.PeerDisconnected as dropped:
            # After an answer the server's session holds state for this episode, which a new session lacks.
            reopen = self._reopen
            if reopen is None:
                raise
            logger.warning('Inference connection dropped before its first answer (%s); reconnecting', dropped)
            self._adopt(reopen())
            # A second drop is a server that cannot serve this observation, and reaches the caller.
            return self._round_trip(obs)

    @staticmethod
    def _wire_values_equal(left: Any, right: Any) -> bool:
        """Compare wire values independently of mapping order and NumPy's elementwise equality."""
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            return left.keys() == right.keys() and all(
                InferenceSession._wire_values_equal(value, right[key]) for key, value in left.items()
            )
        if isinstance(left, list) and isinstance(right, list):
            return len(left) == len(right) and all(
                InferenceSession._wire_values_equal(a, b) for a, b in zip(left, right, strict=True)
            )
        return serialise(left) == serialise(right)

    def _adopt(self, reopened: 'InferenceSession') -> None:
        """Carry on over ``reopened``'s connection, which must serve what this session opened on."""
        # The caller built its rig-side stack from this session's handshake, and the episode records that handshake.
        if (
            reopened.protocol_version is not self._protocol
            or reopened.max_in_flight != self._max_in_flight
            or not self._wire_values_equal(reopened.metadata, self._metadata)
        ):
            reopened.close()
            raise wire.PeerDisconnected('The server this session reconnected to declares other session settings')
        with self._send_lock:
            if not self._closing:
                self._conn, self._session_id, self._closed = reopened._conn, reopened.session_id, False
                self._dial, self._sent_on_conn = reopened._dial, False
                return
        reopened.close()
        raise RuntimeError('The inference session is closing')

    def _round_trip(self, obs: dict[str, Any]) -> Reply:
        self.served_timing = self.wire_timing = {}
        request = (
            obs
            if self._protocol is protocol.ProtocolVersion.V1
            else {protocol.SESSION_ID: self._session_id, protocol.OBSERVATION: obs}
        )
        serialised = self.serialise(request)
        logger.debug('Size of serialised obs: %1.f KiB', len(serialised) / 1024)
        # The send counts toward the answer's timeout: a peer that stops reading stalls the write, not the read.
        deadline = time.monotonic() + self._infer_timeout
        token = object()
        try:
            send_started, sent, sent_alone = self._send(serialised, token, deadline)
            received, answered = self._await_answer(token, sent, deadline)
            wire_timing = {SEND_MS: (sent - send_started) / 1e6, RECV_MS: (answered - sent) / 1e6}
            self.wire_timing = wire_timing
            result = self._decode_answer(received)
            served = self.served_timing
            if sent_alone and protocol.TIMING_RECEIVED_NS in served and protocol.TIMING_SENT_NS in served:
                wire_timing[UPLINK_MS] = (served[protocol.TIMING_RECEIVED_NS] - send_started) / 1e6
                wire_timing[DOWNLINK_MS] = (answered - served[protocol.TIMING_SENT_NS]) / 1e6
            return Reply(result, received)
        except TimeoutError:
            # The observation is in flight but unanswered; the server's late response would sit in the socket and
            # the next ``recv`` would pair it with a future observation. Close so the desynced session can't be
            # reused — a subsequent ``infer`` fails loudly on the closed socket instead.
            self._closed = True
            self._conn.close()
            raise TimeoutError(
                f'No inference response within {self._infer_timeout}s — server stalled or connection half-open'
            ) from None
        except wire.PeerDisconnected:
            self._closed = True
            self._conn.close()
            raise
        finally:
            with self._responses:
                if token in self._pending:
                    self._pending.remove(token)
                self._responses.notify_all()

    def serialise(self, value: Any) -> bytes:
        """``value`` in the encoding of this session's protocol."""
        return serialization.serialise(value) if self._protocol is protocol.ProtocolVersion.V3 else serialise(value)

    def _send(self, serialised: bytes, token: object, deadline: float) -> tuple[int, int, bool]:
        """Queue ``token`` and send its request, timed as the ``wire.send`` span.

        The send ends by the ``time.monotonic()`` instant ``deadline``. Returns the start and the end of the send,
        and whether it went with no earlier call in flight.
        """
        send_attrs: dict[str, Any] = {telemetry_keys.ATTR_WIRE_BYTES: len(serialised)}
        send_started = time.time_ns()
        try:
            with self._send_lock:
                if self._closed:
                    raise wire.PeerDisconnected('The inference session is closed')
                if self._closing:
                    raise RuntimeError('The inference session is closing')
                with self._responses:
                    self._pending.append(token)
                    sent_alone = len(self._pending) == 1
                self.sent_alone = sent_alone
                send_attrs.update(self._connection_attrs())
                self._conn.send(serialised, timeout=time_left(deadline))
        finally:
            # A send that raises gets timed too, so the span is recorded on the way out.
            sent = time.time_ns()
            telemetry.record_span(telemetry_keys.SPAN_WIRE_SEND, send_started, sent, **send_attrs)
        return send_started, sent, sent_alone

    def _await_answer(self, token: object, sent: int, deadline: float) -> tuple[bytes, int]:
        """Wait for ``token``'s turn and read its answer, timed from ``sent`` as the ``wire.recv`` span.

        The read ends by the ``time.monotonic()`` instant ``deadline``. Returns the answer and the time it arrived.
        """
        try:
            with self._responses:
                ready = self._responses.wait_for(
                    lambda: self._closed or self._pending[0] is token, timeout=time_left(deadline)
                )
                if self._closed:
                    raise wire.PeerDisconnected('The inference session is closed')
                if not ready:
                    raise TimeoutError()
            received = self._conn.recv(timeout=time_left(deadline))
        finally:
            answered = time.time_ns()
            telemetry.record_span(telemetry_keys.SPAN_WIRE_RECV, sent, answered)
        return received, answered

    def _connection_attrs(self) -> dict[str, Any]:
        """The connection's attributes of the send about to go out on it. Call it under the send lock."""
        new_connection, self._sent_on_conn = not self._sent_on_conn, True
        return connection_attrs(self._dial, new_connection)

    def _decode_answer(self, received: bytes) -> Any:
        self._answered = True
        self._reopen = None
        response = (
            serialization.deserialise(received)
            if self._protocol is protocol.ProtocolVersion.V3
            else deserialise(received)
        )
        self.served_timing = response.get(protocol.TIMING) or {} if isinstance(response, dict) else {}
        logger.debug('Size of deserialised response: %1.f KiB', len(response) / 1024)

        if isinstance(response, dict) and protocol.ERROR in response:
            if response.get(protocol.STATUS) == protocol.ServerStatus.ERROR:
                self._closed = True
                self._conn.close()
            raise RuntimeError(f'Server error: {response[protocol.ERROR]}')

        if (usage := response.get(legacy_protocol.USAGE)) is not None:
            self._usage = usage
        result = response[protocol.RESULT]
        return result if self._protocol is protocol.ProtocolVersion.V3 else typed_commands(result)

    def close(self) -> None:
        """End the server session and wait for its cleanup before closing the connection."""
        with self._send_lock:
            self._closing = True
            self._reopen = None
        with self._responses:
            drained = self._responses.wait_for(lambda: not self._pending or self._closed, timeout=self._infer_timeout)
            if not drained:
                self._closed = True
                self._responses.notify_all()
                self._conn.close()
                raise TimeoutError('Pending inference calls did not finish before session close')
        if not self._closed:
            self._end_session()

    def _end_session(self, close_by: float | None = None) -> None:
        """End a session with no pending calls. Bound both the acknowledgement and transport close by ``close_by``."""
        try:
            if self._protocol is protocol.ProtocolVersion.V1:
                return
            message = {protocol.SESSION_ID: self._session_id, protocol.END_SESSION: True}
            deadline = time.monotonic() + self._infer_timeout
            if close_by is not None:
                deadline = min(deadline, close_by)
            # The server can acknowledge and close before the transport confirms the final write.
            with suppress(wire.PeerDisconnected):
                self._conn.send(serialization.serialise(message), timeout=time_left(deadline))
            raw = self._conn.recv(timeout=time_left(deadline))
            response = (
                serialization.deserialise(raw) if self._protocol is protocol.ProtocolVersion.V3 else deserialise(raw)
            )
            if protocol.ERROR in response:
                raise RuntimeError(f'Server error: {response[protocol.ERROR]}')
            if response != message:
                raise RuntimeError(f'Unexpected end-session response: {response}')
        finally:
            self._closed = True
            timeout = None if close_by is None else time_left(close_by)
            logger.info('InferenceSession.close: %s', self._conn.close(timeout=timeout))


class ConnectOutcome(Enum):
    RETRY = 'retry'
    SURFACE = 'surface'


class ConnectRetries:
    """The retry policy over one run of refused connect attempts.

    ``COLD`` and ``SILENT`` retry to the deadline. A ``FORBIDDEN`` refusal means a cold backend or a refused
    credential, and gets ``MAX_FORBIDDEN_ATTEMPTS`` attempts. An ``UNRESOLVED`` host name retries for
    ``unresolved_host_deadline`` seconds from the first of an unbroken run of them, and an attempt at that limit is
    its last.
    """

    MAX_FORBIDDEN_ATTEMPTS = 3

    def __init__(self, unresolved_host_deadline: float = DEFAULT_UNRESOLVED_HOST_DEADLINE) -> None:
        self._forbidden_attempts = 0
        self._unresolved_host_deadline = unresolved_host_deadline
        # The ``time.monotonic()`` instant the current run of ``UNRESOLVED`` refusals surfaces at.
        self._unresolved_until: float | None = None

    def take(self, refusal: wire.Refusal) -> ConnectOutcome:
        """Spend a refused connect against the budget."""
        if refusal is not wire.Refusal.UNRESOLVED:
            self._unresolved_until = None
        if refusal is wire.Refusal.FORBIDDEN:
            self._forbidden_attempts += 1
            again = self._forbidden_attempts < self.MAX_FORBIDDEN_ATTEMPTS
        elif refusal is wire.Refusal.UNRESOLVED:
            if self._unresolved_until is None:
                self._unresolved_until = time.monotonic() + self._unresolved_host_deadline
            again = time_left(self._unresolved_until) > 0
        else:
            again = refusal in (wire.Refusal.COLD, wire.Refusal.SILENT)
        return ConnectOutcome.RETRY if again else ConnectOutcome.SURFACE

    def longest_pause(self) -> float:
        """The longest pause before the next attempt that lets it begin by the limit of a refusal run."""
        return math.inf if self._unresolved_until is None else time_left(self._unresolved_until)


T = TypeVar('T')


class InferenceClient:
    """The connection to one inference server: a wire, a session address, and the settings each session opens with.

    ``headers`` carry the credentials; the address carries none. ``open_timeout`` bounds one transport
    handshake, whichever the wire makes — a TCP or TLS one, or a connect to a Unix socket —
    ``connect_deadline`` one session opening with its retries while a backend is cold, ``unresolved_host_deadline``
    the retries inside it while the resolver has no answer for the host name, ``infer_timeout`` one inference round
    trip, and ``reconnect_deadline`` the rebuild of a connection that drops before its first answer. No dial, status
    wait or pause lasts past a deadline.

    An edge that holds a dial while it starts a backend wants an ``open_timeout`` and a ``connect_deadline`` as
    long as the cold start: one dial then waits through it. A shorter one makes the client re-dial, and such an
    edge can start a backend for each dial the client gave up on.
    """

    def __init__(
        self,
        client_wire: ClientWire[Any],
        address: wire.SessionAddress,
        *,
        headers: dict[str, str] | None = None,
        open_timeout: float = DEFAULT_OPEN_TIMEOUT,
        connect_deadline: float = DEFAULT_CONNECT_DEADLINE,
        unresolved_host_deadline: float = DEFAULT_UNRESOLVED_HOST_DEADLINE,
        infer_timeout: float = DEFAULT_INFER_TIMEOUT,
        reconnect_deadline: float = DEFAULT_RECONNECT_DEADLINE,
    ):
        if not isinstance(address, client_wire.ADDRESS):
            raise ValueError(
                f'{client_wire.NAME} dials a {client_wire.ADDRESS.__name__}, and this is a '
                f'{type(address).__name__}; build the address the wire names'
            )
        self._wire = client_wire
        self._address = address
        self.session_url = client_wire.session_url(address)
        self.headers = dict(headers) if headers else None
        self.open_timeout = open_timeout
        self.connect_deadline = connect_deadline
        self.unresolved_host_deadline = unresolved_host_deadline
        self.infer_timeout = infer_timeout
        self.reconnect_deadline = reconnect_deadline

    def _open_session(
        self,
        ready_by: float,
        reopen: Callable[[], InferenceSession] | None,
        open_timeout: float,
        opening_arguments: bytes | None,
    ) -> InferenceSession:
        """One attempt at a session, whose dial waits ``open_timeout`` at most and whose handshake waits for no
        status update past the ``time.monotonic()`` instant ``ready_by``. The connection closes when the handshake
        does not finish.

        A refusal sent as a protocol frame (a rejected session param) raises past every
        transport handler, and a connection may hold a reader thread until it is closed.
        """
        dial_started = time.monotonic()
        headers = self.headers
        if headers and any(name.lower() == wire.SESSION_ARGUMENTS_HEADER for name in headers):
            raise ValueError(f'{wire.SESSION_ARGUMENTS_HEADER} is reserved for session arguments')
        if opening_arguments is not None:
            headers = {**(headers or {}), wire.SESSION_ARGUMENTS_HEADER: wire.SESSION_ARGUMENTS_VALUE}
        conn = self._wire.dial(self._address, headers, open_timeout)
        dial = Dial(self.session_url, (time.monotonic() - dial_started) * 1000.0)
        try:
            if opening_arguments is not None:
                headers = conn.response_headers(min(STATUS_UPDATE_TIMEOUT_S, time_left(ready_by)))
                if headers.get(wire.SESSION_ARGUMENTS_HEADER) != wire.SESSION_ARGUMENTS_VALUE:
                    raise RuntimeError('This server does not support session arguments')
                # The server can refuse and end the call before the transport confirms the write.
                with suppress(wire.PeerDisconnected):
                    conn.send(opening_arguments, timeout=time_left(ready_by))
            return InferenceSession(conn, infer_timeout=self.infer_timeout, ready_by=ready_by, reopen=reopen, dial=dial)
        except BaseException:
            try:
                conn.close(timeout=time_left(ready_by))
            except Exception as error:
                raise RuntimeError(f'Could not close the failed connection to {self.session_url}') from error
            raise

    def new_session(
        self,
        cancelled: Callable[[], bool] | None = None,
        *,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
    ) -> InferenceSession:
        """Creates a new inference session on the server's model.

        Raises ``wire.ConnectRefused`` when the wire refuses the session and no retry clears it. A rollout supplies
        its discard signal during startup. Standalone callers can supply ``cancelled``. The client checks before each
        attempt, every ``CANCEL_POLL_S`` of each pause, and before returning an open session. A discard raises
        ``SessionOpeningCancelled``. An attempt in flight finishes first, and its dial waits ``open_timeout`` at most.
        A ready session gets at most one cancellation poll interval, within the opening deadline, to acknowledge close.
        """
        opening_arguments = (
            serialization.serialise({protocol.ARGS: args, protocol.KWARGS: dict(kwargs or {})})
            if args or kwargs
            else None
        )
        if opening_arguments is not None and len(opening_arguments) > wire.MAX_MESSAGE_BYTES:
            raise ValueError(f'Serialized session arguments exceed the {wire.MAX_MESSAGE_BYTES}-byte message limit')
        return self._connect(
            self.connect_deadline,
            opening_arguments,
            reopen=lambda: self._connect(self.reconnect_deadline, opening_arguments, reopen=None),
            cancelled=opening_cancellation(cancelled),
        )

    def wait_for_server(self) -> None:
        """Return once a server answers on the address, without opening a session.

        Retries a cold server as ``new_session`` does, until the connect deadline. Raises ``wire.ConnectRefused``
        when the wire refuses the server and no retry clears it. On a wire that carries no probe, a keepalive that
        returns is the answer.
        """

        def probe(open_timeout: float) -> None:
            try:
                refusal = self._wire.probe(self._address, self.headers, open_timeout)
            except wire.ProbeUnsupported:
                self._wire.keepalive(self._address, self.headers, open_timeout)
                return
            if refusal is not None:
                raise wire.ConnectRefused(refusal, f'{self.session_url} refused the probe: {refusal.value}')

        self._retry(time.monotonic() + self.connect_deadline, probe)

    def _connect(
        self,
        deadline_sec: float,
        opening_arguments: bytes | None,
        reopen: Callable[[], InferenceSession] | None,
        cancelled: Callable[[], bool] | None = None,
    ) -> InferenceSession:
        """A session on the server, retrying a cold backend, by ``deadline_sec`` of wall clock from now."""
        deadline = time.monotonic() + deadline_sec
        session, last_refusal = self._retry(
            deadline, lambda timeout: self._open_session(deadline, reopen, timeout, opening_arguments), cancelled
        )
        try:
            if cancelled is not None and cancelled():
                raise self._opening_cancelled(last_refusal) from last_refusal
        except BaseException:
            try:
                session._end_session(min(deadline, time.monotonic() + CANCEL_POLL_S))
            except (OSError, wire.PeerDisconnected):
                # Preserve the discard or the error reading its signal.
                logger.exception('Could not close the discarded connection to %s', self.session_url)
            raise
        return session

    @staticmethod
    def _cancelled_during_pause(seconds: float, cancelled: Callable[[], bool] | None) -> bool:
        """Wait up to ``seconds``, returning True as soon as the caller discards the opening."""
        if cancelled is None:
            time.sleep(seconds)
            return False
        until = time.monotonic() + seconds
        while (left := time_left(until)) > 0:
            if cancelled():
                return True
            time.sleep(min(CANCEL_POLL_S, left))
        return False

    def _retry(
        self, deadline: float, attempt: Callable[[float], T], cancelled: Callable[[], bool] | None = None
    ) -> tuple[T, Exception | None]:
        """Return the successful result and last refusal. Stop retrying at the monotonic ``deadline``.

        ``attempt`` takes the seconds its dial may wait: ``open_timeout`` or the time left, whichever is shorter.
        ``cancelled`` ends the retries as ``new_session`` says.
        """
        pauses = wire.retry_pauses()
        retries = ConnectRetries(self.unresolved_host_deadline)
        not_ready: Exception | None = None
        while cancelled is None or not cancelled():
            if not_ready is not None and time_left(deadline) <= 0:
                raise TimeoutError(self._naming_the_url(not_ready)) from not_ready
            open_timeout = min(self.open_timeout, time_left(deadline))
            try:
                return attempt(open_timeout), not_ready
            except wire.ConnectRefused as e:
                refusal, not_ready = e.refusal, e
            # A status handshake the server did not finish: a backend that is not ready.
            except (TimeoutError, wire.PeerDisconnected) as e:
                refusal, not_ready = wire.Refusal.COLD, e
            if retries.take(refusal) is ConnectOutcome.SURFACE:
                raise not_ready
            pause = next(pauses)
            logger.info('Server not ready (cold start?): %s; retrying in %.0fs', not_ready, pause)
            if self._cancelled_during_pause(min(pause, retries.longest_pause(), time_left(deadline)), cancelled):
                break
        raise self._opening_cancelled(not_ready) from not_ready

    def _opening_cancelled(self, last_refusal: Exception | None) -> SessionOpeningCancelled:
        return SessionOpeningCancelled(
            f'The caller cancelled the session opening: {self._naming_the_url(last_refusal)}'
        )

    def _naming_the_url(self, failure: Exception | None) -> str:
        """What ``failure`` says, with the session URL where it does not name the URL itself."""
        if failure is None:
            return self.session_url
        said = str(failure)
        return said if self.session_url in said else f'{said} (connecting to {self.session_url})'

    def keepalive(self) -> int | None:
        """Reset the server's idle timer, outside any session. Returns the seconds the server stays alive after
        the call, or ``None`` for a server with no idle timeout.

        A server binds its wires only after its model has loaded and warmed, so any answer means it is ready.
        Raises ``wire.KeepaliveUnsupported`` where the server serves sessions but not the call.
        """
        return self._wire.keepalive(self._address, self.headers, self.open_timeout)
