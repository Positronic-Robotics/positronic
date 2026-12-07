"""Serve a warmed native model and its sessions in one process."""

import asyncio
import hmac
import json
import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from importlib.metadata import version
from typing import Any, TypeVar
from uuid import uuid4

from positronic_wire import wire

from . import keys, protocol, serialization, server_wire, spec

logger = logging.getLogger(__name__)
T = TypeVar('T')


class Session(ABC):
    """A prepared, warm session that owns its state while sharing loaded weights.

    ``close`` releases that state. ``output_images`` selects result values for JPEG serialization.
    ``max_in_flight`` bounds the client's outstanding calls and worker count.
    """

    def __init__(
        self,
        client_stack: dict[str, Any],
        *,
        max_in_flight: int = 1,
        metadata: dict[str, Any] | None = None,
        output_images: Sequence[serialization.JpegEncoding] = (),
    ):
        if type(max_in_flight) is not int or max_in_flight < 1:
            raise ValueError('max_in_flight must be a positive integer')
        self.client_stack = client_stack
        self.max_in_flight = max_in_flight
        self.metadata = {} if metadata is None else metadata
        self.output_images = output_images

    @abstractmethod
    def infer(self, observation: Any) -> Any: ...

    def close(self) -> None:
        """Release this session's resources after its operations finish."""
        return None


class PreparationCancelled(Exception):
    """A preparation stopped because the server set ``Model.preparation_cancelled``."""


class _Hold:
    """The hold that one preparation states, and the wake of the loop that sends it to the opener."""

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        # The `time.monotonic()` instant at which the hold ends, or None before the preparation states one.
        self._until: float | None = None
        self.stated = asyncio.Event()

    def state(self, seconds: float) -> None:
        """Start a hold of ``seconds`` from now. Any thread can call it."""
        self._until = time.monotonic() + seconds
        self._loop.call_soon_threadsafe(self.stated.set)

    def waiting(self) -> dict[str, Any]:
        """The waiting status, with the seconds left of a stated hold."""
        if self._until is None:
            return {protocol.STATUS: protocol.ServerStatus.WAITING}
        left = max(0.0, self._until - time.monotonic())
        return {protocol.STATUS: protocol.ServerStatus.WAITING, protocol.HOLD_LEFT_S: left}


class Model(ABC):
    """Loaded, warm model resources and the operation that prepares each session.

    ``parameters`` declares accepted session names and their defaults. ``prepare_session`` receives
    resolved values, validates their model-specific meaning and returns only once that session is warm.
    A preparation that waits for an event outside the server, such as a person, states the wait with
    ``state_hold``, watches ``preparation_cancelled`` and raises ``PreparationCancelled`` when it is set. A
    preparation that raises must release any resources it acquired before returning a session.
    ``session_purpose`` holds only during ``prepare_session``, and a model that has no use for it ignores it.
    """

    def __init__(self, *, parameters: dict[str, Any] | None = None, metadata: dict[str, Any] | None = None):
        self.parameters = {} if parameters is None else parameters
        self.metadata = {} if metadata is None else metadata
        self._preparation_cancelled = threading.Event()
        self._session_purpose: str | None = None
        self._hold: _Hold | None = None

    @property
    def preparation_cancelled(self) -> threading.Event:
        """Set when the session that ``prepare_session`` prepares can no longer open: its opener left, or the
        server stops. The server gives each preparation its own event."""
        return self._preparation_cancelled

    @property
    def session_purpose(self) -> str | None:
        """The session purpose of the session that ``prepare_session`` prepares. ``None`` when the client named none,
        and outside a preparation."""
        return self._session_purpose

    def state_hold(self, seconds: float) -> None:
        """State that the preparation in progress can wait ``seconds`` more. The server sends the time left to the
        opener, which waits for it. Outside a preparation it does nothing."""
        if self._hold is not None:
            self._hold.state(seconds)

    @abstractmethod
    def prepare_session(self, params: dict[str, Any], /, *args: Any, **kwargs: Any) -> Session:
        """Prepare this run with its resolved URL parameters and the arguments supplied by its caller."""

    def close(self) -> None:
        """Release the model's resources after its sessions finish."""
        return None


async def _outlast_cancellation(future: asyncio.Future) -> None:
    """Wait until ``future`` is done, through every cancellation of the waiting task."""
    while not future.done():
        with suppress(asyncio.CancelledError):
            await asyncio.wait({future})


class ModelServer:
    """One model, serialized operations, and independently configured transport listeners.

    Loading, session preparation, inference and cleanup all run on one worker thread. The network
    loop remains available during these operations. The factory must finish shared warm-up before
    returning its model; listeners bind afterwards. Each session must retain its own parameters and
    history, and its warm-up must leave the session in its intended initial state.
    """

    WAITING_INTERVAL_SEC = 5.0

    def __init__(
        self,
        load_model: Callable[[], Model],
        *,
        idle_timeout_min: float | None = None,
        auth_token: str | None = None,
        argument_timeout_sec: float = 30,
    ):
        if auth_token is not None and not (auth_token and all('!' <= c <= '~' for c in auth_token)):
            raise ValueError('auth_token must be non-empty printable ASCII without spaces; pass None to serve open')
        if idle_timeout_min is not None and not 0 < idle_timeout_min < math.inf:
            raise ValueError('idle_timeout_min must be positive and finite, or None')
        self._load_model = load_model
        if not 0 < argument_timeout_sec < math.inf:
            raise ValueError('argument_timeout_sec must be positive and finite')
        self._argument_timeout_sec = argument_timeout_sec
        self._auth_token = auth_token
        self._idle_seconds = None if idle_timeout_min is None else idle_timeout_min * 60
        self._model: Model | None = None
        self._worker: ThreadPoolExecutor | None = None
        self._stop: Future[None] = Future()
        self._sessions: set[asyncio.Task] = set()
        self._last_activity = time.monotonic()

    def _authorized(self, headers: Mapping[str, str]) -> bool:
        if self._auth_token is None:
            return True
        value = headers.get(protocol.AUTH_HEADER.lower(), '')
        return hmac.compare_digest(value.encode(), protocol.bearer(self._auth_token).encode())

    def _keepalive(self) -> int | None:
        self._last_activity = time.monotonic()
        return None if self._idle_seconds is None else math.floor(self._idle_seconds)

    async def _call(self, function: Callable[[], T]) -> T:
        """Keep an operation alive until it finishes, including while its caller is cancelled."""
        assert self._worker is not None
        pending = asyncio.get_running_loop().run_in_executor(self._worker, function)
        try:
            return await asyncio.shield(pending)
        except asyncio.CancelledError:
            await _outlast_cancellation(pending)
            pending.result()
            raise

    async def _answer(
        self, conn: server_wire.ServerConnection, session: Session, session_id: str, received: Awaitable[bytes]
    ) -> None:
        """Answer each request of the session. ``received`` is the receive of its first request."""
        while True:
            raw = await received
            received_ns = time.time_ns()
            self._last_activity = time.monotonic()
            started = time.perf_counter_ns()
            request = serialization.deserialise(raw)
            if request[protocol.SESSION_ID] != session_id:
                raise ValueError('The session ID does not belong to this connection')
            if request.get(protocol.END_SESSION) is True:
                return
            observation = request[protocol.OBSERVATION]
            decoded = time.perf_counter_ns()
            await conn.send(await self._infer_response(session, observation, started, decoded, received_ns))
            received = conn.receive()

    async def _infer_response(
        self, session: Session, observation: Any, started: int, decoded: int, received_ns: int
    ) -> bytes:
        timing = {protocol.TIMING_DECODE: (decoded - started) / 1e6, protocol.TIMING_RECEIVED_NS: received_ns}

        def infer() -> bytes:
            called = time.perf_counter_ns()
            timing[protocol.TIMING_QUEUED] = (called - decoded) / 1e6
            try:
                result = session.infer(observation)
            finally:
                timing[protocol.TIMING_MODEL] = timing[protocol.TIMING_INFER] = (time.perf_counter_ns() - called) / 1e6
            served = time.perf_counter_ns()
            timing[protocol.TIMING_SERVED] = (served - started) / 1e6
            # Pack before releasing the worker: native results can reference reusable model buffers.
            result = serialization.encode_images(result, session.output_images)
            timing[protocol.TIMING_ENCODE] = (time.perf_counter_ns() - served) / 1e6
            timing[protocol.TIMING_SENT_NS] = time.time_ns()
            return serialization.serialise({protocol.RESULT: result, protocol.TIMING: timing})

        try:
            return await self._call(infer)
        except Exception as error:
            logger.exception('Inference failed')
            return serialization.serialise({protocol.ERROR: str(error)})

    async def _prepare(
        self,
        conn: server_wire.ServerConnection,
        prepare: Callable[[], None],
        cancelled: threading.Event,
        hold: _Hold,
        received: asyncio.Task[bytes],
    ) -> None:
        """Run ``prepare`` and send a waiting status each interval and at each statement of ``hold``, until it ends or
        ``received`` finds the opener gone.

        A disconnect during preparation wakes ``received``. An early observation stays in it as the first request.
        """
        pending = asyncio.create_task(self._call(prepare))
        stated = asyncio.create_task(hold.stated.wait())
        watched: set[asyncio.Future] = {pending, received, stated}
        try:
            while not pending.done():
                await conn.send(serialization.serialise(hold.waiting()))
                await asyncio.wait(watched, timeout=self.WAITING_INTERVAL_SEC, return_when=asyncio.FIRST_COMPLETED)
                if received in watched and received.done():
                    received.result()  # Raises `wire.PeerDisconnected` when the opener left.
                    watched.discard(received)
                if stated.done():
                    hold.stated.clear()
                    watched.discard(stated)
                    stated = asyncio.create_task(hold.stated.wait())
                    watched.add(stated)
        except BaseException as stopped:
            logger.info('Cancelled the preparation of a session: %s (%r)', conn.peer, stopped)
            # The opener still owns the session being prepared until its cleanup completes.
            cancelled.set()
            await _outlast_cancellation(pending)
            match pending.exception():
                case None | PreparationCancelled():
                    pass
                case failure:
                    logger.error('A preparation failed after its opener left', exc_info=failure)
            raise
        finally:
            stated.cancel()
        await pending

    async def _receive_arguments(self, conn: server_wire.ServerConnection) -> bytes | None:
        if conn.headers.get(wire.SESSION_ARGUMENTS_HEADER) != wire.SESSION_ARGUMENTS_VALUE:
            return None
        try:
            async with asyncio.timeout(self._argument_timeout_sec):
                return await conn.receive()
        except TimeoutError as error:
            raise TimeoutError('Timed out waiting for session arguments') from error

    @asynccontextmanager
    async def _prepared_session(
        self, conn: server_wire.ServerConnection
    ) -> AsyncIterator[tuple[Session, asyncio.Task[bytes], dict[str, Any]]]:
        """The warm session, the receive of its first request, and the parameters used for preparation."""
        model = self._model
        assert model is not None
        opening = await self._receive_arguments(conn)
        requested = spec.parse_params(conn.query_params)
        params = spec.resolve_params(model.parameters, requested)
        session: Session | None = None
        cancelled = threading.Event()
        hold = _Hold()

        def prepare() -> None:
            nonlocal session
            # The opener can leave while its preparation waits for the worker.
            if cancelled.is_set():
                return
            args, kwargs = [], {}
            if opening is not None:
                match serialization.deserialise(opening):
                    case {protocol.ARGS: list() as args, protocol.KWARGS: dict() as kwargs}:
                        pass
                    case _:
                        raise ValueError('Expected session arguments as an args array and a kwargs map')
            # Preparations run one at a time on the worker, so the event, the purpose and the hold are this
            # preparation's for its whole call.
            model._preparation_cancelled, model._session_purpose, model._hold = cancelled, conn.session_purpose, hold
            try:
                session = model.prepare_session(json.loads(json.dumps(params, allow_nan=False)), *args, **kwargs)
            finally:
                model._session_purpose = model._hold = None
            spec.validate(session.client_stack)

        received = asyncio.create_task(conn.receive())
        try:
            await self._prepare(conn, prepare, cancelled, hold, received)
            assert session is not None
            opening = None
            yield session, received, {keys.SESSION_PARAMS: requested, keys.EFFECTIVE_PARAMS: params}
        finally:
            # A receive that failed with no one to await it is retrieved here, so asyncio does not log it as lost.
            if not received.cancel() and not received.cancelled():
                received.exception()
            if session is not None:
                await self._call(session.close)

    async def _exchange_session(self, conn: server_wire.ServerConnection) -> None:
        model = self._model
        assert model is not None
        session_id = uuid4().hex
        async with self._prepared_session(conn) as (session, received, parameters):
            metadata = {
                **conn.served_address.meta,
                **model.metadata,
                **session.metadata,
                keys.LOCAL_STACK: session.client_stack,
                **parameters,
                keys.MODEL_SERVER_VERSION: version('positronic-model-server'),
            }
            await conn.send(
                serialization.serialise({
                    protocol.STATUS: protocol.ServerStatus.READY,
                    protocol.PROTOCOL_VERSION: protocol.ProtocolVersion.V3,
                    protocol.SESSION_ID: session_id,
                    protocol.MAX_IN_FLIGHT: session.max_in_flight,
                    protocol.META: metadata,
                })
            )
            await self._answer(conn, session, session_id, received)
        await conn.send(serialization.serialise({protocol.SESSION_ID: session_id, protocol.END_SESSION: True}))

    async def _serve_session(self, conn: server_wire.ServerConnection) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._sessions.add(task)
        self._last_activity = time.monotonic()
        try:
            await self._exchange_session(conn)
        except wire.PeerDisconnected:
            logger.info('Session disconnected: %s', conn.peer)
        except Exception as error:
            logger.exception('Session failed: %s', conn.peer)
            try:
                await conn.send(
                    serialization.serialise({protocol.STATUS: protocol.ServerStatus.ERROR, protocol.ERROR: str(error)})
                )
                await conn.refuse(str(error))
            except wire.PeerDisconnected:
                logger.info('Session disconnected before receiving its error: %s', conn.peer)
        finally:
            self._sessions.discard(task)
            self._last_activity = time.monotonic()

    async def _idle_watchdog(self) -> None:
        assert self._idle_seconds is not None
        while True:
            await asyncio.sleep(min(self._idle_seconds, 30))
            if not self._sessions and time.monotonic() - self._last_activity >= self._idle_seconds:
                return

    def _load(self) -> None:
        self._model = self._load_model()
        spec.resolve_params(self._model.parameters, {})

    async def _run(self, wires: Sequence[server_wire.Wire], on_ready: Callable[[], None] | None) -> None:
        started: list[server_wire.Wire] = []
        serving: list[asyncio.Task] = []
        ending: list[asyncio.Future] = []

        try:
            await self._call(self._load)
            if self._stop.cancelled():
                return
            for transport in wires:
                started.append(transport)
                await transport.start(self._serve_session, self._keepalive, self._authorized)
            self._last_activity = time.monotonic()
            serving = [asyncio.create_task(transport.serve()) for transport in started]
            ending = [asyncio.wrap_future(self._stop)]
            if self._idle_seconds is not None:
                ending.append(asyncio.create_task(self._idle_watchdog()))
            if on_ready is not None:
                on_ready()
            await asyncio.wait(serving + ending, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in ending:
                task.cancel()
            await asyncio.gather(*ending, return_exceptions=True)
            await self._finish(started, serving)

    async def _finish(self, started: Sequence[server_wire.Wire], serving: Sequence[asyncio.Task]) -> None:
        stops = await asyncio.gather(*(transport.stop() for transport in started), return_exceptions=True)
        for stopped, task in zip(stops, serving, strict=False):
            if isinstance(stopped, BaseException):
                task.cancel()
        outcomes = await asyncio.gather(*serving, return_exceptions=True)
        for task in self._sessions:
            if not task.cancelling():
                task.cancel()
        sessions = await asyncio.gather(*self._sessions, return_exceptions=True)
        failures = [value for value in [*stops, *sessions, *outcomes] if isinstance(value, Exception)]
        try:
            if self._model is not None:
                await self._call(self._model.close)
        except Exception as error:
            failures.append(error)
        finally:
            self._model = None
        for error in failures[1:]:
            logger.error('Additional shutdown failure', exc_info=error)
        if failures:
            raise failures[0]

    def serve(self, wires: Sequence[server_wire.Wire], on_ready: Callable[[], None] | None = None) -> None:
        """Load and warm once, then serve until shutdown, idle expiry, or a transport ends."""
        if not wires:
            raise ValueError('At least one transport is required')
        if self._worker is not None:
            raise RuntimeError('This server is already running')
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='model') as worker:
            self._worker = worker
            try:
                asyncio.run(self._run(wires, on_ready))
            except KeyboardInterrupt:
                logger.info('Server interrupted')
            finally:
                self._worker = None
                self._stop = Future()

    def shutdown(self) -> None:
        """Request shutdown from any thread; running model work finishes before cleanup."""
        self._stop.cancel()
