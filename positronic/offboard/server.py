"""The inference server: serves a policy pipeline (see ``positronic.offboard.spec``) over the offboard protocol."""

import asyncio
import contextvars
import hmac
import logging
import math
import os
import signal
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from importlib.metadata import version as _pkg_version
from pathlib import Path
from types import FrameType
from typing import Any
from uuid import uuid4

import configuronic as cfn
from platform_client.policy_container import AUTH_TOKEN_ENV
from positronic_model_server import grpc_wire, protocol, server_wire, spec, websocket_wire
from positronic_model_server import keys as offboard_keys
from positronic_model_server.protocol import AUTH_HEADER, bearer
from positronic_wire import wire

from positronic import telemetry
from positronic.offboard import protocol as legacy_protocol
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy import keys as policy_keys
from positronic.policy.base import Obs
from positronic.policy.needs import joined_needs_entry

from .protocol import deserialise, serialise

logger = logging.getLogger(__name__)


class _ServedTiming:
    """What one inference cost the server, in milliseconds on the server's own clock.

    Every figure is a duration, except the instants ``received_ns`` and ``sent_ns``. ``served_ms`` opens when the
    observation arrives and brackets the phases inside it. The answer's serialisation and send fall outside every
    figure: the report rides in that answer.
    """

    def __init__(self) -> None:
        self._opened = time.time_ns()
        self._phases: dict[str, float] = {}

    def _record(self, key: str, start_ns: int, end_ns: int) -> None:
        self._phases[key] = (end_ns - start_ns) / 1e6

    @contextmanager
    def phase(self, key: str) -> Iterator[None]:
        """A block no session call brackets, under a wire key the protocol already spells."""
        started = time.time_ns()
        try:
            yield
        finally:
            self._record(key, started, time.time_ns())

    def report(self) -> dict[str, float]:
        """The phases closed so far, under the span bracketing them."""
        now = time.time_ns()
        return {
            protocol.TIMING_SERVED: (now - self._opened) / 1e6,
            **self._phases,
            protocol.TIMING_RECEIVED_NS: self._opened,
            protocol.TIMING_SENT_NS: now,
        }

    def _record_span(self, name: str, start_ns: int, end_ns: int) -> None:
        key = protocol.timing_key(name)
        index = 2
        while key in self._phases:
            key = protocol.timing_key(f'{name}_{index}')
            index += 1
        self._record(key, start_ns, end_ns)

    def infer(self, function: Callable[[Obs], Any], obs: Obs) -> Any:
        """Bind this request's timing for the duration of the call."""
        with telemetry.timings_to(self._record_span):
            return function(obs)


def _error_text(error: Exception) -> str:
    """The error a client reads: the type names an exception whose text is empty, such as a bare ``TimeoutError``."""
    return f'{type(error).__name__}: {error}'


class PolicyServer:
    """Serve one model through a policy deployment: a declared client processor stack and a server codec.

    ``build_model`` runs once, when ``serve`` starts, and its model serves every session. It returns the model
    warmed, with ``server_utils.warmup``: a client reads any keepalive answer as ready. A config-launched
    pipeline accepts session parameters as dotted configuration overrides. They build a new pipeline and
    never reach the model. An instantiated PolicyDeployment refuses session parameters.
    """

    def __init__(
        self,
        build_model: Callable[[], Model],
        pipeline: cfn.Config | PolicyDeployment,
        idle_timeout_min: float | None = None,
        auth_token: str | None = None,
    ):
        self._pipeline_cfg = pipeline if isinstance(pipeline, cfn.Config) else None
        self._pipeline = pipeline.instantiate() if isinstance(pipeline, cfn.Config) else pipeline
        assert isinstance(self._pipeline, PolicyDeployment), (
            f'PolicyServer requires a PolicyDeployment, got {type(self._pipeline).__name__}'
        )
        self._pipeline.local.to_spec()
        self._build_model = build_model
        # Set by ``serve`` before any wire binds, and closed when it returns.
        self._model: Model | None = None

        self.idle_timeout_min = idle_timeout_min
        self._active_sessions = 0
        self._last_activity = time.monotonic()
        # Each session runs its backend calls on a thread of its own, so the event loop keeps servicing other
        # connections. A model whose sessions share state, such as one backend client, serializes them here.
        self._infer_lock = asyncio.Lock()

        # Set while ``serve`` runs; ``shutdown`` reaches the loop from another thread.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None

        # ``None`` serves open, so a broken secret must not reach that path by accident. Empty would read
        # as open; anything an ``Authorization`` header cannot carry — a newline off the end of a file, a
        # non-ASCII byte — gates the server against everybody, because no client can send the value back.
        if auth_token is not None and not (auth_token and all('!' <= c <= '~' for c in auth_token)):
            raise ValueError('auth_token must be non-empty printable ASCII without spaces; pass None to serve open')
        self._auth_token = auth_token

    def _token_matches(self, authorization: str | None) -> bool:
        if self._auth_token is None:
            return True
        if authorization is None:
            return False
        # Compared as bytes because a header carries any byte the peer sends: ``compare_digest`` raises on
        # a non-ASCII ``str``, which would answer a malformed header with a 500 instead of a refusal.
        return hmac.compare_digest(authorization.encode(), bearer(self._auth_token).encode())

    def _authorized(self, headers: Mapping[str, str]) -> bool:
        """Whether the session headers carry the bearer token this server gates on."""
        return self._token_matches(headers.get(AUTH_HEADER.lower()))

    def _idle_timeout_s(self) -> float | None:
        """The idle time after which the server stops, or ``None`` where idling never stops it."""
        if self.idle_timeout_min is None or not 0 < self.idle_timeout_min < math.inf:
            return None
        return self.idle_timeout_min * 60

    def _keepalive(self) -> int | None:
        """Reset the idle timer, as a session does. Returns the whole seconds the server stays alive after the
        call, or ``None`` where idling never stops it."""
        self._last_activity = time.monotonic()
        timeout_s = self._idle_timeout_s()
        return None if timeout_s is None else math.floor(timeout_s)

    def _session_pipeline(self, params: dict[str, Any]) -> PolicyDeployment:
        """The launch pipeline, or a per-session variant with ``params`` applied as config overrides."""
        if not params:
            return self._pipeline
        if self._pipeline_cfg is None:
            raise ValueError(
                'Session params require a config-launched pipeline; this server was launched from an '
                'instantiated PolicyDeployment'
            )
        # ``override_data``: values came off the wire, so a string stays a string and never names a
        # Python object to import.
        return self._pipeline_cfg.override_data(**params).instantiate()

    @staticmethod
    async def _in_thread(executor: Executor, function: Callable[..., Any], /, *args: Any) -> Any:
        """``asyncio.to_thread`` on ``executor``: the call runs in the caller's context, so its telemetry spans nest."""
        context = contextvars.copy_context()
        return await asyncio.get_running_loop().run_in_executor(executor, partial(context.run, function, *args))

    async def _answer_observations(
        self,
        conn: server_wire.ServerConnection,
        infer: Callable[[Obs], Any],
        usage: Callable[[], dict[str, Any] | None],
        session_id: str,
        lock: asyncio.Lock,
        calls: Executor,
    ) -> None:
        """Answer observations until the client ends this session or disconnects. Each answer carries the
        ``usage`` that the model states after its call, if any."""
        while True:
            message = await conn.receive()
            self._last_activity = time.monotonic()
            timing = _ServedTiming()
            with timing.phase(protocol.TIMING_DECODE):
                request = deserialise(message)
                if request[protocol.SESSION_ID] != session_id:
                    raise ValueError('The session ID does not belong to this connection')
                if request.get(protocol.END_SESSION) is True:
                    return
                raw_obs = request[protocol.OBSERVATION]
            try:
                # Plain acquire, not the keepalive helper: the client is awaiting a ``result`` and would
                # mis-parse a ``waiting`` message. Its ``infer_timeout`` bounds the wait.
                with timing.phase(protocol.TIMING_QUEUED):
                    await lock.acquire()
                try:
                    with timing.phase(protocol.TIMING_INFER):
                        work = asyncio.create_task(self._in_thread(calls, timing.infer, infer, raw_obs))
                        try:
                            actions = await asyncio.shield(work)
                        except asyncio.CancelledError:
                            # Session cleanup must wait for the worker that still uses its state.
                            await work
                            raise
                finally:
                    lock.release()
                spent = usage()
                answer = {protocol.RESULT: actions, protocol.TIMING: timing.report()}
                if spent is not None:
                    answer[legacy_protocol.USAGE] = spent
                await conn.send(serialise(answer))
            except wire.PeerDisconnected:
                raise
            except Exception as e:
                logger.error(f'Error processing message: {e}', exc_info=True)
                await conn.send(serialise({protocol.ERROR: _error_text(e)}))

    async def _serve_session(self, conn: server_wire.ServerConnection):
        logger.info(f'Connected to {conn.peer}')

        self._active_sessions += 1
        self._last_activity = time.monotonic()
        try:
            model = self._model
            assert model is not None, 'A session arrived before the model loaded'
            pipeline = self._session_pipeline(spec.parse_params(conn.query_params))
            session_id = uuid4().hex
            model_meta, pipeline_meta = model.meta(), pipeline.meta()
            meta = {
                **conn.served_address.meta,
                **model_meta,
                **pipeline_meta,
                **joined_needs_entry(model_meta, pipeline_meta),
                offboard_keys.LOCAL_STACK: pipeline.local.to_spec(),
                policy_keys.COMPRESS_IMAGES: pipeline.compress_images,
                policy_keys.POSITRONIC_VERSION: _pkg_version('positronic'),
            }
            # A model with independent sessions locks each session alone, so no session waits for another.
            lock = asyncio.Lock() if model.independent_sessions else self._infer_lock
            calls = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'session-{session_id[:8]}')
            infer = partial(model, session_id=session_id)
            infer = telemetry.traced(protocol.MODEL_CALL)(infer)
            if pipeline.codec is not None:
                infer = pipeline.codec.wrap(infer)
            try:
                await conn.send(
                    serialise({
                        protocol.STATUS: protocol.ServerStatus.READY,
                        protocol.PROTOCOL_VERSION: legacy_protocol.CURRENT_VERSION,
                        protocol.META: meta,
                        protocol.SESSION_ID: session_id,
                    })
                )
                await self._answer_observations(conn, infer, partial(model.usage, session_id), session_id, lock, calls)
            finally:
                try:
                    # Serialize access to model state until the model hands off its independent cleanup.
                    async with lock:
                        cleanup = await self._in_thread(calls, model.end_session, session_id)
                finally:
                    calls.shutdown(wait=False)
                if isinstance(cleanup, Future):
                    await asyncio.shield(asyncio.wrap_future(cleanup))
            await conn.send(serialise({protocol.SESSION_ID: session_id, protocol.END_SESSION: True}))

        except wire.PeerDisconnected:
            logger.info('Client disconnected')
        except Exception as e:
            logger.error(f'Failed session: {e}', exc_info=True)
            try:
                await conn.send(
                    serialise({protocol.STATUS: protocol.ServerStatus.ERROR, protocol.ERROR: _error_text(e)})
                )
                await conn.refuse(_error_text(e))
            except wire.PeerDisconnected:
                logger.debug('The client was gone before the error reached it', exc_info=True)
            except Exception:
                logger.error(f'Failed to tell {conn.peer} its session failed: {e}', exc_info=True)
        finally:
            self._active_sessions = max(0, self._active_sessions - 1)
            self._last_activity = time.monotonic()

    async def _idle_watchdog(self):
        """Return once no session or keepalive call has touched the server for ``idle_timeout_min``."""
        timeout_s = self._idle_timeout_s()
        assert timeout_s is not None
        poll = min(timeout_s, 30)
        while True:
            await asyncio.sleep(poll)
            if self._active_sessions > 0:
                continue
            idle = time.monotonic() - self._last_activity
            if idle >= timeout_s:
                logger.warning(f'No activity for {idle:.0f}s (idle timeout {timeout_s:.0f}s); shutting down server')
                return

    @staticmethod
    def _raise_first_wire_failure(started: Sequence[server_wire.Wire], outcomes: Sequence[Any]):
        """Raise the first wire that ended on an error, and log every other one."""
        failed = [(w, e) for w, e in zip(started, outcomes, strict=True) if isinstance(e, Exception)]
        # Only one failure can raise; this logs the rest, and nothing else does.
        for w, error in failed[1:]:
            logger.error(f'{type(w).__name__} also failed: {error}', exc_info=error)
        if failed:
            # A wire that ended on an error raises; a silent return reads as a shutdown.
            raise failed[0][1]

    def _load(self) -> None:
        self._model = self._build_model()

    @contextmanager
    def _sigterm_ends_serve(self) -> Iterator[None]:
        """SIGTERM ends ``serve`` within the block, and reaches the handler that it had before once the block ends.

        Uvicorn raises SIGTERM again as it stops, and the default handler would end the process there.
        """
        # Python sets a signal handler on the main thread only.
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        received = False

        def end_serve(_signum: int, _frame: FrameType | None) -> None:
            nonlocal received
            received = True
            self.shutdown()

        previous = signal.signal(signal.SIGTERM, end_serve)
        try:
            yield
        finally:
            signal.signal(signal.SIGTERM, previous)
        if received:
            signal.raise_signal(signal.SIGTERM)

    def serve(self, wires: Sequence[server_wire.Wire], on_ready: Callable[[], None] | None = None):
        """Serve sessions on every wire in ``wires``, until one of them ends, the server goes idle or SIGTERM arrives.

        Every wire shares this server's model and inference lock. ``on_ready`` runs on the server's
        own loop once every wire has bound; a caller that asked for port 0 reads the port there.
        """
        if not wires:
            raise ValueError('wires must hold at least one wire; a server with none binds nothing and answers nobody')

        async def _run():
            self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
            await asyncio.to_thread(self._load)
            # A wire binds when it starts; the ``finally`` stops every started one, even when a later one cannot bind.
            started: list[server_wire.Wire] = []
            serving: list[asyncio.Task] = []
            ending: list[asyncio.Task] = []
            try:
                for w in wires:
                    await w.start(self._serve_session, self._keepalive, self._authorized, accept_arguments=False)
                    started.append(w)
                self._last_activity = time.monotonic()
                if on_ready is not None:
                    on_ready()
                serving = [asyncio.create_task(w.serve()) for w in started]
                # What else ends the server: a caller's ``shutdown``, and the idle timeout.
                ending = [asyncio.create_task(self._stop.wait())]
                if self._idle_timeout_s() is not None:
                    ending.append(asyncio.create_task(self._idle_watchdog()))
                await asyncio.wait(serving + ending, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in ending:
                    task.cancel()
                for w in started:
                    await w.stop()
                # Each wire ends the sessions it carries before this returns and the model closes.
                outcomes = await asyncio.gather(*serving, return_exceptions=True)

            self._raise_first_wire_failure(started, outcomes)

        with self._sigterm_ends_serve():
            try:
                asyncio.run(_run())
            except KeyboardInterrupt:
                logger.info('Server stopped by user')
            finally:
                self._loop, self._stop = None, None
                if self._model is not None:
                    self._model.close()
                    self._model = None

    def shutdown(self):
        """Ask a running ``serve`` to end, from any thread. A server that is not serving ignores it."""
        loop, stop = self._loop, self._stop
        if loop is not None and stop is not None:
            loop.call_soon_threadsafe(stop.set)


# Named rather than positional: configuronic addresses an override by parameter name.
websocket = cfn.Config(
    websocket_wire.WebsocketWire, served_address=cfn.Config(server_wire.ServedHostPort, host='0.0.0.0', port=8000)
)
grpc = cfn.Config(grpc_wire.GrpcWire, served_address=cfn.Config(server_wire.ServedHostPort, host='0.0.0.0', port=8001))


@cfn.config()
def socket_at(uds: str) -> websocket_wire.ServedUnixSocket:
    """The Unix socket a wire binds, named on the command line."""
    return websocket_wire.ServedUnixSocket(Path(uds))


def serve_model(
    build_model: Callable[[], Model],
    pipeline: cfn.Config | PolicyDeployment,
    wires: Sequence[server_wire.Wire],
    idle_timeout_min: float | None,
) -> None:
    """Serve ``build_model`` through ``pipeline`` on every wire in ``wires``, until the server stops.

    The bearer token comes from ``AUTH_TOKEN_ENV``; a flag would put a secret in the process arguments.
    Unset serves open.
    """
    server = PolicyServer(
        build_model, pipeline, idle_timeout_min=idle_timeout_min, auth_token=os.environ.get(AUTH_TOKEN_ENV)
    )
    server.serve(wires)


@cfn.config(websocket=websocket, grpc=None, idle_timeout_min=None)
def serve(
    model: cfn.Config,
    pipeline: cfn.Config,
    websocket: server_wire.Wire | None,
    grpc: server_wire.Wire | None,
    idle_timeout_min: float | None,
):
    """The CLI entry point of a vendor server that binds a ``model`` config and a ``pipeline`` config; the
    commands are configs of this.

    ``model`` names the one checkpoint the server loads: ``--model.checkpoints_dir=...`` for LeRobot and
    OpenPI, ``--model.model_source=...`` for GR00T. ``pipeline`` is the rig-side stack and the server codec.

    Each wire carries the address it binds, and this binds what it is given::

        --websocket.served_address.port=9000
        --websocket.served_address=@positronic.offboard.server.socket_at --websocket.served_address.uds=/run/p.sock
        --grpc=@positronic.offboard.server.grpc --grpc.served_address.port=8001

    The bearer token comes from ``AUTH_TOKEN_ENV``, as ``serve_model`` reads it.
    """
    serve_model(model, pipeline, [w for w in (websocket, grpc) if w is not None], idle_timeout_min)
