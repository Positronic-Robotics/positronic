import collections.abc as cabc
import hashlib
import logging
from concurrent.futures import Future, wait
from contextlib import contextmanager
from functools import partial
from threading import Thread
from typing import Any, NamedTuple

import numpy as np
from positronic_model_server import keys as offboard_keys
from positronic_model_server.protocol import ProtocolVersion
from positronic_model_server.serialization import DEFAULT_JPEG_QUALITY, encode_jpeg
from positronic_model_server.tree import map_leaves
from positronic_wire import registry
from positronic_wire.wire import SessionAddress

from positronic import keys, telemetry, telemetry_keys
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.models import parse_ee_frames
from positronic.offboard.client import (
    DEFAULT_CONNECT_DEADLINE,
    DEFAULT_INFER_TIMEOUT,
    DEFAULT_OPEN_TIMEOUT,
    DEFAULT_UNRESOLVED_HOST_DEADLINE,
    DOWNLINK_MS,
    RECV_MS,
    SEND_MS,
    UPLINK_MS,
    InferenceClient,
    InferenceSession,
    Reply,
    server_compute_ms,
)
from positronic.policy import keys as policy_keys
from positronic.utils.lazy import OverlayMapping

from .base import Obs, Policy, PolicyRun, Processor, Runtime, Step
from .codecs import PolicyCommandError
from .codecs.action import JointPositionAction
from .compatibility import value_only_stack
from .executor import ExecutionRuntime, _episode_executor, report_server_time
from .needs import Needs, joined_needs_entry, stated_needs
from .sequential import Sequential
from .spec import from_spec


def _prepare_value(value: Any, jpeg_quality: int) -> Any:
    if isinstance(value, np.ndarray) and value.ndim in (3, 4) and value.shape[-1] == 3:
        # A raw HD frame — especially a (T, H, W, 3) stack — can exceed a proxy's message cap.
        return encode_jpeg(value, jpeg_quality)
    return value


def prepare_obs(
    obs: cabc.Mapping[str, Any], compress_images: bool, jpeg_quality: int = DEFAULT_JPEG_QUALITY
) -> dict[str, Any]:
    if not compress_images:
        return dict(obs)
    return map_leaves(obs, partial(_prepare_value, jpeg_quality=jpeg_quality))


def _network_attrs(wire_timing: cabc.Mapping[str, float]) -> dict[str, float]:
    """The one-way times of a call, and their sum, which holds no clock offset."""
    if UPLINK_MS not in wire_timing:
        return {}
    uplink_ms, downlink_ms = wire_timing[UPLINK_MS], wire_timing[DOWNLINK_MS]
    return {
        telemetry_keys.ATTR_WIRE_UPLINK_MS: uplink_ms,
        telemetry_keys.ATTR_WIRE_DOWNLINK_MS: downlink_ms,
        telemetry_keys.ATTR_WIRE_NETWORK_MS: uplink_ms + downlink_ms,
    }


class RoundTrip(NamedTuple):
    """One inference over the wire: the observation as sent, and its reply."""

    sent: dict[str, Any]
    reply: Reply


def round_trip(
    session: InferenceSession,
    obs: cabc.Mapping[str, Any],
    compress_images: bool,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
) -> RoundTrip:
    """One inference over the wire, timed as the ``policy.infer`` span.

    Image preparation has its own span; the inference span covers only the server round trip. The server's own
    compute time, where it reports one, goes to ``report_server_time``.
    """
    with telemetry.span(telemetry_keys.SPAN_POLICY_PREPARE):
        prepared = prepare_obs(obs, compress_images, jpeg_quality)
    with telemetry.span(telemetry_keys.SPAN_POLICY_INFER) as span:
        try:
            reply = session.infer_reply(prepared)
        finally:
            served = {f'{telemetry_keys.ATTR_SERVED_PREFIX}{k}': v for k, v in session.served_timing.items()}
            alone = {} if session.sent_alone is None else {telemetry_keys.ATTR_WIRE_SENT_ALONE: session.sent_alone}
            telemetry.set_attrs(span, **served, **_network_attrs(session.wire_timing), **alone)
    if (compute_ms := server_compute_ms(session.served_timing)) is not None:
        report_server_time(compute_ms / 1e3)
    return RoundTrip(prepared, reply)


def _digest(value: Any, sent: Any, encode: cabc.Callable[[Any], bytes]) -> Any:
    # A mapping with bytes keys is a value in its wire envelope, such as an image that the client stack encoded.
    enveloped = isinstance(value, cabc.Mapping) and any(isinstance(key, bytes) for key in value)
    if isinstance(value, cabc.Mapping) and not enveloped:
        return {key: _digest(item, sent[key], encode) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_digest(item, sent_item, encode) for item, sent_item in zip(value, sent, strict=True)]
    if not (enveloped or isinstance(value, bytes) or (isinstance(value, np.ndarray) and value.ndim >= 3)):
        return sent
    encoding = encode(sent)
    if isinstance(value, np.ndarray):
        shape = list(value.shape)
    else:
        shape = [len(value if isinstance(value, bytes) else encoding)]
    return {policy_keys.CallLog.SHAPE: shape, policy_keys.CallLog.SHA256: hashlib.sha256(encoding).hexdigest()}


def request_digest(
    encode: cabc.Callable[[Any], bytes], obs: cabc.Mapping[str, Any], sent: cabc.Mapping[str, Any]
) -> bytes:
    """``sent``, the observation ``obs`` as the wire carried it, in the wire's encoding ``encode``.

    Each bytes value, each array of three or more dimensions and each enveloped value of ``obs``, such as an image, is
    in place of its shape and the SHA-256 of its encoding in ``sent``. The shape of bytes is their length, and the shape
    of an enveloped value is the length of its encoding.
    """
    return encode(_digest(obs, sent, encode))


def declared_stack(meta: cabc.Mapping[str, Any]) -> Processor:
    """The client stack a server's handshake declares.

    Raise ``PolicyCommandError`` when this client cannot build that stack.
    """
    declared = meta.get(offboard_keys.LOCAL_STACK)
    if declared is None:
        raise PolicyCommandError('Server declares no client processor stack')
    try:
        stack = from_spec(declared)
    except Exception as e:
        raise PolicyCommandError(f'This client cannot build the client stack that the server declares: {e!r}') from e
    if not isinstance(stack, Processor):
        raise PolicyCommandError('The declared client stack must be a processor')
    return stack


logger = logging.getLogger(__name__)

# FOOTGUN: the session close waits for the server to acknowledge the end of the session, for up to the infer
# timeout. A finished run stays alive through that wait, and a watcher that reads liveness calls it healthy.
_CLOSE_TIMEOUT_S = 5.0


def _close_within_bound(session: Any) -> None:
    """Close the session. A close that the server does not answer within the bound continues in the background."""
    closed: Future[None] = Future()

    def close() -> None:
        try:
            session.close()
        except BaseException as failure:
            closed.set_exception(failure)
        else:
            closed.set_result(None)

    Thread(target=close, name='RemotePolicy.close', daemon=True).start()
    if wait([closed], timeout=_CLOSE_TIMEOUT_S).done:
        closed.result()
        return
    logger.warning(
        'The server did not answer the session close within %.1fs. The run continues. The close continues in the '
        'background, and the session closes its connection when the server answers or its infer timeout ends.',
        _CLOSE_TIMEOUT_S,
    )
    closed.add_done_callback(_log_late_close_failure)


def _log_late_close_failure(closed: Future[None]) -> None:
    if (failure := closed.exception()) is not None:
        logger.error('The session close failed after the run continued: %r', failure)


def _server_frames(declared: dict[str, Any], from_stack: dict[str, Any]) -> dict[str, Any]:
    """The frame of each pose signal that a server states in its metadata or through its client stack."""
    # A server repeats its client stack's frames in its metadata, and the harness checks only the merged copy.
    in_metadata, in_stack = parse_ee_frames(declared), parse_ee_frames(from_stack)
    if disagree := sorted(name for name in in_metadata.keys() & in_stack.keys() if in_metadata[name] != in_stack[name]):
        raise ValueError(
            f'The server states two different {roboarm_keys.EE_FRAMES} for {disagree}: one in its metadata and one '
            'in its client stack'
        )
    return {**from_stack, **declared}


def _encodes_in_order(stack: Processor) -> bool:
    """A codec of the stack reads the state that its previous encode left, so its calls run one at a time."""
    return isinstance(stack, Sequential) and stack._encode_depends_on_previous


@contextmanager
def call_log_fields(runtime: Runtime, call_id: int | None = None) -> cabc.Iterator[dict[str, Any]]:
    """Stamp a round trip on the episode clock. Record failures here; the caller adds the reply on success."""
    executor = _episode_executor(runtime)
    fields: dict[str, Any] = {}
    if executor is not None:
        fields[policy_keys.CallLog.SENT_NS] = executor._clock()
    if call_id is not None:
        fields[policy_keys.CallLog.ID] = call_id
    try:
        yield fields
    except Exception as failure:
        runtime.record(policy_keys.CallLog.NAME, {**fields, policy_keys.CallLog.ERROR: repr(failure)})
        raise
    if executor is not None:
        fields[policy_keys.CallLog.ANSWERED_NS] = executor._clock()


def _without_packed_dims(value: Any) -> Any:
    """``value`` without the leading list layers of length 1 that a declared ``PackFields`` adds."""
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


class _RecordedInference:
    """The inference function of one remote run. It records each call as the series of ``policy_keys.CallLog``.

    A call records an ID only when its observation carries ``CALL_ID``.
    """

    def __init__(self, runtime: Runtime, session: InferenceSession, compress_images: bool, jpeg_quality: int):
        self._runtime = runtime
        self._session = session
        self._compress_images = compress_images
        self._jpeg_quality = jpeg_quality
        # The ID of the session that answered the latest call.
        self.answered_session_id = session.session_id

    def __call__(self, obs: cabc.Mapping[str, Any]) -> list[dict[str, Any]] | dict[str, Any]:
        with call_log_fields(self._runtime, _without_packed_dims(obs.get(policy_keys.CALL_ID))) as fields:
            trip = round_trip(self._session, obs, self._compress_images, self._jpeg_quality)
        self.answered_session_id = self._session.session_id
        self._runtime.record(policy_keys.CallLog.NAME, {**fields, **self._answered(obs, trip)})
        return trip.reply.result

    def _answered(self, obs: cabc.Mapping[str, Any], trip: RoundTrip) -> dict[str, Any]:
        """The record of the answer of a call. The session's timings are of this thread's latest call."""
        wire_timing = self._session.wire_timing
        record = {
            policy_keys.CallLog.ELAPSED_MS: wire_timing[SEND_MS] + wire_timing[RECV_MS],
            policy_keys.CallLog.ANSWER: trip.reply.received,
            policy_keys.CallLog.REQUEST: request_digest(self._session.serialise, obs, trip.sent),
        }
        if (served_ms := server_compute_ms(self._session.served_timing)) is not None:
            record[policy_keys.CallLog.SERVED_MS] = served_ms
        if UPLINK_MS in wire_timing:
            record[policy_keys.CallLog.UPLINK_MS] = wire_timing[UPLINK_MS]
            record[policy_keys.CallLog.DOWNLINK_MS] = wire_timing[DOWNLINK_MS]
        return record


class RemotePolicy(Policy):
    """Run the server-declared client stack around an ordinary remote inference call.

    ``wire`` names the transport and ``address`` is the address it dials. ``open_timeout``, ``connect_deadline`` and
    ``unresolved_host_deadline`` bound the connect, as in ``InferenceClient``. ``jpeg_quality`` sets the JPEG quality
    of images sent to a server that asks for compressed images.
    Each run owns a server session and its connection. Submitted calls finish before the harness
    closes the generator; closing the session waits for the server to release its state, then closes the
    connection, and the run waits for that close only up to a bound. The declared stack determines when client
    codecs run. ``meta`` holds only the client's own values. Each run records the server's values in the episode
    metadata before its first yield, with the frames that the server and its declared stack state as ``EE_FRAMES``,
    the needs that they state as ``NEEDS``, and the ID of the session that serves the episode as ``SESSION_ID``. The
    declared stack gets an observation of ``keys.travels_on_ask`` only where those needs name it. Where those needs
    name a camera, it gets only the cameras that they name. A server that states usage gives the totals of its latest
    answer as ``USAGE``. Each call records the series of ``policy_keys.CallLog`` with ``runtime.record``.
    ``wait_for_server`` waits for the server without a session.
    """

    def __init__(
        self,
        wire: str,
        address: SessionAddress,
        *,
        headers: dict[str, str] | None = None,
        open_timeout: float = DEFAULT_OPEN_TIMEOUT,
        connect_deadline: float = DEFAULT_CONNECT_DEADLINE,
        unresolved_host_deadline: float = DEFAULT_UNRESOLVED_HOST_DEADLINE,
        infer_timeout: float = DEFAULT_INFER_TIMEOUT,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ):
        self._client = InferenceClient(
            registry.client_wire(wire),
            address,
            headers=headers,
            open_timeout=open_timeout,
            connect_deadline=connect_deadline,
            unresolved_host_deadline=unresolved_host_deadline,
            infer_timeout=infer_timeout,
        )
        self._jpeg_quality = jpeg_quality

    def meta(self) -> dict[str, Any]:
        return {policy_keys.TYPE: 'remote'}

    def wait_for_server(self) -> None:
        """Return once the server has loaded its model. Opens no session."""
        self._client.wait_for_server()

    @staticmethod
    def _require_robot_commands(step: Step) -> None:
        """Raise ``PolicyCommandError`` when a robot command channel of ``step`` holds no command object."""
        for name, value in step.commands.items():
            if keys.is_robot_command(name) and not isinstance(value, command.CommandType):
                raise PolicyCommandError(
                    f'{name} carries a {type(value).__name__}, not a command. A protocol v3 server answers the output '
                    'of its model, and the client stack that it declares decodes that output into commands, for '
                    f'example with {JointPositionAction.WIRE_NAME}. Only a v2 server can answer a command as a plain '
                    'mapping.'
                )

    @staticmethod
    def _close_stack(execution: ExecutionRuntime | None, run: PolicyRun | None) -> None:
        """Drain calls before closing the run that owns their resources."""
        if execution is not None:
            execution.close()
        if run is not None:
            run.close()

    @staticmethod
    def _client_metadata(stack: dict[str, Any], version: ProtocolVersion) -> dict[str, Any]:
        if version is not ProtocolVersion.V3:
            return {}
        if any(k == policy_keys.SERVER or k.startswith(f'{policy_keys.SERVER}.') for k in stack):
            raise ValueError('The client stack cannot supply server metadata')
        return stack

    @staticmethod
    def _without_unasked(obs: Obs, asked: Needs) -> Obs:
        """``obs`` without each observation that travels on ask and that ``asked`` does not name, and, where ``asked``
        names a camera, without each camera that it does not name."""
        names_a_camera = any(keys.is_camera(name) for name in asked.observations)
        on_ask = [name for name in obs if keys.travels_on_ask(name) or (names_a_camera and keys.is_camera(name))]
        unasked = [name for name in on_ask if name not in asked.observations]
        return OverlayMapping(obs, remove=unasked) if unasked else obs

    def run(self, runtime: Runtime, /, *args: Any, **kwargs: Any) -> PolicyRun:
        session = self._client.new_session(args=args, kwargs=kwargs)
        del args, kwargs
        execution = None
        run = None
        try:
            try:
                server_meta = dict(session.metadata)
                stack = declared_stack(server_meta)
                execution = ExecutionRuntime(
                    runtime, max_in_flight=1 if _encodes_in_order(stack) else session.max_in_flight
                )
                stack_meta = dict(stack.meta())
                # The declared stack runs on this client under every protocol, so its frames and its needs count for
                # each server.
                stack_frames = stack_meta.pop(roboarm_keys.EE_FRAMES, {})
                needs = joined_needs_entry(server_meta, stack_meta)
                asked = stated_needs(needs)
                stack_meta.pop(policy_keys.NEEDS, None)
                client_meta = self._client_metadata(stack_meta, session.protocol_version)
                # Either side of the server's deployment may state the frames, so the run records both as one entry
                # keyed by pose signal.
                frames = _server_frames(server_meta.get(roboarm_keys.EE_FRAMES, {}), stack_frames)
                server_compresses_images = bool(server_meta.get(policy_keys.COMPRESS_IMAGES))
            except PolicyCommandError:
                raise
            except Exception as e:
                raise PolicyCommandError(f'This client cannot use the metadata that the server states: {e!r}') from e
            episode_meta: dict[str, Any] = {**client_meta, policy_keys.SERVER: server_meta, **needs}
            if frames:
                episode_meta[roboarm_keys.EE_FRAMES] = frames
            if server_compresses_images:
                episode_meta[policy_keys.JPEG_QUALITY] = self._jpeg_quality
            recorded_session_id = session.session_id
            episode_meta[policy_keys.SESSION_ID] = recorded_session_id
            for name, value in episode_meta.items():
                runtime.set_metadata(name, value)
            compress_images = session.protocol_version is not ProtocolVersion.V3 and server_compresses_images

            recorded_usage = None
            infer = _RecordedInference(runtime, session, compress_images, self._jpeg_quality)
            run = execution.start(value_only_stack(stack), infer)
            obs = yield
            while True:
                try:
                    step = run.send(self._without_unasked(obs, asked))
                    if isinstance(step, Step):
                        self._require_robot_commands(step)
                except StopIteration as end:
                    return end.value
                except PolicyCommandError:
                    raise
                # A data error from the declared stack or its step is the policy's; a transport error is not one.
                except (KeyError, TypeError, ValueError, IndexError, AttributeError) as e:
                    raise PolicyCommandError(
                        f'The client stack that the server declares cannot use the answer or the observation: {e!r}'
                    ) from e
                finally:
                    # A connection that drops before its first answer reopens under a new session ID. The episode
                    # names that session once it answered, so the ID it records has a session that served it.
                    if infer.answered_session_id != recorded_session_id:
                        recorded_session_id = infer.answered_session_id
                        runtime.set_metadata(policy_keys.SESSION_ID, recorded_session_id)
                    # Each answer carries the totals so far, so the latest one holds what the episode spent.
                    if (usage := session.usage) != recorded_usage:
                        recorded_usage = usage
                        runtime.set_metadata(policy_keys.USAGE, recorded_usage)
                obs = yield step
        finally:
            self._close_stack(execution, run)
            _close_within_bound(session)
