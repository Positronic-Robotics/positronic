"""Stand-ins for Optimist: a policy server that answers as Optimist's `websocket_policy_server.py`, a checker
server that answers as an OpenAI-compatible server of Inkling 2 Mini, and a planner broker that answers as Optimist's
`apps/planner_harness/broker.py`.

The policy server packs and unpacks its frames as Optimist's `msgpack_numpy.py` does, and spells its metadata as
Optimist's code does.
"""

import json
import socketserver
import tempfile
import threading
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
from websockets.sync.server import ServerConnection, serve

# The start of the text frame of a busy server, as Optimist's `websocket_client_policy.BUSY_ERROR_PREFIX` spells it.
BUSY_PREFIX = 'Server busy:'

# The state history lags of Optimist's released model: 15 lags from 1.5 s to 0.1 s, oldest first.
LAGS = tuple(round(1.5 - 0.1 * index, 10) for index in range(15))
METADATA = {
    'prompt_style': {
        'episode_prompt': 'now_next',
        'latent_prompts': 'now_next',
        'experts_read': 'now_next',
        'step_vocabulary': 'flora_v2',
    },
    'state_inputs': ['bimanual_eef'],
    'camera_crop_geometry': 'tile_aspect',
    'expert_history_contract': {
        'version': 2,
        'segments': [
            {
                'kind': 'state',
                'row_seconds_before_now': list(LAGS),
                'row_order': 'oldest_first',
                'sampler': 'nearest',
                'rows': ['observation/state_history'],
                'echo_key': 'observation/state_history_lag_seconds',
                'is_pad_key': 'observation/state_history_is_pad',
            }
        ],
    },
    'decodes_frame_stacks': True,
    'stages_observations': True,
}


def check_request(request: dict[str, Any], contract: dict[str, Any]) -> None:
    """Raise for a request that Optimist's `yam_inputs.ValidateHistoryRequest` refuses under `contract`, which holds one
    state history segment, or whose state is not 16 finite floats."""
    version = request['observation/expert_history_contract_version']
    if np.ndim(version) != 0 or not np.issubdtype(np.asarray(version).dtype, np.integer):
        raise ValueError(f'The contract version must be an integer, got {version!r}')
    if int(version) != contract['version']:
        raise ValueError(f'The request was built for the contract version {version}, not {contract["version"]}')
    if present := [key for key in request if key.startswith('observation/action_history/')]:
        raise ValueError(f'The request carries {present}, but the served model reads no action history')
    (segment,) = contract['segments']
    expected = np.asarray(segment['row_seconds_before_now'], dtype=np.float64)
    lags = np.asarray(request[segment['echo_key']], dtype=np.float64)
    if lags.shape != expected.shape or not np.allclose(lags, expected, rtol=0, atol=1e-9):
        raise ValueError(f'The state history lags are {lags.tolist()}, not {expected.tolist()}')
    for key, shape in ((segment['rows'][0], (len(expected), 16)), ('observation/state', (16,))):
        rows = np.asarray(request[key])
        if rows.shape != shape or not np.issubdtype(rows.dtype, np.floating) or not np.isfinite(rows).all():
            raise ValueError(f'{key!r} must be finite floats of shape {shape}, got {rows.dtype} {rows.shape}')
    is_pad = np.asarray(request[segment['is_pad_key']])
    if is_pad.shape != expected.shape or is_pad.dtype != np.bool_:
        raise ValueError(f'The padding must be {len(expected)} booleans, got {is_pad.dtype} {is_pad.shape}')


def chunk_of(state: np.ndarray) -> np.ndarray:
    """The chunk that the stand-in answers for a 16-D state: each row holds the state's poses, as 20-D actions, with
    the left grasp point 1 mm higher per row and each opening of the state."""
    actions = np.zeros((90, 20))
    for arm, (position, rot6d, opening) in enumerate((
        (slice(0, 3), slice(6, 12), 18),
        (slice(3, 6), slice(12, 18), 19),
    )):
        x, y, z, w = state[arm * 8 + 3 : arm * 8 + 7]
        matrix = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        actions[:, position] = state[arm * 8 : arm * 8 + 3]
        actions[:, rot6d] = np.concatenate([matrix[:, 0], matrix[:, 1]])
        actions[:, opening] = state[arm * 8 + 7]
    actions[:, 2] += 0.001 * np.arange(1, 91)
    return actions


@dataclass
class OptimistStandIn:
    """Optimist's policy server on a free port of loopback. It records each request, and answers `chunk_of` its state.

    The server refuses a request that `check_request` refuses: it answers with a text frame and closes the connection,
    as Optimist does after a failed request. With `refusals`, it refuses that many requests more. With `busy`, it
    answers that many requests with the text frame of a busy server, and keeps the connection open. With `hang_ups`, it
    closes that many connections after an answer, and sets `hung_up` when the client has closed its side. Each answer
    waits `reply_delay_s`. `metadata`
    replaces the metadata that the server sends; a text in its place goes as a text frame, and the server closes the
    connection.
    """

    refusals: int = 0
    busy: int = 0
    hang_ups: int = 0
    reply_delay_s: float = 0.0
    metadata: dict[str, Any] | str = field(default_factory=lambda: dict(METADATA))
    requests: list[dict[str, Any]] = field(default_factory=list)
    connections: int = 0
    hung_up: threading.Event = field(default_factory=threading.Event)

    @staticmethod
    def _pack_array(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return {b'__ndarray__': True, b'data': obj.tobytes(), b'dtype': obj.dtype.str, b'shape': obj.shape}
        if isinstance(obj, np.generic):
            return {b'__npgeneric__': True, b'data': obj.item(), b'dtype': obj.dtype.str}
        return obj

    @staticmethod
    def _unpack_array(obj: dict) -> Any:
        if b'__ndarray__' in obj:
            return np.ndarray(buffer=obj[b'data'], dtype=np.dtype(obj[b'dtype']), shape=obj[b'shape'])
        if b'__npgeneric__' in obj:
            return np.dtype(obj[b'dtype']).type(obj[b'data'])
        return obj

    def _handle(self, connection: ServerConnection) -> None:
        self.connections += 1
        if isinstance(self.metadata, str):
            connection.send(self.metadata)
            return
        connection.send(msgpack.packb(self.metadata, default=self._pack_array))
        for frame in connection:
            request = msgpack.unpackb(frame, object_hook=self._unpack_array)
            self.requests.append(request)
            if self.busy:
                self.busy -= 1
                connection.send(f'{BUSY_PREFIX} another request is running on the devices.')
                continue
            try:
                check_request(request, self.metadata['expert_history_contract'])
                if self.refusals:
                    self.refusals -= 1
                    raise ValueError('refused')
            except Exception:
                connection.send(traceback.format_exc())
                connection.close(1011, 'Internal server error. Traceback included in previous frame.')
                return
            answer = {
                'actions': chunk_of(request['observation/state']),
                'state': request['observation/state'],
                'policy_timing': {'infer_ms': 1.0},
                'server_timing': {'infer_ms': 1.0},
            }
            time.sleep(self.reply_delay_s)
            connection.send(msgpack.packb(answer, default=self._pack_array))
            if self.hang_ups:
                self.hang_ups -= 1
                connection.close()
                self.hung_up.set()
                return

    @contextmanager
    def serve(self) -> Iterator[str]:
        """Serve, and yield the server's URL."""
        with serve(self._handle, '127.0.0.1', 0, compression=None, max_size=None) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield f'ws://127.0.0.1:{server.socket.getsockname()[1]}'
            finally:
                server.shutdown()
                thread.join(timeout=10)


@dataclass
class CheckerStandIn:
    """A checker server on a free port of loopback. It answers each question with the next of `replies`, and records
    each request body. A reply is the text of the model's message, or an HTTP error status. Each answer waits
    `reply_delay_s`."""

    replies: list[str | None | int]
    model: str = 'inkling-2-mini'
    reply_delay_s: float = 0.0
    requests: list[dict[str, Any]] = field(default_factory=list)

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, body: dict) -> None:
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send({'data': [{'id': stand_in.model}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                stand_in.requests.append(body)
                reply = stand_in.replies.pop(0)
                time.sleep(stand_in.reply_delay_s)
                if isinstance(reply, int):
                    self.send_error(reply)
                    return
                self._send({'choices': [{'message': {'content': reply}}]})

            def log_message(self, format, *args):
                pass

        return Handler

    @contextmanager
    def serve(self) -> Iterator[str]:
        """Serve, and yield the server's URL."""
        server = ThreadingHTTPServer(('127.0.0.1', 0), self._handler())
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_address[1]}'
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=10)


# The settings label of the stand-in broker, as Optimist's `settings.Settings.label` writes it.
BROKER_LABEL = 'planner claude-opus (effort low) · checker inkling-2-mini · until on (no failure check)'


def policy(now: str, next_step: str | None = None) -> dict[str, Any]:
    """The broker's reply for a `Policy` decision."""
    prompt = f'Now: {now}.' + ('' if next_step is None else f' Next: {next_step}.')
    return {'now': now, 'next': next_step, 'example_id': 0, 'prompt': prompt, 'trace': []}


def policy_until(now: str, until: str, view: str = 'top', next_step: str | None = None) -> dict[str, Any]:
    """The broker's reply for a `PolicyUntil` decision."""
    return {**policy(now, next_step), 'view': view, 'until': until}


DONE = {'done': True, 'trace': []}


@dataclass(frozen=True)
class Held:
    """A broker reply that the broker sends only after the test sets `release`."""

    reply: dict[str, Any]
    release: threading.Event = field(default_factory=threading.Event)


@dataclass
class BrokerStandIn:
    """A planner broker on a Unix socket. It answers each decision with the next of `decisions` and each checker
    question with the next of `answers`, and records each request. A reply is a JSON object, a `Held` JSON object,
    or a number of seconds that the broker waits before it closes the connection with no reply. A request with no
    reply left gets an error reply."""

    decisions: list[dict[str, Any] | Held | float]
    answers: list[dict[str, Any] | Held | float] = field(default_factory=list)
    requests: list[dict[str, Any]] = field(default_factory=list)

    @property
    def decision_requests(self) -> list[dict[str, Any]]:
        return [request for request in self.requests if 'kind' not in request]

    @property
    def checker_requests(self) -> list[dict[str, Any]]:
        return [request for request in self.requests if request.get('kind') == 'verify']

    def _reply(self, request: dict[str, Any]) -> dict[str, Any] | Held | float:
        kind = request.get('kind')
        if kind == 'settings':
            return {'settings': BROKER_LABEL, 'errors': []}
        replies = self.answers if kind == 'verify' else self.decisions
        return replies.pop(0) if replies else {'error': 'RuntimeError: the stand-in has no reply left'}

    def _handler(self) -> type[socketserver.StreamRequestHandler]:
        stand_in = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                request = json.loads(self.rfile.readline())
                stand_in.requests.append(request)
                reply = stand_in._reply(request)
                if isinstance(reply, float | int):
                    time.sleep(reply)
                    return
                if isinstance(reply, Held):
                    reply.release.wait()
                    reply = reply.reply
                self.wfile.write(json.dumps(reply).encode() + b'\n')

        return Handler

    @contextmanager
    def serve(self) -> Iterator[Path]:
        """Serve, and yield the path of the socket."""
        # A Unix socket path has a short byte limit, which a test's own directory can pass.
        with tempfile.TemporaryDirectory(dir='/tmp', prefix='broker-') as directory:
            path = Path(directory) / 'broker.sock'
            server = socketserver.ThreadingUnixStreamServer(str(path), self._handler())
            server.daemon_threads = True
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield path
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=10)
