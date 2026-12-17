"""Stand-ins for Optimist: a policy server that answers as Optimist's `websocket_policy_server.py`, and a checker
server that answers as an OpenAI-compatible server of Inkling 2 Mini.

The policy server packs and unpacks its frames as Optimist's `msgpack_numpy.py` does, and spells its metadata as
Optimist's code does.
"""

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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


def _pack_array(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return {b'__ndarray__': True, b'data': obj.tobytes(), b'dtype': obj.dtype.str, b'shape': obj.shape}
    if isinstance(obj, np.generic):
        return {b'__npgeneric__': True, b'data': obj.item(), b'dtype': obj.dtype.str}
    return obj


def _unpack_array(obj: dict) -> Any:
    if b'__ndarray__' in obj:
        return np.ndarray(buffer=obj[b'data'], dtype=np.dtype(obj[b'dtype']), shape=obj[b'shape'])
    if b'__npgeneric__' in obj:
        return np.dtype(obj[b'dtype']).type(obj[b'data'])
    return obj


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

    With `refusals`, the server answers that many requests with a text frame and closes the connection, as Optimist
    does after a failed request. With `busy`, it answers that many requests with the text frame of a busy server, and
    keeps the connection open. With `hang_ups`, it closes that many connections after an answer, and sets `hung_up`
    when the client has closed its side. `metadata` replaces the metadata that the server sends; a text in its place
    goes as a text frame, and the server closes the connection.
    """

    refusals: int = 0
    busy: int = 0
    hang_ups: int = 0
    metadata: dict[str, Any] | str = field(default_factory=lambda: dict(METADATA))
    requests: list[dict[str, Any]] = field(default_factory=list)
    connections: int = 0
    hung_up: threading.Event = field(default_factory=threading.Event)

    def _handle(self, connection: ServerConnection) -> None:
        self.connections += 1
        if isinstance(self.metadata, str):
            connection.send(self.metadata)
            return
        connection.send(msgpack.packb(self.metadata, default=_pack_array))
        for frame in connection:
            request = msgpack.unpackb(frame, object_hook=_unpack_array)
            self.requests.append(request)
            if self.busy:
                self.busy -= 1
                connection.send(f'{BUSY_PREFIX} another request is running on the devices.')
                continue
            if self.refusals:
                self.refusals -= 1
                connection.send('Traceback (most recent call last):\nValueError: refused')
                connection.close(1011, 'Internal server error. Traceback included in previous frame.')
                return
            answer = {
                'actions': chunk_of(request['observation/state']),
                'state': request['observation/state'],
                'policy_timing': {'infer_ms': 1.0},
                'server_timing': {'infer_ms': 1.0},
            }
            connection.send(msgpack.packb(answer, default=_pack_array))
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
    each request body. A reply is the text of the model's message, or an HTTP error status."""

    replies: list[str | None | int]
    model: str = 'inkling-2-mini'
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
