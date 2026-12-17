"""Stand-ins for Ora: a model server that answers as Ora's streaming server answers, and a checkout whose kinematics
`backend.py` loads.

The server and the kinematics spell Ora's wire and modules as Ora's code does, apart from the constants of the
adapter, so that a typo there fails a test.
"""

import io
import json
import textwrap
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
from PIL import Image
from websockets.sync.server import ServerConnection, serve

# The chunk that answers every observation: the left arm moves and closes its gripper, the right arm stays still and
# opens its gripper.
CHUNK = np.zeros((5, 20), dtype=np.float32)
CHUNK[:, 0:3] = 0.01 * np.arange(1, 6, dtype=np.float32)[:, None]
CHUNK[:, 9] = 1.0
CHECKPOINT = 'stand-in-checkpoint'
ACTION_SPACE = 'xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor'
# The camera shapes of Ora's SGLang server by default: the top view, then the wrists, as (height, width, channels).
DEFAULT_SHAPES = [[540, 960, 3], [360, 640, 3], [360, 640, 3]]
REASONING = 'the cup is on the left'


def _pack(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {'__ndarray__': True, 'data': value.tobytes(), 'dtype': value.dtype.str, 'shape': list(value.shape)}
    raise TypeError(type(value).__name__)


def _unpack(mapping: dict[str, Any]) -> Any:
    if mapping.get('__ndarray__') is True:
        return np.frombuffer(mapping['data'], dtype=np.dtype(mapping['dtype'])).reshape(mapping['shape'])
    return mapping


def jpeg_shape(data: bytes) -> tuple[int, int]:
    """The (height, width) of a JPEG frame."""
    with Image.open(io.BytesIO(data), formats=('JPEG',)) as image:
        return image.height, image.width


@dataclass
class Episode:
    """The messages that one connection sent to the server, in order."""

    messages: list[dict[str, Any]] = field(default_factory=list)
    # The action chunks that the server sent back.
    chunks: int = 0

    def of_type(self, kind: str) -> list[dict[str, Any]]:
        return [message for message in self.messages if message['type'] == kind]


class OraStandIn:
    """Ora's streaming server, on a free port of loopback.

    The first observation of each episode turns to reasoning, as Ora's opening turn does; each later one answers
    `CHUNK`. With `chunks_before_done`, the observation after that many chunks ends the episode as done. With
    `flexible_shapes`, the server takes camera shapes per episode.
    """

    def __init__(self, chunks_before_done: int | None = None, flexible_shapes: bool = True):
        self._chunks_before_done = chunks_before_done
        self._flexible_shapes = flexible_shapes
        self.episodes: list[Episode] = []

    @staticmethod
    def _send(connection: ServerConnection, kind: str, session_id: str, **fields: Any) -> None:
        message = {'protocol_version': 6, 'type': kind, 'session_id': session_id, **fields}
        connection.send(msgpack.packb(message, default=_pack, use_bin_type=True))

    def _hello(self, connection: ServerConnection) -> None:
        tokens = {'max_image_tokens': 4096} if self._flexible_shapes else {}
        self._send(
            connection,
            'server_hello',
            'stand-in',
            checkpoint_sha256=CHECKPOINT,
            config_sha256='stand-in-config',
            camera_keys=['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb'],
            camera_shapes=DEFAULT_SHAPES,
            state_dim=20,
            action_space_id=ACTION_SPACE,
            action_horizon=5,
            action_dim=20,
            replan_stride=5,
            action_start_offset_steps=5,
            max_context_tokens=65536,
            decode_options_override=True,
            jpeg_observations=True,
            **tokens,
        )

    def _observe(self, connection: ServerConnection, message: dict[str, Any], episode: Episode) -> None:
        """Answer one observation of `episode`."""
        session, seq = message['session_id'], message['observation_seq']
        self._send(connection, 'observation_status', session, observation_seq=seq, status='accepted')
        if episode.chunks == 0 and len(episode.of_type('observation')) == 1:
            self._send(connection, 'route', session, turn_id=0, observation_seq=seq, route='text')
            self._send(connection, 'text_delta', session, turn_id=0, observation_seq=seq, token_ids=[1], text=REASONING)
            self._send(connection, 'text_done', session, turn_id=0, observation_seq=seq)
            return
        if episode.chunks == self._chunks_before_done:
            self._send(connection, 'episode_closed', session, reason='task_done', turn_id=1, observation_seq=seq)
            connection.close(1000, 'task complete')
            return
        self._send(connection, 'route', session, turn_id=1, observation_seq=seq, route='action')
        timing = {'prepare_ms': 1.0, 'generate_ms': 2.0, 'decode_ms': 1.0, 'total_ms': 4.0}
        self._send(
            connection,
            'action_chunk',
            session,
            turn_id=1,
            observation_seq=seq,
            capture_time_ns=message['capture_time_ns'],
            action_space_id=ACTION_SPACE,
            actions=CHUNK,
            token_ids=[2],
            timing=timing,
        )
        episode.chunks += 1

    def _handle(self, connection: ServerConnection) -> None:
        episode = Episode()
        self.episodes.append(episode)
        self._hello(connection)
        for frame in connection:
            message = msgpack.unpackb(frame, object_hook=_unpack, raw=False)
            episode.messages.append(message)
            session, kind = message['session_id'], message['type']
            if kind == 'start_episode':
                if 'camera_shapes' in message and not self._flexible_shapes:
                    self._send(connection, 'error', session, code='protocol_error', message='fixed camera contract')
                    return
                self._send(connection, 'episode_started', session)
            elif kind == 'observation':
                self._observe(connection, message, episode)
            elif kind == 'user_chat':
                self._send(connection, 'text_delta', session, turn_id=2, observation_seq=None, token_ids=[3], text='ok')
                self._send(connection, 'text_done', session, turn_id=2, observation_seq=None)
            elif kind == 'close_episode':
                self._send(connection, 'episode_closed', session)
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


# A checkout of Ora with the modules that `backend.py` imports. The forward kinematics copies the 6 joints of each arm
# into its pose and its gripper into the state; the inverse kinematics steps each row 0.01 from its seed and takes the
# grippers of the chunk. An arm whose chunk moves less than 1 mm stands still. Each call writes a line to the log that
# `ORA_STAND_IN_LOG` names.
_MODULES = {
    'serving/sglang/omni_yam/kinematics.py': """
        import json
        import os
        from pathlib import Path

        import numpy as np

        ARM_MJCF = 'data/mujoco/yam/assets/i2rt_yam/yam.xml'
        IK_FRAME_ORIGINS = ((0.2525, 0.31, 0.75), (0.2525, -0.31, 0.75))


        def record(entry):
            with open(os.environ['ORA_STAND_IN_LOG'], 'a') as log:
                log.write(json.dumps(entry) + '\\n')


        def package_root():
            return Path('/ora/serving/sglang/omni_yam')


        class YamKinematics:
            def __init__(self, *, control_dt):
                record({'control_dt': control_dt})
                self.encoder = self.controller = None
                self._fast = 'compiled'

            def encode(self, measured):
                return self.encoder.encode(measured)

            def reset(self):
                record({'reset': True})

            def plan(self, chunk, anchor, seed, previous):
                record({'plan': {'anchor': anchor.tolist(), 'seed': seed.tolist(),
                                 'previous': None if previous is None else previous.tolist()}})
                rows = [seed + 0.01 * (index + 1) for index in range(len(chunk))]
                for row, action in zip(rows, chunk):
                    row[[6, 13]] = action[[9, 19]]
                still = tuple(bool(np.abs(chunk[:, arm * 10 : arm * 10 + 3]).max() < 1e-3) for arm in (0, 1))
                return rows, still
    """,
    'ora/robot/yamctl.py': """
        import numpy as np

        from omni_yam.kinematics import record


        class EefStateEncoder:
            def __init__(self, path):
                record({'station': path})

            def encode(self, measured):
                state = np.zeros(20, dtype=np.float32)
                for arm in (0, 1):
                    state[arm * 10 : arm * 10 + 6] = measured[arm * 7 : arm * 7 + 6]
                    state[arm * 10 + 9] = measured[arm * 7 + 6]
                return state


        class FastIK:
            def __init__(self, controller):
                record({'fast_ik': True})
    """,
    'ora/robot/controllers.py': """
        from omni_yam.kinematics import record


        class VirtualLeaderEefController:
            def __init__(self, **settings):
                record({'controller': settings})
    """,
}


def write_checkout(root: Path) -> None:
    """Write the stand-in modules of Ora's checkout under `root`."""
    for name, source in _MODULES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source).lstrip())


def read_log(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def fake_forward_kinematics(joints: np.ndarray) -> np.ndarray:
    """The state that the stand-in checkout gives for 14 joints."""
    state = np.zeros(20, dtype=np.float32)
    for arm in (0, 1):
        state[arm * 10 : arm * 10 + 6] = joints[arm * 7 : arm * 7 + 6]
        state[arm * 10 + 9] = joints[arm * 7 + 6]
    return state
