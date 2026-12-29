"""Stand-ins for Ora: a model server that answers as Ora's streaming server answers, and a checkout whose kinematics
`backend.py` loads.

The server takes the names of Ora's wire from `episode.py`, and spells the rest of Ora's wire and modules as Ora's
code does.
"""

import io
import json
import textwrap
import threading
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
from PIL import Image
from websockets.sync.server import ServerConnection, serve

from positronic.vendors.ora.episode import NDARRAY_MARKER, PROTOCOL_VERSION, Field, MessageType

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
    # The index of each chunk that a reasoning turn came before.
    reasoned: set[int] = field(default_factory=set)

    def of_type(self, kind: MessageType) -> list[dict[str, Any]]:
        return [message for message in self.messages if message[Field.TYPE] == kind]


class OraStandIn:
    """Ora's streaming server, on a free port of loopback.

    Each observation answers `CHUNK`, after a reasoning turn for the chunks that `reasons_before` indexes: by default
    the first of each episode, as Ora's opening turn does. With `chunks_before_done`, the observation after that many
    chunks ends the episode as done. With `flexible_shapes`, the server takes camera shapes per episode. With `swings`,
    every other chunk moves the left arm the other way.
    """

    def __init__(
        self,
        chunks_before_done: int | None = None,
        flexible_shapes: bool = True,
        reasons_before: Collection[int] = (0,),
        swings: bool = False,
    ):
        self._chunks_before_done = chunks_before_done
        self._reasons_before = reasons_before
        self._flexible_shapes = flexible_shapes
        self._swings = swings
        self.episodes: list[Episode] = []

    @staticmethod
    def _pack(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return {
                NDARRAY_MARKER: True,
                Field.DATA: value.tobytes(),
                Field.DTYPE: value.dtype.str,
                Field.SHAPE: list(value.shape),
            }
        raise TypeError(type(value).__name__)

    @staticmethod
    def _unpack(mapping: dict[str, Any]) -> Any:
        if mapping.get(NDARRAY_MARKER) is True:
            return np.frombuffer(mapping[Field.DATA], dtype=mapping[Field.DTYPE]).reshape(mapping[Field.SHAPE])
        return mapping

    @staticmethod
    def _send(connection: ServerConnection, kind: str, session_id: str, fields: dict[str, Any], **unread: Any) -> None:
        """Send a message of `fields`, which the client reads, and of `unread`, which only Ora's own client reads."""
        message = {
            Field.PROTOCOL_VERSION: PROTOCOL_VERSION,
            Field.TYPE: kind,
            Field.SESSION_ID: session_id,
            **fields,
            **unread,
        }
        connection.send(msgpack.packb(message, default=OraStandIn._pack, use_bin_type=True))

    def _hello(self, connection: ServerConnection) -> None:
        hello = {
            Field.CHECKPOINT_SHA256: CHECKPOINT,
            Field.CAMERA_KEYS: ['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb'],
            Field.CAMERA_SHAPES: DEFAULT_SHAPES,
            Field.STATE_DIM: 20,
            Field.ACTION_SPACE_ID: ACTION_SPACE,
            Field.ACTION_HORIZON: 5,
            Field.ACTION_DIM: 20,
            Field.DECODE_OPTIONS_OVERRIDE: True,
        }
        if self._flexible_shapes:
            hello[Field.MAX_IMAGE_TOKENS] = 4096
        self._send(
            connection,
            MessageType.SERVER_HELLO,
            'stand-in',
            hello,
            config_sha256='stand-in-config',
            replan_stride=5,
            action_start_offset_steps=5,
            max_context_tokens=65536,
            jpeg_observations=True,
        )

    def _observe(self, connection: ServerConnection, message: dict[str, Any], episode: Episode) -> None:
        """Answer one observation of `episode`."""
        session, seq = message[Field.SESSION_ID], message[Field.OBSERVATION_SEQ]
        answer = {Field.OBSERVATION_SEQ: seq}
        self._send(connection, MessageType.OBSERVATION_STATUS, session, {**answer, Field.STATUS: 'accepted'})
        if episode.chunks in self._reasons_before and episode.chunks not in episode.reasoned:
            episode.reasoned.add(episode.chunks)
            self._send(connection, 'route', session, answer, turn_id=0, route='text')
            self._send(connection, MessageType.TEXT_DELTA, session, {**answer, Field.TEXT: REASONING}, turn_id=0)
            self._send(connection, MessageType.TEXT_DONE, session, answer, turn_id=0)
            return
        if episode.chunks == self._chunks_before_done:
            self._send(
                connection, MessageType.EPISODE_CLOSED, session, {**answer, Field.REASON: 'task_done'}, turn_id=1
            )
            connection.close(1000, 'task complete')
            return
        self._send(connection, 'route', session, answer, turn_id=1, route='action')
        actions = CHUNK.copy()
        if self._swings and episode.chunks % 2:
            actions[:, 0:3] *= -1
        chunk = {
            **answer,
            Field.ACTIONS: actions,
            Field.TIMING: {'prepare_ms': 1.0, 'generate_ms': 2.0, 'decode_ms': 1.0, 'total_ms': 4.0},
        }
        self._send(
            connection,
            MessageType.ACTION_CHUNK,
            session,
            chunk,
            turn_id=1,
            capture_time_ns=message[Field.CAPTURE_TIME_NS],
            action_space_id=ACTION_SPACE,
            token_ids=[2],
        )
        episode.chunks += 1

    def _handle(self, connection: ServerConnection) -> None:
        episode = Episode()
        self.episodes.append(episode)
        self._hello(connection)
        for frame in connection:
            message = msgpack.unpackb(frame, object_hook=self._unpack, raw=False)
            episode.messages.append(message)
            session, kind = message[Field.SESSION_ID], message[Field.TYPE]
            if kind == MessageType.START_EPISODE:
                if Field.CAMERA_SHAPES in message and not self._flexible_shapes:
                    refusal = {Field.CODE: 'protocol_error', Field.MESSAGE: 'fixed camera contract'}
                    self._send(connection, MessageType.ERROR, session, refusal)
                    return
                self._send(connection, MessageType.EPISODE_STARTED, session, {})
            elif kind == MessageType.OBSERVATION:
                self._observe(connection, message, episode)
            elif kind == MessageType.USER_CHAT:
                self._send(connection, MessageType.TEXT_DELTA, session, {Field.TEXT: 'ok'}, turn_id=2)
                self._send(connection, MessageType.TEXT_DONE, session, {}, turn_id=2)
            elif kind == MessageType.CLOSE_EPISODE:
                self._send(connection, MessageType.EPISODE_CLOSED, session, {})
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


class Logged(StrEnum):
    """The names in the log of the stand-in kinematics: the kind of each entry, and the fields of a plan."""

    CONTROL_DT = 'control_dt'
    STATION = 'station'
    CONTROLLER = 'controller'
    FAST_IK = 'fast_ik'
    RESET = 'reset'
    PLAN = 'plan'
    ANCHOR = 'anchor'
    SEED = 'seed'
    PREVIOUS = 'previous'


# A checkout of Ora with the modules that `backend.py` imports. The forward kinematics copies the 6 joints of each arm
# into its pose and its gripper into the state; the inverse kinematics steps each row 0.01 from its seed, down for a
# chunk that moves the left arm back, and takes the grippers of the chunk. An arm whose chunk moves less than 1 mm
# stands still. Each call writes a line to the log that `ORA_STAND_IN_LOG` names.
_MODULES = {
    'serving/sglang/omni_yam/kinematics.py': """
        import json
        import os
        from pathlib import Path

        import numpy as np

        {logged}
        ARM_MJCF = 'data/mujoco/yam/assets/i2rt_yam/yam.xml'
        IK_FRAME_ORIGINS = ((0.2525, 0.31, 0.75), (0.2525, -0.31, 0.75))


        def record(entry):
            with open(os.environ['ORA_STAND_IN_LOG'], 'a') as log:
                log.write(json.dumps(entry) + '\\n')


        def package_root():
            return Path('/ora/serving/sglang/omni_yam')


        class YamKinematics:
            def __init__(self, *, control_dt):
                record({CONTROL_DT: control_dt})
                self.encoder = self.controller = None
                self._fast = 'compiled'

            def encode(self, measured):
                return self.encoder.encode(measured)

            def reset(self):
                record({RESET: True})

            def plan(self, chunk, anchor, seed, previous):
                record({PLAN: {ANCHOR: anchor.tolist(), SEED: seed.tolist(),
                               PREVIOUS: None if previous is None else previous.tolist()}})
                step = -0.01 if chunk[-1, 0] < 0 else 0.01
                rows = [seed + step * (index + 1) for index in range(len(chunk))]
                for row, action in zip(rows, chunk):
                    row[[6, 13]] = action[[9, 19]]
                still = tuple(bool(np.abs(chunk[:, arm * 10 : arm * 10 + 3]).max() < 1e-3) for arm in (0, 1))
                return rows, still
    """,
    'ora/robot/yamctl.py': """
        import numpy as np

        from omni_yam.kinematics import FAST_IK, STATION, record


        class EefStateEncoder:
            def __init__(self, path):
                record({STATION: path})

            def encode(self, measured):
                state = np.zeros(20, dtype=np.float32)
                for arm in (0, 1):
                    state[arm * 10 : arm * 10 + 6] = measured[arm * 7 : arm * 7 + 6]
                    state[arm * 10 + 9] = measured[arm * 7 + 6]
                return state


        class FastIK:
            def __init__(self, controller):
                record({FAST_IK: True})
    """,
    'ora/robot/controllers.py': """
        from omni_yam.kinematics import CONTROLLER, record


        class VirtualLeaderEefController:
            def __init__(self, **settings):
                record({CONTROLLER: settings})
    """,
}


def write_checkout(root: Path) -> None:
    """Write the stand-in modules of Ora's checkout under `root`."""
    for name, source in _MODULES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        names = '\n'.join(f'{name.name} = {name.value!r}' for name in Logged)
        path.write_text(textwrap.dedent(source).lstrip().replace('{logged}', names))


def read_log(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def fake_forward_kinematics(joints: np.ndarray) -> np.ndarray:
    """The state that the stand-in checkout gives for 14 joints."""
    state = np.zeros(20, dtype=np.float32)
    for arm in (0, 1):
        state[arm * 10 : arm * 10 + 6] = joints[arm * 7 : arm * 7 + 6]
        state[arm * 10 + 9] = joints[arm * 7 + 6]
    return state
