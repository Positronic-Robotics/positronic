"""One episode of an Ora model server, over Ora's streaming protocol version 6.

One WebSocket carries one episode, in binary MsgPack frames. The message types and fields are those of
`ora/robot/protocol.py` in Ora's repository, and the exchange follows Ora's own client, `ora/robot/client.py`, and
its playground suite, `ora/playground/suite.py`.
"""

import logging
import time
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

import msgpack
import numpy as np
from positronic_model_server.serialization import pillow_jpeg
from websockets.sync.client import ClientConnection, connect

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 6
# Ora sends an array as a mapping with this key, beside its bytes, dtype and shape.
NDARRAY_MARKER = '__ndarray__'
# The camera order of the model frames: the top view, then the left and the right wrist.
CAMERA_KEYS = ('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb')
# Per arm, the grasp-site position, its Rot6D and the gripper (1 = closed); left arm first.
STATE_DIM = 20
# Each chunk holds 5 actions of the state's layout, at 30 Hz.
ACTION_SHAPE = (5, STATE_DIM)
# Every Ora preset sends its model frames as JPEG at this quality (`ora/playground/presets.py`).
JPEG_QUALITY = 85
# Ora's client follows this many reasoning turns of one observation, waits this long for a connection, and this long
# for a reply.
MAX_REASONING_TURNS = 8
OPEN_TIMEOUT_S = 30.0
REPLY_TIMEOUT_S = 300.0
# The budget that Ora's suite sends with each observation. The SGLang server does not read it.
DEADLINE_BUDGET_MS = 2000.0
ROBOT_ID = 'positronic'


class MessageType(StrEnum):
    """The message types that this client sends or reads."""

    SERVER_HELLO = 'server_hello'
    START_EPISODE = 'start_episode'
    EPISODE_STARTED = 'episode_started'
    OBSERVATION = 'observation'
    OBSERVATION_STATUS = 'observation_status'
    USER_CHAT = 'user_chat'
    TEXT_DELTA = 'text_delta'
    TEXT_DONE = 'text_done'
    ACTION_CHUNK = 'action_chunk'
    CLOSE_EPISODE = 'close_episode'
    EPISODE_CLOSED = 'episode_closed'
    ERROR = 'error'


@dataclass(frozen=True)
class Sampling:
    """The decode settings that go with each observation, in the fields of Ora's wire."""

    text_temperature: float
    text_top_k: int
    action_temperature: float
    action_top_k: int


def _pack(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return {NDARRAY_MARKER: True, 'data': array.tobytes(), 'dtype': array.dtype.str, 'shape': list(array.shape)}
    raise TypeError(f"Ora's wire carries no {type(value).__name__}")


def _unpack(mapping: dict[str, Any]) -> Any:
    if mapping.get(NDARRAY_MARKER) is True:
        return np.frombuffer(mapping['data'], dtype=np.dtype(mapping['dtype'])).reshape(mapping['shape']).copy()
    return mapping


class OraError(RuntimeError):
    """The Ora server refused a message or failed."""


def _decode(frame: bytes) -> dict[str, Any]:
    return msgpack.unpackb(frame, object_hook=_unpack, raw=False)


def server_hello(url: str, timeout_s: float) -> dict[str, Any]:
    """The hello of the Ora server at `url`. It opens no episode."""
    with connect(url, max_size=None, compression=None, open_timeout=timeout_s) as probe:
        return _decode(probe.recv(timeout=timeout_s))


class OraEpisode:
    """One episode of an Ora model server: its WebSocket, the prompt it holds, and the sequence of its observations.

    Each frame goes as JPEG at Ora's quality, in Ora's camera order, at the size of `camera_shapes` (height, width).
    The episode declares those sizes to a server that takes sizes per episode, and refuses a server whose fixed sizes
    differ. Each observation is manual, as Ora's suite sends it, so a chat about a new prompt does not pause it.
    `ended` is true once Ora ends the episode as done, or once `close` closes it.
    """

    # The statuses of an observation that the server does not act on.
    _REFUSED_STATUSES = ('rejected', 'stale')

    def __init__(
        self, url: str, session_id: str, prompt: str, camera_shapes: tuple[tuple[int, int], ...], sampling: Sampling
    ):
        self._session_id = session_id
        self._sampling = asdict(sampling)
        self._camera_shapes = tuple(camera_shapes)
        self._sequence = 0
        self._socket: ClientConnection = connect(url, max_size=None, compression=None, open_timeout=OPEN_TIMEOUT_S)
        try:
            self._start(prompt)
        except BaseException:
            self._socket.close()
            raise
        self.prompt = prompt
        self.ended = False

    def _start(self, prompt: str) -> None:
        hello = self._receive()
        if hello['type'] != MessageType.SERVER_HELLO:
            raise OraError(f'Expected {MessageType.SERVER_HELLO}, got {hello["type"]}')
        if tuple(hello['camera_keys']) != CAMERA_KEYS:
            raise OraError(f'The server reads the cameras {hello["camera_keys"]}, not {list(CAMERA_KEYS)}')
        shape = (hello['action_horizon'], hello['action_dim'])
        if hello['state_dim'] != STATE_DIM or shape != ACTION_SHAPE:
            raise OraError(f'The server has a state of {hello["state_dim"]} and chunks of {shape}')
        if not hello.get('decode_options_override'):
            raise OraError('The server takes no decode settings per observation')
        shapes = [[height, width, 3] for height, width in self._camera_shapes]
        declared = {}
        if hello.get('max_image_tokens') is not None:
            declared['camera_shapes'] = shapes
        elif [list(fixed) for fixed in hello['camera_shapes']] != shapes:
            raise OraError(f'The server takes only the camera shapes {hello["camera_shapes"]}, not {shapes}')
        self._send(
            MessageType.START_EPISODE,
            prompt=prompt,
            robot_id=ROBOT_ID,
            action_space_id=hello['action_space_id'],
            **declared,
        )
        self._until(MessageType.EPISODE_STARTED)

    def _send(self, kind: MessageType, **fields: Any) -> None:
        message = {'protocol_version': PROTOCOL_VERSION, 'type': kind.value, 'session_id': self._session_id, **fields}
        self._socket.send(msgpack.packb(message, default=_pack, use_bin_type=True))

    def _receive(self) -> dict[str, Any]:
        return _decode(self._socket.recv(timeout=REPLY_TIMEOUT_S))

    def _until(self, *kinds: MessageType) -> list[dict[str, Any]]:
        """The messages up to and with the first of `kinds`. Raise `OraError` on an error or a refused observation."""
        messages = []
        while True:
            message = self._receive()
            messages.append(message)
            if message['type'] == MessageType.ERROR:
                raise OraError(f'{message.get("code")}: {message.get("message")}')
            if message['type'] == MessageType.OBSERVATION_STATUS and message['status'] in self._REFUSED_STATUSES:
                raise OraError(f'The server refused observation {message["observation_seq"]}: {message["status"]}')
            if message['type'] in kinds:
                return messages

    def _observation(self, images: list[np.ndarray], state: np.ndarray) -> dict[str, Any]:
        """The fields of one observation, with the next sequence number."""
        shapes = tuple(image.shape[:2] for image in images)
        if shapes != self._camera_shapes:
            raise ValueError(f'The frames have the shapes {shapes}, not {self._camera_shapes}')
        self._sequence += 1
        return {
            'observation_seq': self._sequence,
            'capture_time_ns': time.time_ns(),
            'deadline_budget_ms': DEADLINE_BUDGET_MS,
            'images': [pillow_jpeg(np.ascontiguousarray(image), JPEG_QUALITY) for image in images],
            'image_encoding': 'jpeg',
            'state': np.asarray(state, dtype=np.float32),
            'manual': True,
            **self._sampling,
        }

    def act(self, images: list[np.ndarray], state: np.ndarray) -> np.ndarray | None:
        """The action chunk for the frames and the 20-D state, or `None` when Ora ends the episode as done.

        A turn that Ora routes to text sends the same frames and state again, as Ora's client does.
        """
        for _ in range(MAX_REASONING_TURNS + 1):
            self._send(MessageType.OBSERVATION, **self._observation(images, state))
            messages = self._until(MessageType.ACTION_CHUNK, MessageType.TEXT_DONE, MessageType.EPISODE_CLOSED)
            last = messages[-1]
            if last['type'] == MessageType.ACTION_CHUNK:
                actions = np.asarray(last['actions'], dtype=np.float32)
                if actions.shape != ACTION_SHAPE:
                    raise OraError(f'Expected a chunk of {ACTION_SHAPE}, got {actions.shape}')
                logger.debug('Ora chunk %d: %s', last['observation_seq'], last.get('timing'))
                return actions
            if last['type'] == MessageType.EPISODE_CLOSED:
                logger.info('Ora ended the episode: %s', last.get('reason'))
                self.ended = True
                return None
            reasoning = ''.join(m['text'] for m in messages if m['type'] == MessageType.TEXT_DELTA)
            logger.info('Ora reasoning: %s', reasoning.strip())
        raise OraError(f'No action chunk after {MAX_REASONING_TURNS} reasoning turns')

    def update_prompt(self, prompt: str, images: list[np.ndarray], state: np.ndarray) -> None:
        """Tell Ora the new prompt in a chat about the frames, as Ora's suite relays a task's new prompt."""
        observation = {
            'protocol_version': PROTOCOL_VERSION,
            'type': MessageType.OBSERVATION.value,
            'session_id': self._session_id,
            **self._observation(images, state),
        }
        self._send(MessageType.USER_CHAT, text=prompt, observation=observation)
        self._until(MessageType.TEXT_DONE)
        self.prompt = prompt

    def close(self) -> None:
        """Close the episode on the server, if Ora has not, and the WebSocket."""
        try:
            if not self.ended:
                self._send(MessageType.CLOSE_EPISODE)
                self._until(MessageType.EPISODE_CLOSED)
                self.ended = True
        finally:
            self._socket.close()
