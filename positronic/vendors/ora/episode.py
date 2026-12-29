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
# Ora sends an array as a mapping with this key, beside `Field.DATA`, `Field.DTYPE` and `Field.SHAPE`.
NDARRAY_MARKER = '__ndarray__'
# The value of `Field.IMAGE_ENCODING` for JPEG frames.
JPEG_ENCODING = 'jpeg'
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
    """The message types of Ora's wire that this package sends or reads."""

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


class Field(StrEnum):
    """The fields of Ora's wire that this package sends or reads."""

    PROTOCOL_VERSION = 'protocol_version'
    TYPE = 'type'
    SESSION_ID = 'session_id'
    # The hello.
    CHECKPOINT_SHA256 = 'checkpoint_sha256'
    CAMERA_KEYS = 'camera_keys'
    CAMERA_SHAPES = 'camera_shapes'
    MAX_IMAGE_TOKENS = 'max_image_tokens'
    STATE_DIM = 'state_dim'
    ACTION_HORIZON = 'action_horizon'
    ACTION_DIM = 'action_dim'
    ACTION_SPACE_ID = 'action_space_id'
    DECODE_OPTIONS_OVERRIDE = 'decode_options_override'
    # The start of an episode.
    PROMPT = 'prompt'
    ROBOT_ID = 'robot_id'
    # An observation, and the replies to it.
    OBSERVATION_SEQ = 'observation_seq'
    CAPTURE_TIME_NS = 'capture_time_ns'
    DEADLINE_BUDGET_MS = 'deadline_budget_ms'
    IMAGES = 'images'
    IMAGE_ENCODING = 'image_encoding'
    STATE = 'state'
    MANUAL = 'manual'
    STATUS = 'status'
    ACTIONS = 'actions'
    TIMING = 'timing'
    TEXT = 'text'
    REASON = 'reason'
    # A chat about an observation.
    OBSERVATION = 'observation'
    # An error.
    CODE = 'code'
    MESSAGE = 'message'
    # An array.
    DATA = 'data'
    DTYPE = 'dtype'
    SHAPE = 'shape'


@dataclass(frozen=True)
class Sampling:
    """The decode settings that go with each observation, in the fields of Ora's wire."""

    text_temperature: float
    text_top_k: int
    action_temperature: float
    action_top_k: int


def _unpack(mapping: dict[str, Any]) -> Any:
    if mapping.get(NDARRAY_MARKER) is True:
        return np.frombuffer(mapping[Field.DATA], dtype=mapping[Field.DTYPE]).reshape(mapping[Field.SHAPE]).copy()
    return mapping


def _decode(frame: bytes) -> dict[str, Any]:
    return msgpack.unpackb(frame, object_hook=_unpack, raw=False)


def server_hello(url: str, timeout_s: float) -> dict[str, Any]:
    """The hello of the Ora server at `url`. It opens no episode."""
    with connect(url, max_size=None, compression=None, open_timeout=timeout_s) as probe:
        return _decode(probe.recv(timeout=timeout_s))


class OraError(RuntimeError):
    """The Ora server refused a message or failed."""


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
        # The turns that Ora answered with text: its reasoning and its replies to a new prompt.
        self.text_turns = 0

    def _start(self, prompt: str) -> None:
        hello = self._receive()
        if hello[Field.TYPE] != MessageType.SERVER_HELLO:
            raise OraError(f'Expected {MessageType.SERVER_HELLO}, got {hello[Field.TYPE]}')
        if tuple(hello[Field.CAMERA_KEYS]) != CAMERA_KEYS:
            raise OraError(f'The server reads the cameras {hello[Field.CAMERA_KEYS]}, not {list(CAMERA_KEYS)}')
        shape = (hello[Field.ACTION_HORIZON], hello[Field.ACTION_DIM])
        if hello[Field.STATE_DIM] != STATE_DIM or shape != ACTION_SHAPE:
            raise OraError(f'The server has a state of {hello[Field.STATE_DIM]} and chunks of {shape}')
        if not hello.get(Field.DECODE_OPTIONS_OVERRIDE):
            raise OraError('The server takes no decode settings per observation')
        shapes = [[height, width, 3] for height, width in self._camera_shapes]
        start = {Field.PROMPT: prompt, Field.ROBOT_ID: ROBOT_ID, Field.ACTION_SPACE_ID: hello[Field.ACTION_SPACE_ID]}
        if hello.get(Field.MAX_IMAGE_TOKENS) is not None:
            start[Field.CAMERA_SHAPES] = shapes
        elif [list(fixed) for fixed in hello[Field.CAMERA_SHAPES]] != shapes:
            raise OraError(f'The server takes only the camera shapes {hello[Field.CAMERA_SHAPES]}, not {shapes}')
        self._send(MessageType.START_EPISODE, start)
        self._until(MessageType.EPISODE_STARTED)

    def _message(self, kind: MessageType, fields: dict[str, Any]) -> dict[str, Any]:
        return {
            Field.PROTOCOL_VERSION: PROTOCOL_VERSION,
            Field.TYPE: kind.value,
            Field.SESSION_ID: self._session_id,
            **fields,
        }

    @staticmethod
    def _pack(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            return {
                NDARRAY_MARKER: True,
                Field.DATA: array.tobytes(),
                Field.DTYPE: array.dtype.str,
                Field.SHAPE: list(array.shape),
            }
        raise TypeError(f"Ora's wire carries no {type(value).__name__}")

    def _send(self, kind: MessageType, fields: dict[str, Any]) -> None:
        self._socket.send(msgpack.packb(self._message(kind, fields), default=self._pack, use_bin_type=True))

    def _receive(self) -> dict[str, Any]:
        return _decode(self._socket.recv(timeout=REPLY_TIMEOUT_S))

    def _until(self, *kinds: MessageType) -> list[dict[str, Any]]:
        """The messages up to and with the first of `kinds`. Raise `OraError` on an error or a refused observation."""
        messages = []
        while True:
            message = self._receive()
            messages.append(message)
            kind = message[Field.TYPE]
            if kind == MessageType.ERROR:
                raise OraError(f'{message.get(Field.CODE)}: {message.get(Field.MESSAGE)}')
            if kind == MessageType.OBSERVATION_STATUS and message[Field.STATUS] in self._REFUSED_STATUSES:
                sequence, status = message[Field.OBSERVATION_SEQ], message[Field.STATUS]
                raise OraError(f'The server refused observation {sequence}: {status}')
            if kind in kinds:
                return messages

    def _observation(self, images: list[np.ndarray], state: np.ndarray) -> dict[str, Any]:
        """The fields of one observation, with the next sequence number."""
        shapes = tuple(image.shape[:2] for image in images)
        if shapes != self._camera_shapes:
            raise ValueError(f'The frames have the shapes {shapes}, not {self._camera_shapes}')
        self._sequence += 1
        return {
            Field.OBSERVATION_SEQ: self._sequence,
            Field.CAPTURE_TIME_NS: time.time_ns(),
            Field.DEADLINE_BUDGET_MS: DEADLINE_BUDGET_MS,
            Field.IMAGES: [pillow_jpeg(np.ascontiguousarray(image), JPEG_QUALITY) for image in images],
            Field.IMAGE_ENCODING: JPEG_ENCODING,
            Field.STATE: np.asarray(state, dtype=np.float32),
            Field.MANUAL: True,
            **self._sampling,
        }

    def act(self, images: list[np.ndarray], state: np.ndarray) -> np.ndarray | None:
        """The action chunk for the frames and the 20-D state, or `None` when Ora ends the episode as done.

        A turn that Ora routes to text sends the same frames and state again, as Ora's client does.
        """
        for _ in range(MAX_REASONING_TURNS + 1):
            self._send(MessageType.OBSERVATION, self._observation(images, state))
            messages = self._until(MessageType.ACTION_CHUNK, MessageType.TEXT_DONE, MessageType.EPISODE_CLOSED)
            last = messages[-1]
            if last[Field.TYPE] == MessageType.ACTION_CHUNK:
                actions = np.asarray(last[Field.ACTIONS], dtype=np.float32)
                if actions.shape != ACTION_SHAPE:
                    raise OraError(f'Expected a chunk of {ACTION_SHAPE}, got {actions.shape}')
                logger.debug('Ora chunk %d: %s', last[Field.OBSERVATION_SEQ], last.get(Field.TIMING))
                return actions
            if last[Field.TYPE] == MessageType.EPISODE_CLOSED:
                logger.info('Ora ended the episode: %s', last.get(Field.REASON))
                self.ended = True
                return None
            reasoning = ''.join(m[Field.TEXT] for m in messages if m[Field.TYPE] == MessageType.TEXT_DELTA)
            logger.info('Ora reasoning: %s', reasoning.strip())
            self.text_turns += 1
        raise OraError(f'No action chunk after {MAX_REASONING_TURNS} reasoning turns')

    def update_prompt(self, prompt: str, images: list[np.ndarray], state: np.ndarray) -> None:
        """Tell Ora the new prompt in a chat about the frames, as Ora's suite relays a task's new prompt."""
        observation = self._message(MessageType.OBSERVATION, self._observation(images, state))
        self._send(MessageType.USER_CHAT, {Field.TEXT: prompt, Field.OBSERVATION: observation})
        self._until(MessageType.TEXT_DONE)
        self.text_turns += 1
        self.prompt = prompt

    def close(self) -> None:
        """Close the episode on the server, if Ora has not, and the WebSocket."""
        try:
            if not self.ended:
                self._send(MessageType.CLOSE_EPISODE, {})
                self._until(MessageType.EPISODE_CLOSED)
                self.ended = True
        finally:
            self._socket.close()
