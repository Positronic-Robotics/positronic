"""The wire of Optimist's policy server: one WebSocket of msgpack frames, as Optimist's `websocket_policy_server.py`
serves it.

The server sends its metadata first. Each request is one observation, and each answer is one mapping, or a text frame
with a traceback when the server fails. The names are those of Optimist's `yam_inputs.py`, `yam_policy.py` and
`prompt_style.py`.
"""

from enum import StrEnum
from typing import Any, Literal

import numpy as np
from positronic_model_server.serialization import deserialize, serialize
from pydantic import BaseModel, ConfigDict, field_validator
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection, connect

# The version of the history contract that the requests follow.
HISTORY_CONTRACT_VERSION = 2
# The prompt style of the Now/Next steps, as a server publishes it (`NOW_NEXT_FLORA_V2.published`).
NOW_NEXT_FLORA_V2 = {
    'episode_prompt': 'now_next',
    'latent_prompts': 'now_next',
    'experts_read': 'now_next',
    'step_vocabulary': 'flora_v2',
}
# The state that the requests carry: the gripper poses of both arms.
BIMANUAL_EEF = 'bimanual_eef'
# Each chunk holds 90 actions of 20 values, at 30 Hz.
ACTION_SHAPE = (90, 20)
FPS = 30.0
OPEN_TIMEOUT_S = 30.0
# The first request after a start compiles the model, which takes minutes.
REPLY_TIMEOUT_S = 1800.0


class Field(StrEnum):
    """The request and answer fields of Optimist's wire that this package sends or reads."""

    COMPOSITE = 'observation/composite_rgb'
    HISTORY_COMPOSITE = 'observation/history/composite_rgb'
    STATE = 'observation/state'
    STATE_HISTORY = 'observation/state_history'
    STATE_HISTORY_LAGS = 'observation/state_history_lag_seconds'
    STATE_HISTORY_IS_PAD = 'observation/state_history_is_pad'
    HISTORY_CONTRACT_VERSION = 'observation/expert_history_contract_version'
    PROMPT = 'prompt'
    ACTIONS = 'actions'
    POLICY_TIMING = 'policy_timing'


class StateHistory(BaseModel):
    """The state history segment of the history contract: the lags of its rows, oldest first, read at the nearest
    sample."""

    model_config = ConfigDict(extra='ignore', frozen=True)

    kind: Literal['state']
    row_seconds_before_now: tuple[float, ...]
    row_order: Literal['oldest_first']
    sampler: Literal['nearest']

    @field_validator('row_seconds_before_now')
    @classmethod
    def _oldest_first(cls, lags: tuple[float, ...]) -> tuple[float, ...]:
        if not lags or min(lags) <= 0 or list(lags) != sorted(lags, reverse=True):
            raise ValueError(f'The lags must be positive and oldest first, got {lags}')
        return lags


class HistoryContract(BaseModel):
    """The history that the server's experts read: a state history, and no action history."""

    model_config = ConfigDict(extra='ignore', frozen=True)

    version: Literal[2]
    segments: tuple[StateHistory]


class ServerMetadata(BaseModel):
    """The metadata of a server that this package can serve: Now/Next prompts, gripper poses in and out, camera crops
    of the tile's aspect, and a state history."""

    model_config = ConfigDict(extra='ignore', frozen=True)

    prompt_style: dict[str, str]
    state_inputs: tuple[str, ...]
    camera_crop_geometry: Literal['tile_aspect']
    expert_history_contract: HistoryContract
    # A server whose experts give joint targets names them here; this package reads gripper poses only.
    action_outputs: None = None

    @field_validator('prompt_style')
    @classmethod
    def _now_next(cls, style: dict[str, str]) -> dict[str, str]:
        if style != NOW_NEXT_FLORA_V2:
            raise ValueError(f'The server reads the prompt style {style}, not the Now/Next style {NOW_NEXT_FLORA_V2}')
        return style

    @field_validator('state_inputs')
    @classmethod
    def _gripper_poses(cls, inputs: tuple[str, ...]) -> tuple[str, ...]:
        if BIMANUAL_EEF not in inputs:
            raise ValueError(f'The server reads {inputs}, not {BIMANUAL_EEF!r}')
        return inputs

    @property
    def state_lags(self) -> tuple[float, ...]:
        """The lags of the state history rows, in seconds, oldest first."""
        return self.expert_history_contract.segments[0].row_seconds_before_now


class OptimistError(RuntimeError):
    """The Optimist server refused a request or failed."""


def server_metadata(url: str, timeout_s: float) -> ServerMetadata:
    """The metadata of the Optimist server at `url`."""
    with connect(url, max_size=None, compression=None, open_timeout=timeout_s) as probe:
        return ServerMetadata.model_validate(deserialize(probe.recv(timeout=timeout_s)))


class OptimistServer:
    """Optimist's policy server at `url`, over one WebSocket that this object opens again after the server closes it.

    The server closes the WebSocket after a failed request. The next request opens a new one.
    """

    def __init__(self, url: str):
        self._url = url
        self._socket: ClientConnection | None = None
        self.metadata = server_metadata(url, OPEN_TIMEOUT_S)

    def _open(self) -> ClientConnection:
        socket = connect(self._url, max_size=None, compression=None, open_timeout=OPEN_TIMEOUT_S)
        try:
            metadata = ServerMetadata.model_validate(deserialize(socket.recv(timeout=OPEN_TIMEOUT_S)))
        except BaseException:
            socket.close()
            raise
        if metadata != self.metadata:
            socket.close()
            raise OptimistError(f'The server changed its metadata from {self.metadata} to {metadata}')
        return socket

    def infer(self, request: dict[str, Any]) -> np.ndarray:
        """The action chunk for `request`, as Optimist's absolute gripper poses."""
        if self._socket is None:
            self._socket = self._open()
        try:
            self._socket.send(serialize(request))
            reply = self._socket.recv(timeout=REPLY_TIMEOUT_S)
        except (ConnectionClosed, TimeoutError):
            self.close()
            raise
        if isinstance(reply, str):
            self.close()
            raise OptimistError(reply)
        actions = np.asarray(deserialize(reply)[Field.ACTIONS], dtype=np.float64)
        if actions.shape != ACTION_SHAPE or not np.isfinite(actions).all():
            raise OptimistError(f'Expected a finite chunk of {ACTION_SHAPE}, got {actions.shape}')
        return actions

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None
