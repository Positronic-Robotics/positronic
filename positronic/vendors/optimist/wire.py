"""The wire of Optimist's policy server: one WebSocket of msgpack frames, as Optimist's `websocket_policy_server.py`
serves it.

The server sends its metadata first. Each request is one observation, and each answer is one mapping, or a text frame
with a traceback when the server fails. The names are those of Optimist's `yam_inputs.py`, `yam_policy.py` and
`prompt_style.py`.
"""

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np
from positronic_model_server.serialization import deserialize, serialize
from pydantic import BaseModel, ConfigDict, field_validator
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection, connect

from positronic import geom

logger = logging.getLogger(__name__)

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
# The state, and each row of the state history, holds per arm, left first: the grasp-point position, the xyzw
# quaternion of the gripper axes, and the opening (1 = open) (`yam_kinematics.joints_to_bimanual_eef`).
ARM_STATE_WIDTH = 8
# Each chunk holds 90 actions of 20 values, at 30 Hz.
ACTION_SHAPE = (90, 20)
FPS = 30.0
# The start of the text frame of a server that runs a request of another client. The server computed nothing for this
# request, and the connection stays open (`websocket_client_policy.BUSY_ERROR_PREFIX`).
BUSY_PREFIX = 'Server busy:'
# The wait before each new try of a request that a busy server refused.
BUSY_WAIT_S = 0.5


def bimanual_state(arms: Sequence[tuple[geom.Transform3D, float]]) -> np.ndarray:
    """The state of the gripper pose and the opening of each arm, left first."""
    rows = [np.concatenate([pose.translation, pose.rotation.as_quat_xyzw, [opening]]) for pose, opening in arms]
    return np.concatenate(rows).astype(np.float32)


def arm_states(state: np.ndarray) -> list[tuple[geom.Transform3D, float]]:
    """The gripper pose and the opening of each arm in `state`, left first."""
    rows = np.asarray(state, dtype=np.float64).reshape(-1, ARM_STATE_WIDTH)
    return [(geom.Transform3D(row[:3], geom.Rotation.from_quat_xyzw(row[3:7])), float(row[7])) for row in rows]


def state_between(earlier: np.ndarray, later: np.ndarray, fraction: float) -> np.ndarray:
    """The state at `fraction` of the way from `earlier` to `later`: linear for the position and the opening, and on
    the shorter arc for the rotation."""
    arms = [
        (pose.interpolate(later_pose, fraction), opening + fraction * (later_opening - opening))
        for (pose, opening), (later_pose, later_opening) in zip(arm_states(earlier), arm_states(later), strict=True)
    ]
    return bimanual_state(arms)


def grasp_points(state: np.ndarray) -> np.ndarray:
    """The grasp-point position of each arm in `state`, one row per arm."""
    return state.reshape(-1, ARM_STATE_WIDTH)[:, :3]


def task_text(task: str) -> str:
    """The words of `task` with single spaces, as a prompt holds them. A task graph files its task by this text."""
    return ' '.join(task.split())


def now_next_prompt(now: str, next_step: str | None) -> str:
    """`Now: <now>.`, and `Next: <next_step>.` unless `now` is the last step (`prompt_style.now_next_prompt`)."""
    parts = [f'Now: {now.rstrip(".")}.']
    if next_step is not None:
        parts.append(f'Next: {next_step.rstrip(".")}.')
    return ' '.join(parts)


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


class StateHistory(BaseModel):
    """The state history segment of the history contract: the lags of its rows, oldest first. The `nearest` sampler
    reads the nearest tick of a client that ticks much faster than the lags."""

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

    version: int
    segments: tuple[StateHistory]

    @field_validator('version')
    @classmethod
    def _version(cls, version: int) -> int:
        if version != HISTORY_CONTRACT_VERSION:
            raise ValueError(f'The server reads the history contract {version}, not {HISTORY_CONTRACT_VERSION}')
        return version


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


def _read_metadata(socket: ClientConnection, timeout_s: float) -> ServerMetadata:
    """The metadata that the server sends first on `socket`, or the text that it sends in its place."""
    frame = socket.recv(timeout=timeout_s)
    if isinstance(frame, str):
        raise OptimistError(frame)
    return ServerMetadata.model_validate(deserialize(frame))


def server_metadata(url: str, timeout_s: float) -> ServerMetadata:
    """The metadata of the Optimist server at `url`."""
    with connect(url, max_size=None, compression=None, open_timeout=timeout_s) as probe:
        return _read_metadata(probe, timeout_s)


@dataclass(frozen=True)
class Timeouts:
    """How long the transport waits, in seconds: to open a WebSocket and read the metadata, for the reply to a request,
    for the reply to the first request after a start, which compiles the model and takes minutes, and for a busy
    server, which runs the request of another client, before the request fails."""

    open_s: float = 30.0
    reply_s: float = 60.0
    compile_s: float = 1800.0
    busy_s: float = 10.0


class OptimistServer:
    """Optimist's policy server at `url`, over one WebSocket that this object opens again after the server closes it.

    The server closes the WebSocket after a failed request. The next request opens a new one. A busy server keeps the
    WebSocket open, and gets the request again.
    """

    def __init__(self, url: str, timeouts: Timeouts):
        self._url = url
        self._timeouts = timeouts
        self._socket: ClientConnection | None = None
        self.metadata = server_metadata(url, timeouts.open_s)

    def _open(self) -> ClientConnection:
        socket = connect(self._url, max_size=None, compression=None, open_timeout=self._timeouts.open_s)
        try:
            metadata = _read_metadata(socket, self._timeouts.open_s)
        except BaseException:
            socket.close()
            raise
        if metadata != self.metadata:
            socket.close()
            raise OptimistError(f'The server changed its metadata from {self.metadata} to {metadata}')
        return socket

    def _send(self, data: bytes) -> ClientConnection:
        """Send `data`, and give the socket that sent it. The server computed nothing on a socket that it closed since
        the last request, so a new socket sends `data` again."""
        if self._socket is not None:
            try:
                self._socket.send(data)
                return self._socket
            except ConnectionClosed:
                logger.info('The Optimist server closed the connection since the last request; opening a new one')
                self.close()
        self._socket = self._open()
        self._socket.send(data)
        return self._socket

    def _round_trip(self, data: bytes, timeout_s: float) -> bytes | str:
        try:
            return self._send(data).recv(timeout=timeout_s)
        except (ConnectionClosed, TimeoutError):
            self.close()
            raise

    def infer(self, request: dict[str, Any]) -> np.ndarray:
        """The action chunk for `request`, as Optimist's absolute gripper poses."""
        return self._infer(request, self._timeouts.reply_s)

    def warm(self, request: dict[str, Any]) -> np.ndarray:
        """The action chunk for the first request after a start, which compiles the model."""
        return self._infer(request, self._timeouts.compile_s)

    def _infer(self, request: dict[str, Any], timeout_s: float) -> np.ndarray:
        """Each try waits `timeout_s` for the reply."""
        data = serialize(request)
        reply = self._round_trip(data, timeout_s)
        busy_until = time.monotonic() + self._timeouts.busy_s
        while isinstance(reply, str) and reply.startswith(BUSY_PREFIX) and time.monotonic() < busy_until:
            logger.info('The Optimist server runs another request; it gets this one again in %.1f s', BUSY_WAIT_S)
            time.sleep(BUSY_WAIT_S)
            reply = self._round_trip(data, timeout_s)
        if isinstance(reply, str):
            if not reply.startswith(BUSY_PREFIX):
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
