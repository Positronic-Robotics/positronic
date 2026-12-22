"""FoveaVLA-Single behind FoveaVLA's own server, which runs in a child process from a FoveaVLA checkout."""

import logging
import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from platform_client.policy_container import WARMUP_DEADLINE_S
from positronic_model_server.serialization import deserialize, serialize
from positronic_wire import wire
from positronic_wire.roboarena import RoboarenaAddress, RoboarenaClientWire

from positronic.offboard.roboarena import HANDSHAKE_TIMEOUT_S, RoboarenaClient
from positronic.offboard.server_utils import refuse_held_port, wait_for_subprocess_ready
from positronic.offboard.spec import Model
from positronic.policy.base import Obs
from positronic.policy.codecs import ACTION
from positronic.vendors import foveavla
from positronic.vendors.foveavla import Stage, codecs

logger = logging.getLogger(__name__)

LOOPBACK = '127.0.0.1'
MEM_FRACTION_ENV = 'XLA_PYTHON_CLIENT_MEM_FRACTION'


class FoveaVLAServer:
    """FoveaVLA's ``scripts/serve.py`` for FoveaVLA-Single, in a child process that ``uv`` runs in ``root``.

    The server binds every interface at ``port``. This process reaches it on the loopback.
    """

    def __init__(self, root: Path, checkpoint: Path, port: int, mem_fraction: float):
        # The child runs in the checkout and also names it as its project, so a relative root would resolve twice.
        self.root, self.checkpoint, self.port, self.mem_fraction = root.absolute(), checkpoint, port, mem_fraction
        self._process: subprocess.Popen | None = None

    def start(self) -> None:
        refuse_held_port(self.port)
        command = ['uv', 'run', '--frozen', '--project', str(self.root), '--', 'python', 'scripts/serve.py']
        command += ['--model', 'foveavla_single', '--checkpoint', str(self.checkpoint), '--port', str(self.port)]
        # FoveaVLA's deployment guide leaves the rest of the GPU to the stereo depth stage.
        env = {**os.environ, MEM_FRACTION_ENV: str(self.mem_fraction)}
        process = self._process = subprocess.Popen(command, cwd=self.root, env=env)
        probe = RoboarenaClient(LOOPBACK, self.port)
        wait_for_subprocess_ready(
            lambda: probe.probe() is None,
            lambda: (process.poll() is not None, process.returncode),
            'FoveaVLA server',
            max_wait=WARMUP_DEADLINE_S,
        )

    def dial(self) -> wire.ClientConnection:
        """A new connection, whose first frame is the metadata of the served model."""
        return RoboarenaClientWire().dial(RoboarenaAddress(LOOPBACK, self.port), None, HANDSHAKE_TIMEOUT_S)

    def stop(self) -> None:
        if self._process is None:
            return
        self._process.terminate()
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._process = None


@dataclass
class _Session:
    """One session's connection to FoveaVLA's server, and the last valid future box that crops its next request."""

    connection: wire.ClientConnection
    box: np.ndarray | None = None
    # The request whose future box the server sends after its actions, and the count of requests sent.
    pending: str | None = None
    sent: int = 0


# FoveaVLA's ``image_tools._DROID_DIRECT_PIXEL_EPSILON``.
_PIXEL_EPSILON = 1e-3


class FoveaVLAModel(Model):
    """FoveaVLA-Single behind FoveaVLA's server. Each session has its own connection and its own last valid box.

    A failed call ends the session's connection and box, so the next call of that session starts as a first call.
    """

    def __init__(self, server: FoveaVLAServer, infer_timeout: float, meta: dict[str, Any]):
        self._server = server
        self._infer_timeout = infer_timeout
        self._meta = meta
        self._sessions: dict[str, _Session] = {}

    def _receive(self, session: _Session) -> tuple[Stage, Any]:
        """The stage of the next answer of ``session``'s pending request, and its result or error."""
        message = deserialize(session.connection.recv(timeout=self._infer_timeout))
        kind, request_id = message.get(foveavla.RESPONSE_KIND), message.get(foveavla.REQUEST_ID)
        if kind != foveavla.STAGED_INFERENCE or str(request_id) != session.pending:
            raise RuntimeError(f'FoveaVLA answered {kind} request {request_id}, not request {session.pending}')
        stage = Stage(message[foveavla.STAGE])
        return stage, message[foveavla.ERROR if stage is Stage.ERROR else foveavla.RESULT]

    @staticmethod
    def _valid_box(result: dict[str, Any]) -> np.ndarray | None:
        """The future box of ``result``, or ``None`` where FoveaVLA's DROID client finds it invalid."""
        box = np.asarray(result[foveavla.FUTURE_BOX], dtype=np.float32)
        valid = np.asarray(result.get(foveavla.FUTURE_BOX_VALID, True), dtype=bool)
        if box.shape != (4,) or valid.ndim != 0 or not valid or not np.all(np.isfinite(box)):
            return None
        if np.any((box < 0.0) | (box > 1.0)) or box[0] >= box[2] or box[1] >= box[3]:
            return None
        return box

    def _take_box(self, session: _Session) -> None:
        stage, answer = self._receive(session)
        session.pending = None
        # FoveaVLA's DROID client crops around the last valid box when the server predicts no valid one.
        match stage:
            case Stage.FUTURE_BOX if (box := self._valid_box(answer)) is not None:
                session.box = box
            case Stage.FUTURE_BOX:
                logger.warning('FoveaVLA predicted an invalid future box; the last valid box stays')
            case Stage.ERROR:
                logger.error('FoveaVLA predicted no future box; the last valid box stays: %s', answer)
            case _:
                raise RuntimeError(f'FoveaVLA answered with {stage} where it owes a future box')

    @staticmethod
    def _crop_start(requested: int, side: int, length: int, box_min: float, box_max: float) -> int:
        if side <= length:
            lower = max(0, math.ceil(box_max - side - _PIXEL_EPSILON))
            upper = min(length - side, math.floor(box_min + _PIXEL_EPSILON))
        else:
            lower, upper = length - side, 0
        if lower > upper:
            raise ValueError('No square crop holds the interaction box')
        return min(max(requested, lower), upper)

    @staticmethod
    def _crop_square(height: int, width: int, box: np.ndarray) -> tuple[int, int, int, int]:
        """The square around ``box`` in source pixels, shifted into the frame: FoveaVLA's direct-v2.2 foveal crop."""
        x1, y1, x2, y2 = box
        left, top, right, bottom = float(x1) * width, float(y1) * height, float(x2) * width, float(y2) * height
        required = max(
            2,
            math.ceil(right - _PIXEL_EPSILON) - math.floor(left + _PIXEL_EPSILON),
            math.ceil(bottom - _PIXEL_EPSILON) - math.floor(top + _PIXEL_EPSILON),
        )
        side = max(
            required, math.ceil(max(right - left, bottom - top) * foveavla.FOVEAL_CONTEXT_SCALE - _PIXEL_EPSILON)
        )
        side = min(side, min(width, height) if required <= min(width, height) else max(width, height))
        requested_left = math.floor(float(x1 + x2) * width / 2 - side / 2 + _PIXEL_EPSILON)
        requested_top = math.floor(float(y1 + y2) * height / 2 - side / 2 + _PIXEL_EPSILON)
        crop_left = FoveaVLAModel._crop_start(requested_left, side, width, left, right)
        crop_top = FoveaVLAModel._crop_start(requested_top, side, height, top, bottom)
        return crop_left, crop_top, crop_left + side, crop_top + side

    @staticmethod
    def _foveal_crop(image: np.ndarray, box: np.ndarray | None) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
        """The foveal view of ``image`` around ``box`` and its square, or the full view and no square with no box."""
        if box is None:
            return codecs.full_view(image), None
        height, width = image.shape[:2]
        left, top, right, bottom = square = FoveaVLAModel._crop_square(height, width, box)
        side = right - left
        # Black fills the part of the square outside the frame.
        canvas = np.zeros((side, side, image.shape[-1]), dtype=image.dtype)
        rows, cols = slice(max(top, 0), min(bottom, height)), slice(max(left, 0), min(right, width))
        canvas[rows.start - top : rows.stop - top, cols.start - left : cols.stop - left] = image[rows, cols]
        if side == foveavla.VIEW_SIZE:
            return canvas, square
        return cv2.resize(canvas, (foveavla.VIEW_SIZE, foveavla.VIEW_SIZE), interpolation=cv2.INTER_AREA), square

    def _infer(self, session: _Session, obs: Obs) -> list[dict[str, Any]]:
        if session.pending is not None:
            self._take_box(session)
        request = dict(obs)
        request[foveavla.FOVEAL_IMAGE], request[foveavla.CROP_BBOX] = self._foveal_crop(
            request.pop(foveavla.SOURCE_IMAGE), session.box
        )
        session.pending = str(session.sent)
        session.sent += 1
        envelope = {
            foveavla.REQUEST_KIND: foveavla.STAGED_INFERENCE,
            foveavla.REQUEST_ID: session.pending,
            foveavla.OBSERVATION: request,
        }
        session.connection.send(serialize(envelope), timeout=self._infer_timeout)
        stage, answer = self._receive(session)
        if stage is not Stage.ACTIONS:
            raise RuntimeError(f'FoveaVLA answered request {session.pending} with no actions: {answer}')
        actions = np.asarray(answer[foveavla.ACTIONS])
        if len(actions) < foveavla.EXECUTED_STEPS:
            raise ValueError(f'FoveaVLA answered {len(actions)} actions; the rig plays {foveavla.EXECUTED_STEPS}')
        return [{ACTION: action} for action in actions]

    # What FoveaVLA's DROID client requires of the server it drives as FoveaVLA-Single, as msgpack carries it.
    _SINGLE_METADATA = {
        'droid_exterior_views': ['physical_left'],
        'future_bbox_views': ['physical_left'],
        'action_space': 'joint_position',
        'requires_wrist_camera': False,
        'foveal_context_format': 'direct_v2.2.0',
        'foveal_context_scale': foveavla.FOVEAL_CONTEXT_SCALE,
        'future_bbox_horizon': foveavla.EXECUTED_STEPS,
        'requires_metric_depth': True,
        'requires_fast_foundation_stereo_pair': True,
        'fast_foundation_online_input_contract': 'rectified_rgb_pair_fx_baseline_and_direct_roi_crop_v1',
        'fast_foundation_input_resolution': list(foveavla.STEREO_SIZE),
    }
    # The metadata of FoveaVLA's server that names the model and the depth stage it serves.
    _SHOWN_METADATA = ('model_name', 'fast_foundation_repository_commit', 'fast_foundation_checkpoint_sha256')

    def _open(self) -> _Session:
        connection = self._server.dial()
        try:
            metadata = deserialize(connection.recv(timeout=self._infer_timeout))
            if wrong := [name for name, value in self._SINGLE_METADATA.items() if metadata.get(name) != value]:
                raise ValueError(
                    f'The FoveaVLA server does not serve FoveaVLA-Single as its DROID client needs: {wrong}'
                )
        except BaseException:
            connection.close()
            raise
        self._meta.update({name: metadata[name] for name in self._SHOWN_METADATA})
        return _Session(connection)

    def __call__(self, obs: Obs, *, session_id: str) -> list[dict[str, Any]]:
        if session_id not in self._sessions:
            self._sessions[session_id] = self._open()
        try:
            return self._infer(self._sessions[session_id], obs)
        except Exception:
            self.end_session(session_id)
            raise

    def end_session(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session is not None:
            session.connection.close()

    def meta(self) -> dict[str, Any]:
        return self._meta

    def close(self) -> None:
        for session_id in list(self._sessions):
            self.end_session(session_id)
        self._server.stop()
