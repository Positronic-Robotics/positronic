"""Serve Ora of Amazon FAR over positronic's session protocol.

This server reaches Ora's own model server at a URL, and runs Ora's kinematics as `backend.py` in a child process.
Each session is one Ora episode. A session can name a rig other than the default of its command, for example `?rig=yam`.

Usage
  python -m positronic.vendors.ora.server abc_sim --model.url=ws://127.0.0.1:18060 \
      --model.ora_python=<Ora>/envs/sglang/.venv/bin/python --model.ora_root=<Ora>
"""

import logging
import math
import os
import socket
import statistics
import subprocess
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import configuronic as cfn
import numpy as np
from eval_vocabulary.episode import PolicyEnd
from platform_client.policy_container import WARMUP_DEADLINE_S
from websockets.exceptions import WebSocketException

from pimm.logging import init_logging
from positronic import keys
from positronic.drivers.roboarm.models import YAM_JOINTS
from positronic.offboard.server import serve
from positronic.offboard.server_utils import wait_for_subprocess_ready, warmup
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy import Sequential
from positronic.policy import keys as policy_keys
from positronic.policy.base import Obs
from positronic.policy.codecs import ACTION, ResizeMode, TransformImages
from positronic.policy.processors import ChunkedSchedule, ConstantDuration, EndOnField, TrajectoryPlayer
from positronic.vendors import ora
from positronic.vendors.ora import codecs
from positronic.vendors.ora.episode import ACTION_SHAPE, Field, OraEpisode, server_hello
from positronic.vendors.ora.kinematics import ARM_JOINTS, BACKEND_SCRIPT, Kinematics

logger = logging.getLogger(__name__)

LEFT_ACTION = keys.arm_channel(ACTION, keys.LEFT_ARM)
RIGHT_ACTION = keys.arm_channel(ACTION, keys.RIGHT_ARM)


def _commands(rows: np.ndarray) -> list[dict[str, Any]]:
    """One joint command and one grip target for each arm, from each row of 14 joint targets."""
    return [{LEFT_ACTION: row[:7], RIGHT_ACTION: row[7:]} for row in rows]


# The row that ends the run, after Ora ends its episode as done.
END_ROW = {policy_keys.END: PolicyEnd.COMPLETE.value}


# Each chunk plays at Ora's 30 Hz, at the full speed.
CHUNK_SEC = ACTION_SHAPE[0] / codecs.FPS
# The lowest playback speed of Ora's chunk player (`ora/playground/server.py`).
MIN_SPEED = 0.25


class _Episode:
    """One session: its Ora episode, its kinematics, the joint targets that its next chunk starts from, its playback
    speed, and the answer of its rig after Ora's done."""

    class _Pace:
        """The playback speed of one session, which starts at 1.

        A call is late when its round trip outlasts the chunk that played while it ran. After `LATE_CHUNKS` late calls
        in a row, the speed drops to what the median round trip of those calls keeps up with, as Ora's station sets it.
        The speed does not rise again in the session.
        """

        # Ora's station slows its playback after this many late chunks in a row, to the speed that their round trip
        # keeps up with, with this spare, in steps of this size (`ora/playground/server.py`).
        LATE_CHUNKS = 3
        SPEED_SPARE = 1.1
        SPEED_STEP = 0.05

        def __init__(self):
            self.speed = 1.0
            self._lates: list[float] = []

        def update(self, elapsed: Sequence[float]) -> None:
            """Count the round trips `elapsed` in seconds, oldest first."""
            for seconds in elapsed:
                if seconds <= CHUNK_SEC / self.speed:
                    self._lates = []
                    continue
                self._lates.append(seconds)
                if len(self._lates) < self.LATE_CHUNKS:
                    continue
                round_trip = statistics.median(self._lates)
                steps = round(CHUNK_SEC / (round_trip * self.SPEED_SPARE) / self.SPEED_STEP, 6)
                fit = math.floor(steps) * self.SPEED_STEP
                self.speed = max(MIN_SPEED, min(self.speed, fit))
                self._lates = []
                logger.info(
                    'Ora playback speed %.2f after %d late chunks, round trip %.0f ms',
                    self.speed,
                    self.LATE_CHUNKS,
                    round_trip * 1e3,
                )

        def stretch(self, rows: np.ndarray, start: np.ndarray) -> np.ndarray:
            """`rows` at the speed, as rows at the full speed: a line from `start` through each row, as Ora's chunk
            player follows it. The last row stays the last row."""
            count = round(len(rows) / self.speed)
            if count == len(rows):
                return rows
            path = np.vstack([start, rows])
            times = np.arange(1, count + 1) * len(rows) / count
            steps = np.arange(len(path))
            return np.stack([np.interp(times, steps, path[:, column]) for column in range(path.shape[1])], axis=1)

    def __init__(self, ora_episode: OraEpisode, kinematics: Kinematics, on_done: codecs.OnDone):
        self.ora = ora_episode
        self.kinematics = kinematics
        self.pace = self._Pace()
        self._on_done = on_done
        # The last two joint targets that the last chunk sent; `None` before the first chunk and after a replan.
        self._tail: np.ndarray | None = None
        self._previous: np.ndarray | None = None
        # The joints of each arm that stands still, held since the chunk where it stopped.
        self._held: dict[int, np.ndarray] = {}

    def restart(self) -> None:
        """Plan the next chunk from the measured joints, as Ora's station does after a reset."""
        self._tail = self._previous = None
        self._held.clear()
        self.kinematics.reset()

    def joint_targets(self, actions: np.ndarray, state: np.ndarray, joints: np.ndarray) -> np.ndarray:
        """The joint targets of `actions`, relative to `state`, which Ora's kinematics made from `joints`.

        A chunk starts from the last target of the previous chunk, or from `joints` for the first. An arm that Ora's
        kinematics finds still keeps the joints it had when it stopped, as Ora's `/act` bridge holds it. The targets
        come at the playback speed.
        """
        seed = joints if self._tail is None else self._tail
        plan = self.kinematics.plan(actions, state, seed, self._previous)
        logger.info(
            'Ora chunk actions=%s anchor=%s seed=%s stationary=%s',
            np.round(actions, 4).tolist(),
            np.round(state, 4).tolist(),
            np.round(seed, 4).tolist(),
            list(plan.stationary),
        )
        rows = plan.rows.copy()
        for arm, (arm_joints, still) in enumerate(zip(ARM_JOINTS, plan.stationary, strict=True)):
            if still:
                rows[:, arm_joints] = self._held.setdefault(arm, seed[arm_joints].copy())
            else:
                self._held.pop(arm, None)
        self._tail, self._previous = rows[-1], rows[-2]
        return self.pace.stretch(rows, seed)

    def after_done(self, joints: np.ndarray) -> list[dict[str, Any]]:
        """The row that ends the run, or one chunk of the last joint targets, or of `joints` before the first chunk."""
        if self._on_done is codecs.OnDone.END:
            return [END_ROW]
        return _commands(np.tile(joints if self._tail is None else self._tail, (ACTION_SHAPE[0], 1)))

    def close(self) -> None:
        try:
            self.ora.close()
        finally:
            self.kinematics.close()


def _stop(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


class OraModel(Model):
    """Ora's model server at `url`, and Ora's kinematics in a child process on `backend_port`, which this model owns.

    Each session opens one Ora episode with the rig of its first request, and one kinematics session. Each request
    sends the frames and Ora's 20-D state of the joints, and answers the chunk as joint targets, one row per action.
    A new prompt goes to Ora as a chat about the frames. After Ora ends the episode as done, each request answers as
    the `on_done` of the rig says.
    """

    def __init__(self, url: str, backend: subprocess.Popen, backend_port: int, meta: dict[str, Any]):
        self._url = url
        self._backend = backend
        self._backend_port = backend_port
        self._meta = meta
        self._episodes: dict[str, _Episode] = {}

    def _open(self, session_id: str, prompt: str, rig: codecs.Rig) -> _Episode:
        kinematics = Kinematics(self._backend_port, rig.kinematics)
        try:
            shapes = tuple(view.shape for view in rig.views)
            return _Episode(OraEpisode(self._url, session_id, prompt, shapes, rig.sampling), kinematics, rig.on_done)
        except BaseException:
            kinematics.close()
            raise

    def __call__(self, obs: Obs, *, session_id: str) -> list[dict[str, Any]]:
        images, prompt = obs[ora.IMAGES], obs[ora.PROMPT]
        joints = np.asarray(obs[ora.JOINTS], dtype=np.float64)
        episode = self._episodes.get(session_id)
        if episode is None:
            episode = self._episodes[session_id] = self._open(session_id, prompt, obs[ora.RIG])
        if episode.ora.ended:
            return episode.after_done(joints)
        episode.pace.update(obs[ora.ELAPSED])
        if obs[ora.REPLAN]:
            episode.restart()
        state = episode.kinematics.encode(joints)
        if prompt != episode.ora.prompt:
            episode.ora.update_prompt(prompt, images, state)
        actions = episode.ora.act(images, state)
        if actions is None:
            return episode.after_done(joints)
        return _commands(episode.joint_targets(actions, state, joints))

    def end_session(self, session_id: str) -> None:
        if (episode := self._episodes.pop(session_id, None)) is not None:
            episode.close()

    def meta(self) -> dict[str, Any]:
        return self._meta

    def close(self) -> None:
        # A session that fails to close does not stop the others or the backend from closing.
        with ExitStack() as stack:
            stack.callback(_stop, self._backend)
            for session_id in list(self._episodes):
                stack.callback(self.end_session, session_id)


# The prompt of each warm-up episode.
WARM_PROMPT = 'pick up the cup'


def _warm_request(rig: codecs.Rig) -> dict[str, Any]:
    """Black frames and zero joints in the views of `rig`."""
    return {
        ora.IMAGES: [np.zeros((*view.shape, 3), dtype=np.uint8) for view in rig.views],
        ora.JOINTS: np.zeros(2 * (YAM_JOINTS + 1)),
        ora.PROMPT: WARM_PROMPT,
        ora.RIG: rig,
        ora.REPLAN: False,
        ora.ELAPSED: [],
    }


@cfn.config(backend_port=9100)
def ora_model(url: str, ora_python: str, ora_root: str, backend_port: int) -> Model:
    """The Ora model server at `url` (`ws://<host>:<port>`), with Ora's kinematics in Ora's interpreter `ora_python`,
    from Ora's checkout `ora_root`, on `backend_port` of loopback.

    The load waits for the model server and the kinematics, then warms one episode of each rig of `codecs.RIGS`, so
    the model server has seen the camera shapes of each rig.
    """
    root = Path(ora_root)
    # Refuse a port another server holds: the readiness probe would reach that server, not Ora's kinematics.
    with socket.socket() as port_check:
        port_check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        port_check.bind(('127.0.0.1', backend_port))
    # Ora's interpreter imports Ora's modules from its checkout and nothing from positronic.
    environment = {**os.environ, 'PYTHONPATH': os.pathsep.join((str(root), str(root / 'serving' / 'sglang')))}
    backend = subprocess.Popen([Path(ora_python), '-P', BACKEND_SCRIPT, f'--port={backend_port}'], env=environment)

    def ready() -> bool:
        """Whether the kinematics listen and the Ora server at `url` sends its hello."""
        with socket.socket() as probe:
            if probe.connect_ex(('127.0.0.1', backend_port)) != 0:
                return False
        try:
            server_hello(url, timeout_s=5.0)
        except (OSError, TimeoutError, WebSocketException):
            return False
        return True

    def exit_status() -> tuple[bool, int | None]:
        code = backend.poll()
        return code is not None, code

    try:
        wait_for_subprocess_ready(ready, exit_status, 'Ora model server and kinematics', max_wait=WARMUP_DEADLINE_S)
        hello = server_hello(url, timeout_s=30.0)
    except BaseException:
        _stop(backend)
        raise
    meta = {policy_keys.TYPE: 'ora', policy_keys.CHECKPOINT_ID: hello[Field.CHECKPOINT_SHA256]}
    model = OraModel(url, backend, backend_port, meta)
    try:
        for rig in codecs.RIGS.values():
            warmup(model, _warm_request(rig))
    except BaseException:
        model.close()
        raise
    return model


# The longest chunk: a chunk at the lowest speed.
MAX_CHUNK_SEC = CHUNK_SEC / MIN_SPEED


@cfn.config(rig=codecs.RigName.ABC_SIM.value)
def pipeline(rig: str) -> PolicyDeployment:
    """The views, the kinematics and the decode settings of the Ora rig `rig` of `codecs.RIGS`, which a session sets in
    its URL query. The client sends each frame at most at the upload size of the rig, plays each row at 30 Hz, asks
    for the next chunk when a chunk starts, and ends the run on the row that ends it (`codecs.OnDone.END`). The codec
    runs on this server."""
    # The session query gives a string, which becomes its enum here.
    try:
        name = codecs.RigName(rig)
    except ValueError:
        raise ValueError(f'Unknown rig {rig!r}; the rigs are {sorted(name.value for name in codecs.RigName)}') from None
    local = Sequential(
        EndOnField(),
        TrajectoryPlayer(replan_on_error=True),
        ChunkedSchedule(codecs.FPS, horizon_sec=MAX_CHUNK_SEC, inference_lead=ConstantDuration(MAX_CHUNK_SEC)),
        TransformImages(*codecs.RIGS[name].upload_size, mode=ResizeMode.BOUND),
    )
    return PolicyDeployment(local, codecs.yam_bimanual.override(rig=name).instantiate())


# One command for each rig that a station runs, which sets the default rig.
COMMANDS = {
    rig.value: serve.override(model=ora_model, pipeline=pipeline.override(rig=rig.value))
    for rig in (codecs.RigName.ABC_SIM, codecs.RigName.YAM)
}


if __name__ == '__main__':
    init_logging()
    cfn.cli(COMMANDS)
