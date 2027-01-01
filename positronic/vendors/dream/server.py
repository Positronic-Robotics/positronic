"""Serve Dream-1 of Dream Labs over positronic's session protocol.

The policy runs at Dream Labs, behind DreamAPI. `dreamlabs-client` reads the API key from `DREAM_API_KEY` or from
`~/.dreamlabs/credentials`. Every face in a frame is blurred before the frame leaves this server, and each chunk keeps
`limits.ChunkLimits`. Each session first sends a canary: a fixed observation whose reply changes only when the model
changes. Each session writes `<sessions_dir>/<session_id>.json`: the canary, and the trace id, timing and limits of
each call. `<session_id>.npz` beside it holds each chunk as DreamAPI answered it and as the limiter sent it.

Usage
  uv run --locked --extra dream python -m positronic.vendors.dream.server yam_bimanual
  uv run --locked --extra dream positronic eval run --eval=.sim.amazon_abc.put_bottles --policy=.remote \\
      --policy.address.host=localhost --policy.address.port=8000 --inference_charge=none
"""

import base64
import dataclasses
import hashlib
import json
import logging
import ssl
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from enum import StrEnum
from pathlib import Path
from typing import Any

import configuronic as cfn
import cv2
import dream as dream_client
import numpy as np
from dream import pacing as dream_pacing
from shared.faceblur import FaceBlurrer

from pimm.logging import init_logging
from positronic import keys
from positronic.gui.video_stream import AnnexBDecoder
from positronic.offboard.server import serve
from positronic.offboard.server_utils import warmup
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy import Sequential
from positronic.policy import keys as policy_keys
from positronic.policy.base import Obs
from positronic.policy.codecs import ACTION, Metadata, PackFields, ResizeMode, SelectObservationFields, TransformImages
from positronic.policy.needs import observations_entry
from positronic.policy.processors import Periodic, TrajectoryPlayer
from positronic.vendors import dream
from positronic.vendors.dream import codecs
from positronic.vendors.dream.limits import ChunkLimits, LimitReport, YamChunkLimiter
from positronic.vendors.dream.stream import DreamStream

logger = logging.getLogger(__name__)

# Dream-1 reads each frame as a JPEG of this quality.
JPEG_QUALITY = 85
VIDEO_BITRATE = 1_000_000


def _canary_request() -> dict[str, Any]:
    """A fixed observation: a gradient with a red block that moves right over the window, and both arms raised."""
    width, height = dream.FRAME_SIZE
    frames = []
    for index in range(codecs.WINDOW_FRAMES):
        frame = np.zeros((height, width, 3), np.uint8)
        frame[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)[None]
        frame[:, :, 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
        cv2.rectangle(frame, (40 + 4 * index, 60), (120 + 4 * index, 140), (200, 50, 50), -1)
        frames.append(frame)
    windows = {
        camera: np.stack([cv2.resize(frame, size) for frame in frames])
        for camera, size in dream.SENT_FRAME_SIZES.items()
    }
    observation: dict[str, Any] = {dream.PROMPT: 'pick up the red block', **dream.STATION_ROBOT}
    for arm, sign in ((keys.LEFT_ARM, 1.0), (keys.RIGHT_ARM, -1.0)):
        slot = dream.ARM_SLOTS[arm]
        observation[dream.JOINT_POS.format(slot=slot)] = [0.1 * sign, 0.8, 0.9, 0.0, 0.2 * sign, 0.0]
        observation[dream.GRIPPER_POS.format(slot=slot)] = [1.0]
    return {
        dream.OBSERVATION: observation,
        dream.FRAMES: {dream.FRAME_WINDOW.format(camera=camera): window for camera, window in windows.items()},
        policy_keys.SAMPLE_INDEX: len(frames) - 1,
    }


def _watch_traces(client: dream_client.DreamClient) -> list[str | None]:
    """The trace id of each reply that `client` gets from now on, in order, `None` for a reply with none."""
    traces: list[str | None] = []
    # HACK: `DreamClient` drops `status.trace_id` from a reply, and Dream Labs needs it to name the model that
    # answered. This reads it off the private transport of dreamlabs-client 1.0.9, which the `dream` extra pins.
    transport = client._policy._transport
    request = transport.request

    def traced(*args: Any, **kwargs: Any) -> Any:
        response = request(*args, **kwargs)
        status = response.get('status') if isinstance(response, dict) else None
        traces.append(status.get('trace_id') if isinstance(status, dict) else None)
        return response

    transport.request = traced
    return traces


class _Session:
    """One session: its DreamAPI client, the trace ids of its replies, the time of its frames, its chunks, and its
    record."""

    def __init__(self, config: dict[str, Any]):
        self.client = dream_client.DreamClient()
        self.client.policy(config)
        self.traces = _watch_traces(self.client)
        self.last_sample_index: int | None = None
        # The time played since the ramp started, at the first row of the next chunk.
        self.elapsed_s = 0.0
        # When the last call answered, on the monotonic clock.
        self.answered_s: float | None = None
        # The last row of each arm that the last call sent; `None` before the first call of the session.
        self.last_sent: dict[str, np.ndarray] | None = None
        # Each chunk as DreamAPI answered it and as the limiter sent it, `(rows, 14)`, left arm first, NaN in `limited`
        # where the server did not send the row. A replan at the client drops rows that the server cannot see.
        self.answered: list[np.ndarray] = []
        self.limited: list[np.ndarray] = []
        self.record: dict[str, Any] = {'calls': [], 'expired': 0, 'renewed': 0, 'replans': 0}

    def close(self) -> None:
        self.client.close()


class Pacing(StrEnum):
    """How `dreamlabs-client` paces chunks: `ASYNC` asks for the next one while the arm plays this one, `SYNC` after."""

    ASYNC = dream_pacing.ASYNC
    SYNC = dream_pacing.SYNC


def _ends_by(deadline: float, duration_s: float) -> bool:
    """Whether `duration_s` from now ends by `deadline`, on the monotonic clock.

    A call that cannot end by its deadline would only delay the error, and every other session with it, as the
    server makes one call at a time.
    """
    return time.monotonic() + duration_s <= deadline


class DreamModel(Model):
    """Dream-1 behind DreamAPI, one DreamAPI session per session.

    A call sends the frame windows of its request, and answers the chunk, limited, as one action per row. A call
    that times out, finds its session expired or its connection closed, or that DreamAPI refuses as retryable, is
    sent again only while the wait asked for and a whole call timeout still end inside `retry_deadline_s`; otherwise
    it raises at once. A call more than `session_idle_s` after the last one starts a new DreamAPI session, as
    DreamAPI ends an idle session.

    A chunk answers an observation that the client took while it played the chunk before. The client plays the rest
    of that chunk first, `dream.ROWS_AHEAD` rows, so the answer drops as many rows, keeps at least one, and the limiter
    starts from the last row sent. In the client's `async` mode the chunk then keeps `execution_horizon` rows, as the
    client paces it; in `sync` mode it keeps every row. A call with `policy_keys.REPLAN_NOW`, or the first call of a
    session, drops no row, and the limiter starts from the measured state; a replan also starts the ramp of the
    limiter again.
    """

    def __init__(
        self,
        config: dict[str, Any],
        limiter: YamChunkLimiter,
        blurrer: FaceBlurrer,
        sessions_dir: Path,
        retry_deadline_s: float,
        session_idle_s: float,
        meta: dict[str, Any],
    ):
        self._config = config
        self._limiter = limiter
        self._blurrer = blurrer
        self._sessions_dir = sessions_dir
        self._retry_deadline_s = retry_deadline_s
        self._call_timeout_s = config['timeout_ms'] / 1000
        self._session_idle_s = session_idle_s
        self._meta = meta
        self._sessions: dict[str, _Session] = {}

    def _jpeg(self, frame: np.ndarray) -> str:
        bgr = self._blurrer.scrub_frame(cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2BGR))
        ok, buffer = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise RuntimeError('A frame does not encode as JPEG')
        return base64.b64encode(buffer.tobytes()).decode('ascii')

    def _send(self, session: _Session, request: dict[str, Any]) -> dict[str, np.ndarray]:
        """The chunk of each arm that DreamAPI answers to `request`, as `(rows, 7)`."""
        observation = request[dream.OBSERVATION]
        windows = request[dream.FRAMES]
        counts = {len(window) for window in windows.values()}
        if len(counts) != 1:
            raise ValueError(f'Every camera must send the same number of frames, got {sorted(counts)}')
        if session.answered_s is not None and time.monotonic() - session.answered_s > self._session_idle_s:
            session.client.reset_episode()
            session.last_sample_index = None
            session.record['renewed'] += 1
        last = request[policy_keys.SAMPLE_INDEX]
        first = last - counts.pop() + 1
        # The SDK retains the overlapping samples. A tick at the same timestamp refreshes only the robot state.
        start = first if session.last_sample_index is None else max(first, min(session.last_sample_index + 1, last))
        for index in range(start, last + 1):
            frames = {key: self._jpeg(window[index - first]) for key, window in windows.items()}
            session.client.set_observation(frames, observation, timestamp=index * codecs.FRAME_PERIOD_S)
            session.last_sample_index = index
        reply = self._get_action(session)
        session.answered_s = time.monotonic()
        return {arm: np.asarray(reply[dream.CHUNKS[arm]], dtype=np.float64) for arm in keys.BIMANUAL_ARMS}

    def _get_action(self, session: _Session) -> dict[str, Any]:
        """DreamAPI's reply to the observation that `session` holds."""
        deadline = time.monotonic() + self._retry_deadline_s
        stale_sent = False
        while True:
            try:
                return session.client.get_action()
            except dream_client.DreamProtocolError as error:
                # dreamlabs-client 1.0.9 sends a call again on a fresh connection when the gateway has closed its idle
                # keep-alive one, but over TLS that close raises `ssl.SSLEOFError`, which it reports as a gateway it
                # cannot reach. It has dropped the connection, so the call goes once more, on a new one.
                stale = isinstance(error.__cause__, ssl.SSLEOFError)
                if stale_sent or not stale or not _ends_by(deadline, self._call_timeout_s):
                    raise
                stale_sent = True
                logger.warning('The gateway closed an idle connection; sending the call again on a new one')
            except dream_client.DreamTimeout:
                if not _ends_by(deadline, self._call_timeout_s):
                    raise
                logger.warning('DreamAPI did not answer in time; sending the call again')
            except dream_client.DreamSessionExpired as error:
                # DreamAPI ends a session that waits too long between calls. It names a new session, which starts with
                # a reset, and the client takes it.
                if not _ends_by(deadline, self._call_timeout_s):
                    raise
                session.record['expired'] += 1
                logger.warning('%s; sending the call again in the new session', error)
            except dream_client.DreamServerError as error:
                wait = error.retry_after_s or 1.0
                if not error.retryable or not _ends_by(deadline, wait + self._call_timeout_s):
                    raise
                logger.warning('DreamAPI refused a call (%s); sending it again in %.1f s', error, wait)
                time.sleep(wait)
                # The gateway may close the new connection during the wait too.
                stale_sent = False

    def _call_record(
        self, session: _Session, rows: int, dropped: int, mode: Pacing, reports: dict[str, LimitReport]
    ) -> dict[str, Any]:
        timing = session.client.last_timing or {}
        return {
            'trace_id': session.traces[-1] if session.traces else None,
            'rows': rows,
            'dropped': dropped,
            'mode': mode,
            **{name: timing.get(name) for name in ('rtt_ms', 'serve_infer_ms', 'gateway_ms')},
            'limits': {arm: dataclasses.asdict(report) for arm, report in reports.items()},
        }

    def _canary(self) -> dict[str, Any]:
        session = _Session(self._config)
        try:
            chunks = self._send(session, _canary_request())
            actions = np.concatenate([chunks[arm] for arm in keys.BIMANUAL_ARMS], axis=1)
            record = {
                'hash': hashlib.sha256(np.round(actions, 3).tobytes()).hexdigest()[:16],
                'mean': np.round(actions.mean(axis=0), 4).tolist(),
                'trace_id': session.traces[-1] if session.traces else None,
            }
        finally:
            session.close()
        logger.info('Dream canary %s (trace %s)', record['hash'], record['trace_id'])
        return record

    @staticmethod
    def _measured(observation: dict[str, Any]) -> dict[str, np.ndarray]:
        """The state of each arm in a Dream observation, as one row: 6 joints, then the gripper opening."""
        return {
            arm: np.concatenate([
                observation[dream.JOINT_POS.format(slot=slot)],
                observation[dream.GRIPPER_POS.format(slot=slot)],
            ])
            for arm, slot in dream.ARM_SLOTS.items()
        }

    def __call__(self, obs: Obs, *, session_id: str) -> list[dict[str, Any]]:
        session = self._sessions.get(session_id)
        if session is None:
            canary = self._canary()
            session = self._sessions[session_id] = _Session(self._config)
            session.record['canary'] = canary
        # On an arm error the client drops the rest of the chunk and replans, and the rows it played are unknown.
        replan = obs.get(policy_keys.REPLAN_NOW, False)
        if replan:
            session.elapsed_s = 0.0
            session.record['replans'] += 1
        if replan or session.last_sent is None:
            start, ahead = self._measured(obs[dream.OBSERVATION]), 0
        else:
            start, ahead = session.last_sent, obs[dream.ROWS_AHEAD]
        chunks = self._send(session, dict(obs))
        answered = len(chunks[keys.LEFT_ARM])
        dropped = min(ahead, answered - 1)
        mode = Pacing(session.client.mode)
        match mode:
            case Pacing.SYNC:
                end = answered
            case Pacing.ASYNC:
                end = min(answered, dropped + session.client.execution_horizon)
        limited, reports = {}, {}
        for arm in keys.BIMANUAL_ARMS:
            limited[arm], reports[arm] = self._limiter.limit(chunks[arm][dropped:end], start[arm], session.elapsed_s)
        session.last_sent = {arm: rows[-1] for arm, rows in limited.items()}
        rows = end - dropped
        session.elapsed_s += rows / dream.FPS
        call = self._call_record(session, rows, dropped, mode, reports)
        session.record['calls'].append(call)
        logger.info('Dream call: trace %s, %s ms round trip', call['trace_id'], call['rtt_ms'])
        session.answered.append(np.concatenate([chunks[arm] for arm in keys.BIMANUAL_ARMS], axis=1))
        actions = np.concatenate([limited[arm] for arm in keys.BIMANUAL_ARMS], axis=1)
        recorded = np.full((answered, actions.shape[1]), np.nan)
        recorded[dropped:end] = actions
        session.limited.append(recorded)
        return [{keys.arm_channel(ACTION, arm): limited[arm][i] for arm in keys.BIMANUAL_ARMS} for i in range(rows)]

    def end_session(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session is None:
            return
        try:
            record = {**self._meta, **session.record, policy_keys.SESSION_ID: session_id}
            path = self._sessions_dir / f'{session_id}.json'
            pending = path.with_suffix('.json.tmp')
            pending.write_text(json.dumps(record, indent=1))
            pending.replace(path)
            if session.answered:
                np.savez_compressed(
                    path.with_suffix('.npz'), answered=np.stack(session.answered), limited=np.stack(session.limited)
                )
        finally:
            session.close()

    def meta(self) -> dict[str, Any]:
        return self._meta

    def close(self) -> None:
        for session_id in list(self._sessions):
            self.end_session(session_id)


def _wait_until_warm(config: dict[str, Any], deadline_s: float) -> None:
    """Send black frames until the model answers. A cold model takes up to an hour to start."""
    observation = _canary_request()[dream.OBSERVATION]
    frames = {}
    for camera, (width, height) in dream.SENT_FRAME_SIZES.items():
        black = cv2.imencode('.jpg', np.zeros((height, width, 3), np.uint8))[1].tobytes()
        frames[dream.FRAME_WINDOW.format(camera=camera)] = base64.b64encode(black).decode()
    deadline = time.monotonic() + deadline_s
    with dream_client.DreamClient() as client:
        client.policy(config)
        client.set_observation(frames, observation, timestamp=0.0)
        call_timeout_s = config['timeout_ms'] / 1000
        stale_sent = False
        while True:
            try:
                client.get_action()
                return
            except dream_client.DreamProtocolError as error:
                # The gateway may close the keep-alive connection during the wait, as in `DreamModel._get_action`.
                stale = isinstance(error.__cause__, ssl.SSLEOFError)
                if stale_sent or not stale or not _ends_by(deadline, call_timeout_s):
                    raise
                stale_sent = True
                logger.info('The gateway closed an idle connection; asking again on a new one')
            except dream_client.DreamTimeout:
                if not _ends_by(deadline, call_timeout_s):
                    raise
                logger.info('Dream-1 did not answer in time while it starts; asking again')
            except dream_client.DreamSessionExpired as error:
                # A wait for a cold model outlasts DreamAPI's idle limit of a session, and the client takes the new one.
                if not _ends_by(deadline, call_timeout_s):
                    raise
                logger.info('%s; asking again in the new session', error)
            except dream_client.DreamServerError as error:
                wait = error.retry_after_s or 30.0
                if not error.retryable or not _ends_by(deadline, wait + call_timeout_s):
                    raise
                logger.info('Dream-1 is starting (%s); asking again in %.0f s', error.reason, wait)
                time.sleep(wait)
                stale_sent = False


class _VideoSession:
    """Decode one ordered camera upload at a time while a prediction uses a snapshot of the window."""

    def __init__(self):
        self.decoders = {camera: AnnexBDecoder() for camera in (dream.LEFT_CAMERA, dream.RIGHT_CAMERA)}
        self.history: deque[dict[str, np.ndarray]] = deque(maxlen=codecs.WINDOW_FRAMES)
        self.last_index: int | None = None
        self.pending: Future[list[dict[str, Any]]] | None = None

    def read_prediction(self) -> list[dict[str, Any]] | None:
        if self.pending is None:
            raise ValueError('No Dream prediction is outstanding for this session')
        if not self.pending.done():
            return None
        completed, self.pending = self.pending, None
        return completed.result()

    def upload(self, obs: Obs, submit: Callable[[Obs], Future[list[dict[str, Any]]]]) -> None:
        if obs[dream.START_PREDICTION] and self.pending is not None:
            raise ValueError('A Dream prediction is already outstanding for this session')
        index = obs[policy_keys.SAMPLE_INDEX]
        if self.last_index is not None and index < self.last_index:
            raise ValueError('Dream video sample indices must be nondecreasing')
        frames = {}
        for camera in dream.CAMERAS:
            key = dream.FRAME_WINDOW.format(camera=camera)
            view = obs[dream.FRAMES][key]
            if camera in self.decoders:
                view = self.decoders[camera].decode(view)
            frames[key] = codecs.prepare_frame(view, obs[codecs.CROP_META], dream.SENT_FRAME_SIZES[camera])
        if self.last_index is not None:
            if index == self.last_index:
                self.history.pop()
            else:
                gap = min(index - self.last_index - 1, codecs.WINDOW_FRAMES - 1)
                self.history.extend([self.history[-1]] * gap)
        self.history.append(frames)
        self.last_index = index
        if obs[dream.START_PREDICTION]:
            windows = {key: [sample[key] for sample in self.history] for key in frames}
            self.pending = submit({**obs, dream.FRAMES: windows})


class DreamVideoModel(Model):
    """Receive periodic video samples and run DreamAPI predictions on the shared blurrer and limiter's worker."""

    def __init__(self, predictor: Model):
        self._predictor = predictor
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dream-predict')
        self._sessions: dict[str, _VideoSession] = {}

    def __call__(self, obs: Obs, *, session_id: str) -> list[dict[str, Any]] | None:
        if session_id not in self._sessions:
            self._sessions[session_id] = _VideoSession()
        session = self._sessions[session_id]
        if obs.get(dream.READ_PREDICTION):
            return session.read_prediction()
        session.upload(obs, lambda window: self._worker.submit(self._predict, window, session_id))
        return None

    def _predict(self, window: Obs, session_id: str) -> list[dict[str, Any]]:
        started = time.monotonic()
        chunk = self._predictor(window, session_id=session_id)
        if chunk:
            chunk[0] = {**chunk[0], dream.PREDICTION_SECONDS: time.monotonic() - started}
        return chunk

    def end_session(self, session_id: str) -> Future[None] | None:
        session = self._sessions.pop(session_id, None)
        if session is None:
            return None
        pending = session.pending
        if pending is not None and pending.cancel():
            pending = None
        return self._worker.submit(self._finish_session, session_id, pending)

    def _finish_session(self, session_id: str, pending: Future[list[dict[str, Any]]] | None) -> None:
        try:
            if pending is not None:
                pending.result()
        finally:
            cleanup = self._predictor.end_session(session_id)
            if cleanup is not None:
                cleanup.result()

    def meta(self) -> dict[str, Any]:
        return self._predictor.meta()

    def close(self) -> None:
        try:
            for session_id in list(self._sessions):
                cleanup = self.end_session(session_id)
                if cleanup is not None:
                    cleanup.result()
        finally:
            self._worker.shutdown(wait=True)
            self._predictor.close()


@cfn.config(
    checkpoint='dreamlabs/dream-1-beta',
    limits=cfn.Config(ChunkLimits),
    sessions_dir='dream_sessions',
    timeout_ms=45000,
    warm_deadline_s=4500.0,
    retry_deadline_s=120.0,
    session_idle_s=20.0,
)
def dream_model(
    checkpoint: str,
    limits: ChunkLimits,
    sessions_dir: str,
    timeout_ms: int,
    warm_deadline_s: float,
    retry_deadline_s: float,
    session_idle_s: float,
) -> Model:
    """Dream-1 checkpoint `checkpoint` behind DreamAPI, warm before it serves.

    `sessions_dir` is relative to the working directory unless absolute, and a leading `~` is the home directory.
    `_record` off asks DreamAPI not to save the sessions to the account. The terms of the API still let Dream Labs
    train on every request.
    """
    config = {
        'checkpoint': checkpoint,
        'timeout_ms': timeout_ms,
        'strict': False,
        '_record': False,
        'action_hz': dream.FPS,
    }
    directory = Path(sessions_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    logger.info('Session records go to %s', directory)
    meta = {
        policy_keys.CHECKPOINT_ID: checkpoint,
        policy_keys.TYPE: 'dream',
        'dream.client_version': dream_client.__version__,
        'dream.limits': dataclasses.asdict(limits),
    }
    limiter = YamChunkLimiter(limits, dream.FPS)
    model = DreamModel(config, limiter, FaceBlurrer(), directory, retry_deadline_s, session_idle_s, meta)
    _wait_until_warm(config, warm_deadline_s)
    warmup(model, _canary_request())
    return DreamVideoModel(model)


@cfn.config(crop_to_aspect=True, max_lead_s=1.6, video_bitrate=VIDEO_BITRATE)
def pipeline(crop_to_aspect: bool, max_lead_s: float, video_bitrate: int) -> PolicyDeployment:
    """Send one H.264 frame per camera and one JPEG `dream.HEAD_VIEW` every 0.2 s, and play the returned chunks at
    20 Hz."""
    # `DreamStream` scales the three cameras to the policy's view, so the head view travels as a field of its own.
    # `PackFields()` passes every other field through.
    head_view = (
        Metadata(observations_entry([keys.EXTERIOR_IMAGE]))
        | (PackFields() & SelectObservationFields({dream.HEAD_VIEW: keys.EXTERIOR_IMAGE}))
        | TransformImages(*dream.HEAD_UPLOAD_SIZE, mode=ResizeMode.BOUND, paths=[[dream.HEAD_VIEW]])
    )
    local = Sequential(
        TrajectoryPlayer(replan_on_error=True),
        Periodic(dream.VIDEO_FPS),
        head_view,
        DreamStream(video_bitrate, max_lead_s),
    )
    codec = codecs.yam_bimanual.override(crop_to_aspect=crop_to_aspect).instantiate()
    return PolicyDeployment(local, codec)


COMMANDS = {'yam_bimanual': serve.override(model=dream_model, pipeline=pipeline)}


if __name__ == '__main__':
    init_logging()
    cfn.cli(COMMANDS)
