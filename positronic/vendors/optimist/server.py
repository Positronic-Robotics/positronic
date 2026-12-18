"""Serve Optimist over positronic's session protocol.

This server reaches Optimist's own policy server at a URL. In the task-graph mode it reads the task graphs from a
directory and asks a checker model at a URL. In the planner mode it asks Optimist's planner broker on a Unix socket.
Each session is one episode. A session can name a rig other than the default of its command, and a prompt mode, for
example `?rig=yam&mode=task_graph`.

Usage, with Optimist's policy server on port 8000
  python -m positronic.vendors.optimist.server abc_sim --model.url=ws://127.0.0.1:8000 \
      --websocket.served_address.port=8100
  python -m positronic.vendors.optimist.server yam --model.url=ws://127.0.0.1:8000 \
      --model.graphs_dir=<graphs> --model.checker_url=http://127.0.0.1:8856 --websocket.served_address.port=8100
  python -m positronic.vendors.optimist.server yam --model.url=ws://127.0.0.1:8000 \
      --model.planner_socket=<broker socket> --websocket.served_address.port=8100
"""

import logging
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import configuronic as cfn
import numpy as np
from eval_vocabulary.episode import PolicyEnd
from platform_client.policy_container import WARMUP_DEADLINE_S
from websockets.exceptions import WebSocketException

from pimm.logging import init_logging
from positronic import geom
from positronic.offboard.server import serve
from positronic.offboard.server_utils import run_with_progress, wait_for_subprocess_ready
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy import Sequential
from positronic.policy import keys as policy_keys
from positronic.policy.base import Obs
from positronic.policy.codecs import ResizeMode, TransformImages
from positronic.policy.processors import (
    ConstantDuration,
    EndOnField,
    InferenceSchedule,
    Periodic,
    RequestTiming,
    TrajectoryMerge,
    TrajectoryPlayer,
)
from positronic.vendors import optimist
from positronic.vendors.optimist import codecs
from positronic.vendors.optimist.codecs import OnDone, PromptMode, Rig
from positronic.vendors.optimist.episode import HISTORY_SECONDS, NS, ChunkClock, History, Sample, Settle, request
from positronic.vendors.optimist.planner import Broker, BrokerError, Planner
from positronic.vendors.optimist.task_graph import (
    Checker,
    CheckerError,
    CheckerModel,
    Snapshot,
    TaskGraphs,
    Walk,
    load_task_graphs,
)
from positronic.vendors.optimist.wire import (
    ACTION_SHAPE,
    FPS,
    OptimistError,
    OptimistServer,
    ServerMetadata,
    Timeouts,
    bimanual_state,
    now_next_prompt,
    server_metadata,
    task_text,
)

logger = logging.getLogger(__name__)

# The row that ends the run, after the task graph is done.
END_ROW = {policy_keys.END: PolicyEnd.COMPLETE.value}
# The client asks for a sample at this rate, and the server keeps the history of the samples. The rig's step and the
# one call at a time move the samples off this grid (README).
SAMPLE_FPS = 20.0
# The largest frame (width, height) that the client sends.
UPLOAD_SIZE = (640, 480)


class _Episode:
    """One session: its history, when its next chunk is due, and the walk of its prompts in a walk mode."""

    def __init__(self, walk: Walk | None, on_done: OnDone, chunk_s: float, settle: Settle, horizon_s: float):
        self.history = History(horizon_s)
        self.clock = ChunkClock(chunk_s, settle)
        self.walk = walk
        self.on_done = on_done
        # Whether the walk's last prompt played a chunk that the walk has not seen.
        self.unchecked = False

    @property
    def done(self) -> bool:
        return self.walk is not None and self.walk.done

    def prompt(self, task: str, now: Snapshot) -> str | None:
        """The prompt of the chunk that is due at `now`, or `None` for no chunk: the walk is done, or it waits."""
        if self.walk is None:
            return now_next_prompt(task_text(task), None)
        played, self.unchecked = self.unchecked, False
        return self.walk.prompt(now, played)

    def after_done(self) -> list[dict[str, Any]] | None:
        """The row that ends the run, or no new chunk, so the arms hold their last targets."""
        return [END_ROW] if self.on_done is OnDone.END else None


class OptimistModel(Model):
    """Optimist's policy server, in the task-graph mode the task graphs and the checker, and in the planner mode the
    planner broker.

    Each call adds its sample to the history of its session. When the next chunk is due, the call asks Optimist for a
    chunk and answers its first `executed_actions` rows. Every other call answers `None`, so the client plays on.
    In a walk mode, the walk first gives the prompt of the chunk: the task graph asks the checker about the step of the
    last chunk, and the planner asks the broker. A walk that gives no prompt holds the arms. After the walk is done,
    each call answers as the `on_done` of the session says.
    """

    def __init__(
        self,
        server: OptimistServer,
        executed_actions: int,
        task_graphs: TaskGraphs | None,
        planner: Planner | None,
        settle: Settle,
    ):
        if not 0 < executed_actions <= ACTION_SHAPE[0]:
            raise ValueError(f'executed_actions must be from 1 to {ACTION_SHAPE[0]}, got {executed_actions}')
        self._server = server
        self._executed = executed_actions
        self._settle = settle
        self._task_graphs = task_graphs
        self._planner = planner
        self._episodes: dict[str, _Episode] = {}

    def _walk(self, mode: PromptMode, task: str, start_ns: int) -> Walk | None:
        match mode:
            case PromptMode.INSTRUCTION:
                return None
            case PromptMode.TASK_GRAPH:
                if self._task_graphs is None:
                    raise ValueError('This server has no task graphs: start it with --model.graphs_dir')
                return self._task_graphs.walk(task)
            case PromptMode.PLANNER:
                if self._planner is None:
                    raise ValueError('This server has no planner: start it with --model.planner_socket')
                return self._planner.walk(task, start_ns, self._executed)

    def __call__(self, obs: Obs, *, session_id: str) -> list[dict[str, Any]] | None:
        episode = self._episodes.get(session_id)
        time_ns = obs[optimist.TIME_NS]
        if episode is None:
            walk = self._walk(obs[optimist.MODE], obs[optimist.TASK], time_ns)
            chunk_s = self._executed / FPS
            horizon_s = max(*self._server.metadata.state_lags, self._settle.window_s)
            episode = _Episode(walk, obs[optimist.ON_DONE], chunk_s, self._settle, horizon_s)
            self._episodes[session_id] = episode
        episode.history.push(Sample(time_ns, obs[optimist.COMPOSITE], obs[optimist.POSES]))
        if obs[optimist.REPLAN]:
            episode.clock.drop()
            if episode.walk is not None and episode.unchecked:
                episode.walk.cut_short()
                episode.unchecked = False
        episode.clock.finished(obs[optimist.FINISHED_CALLS])
        if episode.done:
            return episode.after_done()
        if not (episode.history.covers(time_ns) and episode.clock.due(time_ns, episode.history)):
            return None
        prompt = episode.prompt(obs[optimist.TASK], Snapshot(time_ns, obs[optimist.FRAMES], obs[optimist.POSES]))
        if prompt is None:
            return episode.after_done() if episode.done else None
        actions = self._server.infer(request(episode.history, self._server.metadata.state_lags, prompt))
        episode.clock.asked(obs[optimist.CALL_ID], time_ns)
        episode.unchecked = True
        return codecs.commands(actions[: self._executed])

    def end_session(self, session_id: str) -> None:
        self._episodes.pop(session_id, None)

    def meta(self) -> dict[str, Any]:
        tasks = [] if self._task_graphs is None else self._task_graphs.tasks
        planner = None if self._planner is None else self._planner.label
        return {policy_keys.TYPE: 'optimist', optimist.TASK_GRAPHS: tasks, optimist.PLANNER: planner}

    def close(self) -> None:
        try:
            self._server.close()
        finally:
            if self._task_graphs is not None:
                self._task_graphs.close()


# The prompt of the warm-up request.
WARM_PROMPT = 'Now: pick up the cup.'
# A valid state for a request with no robot: both grasp points at the origin, the identity rotation, closed grippers
# (`yam_policy.PLACEHOLDER_BIMANUAL_EEF_POSE`).
PLACEHOLDER_STATE = bimanual_state([(geom.Transform3D.identity, 0.0)] * 2)


def warm_request(metadata: ServerMetadata) -> dict[str, Any]:
    """A request of black frames and placeholder poses, with the full history that `metadata` asks for."""
    history = History(max(metadata.state_lags))
    composite = np.zeros((codecs.TILE_SHAPE[0], len(codecs.Camera) * codecs.TILE_SHAPE[1], 3), dtype=np.uint8)
    # Two samples, so the history reaches back far enough.
    for time_s in (0.0, 2 * max(HISTORY_SECONDS, *metadata.state_lags)):
        history.push(Sample(round(time_s * NS), composite, PLACEHOLDER_STATE))
    return request(history, metadata.state_lags, WARM_PROMPT)


def _wait_for(probe: Callable[[], object], not_ready: tuple[type[Exception], ...], what: str) -> None:
    """Wait until `probe` raises none of `not_ready`, for at most the warm-up deadline of a policy server. Each new
    reason why `what` is not ready goes to the log."""
    last_reason = None

    def ready() -> bool:
        nonlocal last_reason
        try:
            probe()
        except not_ready as error:
            if repr(error) != last_reason:
                logger.info('%s is not ready: %r', what, error)
                last_reason = repr(error)
            return False
        return True

    wait_for_subprocess_ready(ready, lambda: (False, None), what, max_wait=WARMUP_DEADLINE_S)


@cfn.config(
    executed_actions=45,
    graphs_dir=None,
    checker_url='http://127.0.0.1:8856',
    checker_model=cfn.Config(CheckerModel),
    checker_timeout_s=60.0,
    planner_socket=None,
    call_budget_s=170.0,
    planner_retry_s=2.0,
    max_chunks=5,
    settle=cfn.Config(Settle),
    timeouts=cfn.Config(Timeouts),
)
def optimist_model(
    url: str,
    executed_actions: int,
    graphs_dir: str | None,
    checker_url: str,
    checker_model: CheckerModel,
    checker_timeout_s: float,
    planner_socket: str | None,
    call_budget_s: float,
    planner_retry_s: float,
    max_chunks: int,
    settle: Settle,
    timeouts: Timeouts,
) -> OptimistModel:
    """Optimist's policy server at `url` (`ws://<host>:<port>`), which plays `executed_actions` of each chunk of 90.

    With `graphs_dir`, the server also runs the task-graph mode: it reads the graphs of `graphs_dir`, asks the checker
    model `checker_model` at `checker_url` with its answer settings, and waits `checker_timeout_s` for each answer.
    With `planner_socket`, the server also runs the planner mode: it asks Optimist's planner broker on that Unix
    socket. One chunk call takes at most `call_budget_s`, under the client's call timeout of 180 s: the broker requests
    take what the Optimist reply timeout leaves of it. After a failed request, the arms hold `planner_retry_s`. A loop
    that plays `max_chunks` chunks with no yes ends.
    `settle` says when the arms count as settled after a chunk, and `timeouts` how long the transport waits. The load
    reads the graphs, waits for each server, asks the checker one question, reads the settings of the broker, then
    sends Optimist one request, which compiles its model.
    """
    planner_budget_s = call_budget_s - timeouts.reply_s
    if planner_socket is not None and planner_budget_s <= 0:
        raise ValueError(
            f'call_budget_s ({call_budget_s}) leaves no time for the planner after the Optimist reply timeout'
        )
    graphs = None if graphs_dir is None else load_task_graphs(Path(graphs_dir))
    optimist_down = (OSError, TimeoutError, WebSocketException, OptimistError)
    _wait_for(lambda: server_metadata(url, timeouts.open_s), optimist_down, f'The Optimist server at {url}')
    server = OptimistServer(url, timeouts)
    task_graphs = None
    try:
        if graphs is not None:
            checker = Checker(checker_url, checker_model, checker_timeout_s)
            task_graphs = TaskGraphs(graphs, checker, max_chunks)
            _wait_for(checker.probe, (CheckerError,), f'The checker at {checker_url}')
            run_with_progress(checker.warm, 'Warming up the checker')
        planner = None
        if planner_socket is not None:
            broker = Broker(Path(planner_socket))
            probe = partial(broker.settings, planner_budget_s)
            _wait_for(probe, (BrokerError,), f'The planner broker at {planner_socket}')
            planner = Planner(broker, probe(), max_chunks, planner_budget_s, planner_retry_s)
            logger.info('Planner: %s', planner.label)
        warm = warm_request(server.metadata)
        run_with_progress(lambda: server.warm(warm), 'Warming up Optimist')
        return OptimistModel(server, executed_actions, task_graphs, planner, settle)
    except BaseException:
        server.close()
        if task_graphs is not None:
            task_graphs.close()
        raise


@cfn.config(rig=Rig.ABC_SIM.value, mode=PromptMode.INSTRUCTION.value, top_crops=codecs.TOP_CROPS)
def pipeline(rig: str, mode: str, top_crops: dict[Rig, codecs.CameraCrop]) -> PolicyDeployment:
    """The Optimist deployment of `rig`, in the prompt `mode`, which a session sets in its URL query. `top_crops` holds
    the crop of the top camera of each rig, for example `--pipeline.top_crops.yam.scale=0.9`.

    The client sends a sample at `SAMPLE_FPS`, each frame at most at `UPLOAD_SIZE`, and plays each chunk at 30 Hz
    after the last one. It ends the run on the row that ends it. The codec runs on this server.
    """
    # The session query gives strings, which become their enums here.
    try:
        rig_name, prompt_mode = Rig(rig), PromptMode(mode)
    except ValueError as error:
        rigs, modes = [r.value for r in Rig], [m.value for m in PromptMode]
        raise ValueError(f'{error}; the rigs are {rigs}, the modes are {modes}') from None
    period_s = 1 / SAMPLE_FPS
    local = Sequential(
        EndOnField(),
        TrajectoryPlayer(replan_on_error=True),
        Periodic(SAMPLE_FPS),
        InferenceSchedule(
            FPS,
            request_timing=RequestTiming.every(period_s),
            merge=TrajectoryMerge.after_previous(),
            latency_estimate=ConstantDuration(),
        ),
        TransformImages(*UPLOAD_SIZE, mode=ResizeMode.BOUND),
    )
    codec = codecs.yam_bimanual.override(mode=prompt_mode, rig=rig_name, top_crop=top_crops[rig_name]).instantiate()
    return PolicyDeployment(local, codec)


# One command for each rig that a station runs, which sets the default rig.
COMMANDS = {rig.value: serve.override(model=optimist_model, pipeline=pipeline.override(rig=rig.value)) for rig in Rig}


if __name__ == '__main__':
    init_logging()
    cfn.cli(COMMANDS)
