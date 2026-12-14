"""Serve a pi0.5 checkpoint fine-tuned on ABC's real data over positronic's session protocol.

The policy runs in the openpi environment of the author's fork, as the author's own openpi server, on this machine.
A session picks the crop of its views in the query of its URL, for example `?crop=yambox`.

Commands
  bottles_16k  The bottles checkpoint: one task, its own norm stats.
  abc4_30k     A checkpoint fine-tuned on the real data of four ABC tasks, with the prompt of each task.
  abc11_30k    A checkpoint fine-tuned on the real data of eleven ABC tasks, with the prompt of each task.
  abc15_30k    A checkpoint fine-tuned on the real data of fifteen ABC tasks, with the prompt of each task.
  abc11_last_command
               A checkpoint with the prompts of `abc11_30k` that reads the last command that the arms got and then
               the measured joints as its state. It needs a fork with the server flag `--last-command-key`.
  abc11_last_command_rtc
               `abc11_last_command` for a checkpoint trained with a committed prefix of up to 20 actions. Each chunk
               starts with the planned commands that the arm plays while the policy computes. It needs a fork with the
               server flag `--action-prefix`.
  abc11_last_command_chunked
               `abc11_last_command` with the chunked schedule: each chunk plays from its first action after the old
               one ends, so it starts from the command that the arm holds.

Usage
  python -m positronic.vendors.pi05_abc.server <command> --model.checkpoint=<checkpoint dir> --model.fork=<fork>
"""

import math
import os
import socket
import subprocess
import time
from collections import deque
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import configuronic as cfn
import numpy as np
from platform_client.policy_container import WARMUP_DEADLINE_S

from pimm.logging import init_logging
from positronic.offboard.roboarena import RoboarenaClient
from positronic.offboard.server import serve
from positronic.offboard.server_utils import wait_for_subprocess_ready, warmup
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy import Sequential
from positronic.policy import keys as policy_keys
from positronic.policy.base import Obs
from positronic.policy.codecs import ACTION, ResizeMode, TransformImages
from positronic.policy.processors import ChunkedSchedule, ConstantDuration, RTCSchedule, TrajectoryPlayer
from positronic.vendors import pi05_abc
from positronic.vendors.pi05_abc import codecs
from positronic.vendors.pi05_abc.gripper_wait import GripperWait

# The norm stats of each checkpoint, in its checkpoint directory.
BOTTLES_NORM_STATS = Path('assets/put_the_plastic_bottles_in_the_bin/norm_stats.json')
ABC4_NORM_STATS = Path('assets/abc4_yam/norm_stats.json')
ABC11_NORM_STATS = Path('assets/abc11_yam/norm_stats.json')
ABC15_NORM_STATS = Path('assets/abc15_yam/norm_stats.json')
# The state stats of `abc11_yam` twice, for the last command and then the measured joints; the action stats of
# `abc11_yam`.
ABC11_LAST_COMMAND_NORM_STATS = Path('assets/abc11_yam_last_command_and_measured/norm_stats.json')
# The fork's interpreter, the author's server, and the openpi sources where the author runs the server.
FORK_PYTHON = Path('.venv/bin/python')
FORK_SERVER = Path('yam_abc_reproduce/deploy/servers/openpi_server.py')
FORK_OPENPI = Path('third_party/policy/openpi')
# The fork's `YamInputs` reads `observation/image`, `observation/left_wrist`, `observation/right_wrist` and
# `observation/state`; the server snapshot renames the camera roles to these keys.
IMAGE_KEY_MAP = f'{pi05_abc.TOP_CAMERA}=image,{pi05_abc.LEFT_CAMERA}=left_wrist,{pi05_abc.RIGHT_CAMERA}=right_wrist'
FLATTEN_PREFIX = 'observation/'
# The fork's config with the last command and then the measured joints as its state, and the key where it reads the
# last command.
LAST_COMMAND_CONFIG = 'pi05_abc130k_last_command_and_measured'
LAST_COMMAND_KEY = f'{FLATTEN_PREFIX}last_command'
# JAX takes most of the GPU at its first use unless this is false, so a second server on that GPU finds none free.
PREALLOCATE_ENV = 'XLA_PYTHON_CLIENT_PREALLOCATE'
# The client asks for a chunk once per this many actions, as often as the author's evaluation asks.
ACTIONS_PER_REQUEST = 15
# The chunked schedule asks for the next chunk one action period before the old chunk ends. The observation then falls
# in the period of the last old action, so the plan still holds the command that the arm keeps until the answer. With
# no lead the plan has ended at the observation, and the last command is the measured state.
CHUNKED_REQUEST_LEAD_SEC = 1 / codecs.FPS
# The fork's config trained with a committed prefix of 0 to 20 actions, and that largest prefix.
RTC_CONFIG = 'pi05_abc130k_last_command_and_measured_rtc'
RTC_MAX_DELAY = 20
# The prefix covers the longest of this many recent calls of a session, as the real-time chunking paper sets it
# (arXiv 2506.07339, b = 10).
DELAY_WINDOW = 10


class CommittedLength:
    """The length of the committed prefix of one session: the actions that the arm plays before the next chunk
    arrives. It is the longest of the last `window` call durations in actions, rounded up, at most `max_actions`."""

    def __init__(self, fps: float, max_actions: int, window: int = DELAY_WINDOW):
        self._fps = fps
        self._max_actions = max_actions
        self._delays: deque[float] = deque(maxlen=window)

    def update(self, elapsed_sec: Sequence[float], available: int) -> int:
        """Record the durations of newly completed calls and return the length for a plan of `available` commands."""
        self._delays.extend(elapsed_sec)
        if not self._delays:
            return 0
        # A tolerance keeps a duration of exactly k periods at k actions, not k + 1.
        actions = math.ceil(max(self._delays) * self._fps - 1e-6)
        return max(0, min(actions, self._max_actions, available))


class Pi05AbcModel(Model):
    """The checkpoint behind the author's server in a child process, which this model owns."""

    def __init__(self, backend: subprocess.Popen, port: int, meta: dict[str, Any], rtc_max_delay: int | None = None):
        self._backend = backend
        self._client = RoboarenaClient(port=port)
        self._meta = meta
        self._rtc_max_delay = rtc_max_delay
        self._committed: dict[str, CommittedLength] = {}
        self._gripper_waits: dict[str, GripperWait] = {}

    def __call__(self, obs: Obs, *, session_id: str) -> list[dict[str, Any]]:
        request = dict(obs)
        gripper_wait = request.pop(pi05_abc.GRIPPER_WAIT, False)
        sends_plan = pi05_abc.PLANNED_AFTER_HELD in request
        if sends_plan != (self._rtc_max_delay is not None):
            raise ValueError(
                'A committed prefix needs both a pipeline with `committed_prefix` and a model with `rtc_max_delay`; '
                f'the request {"holds" if sends_plan else "has no"} plan, and rtc_max_delay is {self._rtc_max_delay}'
            )
        if self._rtc_max_delay is not None:
            elapsed = request.pop(pi05_abc.CALL_ELAPSED_SEC, ())
            planned = request.pop(pi05_abc.PLANNED_AFTER_HELD)
            plan = np.asarray(planned, np.float32).reshape(-1, codecs.BIMANUAL_SIZE)
            committed = self._committed.setdefault(session_id, CommittedLength(codecs.FPS, self._rtc_max_delay))
            length = committed.update(elapsed, len(plan))
            request[pi05_abc.ACTION_PREFIX] = plan[:length]
            request[pi05_abc.PREFIX_LENGTH] = length
        actions = np.asarray(self._client.infer(request)[pi05_abc.ACTIONS])
        if gripper_wait:
            wait = self._gripper_waits.setdefault(session_id, GripperWait())
            actions = wait.edit(actions, request[pi05_abc.LAST_COMMAND], request[pi05_abc.STATE], time.monotonic())
        return [{ACTION: action} for action in actions]

    def end_session(self, session_id: str) -> None:
        self._committed.pop(session_id, None)
        self._gripper_waits.pop(session_id, None)

    def meta(self) -> dict[str, Any]:
        return self._meta

    def close(self) -> None:
        self._client.close()
        self._backend.terminate()
        try:
            self._backend.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._backend.kill()
            self._backend.wait()


def _warm_observation(last_command: bool, committed_prefix: bool = False) -> dict[str, Any]:
    """Black views and a zero state, in the fields of the author's server. With `last_command`, also a zero last
    command; with `committed_prefix`, also an empty plan after it."""
    width, height = codecs.VIEW_SIZE
    view = np.zeros((3, height, width), dtype=np.uint8)
    cameras = (pi05_abc.TOP_CAMERA, pi05_abc.LEFT_CAMERA, pi05_abc.RIGHT_CAMERA)
    state = np.zeros(codecs.BIMANUAL_SIZE, dtype=np.float32)
    return {
        pi05_abc.STATE: state,
        pi05_abc.IMAGES: dict.fromkeys(cameras, view),
        pi05_abc.PROMPT: codecs.TASK,
        **({pi05_abc.LAST_COMMAND: state} if last_command else {}),
        **({pi05_abc.PLANNED_AFTER_HELD: np.zeros((0, codecs.BIMANUAL_SIZE), np.float32)} if committed_prefix else {}),
    }


def _exit_status(process: subprocess.Popen) -> tuple[bool, int | None]:
    code = process.poll()
    return code is not None, code


@cfn.config(
    config_name='pi05_abc130k', port=9000, norm_stats=BOTTLES_NORM_STATS, last_command=False, rtc_max_delay=None
)
def pi05_abc_model(
    checkpoint: str,
    fork: str,
    config_name: str,
    port: int,
    norm_stats: Path,
    last_command: bool,
    rtc_max_delay: int | None,
) -> Model:
    """The checkpoint directory `checkpoint`, served by the author's server in the fork checkout `fork`, with the norm
    stats file `norm_stats` of the checkpoint directory. With `last_command`, the author's server passes the last
    command of each request to the config `config_name`. With `rtc_max_delay`, each request commits the first planned
    commands, as many as the arm plays during the longest recent call and at most `rtc_max_delay`.

    The author's server loads the checkpoint and compiles the model before it listens.
    """
    # The child runs in the fork's openpi directory, where a relative path names another file.
    checkpoint_dir, fork_dir = Path(checkpoint).resolve(), Path(fork).resolve()
    # rules-allow: hardcoded-keys — the flags of the author's server as it parses them.
    command = [
        fork_dir / FORK_PYTHON,
        fork_dir / FORK_SERVER,
        '--host',
        '127.0.0.1',
        '--port',
        str(port),
        '--config',
        config_name,
        '--checkpoint',
        checkpoint_dir,
        '--norm-stats-path',
        checkpoint_dir / norm_stats,
        '--prompt',
        codecs.TASK,
        '--image-key-map',
        IMAGE_KEY_MAP,
        '--flatten-prefix',
        FLATTEN_PREFIX,
        '--state-key',
        f'{FLATTEN_PREFIX}state',
        *(['--last-command-key', LAST_COMMAND_KEY] if last_command else []),
        *(['--action-prefix'] if rtc_max_delay is not None else []),
    ]
    # Refuse a port another server holds: the readiness probe would reach that server, not this checkpoint.
    with socket.socket() as port_check:
        port_check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        port_check.bind(('127.0.0.1', port))
    env = os.environ.copy()
    env.setdefault(PREALLOCATE_ENV, 'false')
    backend = subprocess.Popen(command, env=env, cwd=fork_dir / FORK_OPENPI)
    meta = {
        policy_keys.CHECKPOINT_ID: checkpoint_dir.name,
        policy_keys.TYPE: 'openpi',
        policy_keys.CONFIG_NAME: config_name,
        policy_keys.CHECKPOINT_PATH: str(checkpoint_dir),
    }
    model = Pi05AbcModel(backend, port, meta, rtc_max_delay)
    try:
        probe = RoboarenaClient(port=port)
        wait_for_subprocess_ready(
            lambda: probe.probe() is None,
            partial(_exit_status, backend),
            "the author's openpi server",
            max_wait=WARMUP_DEADLINE_S,
        )
        # The author's server swallows a failed warm-up of its own, so this one proves that the policy answers.
        warmup(model, _warm_observation(last_command, rtc_max_delay is not None))
    except Exception:
        model.close()
        raise
    return model


def _inference_schedule(chunked: bool) -> ChunkedSchedule | RTCSchedule:
    chunk_sec = ACTIONS_PER_REQUEST / codecs.FPS
    if chunked:
        lead = ConstantDuration(CHUNKED_REQUEST_LEAD_SEC)
        return ChunkedSchedule(codecs.FPS, horizon_sec=chunk_sec, inference_lead=lead)
    return RTCSchedule(codecs.FPS, call_after_sec=chunk_sec, latency_estimate=ConstantDuration())


@cfn.config(
    crop=codecs.Crop.YAMBOX_WIDE_TOP.value,
    prompts=codecs.BOTTLES_PROMPTS,
    last_command=False,
    committed_prefix=False,
    any_task=True,
    gripper_wait=False,
    chunked=False,
)
def pipeline(
    crop: str,
    prompts: dict[str, str],
    last_command: bool,
    committed_prefix: bool,
    any_task: bool,
    gripper_wait: bool,
    chunked: bool,
) -> PolicyDeployment:
    """The views cropped by the set `crop` of `codecs.CROPS`, which a session sets in its URL query, and the prompt of
    each task instruction in `prompts`. A task instruction with no prompt goes as its own prompt, or with `any_task`
    off is refused. The client shrinks each view to fit the view size, or twice that size for a cropped view. With
    `last_command`, the client sends its plan in each observation, and each request holds the last command that the
    arms got. With `committed_prefix`, each request also holds the plan after the held command and the durations of
    the completed calls. With `gripper_wait`, which needs `last_command`, the server holds the joints of an arm while
    its gripper closes; a session sets it in its URL query, for example `?gripper_wait=true`.

    The client asks for a chunk once per `ACTIONS_PER_REQUEST` actions. With `chunked`, the arm plays each chunk from
    its first action after the old one ends, and waits for the answer at the last old command. The README tells how a
    new chunk joins the old one."""
    if chunked and committed_prefix:
        raise ValueError('A committed prefix needs the RTC schedule: a chunked arm plays no old action during a call')
    try:
        crop_set = codecs.Crop(crop)
    except ValueError:
        raise ValueError(f'Unknown crop {crop!r}; the crops are {sorted(c.value for c in codecs.Crop)}') from None
    crops = codecs.CROPS[crop_set]
    width, height = codecs.VIEW_SIZE
    upload_size = (2 * width, 2 * height) if crops else codecs.VIEW_SIZE
    schedule = Sequential(
        TrajectoryPlayer(plan_key=policy_keys.PLAN if last_command else None, replan_on_error=True),
        _inference_schedule(chunked),
    )
    return PolicyDeployment(
        Sequential(schedule, TransformImages(*upload_size, mode=ResizeMode.BOUND)),
        codecs.abc.override(
            prompts=prompts,
            crops=crops,
            last_command=last_command,
            committed_prefix=committed_prefix,
            any_task=any_task,
            gripper_wait=gripper_wait,
        ).instantiate(),
    )


last_command_model = pi05_abc_model.override(
    config_name=LAST_COMMAND_CONFIG, norm_stats=ABC11_LAST_COMMAND_NORM_STATS, last_command=True
)

COMMANDS = {
    'bottles_16k': serve.override(model=pi05_abc_model, pipeline=pipeline),
    'abc4_30k': serve.override(
        model=pi05_abc_model.override(norm_stats=ABC4_NORM_STATS),
        pipeline=pipeline.override(prompts=codecs.ABC4_PROMPTS),
    ),
    'abc11_30k': serve.override(
        model=pi05_abc_model.override(norm_stats=ABC11_NORM_STATS),
        pipeline=pipeline.override(prompts=codecs.ABC11_PROMPTS),
    ),
    'abc15_30k': serve.override(
        model=pi05_abc_model.override(norm_stats=ABC15_NORM_STATS),
        pipeline=pipeline.override(prompts=codecs.ABC15_PROMPTS),
    ),
    'abc11_last_command': serve.override(
        model=last_command_model, pipeline=pipeline.override(prompts=codecs.ABC11_PROMPTS, last_command=True)
    ),
    'abc11_last_command_chunked': serve.override(
        model=last_command_model,
        pipeline=pipeline.override(prompts=codecs.ABC11_PROMPTS, last_command=True, chunked=True),
    ),
    'abc11_last_command_rtc': serve.override(
        model=pi05_abc_model.override(
            config_name=RTC_CONFIG,
            norm_stats=ABC11_LAST_COMMAND_NORM_STATS,
            last_command=True,
            rtc_max_delay=RTC_MAX_DELAY,
        ),
        pipeline=pipeline.override(prompts=codecs.ABC11_PROMPTS, last_command=True, committed_prefix=True),
    ),
}


if __name__ == '__main__':
    init_logging()
    cfn.cli(COMMANDS)
