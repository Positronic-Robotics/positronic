"""The planner mode of Optimist: a planner model picks the prompt of each chunk, as in Optimist's live planner.

Optimist's own planner side, its broker (`apps/planner_harness/broker.py`), runs beside the policy server. It holds the
planner's transcript, its prompts and tools, and the checker. This module is the rig side of Optimist's
`rig_client/link.py`: it asks the broker for each decision, and runs each `PolicyUntil` loop. The broker serves one JSON
line per request on a Unix socket.

A decision is a `Policy` prompt, which plays one chunk, a `PolicyUntil` prompt, which plays until the checker answers
yes about the named camera, or `Done`, which ends the episode. The adapter asks no failure question (`fail_if`).
"""

import json
import logging
import socket
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from positronic.vendors.optimist.codecs import Camera
from positronic.vendors.optimist.episode import NS
from positronic.vendors.optimist.task_graph import Answer, LoopEnd, Snapshot, UntilLoop, View, Walk, jpeg_base64
from positronic.vendors.optimist.wire import ARM_STATE_WIDTH, now_next_prompt

logger = logging.getLogger(__name__)

# Optimist's client tells the planner and the checker that each picture is the window of the policy's crop
# (`link.CROPPED_NOTE`).
CROPPED_NOTE = "Each camera's picture is cropped to the part of it the robot's policy sees."
# What the checker reads about the three pictures of a check with no camera named
# (`config.DEFAULT_CAMERA_DESCRIPTIONS['all']` of Optimist).
ALL_CAMERAS = (
    'The pictures show a two-armed robot now, from three cameras: the top camera, the left wrist camera and the right '
    "wrist camera. The robot's left arm is on the left of the top camera's picture."
)
# The name of the top picture of the previous chunk call.
PREVIOUS_TOP = 'previous_top'
ARM_NAMES = ('left arm', 'right arm')
# An arm that moves less than this is still, and an opening that changes less than this is no gripper change
# (`latent_prompt_controller.motion_summary` of Optimist).
STILL_M = 0.015
GRIPPER_CHANGE = 0.15


class BrokerError(RuntimeError):
    """The broker failed, gave no reply in time, or gave a reply that is not of its protocol."""


class Broker:
    """Optimist's planner broker on the Unix socket at `path`. Each request opens its own connection."""

    def __init__(self, path: Path):
        self._path = path

    def _ask(self, request: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        if timeout_s <= 0:
            raise BrokerError('The chunk call has no time left for the broker')
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(timeout_s)
                connection.connect(str(self._path))
                connection.sendall(json.dumps(request, allow_nan=False).encode() + b'\n')
                with connection.makefile('rb') as stream:
                    line = stream.readline()
            reply = json.loads(line)
        except (OSError, ValueError) as error:
            raise BrokerError(f'The broker at {self._path} failed: {error!r}') from error
        if not isinstance(reply, dict):
            raise BrokerError(f'The broker gave {reply!r}, not a JSON object')
        if 'error' in reply:
            raise BrokerError(f'The broker failed: {reply["error"]}')
        return reply

    def settings(self, timeout_s: float) -> str:
        """The label of the broker's settings: its planner, effort, checker and tools."""
        reply = self._ask({'kind': 'settings', 'set': {}}, timeout_s)
        if not isinstance(reply.get('settings'), str):
            raise BrokerError(f'The broker gave no settings label: {reply!r}')
        return reply['settings']

    def decide(self, request: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        return self._ask(request, timeout_s)

    def verify(self, request: dict[str, Any], timeout_s: float) -> Answer:
        reply = self._ask({'kind': 'verify', **request}, timeout_s)
        try:
            return Answer(reply.get('answer'))
        except ValueError:
            raise BrokerError(f'The broker gave no checker answer: {reply!r}') from None


class Command(BaseModel):
    """A decision of the planner that plays: a `Policy` prompt, or a `PolicyUntil` prompt with its question."""

    model_config = ConfigDict(extra='ignore', frozen=True)

    now: str
    next: str | None = None
    prompt: str
    view: View | None = None
    until: str | None = None
    fail_if: str | None = None


def arm_states(poses: np.ndarray) -> list[dict[str, Any]]:
    """The grasp point and the opening of each arm in `poses`, as Optimist's client reports them to the planner."""
    rows = np.asarray(poses, dtype=np.float64).reshape(-1, ARM_STATE_WIDTH)
    return [
        {'name': name, 'position_m': row[:3].tolist(), 'gripper_opening': float(np.clip(row[7], 0.0, 1.0))}
        for name, row in zip(ARM_NAMES, rows, strict=True)
    ]


def motion_text(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> str:
    """One line on how each arm moved between two `arm_states`: the distance, the vertical move and a gripper change."""
    parts = []
    for start, end in zip(before, after, strict=True):
        delta = np.subtract(end['position_m'], start['position_m'])
        words = []
        if (distance := float(np.linalg.norm(delta))) >= STILL_M:
            move = f'moved {100 * distance:.0f} cm'
            if abs(delta[2]) >= STILL_M:
                move += f' ({100 * abs(delta[2]):.0f} cm {"up" if delta[2] > 0 else "down"})'
            words.append(move)
        change = end['gripper_opening'] - start['gripper_opening']
        if change <= -GRIPPER_CHANGE:
            words.append('gripper closed')
        elif change >= GRIPPER_CHANGE:
            words.append('gripper opened')
        parts.append(f'{start["name"]}: {", ".join(words) if words else "still"}')
    return '; '.join(parts)


class PlannerWalk(Walk):
    """One episode of `task`, whose prompts the broker's planner picks. The episode starts at `start_ns` on the client's
    clock. Each chunk plays `chunk_rows` rows; a `PolicyUntil` loop plays at most `max_chunks` chunks.

    A decision ends with a prompt or with `Done`. A `PolicyUntil` loop asks the broker's checker after each chunk, and
    goes on with no decision while it answers no. Any other end of the loop goes back to the planner. The broker
    requests of one chunk call take at most `budget_s`. When a request fails or takes longer, the walk gives no prompt,
    so the arms hold, and asks again `retry_s` later on the client's clock.
    """

    def __init__(
        self,
        broker: Broker,
        task: str,
        start_ns: int,
        max_chunks: int,
        chunk_rows: int,
        budget_s: float,
        retry_s: float,
    ):
        self._broker = broker
        self._budget_s = budget_s
        self._retry_s = retry_s
        self._task = task
        self._start_ns = start_ns
        self._max_chunks = max_chunks
        self._chunk_rows = chunk_rows
        self._episode = uuid.uuid4().hex
        self._command: Command | None = None
        self._loop: UntilLoop | None = None
        self._done = False
        # What the next decision reads: the last chunk, the last loop, and the views and the arms of the last call.
        self._chunk_result: dict[str, Any] | None = None
        self._until_result: dict[str, Any] | None = None
        self._checks: list[dict[str, Any]] = []
        self._previous_top: np.ndarray | None = None
        self._previous_arms: list[dict[str, Any]] | None = None
        self._retry_ns: int | None = None

    @property
    def done(self) -> bool:
        return self._done

    def prompt(self, now: Snapshot, played: bool) -> str | None:
        deadline = time.monotonic() + self._budget_s
        if played:
            self._after_chunk(now, deadline)
        if self._command is None:
            if self._retry_ns is not None and now.time_ns < self._retry_ns:
                return None
            try:
                self._command = self._decide(now, deadline)
            except BrokerError as error:
                logger.error('No planner decision; the arms hold for %.1f s: %s', self._retry_s, error)
                self._retry_ns = now.time_ns + round(self._retry_s * NS)
                return None
            self._retry_ns = None
            if self._command is None:
                return None
        self._previous_top = now.frames[Camera.TOP]
        self._previous_arms = arm_states(now.poses)
        return self._command.prompt

    def cut_short(self) -> None:
        self._chunk_result = {'executed_steps': None, 'planned_steps': self._chunk_rows, 'rejection': None}
        if self._loop is not None:
            self._finish(LoopEnd.CUT_SHORT)
        self._command = None

    def _seconds(self, now: Snapshot) -> float:
        return (now.time_ns - self._start_ns) / NS

    def _after_chunk(self, now: Snapshot, deadline: float) -> None:
        """Ask the checker about the chunk of a `PolicyUntil` loop, and end the loop on its answer. A `Policy` prompt
        plays one chunk."""
        assert self._command is not None, 'A chunk plays a command'
        self._chunk_result = {'executed_steps': self._chunk_rows, 'planned_steps': self._chunk_rows, 'rejection': None}
        if self._loop is None:
            self._command = None
            return
        command = self._command
        check: dict[str, Any] = {'chunk': self._loop.chunks + 1, 'executed_seconds': self._seconds(now)}
        try:
            answer = self._broker.verify(self._check_request(command, now), deadline - time.monotonic())
            check['answer'] = answer.value
        except BrokerError as error:
            logger.error('The checker failed on %r: %s', command.until, error)
            answer = None
            check['error'] = str(error)
        self._checks.append(check)
        end = self._loop.after_chunk(answer)
        logger.info('Checker: %s -> %s (chunk %d of %d)', command.until, answer, self._loop.chunks, self._max_chunks)
        if end is not None:
            self._finish(end)
            self._command = None

    @staticmethod
    def _check_request(command: Command, now: Snapshot) -> dict[str, Any]:
        request = {
            'state': f'{ALL_CAMERAS} {CROPPED_NOTE}',
            'question': command.until,
            'role': 'until',
            'images': {camera.value: jpeg_base64(frame) for camera, frame in now.frames.items()},
            'cropped': True,
        }
        if command.view is not None:
            request['view'] = command.view.value
        return request

    def _finish(self, end: LoopEnd) -> None:
        """End the `PolicyUntil` loop for `end`, and keep its result for the next decision."""
        assert self._command is not None and self._loop is not None, 'Only a loop ends'
        command = self._command
        self._until_result = {
            'tool': 'PolicyUntil',
            'prompt': command.prompt,
            'view': None if command.view is None else command.view.value,
            'until': command.until,
            'fail_if': None,
            'reason': end.value,
            'completed_chunks': self._loop.chunks,
            'max_chunks': self._max_chunks,
            'checks': self._checks,
        }
        logger.info('PolicyUntil ended after %d of %d chunks: %s', self._loop.chunks, self._max_chunks, end)
        self._loop, self._checks = None, []

    def _decide(self, now: Snapshot, deadline: float) -> Command | None:
        """The planner's decision about `now`, or `None` when it ends the episode."""
        arms = arm_states(now.poses)
        observation = {
            'previous_rig_result': self._chunk_result,
            'previous_until_result': self._until_result,
            'until_max_chunks': self._max_chunks,
            'executed_seconds': self._seconds(now),
            'motion': None if self._previous_arms is None else motion_text(self._previous_arms, arms),
            'arms': arms,
            'views': CROPPED_NOTE,
        }
        frames: dict[str, np.ndarray] = {} if self._previous_top is None else {PREVIOUS_TOP: self._previous_top}
        frames.update({camera.value: frame for camera, frame in now.frames.items()})
        request = {
            'episode': self._episode,
            'task': self._task,
            'observation': json.dumps(observation),
            'images': {name: jpeg_base64(frame) for name, frame in frames.items()},
            'cropped': True,
        }
        reply = self._broker.decide(request, deadline - time.monotonic())
        if reply.get('done') is True:
            logger.info('The planner ended the episode')
            self._done = True
            return None
        try:
            command = Command.model_validate(reply)
        except ValidationError as error:
            raise BrokerError(f'The broker gave no command: {error}') from error
        if command.prompt != now_next_prompt(
            command.now.strip(), None if command.next is None else command.next.strip()
        ):
            raise BrokerError(f'The prompt {command.prompt!r} is not the Now/Next text of its steps')
        if command.fail_if is not None:
            logger.warning('The adapter asks no failure question; start the broker with fail_check off')
        self._chunk_result = self._until_result = None
        if command.until is not None:
            self._loop = UntilLoop(self._max_chunks)
        logger.info('Planner: %s%s', command.prompt, '' if command.until is None else f' until {command.until}')
        return command


class Planner:
    """The broker of a server, its settings label, the chunk cap of each `PolicyUntil` loop, the most time of the
    broker requests of one chunk call, and the wait after a failed request (`PlannerWalk`)."""

    def __init__(self, broker: Broker, label: str, max_chunks: int, budget_s: float, retry_s: float):
        self.broker = broker
        self.label = label
        self._max_chunks = max_chunks
        self._budget_s = budget_s
        self._retry_s = retry_s

    def walk(self, task: str, start_ns: int, chunk_rows: int) -> PlannerWalk:
        """A new episode of `task` that starts at `start_ns`, with chunks of `chunk_rows` rows."""
        return PlannerWalk(self.broker, task, start_ns, self._max_chunks, chunk_rows, self._budget_s, self._retry_s)
