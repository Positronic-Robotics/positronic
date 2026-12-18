"""The task-graph mode of Optimist: the steps of a task, baked once, and a checker model that tells when a step is done.

A task graph is the JSON file that Optimist's `apps/planner_harness/planner/bake.py` writes, one file per task. Each
step gives the Now/Next prompt, the camera and the yes/no question of the checker, and the step that follows each
end of its loop. A loop plays one chunk after the other, and asks the checker after each chunk. The loop ends:

- on a yes: the walk goes to `on_yes`;
- after `max_chunks` chunks with no yes: the walk goes to `on_limit`;
- on another answer, a checker failure, or a chunk that the client cuts short: the step runs again.

A target is a step id, or `done`, which ends the episode. A step runs at most `max_visits` loops; after that the walk
goes to its `on_exhausted` target. These are the rules of Optimist's `task_graph.GraphRunner`, with no planner model
and no failure question.

The planner mode (`planner.py`) runs the same loops, and takes its prompts from a planner model in place of a graph.
"""

import base64
import json
import logging
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import httpx
import numpy as np
from positronic_model_server.serialization import pillow_jpeg
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from positronic.vendors.optimist.codecs import TILE_SHAPE, Camera
from positronic.vendors.optimist.wire import now_next_prompt, task_text

logger = logging.getLogger(__name__)

DONE = 'done'
# The file of general lessons beside the graphs of Optimist's console, which holds no graph.
LESSONS_FILE = 'lessons.json'


class View(StrEnum):  # NOLINT(dup_struct): a checker view of a graph step; it adds BOTH_WRISTS to `codecs.Camera`
    """The pictures that the checker gets for a step: one camera, or both wrist cameras."""

    TOP = Camera.TOP.value
    LEFT_WRIST = Camera.LEFT_WRIST.value
    RIGHT_WRIST = Camera.RIGHT_WRIST.value
    BOTH_WRISTS = 'both_wrists'

    @property
    def cameras(self) -> tuple[Camera, ...]:
        if self is View.BOTH_WRISTS:
            return Camera.LEFT_WRIST, Camera.RIGHT_WRIST
        return (Camera(self.value),)


# What the checker reads about the pictures of each view (`config.DEFAULT_CAMERA_DESCRIPTIONS` of Optimist).
VIEW_DESCRIPTIONS = {
    View.TOP: (
        "The picture is from a camera above a two-armed robot, looking down at its table. The robot's left arm is on "
        "the picture's left."
    ),
    View.LEFT_WRIST: (
        "The picture is from a camera on a two-armed robot's left wrist, looking past its gripper's fingers."
    ),
    View.RIGHT_WRIST: (
        "The picture is from a camera on a two-armed robot's right wrist, looking past its gripper's fingers."
    ),
    View.BOTH_WRISTS: (
        "The pictures are from cameras on a two-armed robot's left and right wrists, each looking past its own "
        "gripper's fingers."
    ),
}


class Step(BaseModel):
    """One step of a task graph: its prompt, its checker question, and the target of each end of its loop."""

    model_config = ConfigDict(extra='ignore', frozen=True)

    id: str
    now: str
    next: str | None = None
    view: View
    until: str
    on_yes: str
    on_limit: str
    max_visits: int
    on_exhausted: str

    @property
    def prompt(self) -> str:
        return now_next_prompt(self.now, self.next)


class TaskGraph(BaseModel):
    """The steps of one task, from the step `start`."""

    model_config = ConfigDict(extra='ignore', frozen=True)

    task: str
    start: str
    steps: tuple[Step, ...]

    @model_validator(mode='after')
    def _targets_are_steps(self) -> 'TaskGraph':
        ids = [step.id for step in self.steps]
        if len(set(ids)) != len(ids) or DONE in ids:
            raise ValueError(f'The step ids must be distinct and not {DONE!r}: {ids}')
        targets = {self.start} | {
            target for step in self.steps for target in (step.on_yes, step.on_limit, step.on_exhausted)
        }
        if unknown := targets - {*ids, DONE}:
            raise ValueError(f'The graph of {self.task!r} names targets that are no step: {sorted(unknown)}')
        return self

    def step(self, step_id: str) -> Step:
        return next(step for step in self.steps if step.id == step_id)


def load_task_graphs(directory: Path) -> dict[str, TaskGraph]:
    """The task graphs of the JSON files in `directory`, by `task_text` of their task. A directory that is missing or
    holds no graph, and a file that is not a valid graph, raise."""
    if not directory.is_dir():
        raise FileNotFoundError(f'There is no task graph directory {directory}')
    graphs = {}
    for path in sorted(directory.glob('*.json')):
        if path.name == LESSONS_FILE:
            continue
        try:
            graph = TaskGraph.model_validate_json(path.read_text())
        except ValidationError as error:
            raise ValueError(f'{path} is not a valid task graph: {error}') from error
        key = task_text(graph.task)
        if key in graphs:
            raise ValueError(f'Two files in {directory} hold a graph of {key!r}')
        graphs[key] = graph
    if not graphs:
        raise ValueError(f'{directory} holds no task graph')
    return graphs


class Answer(StrEnum):
    YES = 'yes'
    NO = 'no'
    # Any reply that is not yes or no.
    UNCERTAIN = 'uncertain'


class LoopEnd(StrEnum):
    """Why a loop ended, in the words of Optimist's rig client (`link.PlannerLink._finish`)."""

    YES = 'yes'
    UNCERTAIN = 'uncertain'
    CHECKER_ERROR = 'checker error'
    CHUNK_CAP = 'chunk cap reached'
    CUT_SHORT = 'chunk rejected or cut short'


class UntilLoop:
    """The chunks of one prompt, which play until the checker answers yes. The loop ends on any answer that is not
    no, on a checker failure, after `max_chunks` chunks, or on a chunk that the client cuts short."""

    def __init__(self, max_chunks: int):
        self.max_chunks = max_chunks
        self.chunks = 0

    def after_chunk(self, answer: Answer | None) -> LoopEnd | None:
        """Count a chunk that played to its end, and give why the loop ends on the checker's `answer` about it
        (`None` for a checker failure), or `None` when the loop goes on."""
        self.chunks += 1
        if answer is None:
            return LoopEnd.CHECKER_ERROR
        if answer is not Answer.NO:
            return LoopEnd(answer.value)
        return LoopEnd.CHUNK_CAP if self.chunks >= self.max_chunks else None


class CheckerError(RuntimeError):
    """The checker server failed, or gave a reply that is not a chat completion."""


# The JSON schema of the checker's reply, which the server holds the reply to.
YES_NO_SCHEMA = {
    'type': 'object',
    'properties': {'answer': {'type': 'string', 'enum': ['yes', 'no']}},
    'required': ['answer'],
    'additionalProperties': False,
}


# Optimist's client sends each picture to the checker and the planner as a JPEG of this quality.
JPEG_QUALITY = 92
# The question that the load asks the checker about a black picture, so that the first question of a step finds the
# checker warm.
WARM_QUESTION = 'Is the table empty?'


def jpeg_base64(frame: np.ndarray) -> str:
    """`frame` as a JPEG of `JPEG_QUALITY`, in base64."""
    return base64.b64encode(pillow_jpeg(np.ascontiguousarray(frame, dtype=np.uint8), JPEG_QUALITY)).decode()


class _Reply(BaseModel):
    answer: str


@dataclass(frozen=True)
class CheckerModel:
    """The checker model and the settings of its answers. The defaults are those of Optimist's catalogue entry
    `inkling-2-mini` (`apps/planner_harness/models.json`)."""

    name: str = 'inkling-2-mini'
    max_tokens: int = 1024
    temperature: float = 1.0
    # The server's chat template reads it, so the values that it takes depend on the model.
    reasoning_effort: str = 'low'


class Checker:
    """A checker model on an OpenAI-compatible server at `url`, which answers a yes/no question about pictures, as
    Optimist's `providers.yes_no` asks it."""

    def __init__(self, url: str, model: CheckerModel, timeout_s: float):
        self._model = model
        self._client = httpx.Client(base_url=url, timeout=timeout_s)

    def probe(self) -> None:
        """Raise unless the server answers and serves the model."""
        try:
            response = self._client.get('/v1/models')
            response.raise_for_status()
            served = [entry['id'] for entry in response.json()['data']]
        except (httpx.HTTPError, ValueError, LookupError, TypeError) as error:
            raise CheckerError(f'The checker gives no model list: {error!r}') from error
        if self._model.name not in served:
            raise CheckerError(f'The checker serves {served}, not {self._model.name!r}')

    def warm(self) -> None:
        """Ask `WARM_QUESTION` about a black top picture of the size of a tile."""
        self.ask(WARM_QUESTION, View.TOP, {Camera.TOP: np.zeros((*TILE_SHAPE, 3), dtype=np.uint8)})

    def ask(self, question: str, view: View, frames: dict[Camera, np.ndarray]) -> Answer:
        """The answer to `question` about the frames of the cameras of `view`."""
        cameras = view.cameras
        labels = ', '.join(
            f'[attached frame {number}] ({camera.value.replace("_", " ")} camera)'
            for number, camera in enumerate(cameras, start=1)
        )
        where = f'The picture is {labels}.' if len(cameras) == 1 else f'The pictures are {labels}.'
        prompt = f'{VIEW_DESCRIPTIONS[view]} {where}\nQuestion: {question}\nAnswer yes or no.'
        pictures = [
            {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + jpeg_base64(frames[camera])}}
            for camera in cameras
        ]
        schema_text = 'Reply with only the JSON object, matching this JSON schema: ' + json.dumps(YES_NO_SCHEMA)
        body = {
            'model': self._model.name,
            'messages': [
                {
                    'role': 'user',
                    'content': [{'type': 'text', 'text': prompt}, *pictures, {'type': 'text', 'text': schema_text}],
                }
            ],
            'max_tokens': self._model.max_tokens,
            'temperature': self._model.temperature,
            'chat_template_kwargs': {'reasoning_effort': self._model.reasoning_effort},
            'response_format': {
                'type': 'json_schema',
                'json_schema': {'name': 'reply', 'strict': True, 'schema': YES_NO_SCHEMA},
            },
        }
        try:
            response = self._client.post('/v1/chat/completions', json=body)
            response.raise_for_status()
            text = response.json()['choices'][0]['message']['content']
        except (httpx.HTTPError, ValueError, LookupError, TypeError) as error:
            raise CheckerError(f'The checker failed on {question!r}: {error!r}') from error
        return self._answer(question, text)

    @staticmethod
    def _answer(question: str, text: str | None) -> Answer:
        """The answer in the text of the checker's reply, as Optimist's `providers.yes_no` reads it."""
        try:
            word = _Reply.model_validate_json(text or '').answer.strip().lower().rstrip('.!')
        except ValidationError:
            word = None
        if word in (Answer.YES, Answer.NO):
            return Answer(word)
        logger.warning('The checker gave no yes or no to %r: %r', question, text)
        return Answer.UNCERTAIN

    def close(self) -> None:
        self._client.close()


@dataclass(frozen=True)
class Snapshot:
    """The sample at which a chunk is due, as a walk sees it: its time on the client's clock, the window of each camera
    at the camera's own resolution, and the gripper poses (`wire.bimanual_state`)."""

    time_ns: int
    frames: dict[Camera, np.ndarray]
    poses: np.ndarray


class Walk(ABC):
    """The prompts of one episode, from a task graph or from a planner model."""

    @property
    @abstractmethod
    def done(self) -> bool:
        """Whether the walk ended the episode."""

    @abstractmethod
    def prompt(self, now: Snapshot, played: bool) -> str | None:
        """The prompt of the chunk that is due at `now`, or `None` for no chunk: the walk is done, or it waits.
        `played` says that the last chunk played to its end after the last prompt."""

    @abstractmethod
    def cut_short(self) -> None:
        """End the loop of the last prompt, because the client cut its chunk short."""


class GraphWalk(Walk):
    """One episode's walk through a task graph. `step` is the step that plays, or `None` once the walk is done."""

    def __init__(self, graph: TaskGraph, checker: Checker, max_chunks: int):
        self._graph = graph
        self._checker = checker
        self._max_chunks = max_chunks
        self._visits: Counter[str] = Counter()
        self._loop = UntilLoop(max_chunks)
        self.step: Step | None = None
        self._go(graph.start)

    def _go(self, target: str) -> None:
        """Start a loop of `target`, or of the first step that its `on_exhausted` chain reaches with visits left."""
        passed = set()
        while target != DONE and target not in passed:
            step = self._graph.step(target)
            if self._visits[target] < step.max_visits:
                self._visits[target] += 1
                self.step, self._loop = step, UntilLoop(self._max_chunks)
                logger.info('Task graph step %s: %s', step.id, step.prompt)
                return
            passed.add(target)
            target = step.on_exhausted
        self.step = None
        logger.info('The task graph is done')

    @property
    def done(self) -> bool:
        return self.step is None

    def prompt(self, now: Snapshot, played: bool) -> str | None:
        if played:
            self._after_chunk(now.frames)
        return None if self.step is None else self.step.prompt

    def _after_chunk(self, frames: dict[Camera, np.ndarray]) -> None:
        """Ask the checker about `frames`, which the cameras took after a chunk of the step, and follow its answer."""
        assert self.step is not None, 'A done walk plays no chunk'
        step = self.step
        try:
            answer = self._checker.ask(step.until, step.view, frames)
        except CheckerError as error:
            # A checker failure ends the loop with no answer, and the episode goes on with the step again.
            logger.error('Task graph step %s: %s', step.id, error)
            answer = None
        end = self._loop.after_chunk(answer)
        logger.info('Checker: %s -> %s (chunk %d of step %s)', step.until, answer, self._loop.chunks, step.id)
        if end is LoopEnd.YES:
            self._go(step.on_yes)
        elif end is LoopEnd.CHUNK_CAP:
            self._go(step.on_limit)
        elif end is not None:
            logger.info('Task graph step %s runs again: %s', step.id, end)
            self._go(step.id)

    def cut_short(self) -> None:
        """End the loop of the step with no answer, and run the step again."""
        assert self.step is not None, 'A done walk plays no chunk'
        logger.info('Task graph step %s runs again: %s', self.step.id, LoopEnd.CUT_SHORT)
        self._go(self.step.id)


class TaskGraphs:
    """The task graphs of a server by `task_text` of their task, and the checker that their walks ask. A step that plays
    `max_chunks` chunks with no yes ends its loop."""

    def __init__(self, graphs: dict[str, TaskGraph], checker: Checker, max_chunks: int):
        self._graphs = graphs
        self._checker = checker
        self._max_chunks = max_chunks

    @property
    def tasks(self) -> list[str]:
        return sorted(self._graphs)

    def walk(self, task: str) -> GraphWalk:
        """A new walk through the graph of `task`."""
        graph = self._graphs.get(task_text(task))
        if graph is None:
            raise ValueError(f'No task graph for {task!r}; the graphs are for {self.tasks}')
        return GraphWalk(graph, self._checker, self._max_chunks)

    def close(self) -> None:
        self._checker.close()
