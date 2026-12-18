"""The walk of a task graph and the checker, run against a stand-in checker."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pytest
from pydantic import ValidationError

from positronic.vendors.optimist.codecs import Camera
from positronic.vendors.optimist.task_graph import (
    DONE,
    Answer,
    Checker,
    CheckerError,
    CheckerModel,
    GraphWalk,
    Snapshot,
    TaskGraph,
    View,
)
from positronic.vendors.optimist.tests.optimist_stand_in import CheckerStandIn

YES, NO, MAYBE = (json.dumps({'answer': answer}) for answer in ('yes', 'no', 'maybe'))
FRAMES = {camera: np.zeros((48, 64, 3), dtype=np.uint8) for camera in Camera}
NOW = Snapshot(0, FRAMES, np.zeros(16, dtype=np.float32))


def _step(step_id: str, **changes) -> dict:
    """A step that runs once and goes to `done` at each end of its loop, with `changes`."""
    step = {'id': step_id, 'now': f'do {step_id}', 'view': 'top', 'until': f'Is {step_id} done?', 'max_visits': 1}
    return {**step, 'on_yes': DONE, 'on_limit': DONE, 'on_exhausted': DONE, **changes}


def _graph(*steps: dict) -> TaskGraph:
    return TaskGraph.model_validate({'task': 'set the table', 'start': steps[0]['id'], 'steps': list(steps)})


@contextmanager
def _walk(graph: TaskGraph, replies: list[str | None | int], max_chunks: int = 2) -> Iterator[GraphWalk]:
    stand_in = CheckerStandIn(replies)
    with stand_in.serve() as url:
        checker = Checker(url, CheckerModel(), timeout_s=60.0)
        try:
            yield GraphWalk(graph, checker, max_chunks)
        finally:
            checker.close()


def _ids(walk: GraphWalk, chunks: int) -> list[str | None]:
    """The step after each of `chunks` chunks."""
    ids = []
    for _ in range(chunks):
        prompt = walk.prompt(NOW, played=True)
        assert (prompt is None) == walk.done
        ids.append(None if walk.step is None else walk.step.id)
    return ids


def test_a_yes_goes_to_the_on_yes_step():
    graph = _graph(_step('lay', on_yes='fold'), _step('fold'))
    with _walk(graph, [YES, YES]) as walk:
        assert _ids(walk, 2) == ['fold', None]


def test_a_loop_of_max_chunks_with_no_yes_goes_to_the_on_limit_step():
    graph = _graph(_step('lay', on_limit='fold'), _step('fold'))
    with _walk(graph, [NO, NO], max_chunks=2) as walk:
        assert _ids(walk, 2) == ['lay', 'fold']


def test_an_answer_that_is_not_yes_or_no_runs_the_step_again_until_its_visits_run_out():
    graph = _graph(_step('lay', max_visits=2, on_limit='fold', on_exhausted='clean'), _step('fold'), _step('clean'))
    # The new loop counts its chunks from zero, so one no after it does not reach the limit of 2.
    with _walk(graph, [MAYBE, NO, MAYBE]) as walk:
        assert _ids(walk, 3) == ['lay', 'lay', 'clean']


def test_a_checker_failure_runs_the_step_again():
    graph = _graph(_step('lay', max_visits=2, on_limit='fold', on_exhausted='clean'), _step('fold'), _step('clean'))
    with _walk(graph, [500, NO, 500]) as walk:
        assert _ids(walk, 3) == ['lay', 'lay', 'clean']


def test_a_chunk_that_the_client_cuts_short_runs_the_step_again():
    graph = _graph(_step('lay', max_visits=2, on_limit='fold', on_exhausted='clean'), _step('fold'), _step('clean'))
    with _walk(graph, [NO, NO]) as walk:
        walk.prompt(NOW, played=True)
        walk.cut_short()
        assert _ids(walk, 1) == ['lay']
        walk.cut_short()
        assert walk.step is not None and walk.step.id == 'clean'


def test_a_walk_whose_exhausted_steps_lead_in_a_circle_is_done():
    graph = _graph(_step('lay', on_yes='fold', on_exhausted='fold'), _step('fold', on_yes='lay', on_exhausted='lay'))
    with _walk(graph, [YES, YES]) as walk:
        assert _ids(walk, 2) == ['fold', None]


def test_a_graph_whose_step_hands_the_decision_to_the_planner_is_refused():
    with pytest.raises(ValidationError, match='planner'):
        _graph(_step('lay', on_limit='planner'))


@pytest.mark.parametrize(
    'text, answer',
    [
        (json.dumps({'answer': ' Yes.'}), Answer.YES),
        (json.dumps({'answer': 'NO!'}), Answer.NO),
        (MAYBE, Answer.UNCERTAIN),
        ('yes', Answer.UNCERTAIN),
        (None, Answer.UNCERTAIN),
    ],
    ids=['yes', 'no', 'maybe', 'no_json', 'no_content'],
)
def test_the_checker_reads_its_reply_as_optimist_reads_it(text, answer, caplog):
    stand_in = CheckerStandIn([text])
    with stand_in.serve() as url, caplog.at_level(logging.WARNING):
        checker = Checker(url, CheckerModel(), timeout_s=60.0)
        assert checker.ask('Is the cup in the air?', View.TOP, FRAMES) is answer
        checker.close()

    assert (answer is Answer.UNCERTAIN) == any('no yes or no' in record.message for record in caplog.records)


def test_a_checker_answer_slower_than_the_checker_timeout_fails():
    stand_in = CheckerStandIn([json.dumps({'answer': 'yes'})], reply_delay_s=0.5)
    with stand_in.serve() as url:
        checker = Checker(url, CheckerModel(), timeout_s=0.1)
        with pytest.raises(CheckerError, match='Timeout'):
            checker.ask('Is the cup in the air?', View.TOP, FRAMES)
        checker.close()


def test_the_checker_asks_with_the_answer_settings_of_its_model():
    model = CheckerModel(name='other-checker', max_tokens=256, temperature=0.2, reasoning_effort='high')
    stand_in = CheckerStandIn([YES], model=model.name)
    with stand_in.serve() as url:
        checker = Checker(url, model, timeout_s=60.0)
        checker.probe()
        checker.ask('Is the cup in the air?', View.TOP, FRAMES)
        checker.close()

    (body,) = stand_in.requests
    assert body['model'] == 'other-checker'
    assert body['max_tokens'] == 256
    assert body['temperature'] == 0.2
    assert body['chat_template_kwargs'] == {'reasoning_effort': 'high'}
