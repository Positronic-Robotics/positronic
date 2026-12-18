"""The walk of the planner mode, run against a stand-in for Optimist's planner broker."""

import base64
import io
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest
from PIL import Image

from positronic import geom
from positronic.vendors.optimist import planner
from positronic.vendors.optimist.codecs import Camera
from positronic.vendors.optimist.planner import Broker, PlannerWalk
from positronic.vendors.optimist.task_graph import Snapshot
from positronic.vendors.optimist.tests.optimist_stand_in import DONE, BrokerStandIn, Held, policy, policy_until
from positronic.vendors.optimist.wire import bimanual_state

TASK = 'put the cup on the plate'
START_NS = 1_000_000_000
CHUNK_ROWS = 45
BUDGET_S = 150.0
RETRY_S = 2.0
LIFT = policy_until('lift the cup', 'Is the cup in the air?', next_step='place the cup')
PLACE = policy('place the cup')
NO, YES = {'answer': 'no', 'model': 'inkling-2-mini'}, {'answer': 'yes', 'model': 'inkling-2-mini'}


def _now(seconds: float, red: int = 0, lift_m: float = 0.0, left_opening: float = 1.0) -> Snapshot:
    """The sample `seconds` after the start of the episode. The red channel of the top window is `red`; the left grasp
    point is `lift_m` above its start."""
    frames = {camera: np.full((60, 80, 3), (0, 100, 200), dtype=np.uint8) for camera in Camera}
    frames[Camera.TOP][..., 0] = red
    left = geom.Transform3D(np.array([0.3, 0.2, 0.1 + lift_m]))
    right = geom.Transform3D(np.array([0.35, -0.25, 0.15]))
    poses = bimanual_state([(left, left_opening), (right, 0.0)])
    return Snapshot(START_NS + round(seconds * 1e9), frames, poses)


@contextmanager
def _walk(stand_in: BrokerStandIn, max_chunks: int = 5, budget_s: float = BUDGET_S) -> Iterator[PlannerWalk]:
    with stand_in.serve() as path:
        yield PlannerWalk(Broker(path), TASK, START_NS, max_chunks, CHUNK_ROWS, budget_s, RETRY_S)


def _observation(request: dict[str, Any]) -> dict[str, Any]:
    return json.loads(request['observation'])


def _red(picture: str) -> int:
    pixels = np.asarray(Image.open(io.BytesIO(base64.b64decode(picture))))
    return int(pixels[30, 40, 0])


def test_the_first_decision_sends_the_task_the_three_windows_and_the_state_of_the_arms():
    stand_in = BrokerStandIn([PLACE])
    with _walk(stand_in) as walk:
        prompt = walk.prompt(_now(1.5, red=90), played=False)

    assert prompt == 'Now: place the cup.'
    (request,) = stand_in.requests
    assert request['task'] == TASK and request['cropped'] is True
    assert list(request['images']) == ['top', 'left_wrist', 'right_wrist']
    assert abs(_red(request['images']['top']) - 90) <= 3
    observation = _observation(request)
    assert observation['previous_rig_result'] is None and observation['previous_until_result'] is None
    assert observation['until_max_chunks'] == 5
    assert observation['executed_seconds'] == pytest.approx(1.5)
    assert observation['motion'] is None
    assert observation['views'] == planner.CROPPED_NOTE
    left, right = observation['arms']
    assert left['name'] == 'left arm' and left['position_m'] == pytest.approx([0.3, 0.2, 0.1])
    assert left['gripper_opening'] == 1.0 and right['gripper_opening'] == 0.0


def test_a_policy_prompt_plays_one_chunk_and_the_next_decision_sees_the_previous_top_and_the_motion():
    stand_in = BrokerStandIn([PLACE, PLACE])
    with _walk(stand_in) as walk:
        walk.prompt(_now(1.5, red=90), played=False)
        walk.prompt(_now(3.5, red=180, lift_m=0.1, left_opening=0.0), played=True)

    first, second = stand_in.decision_requests
    assert first['episode'] == second['episode']
    assert list(second['images']) == ['previous_top', 'top', 'left_wrist', 'right_wrist']
    assert abs(_red(second['images']['previous_top']) - 90) <= 3
    assert abs(_red(second['images']['top']) - 180) <= 3
    observation = _observation(second)
    assert observation['previous_rig_result'] == {'executed_steps': 45, 'planned_steps': 45, 'rejection': None}
    assert observation['motion'] == 'left arm: moved 10 cm (10 cm up), gripper closed; right arm: still'
    assert stand_in.checker_requests == []


def test_a_policy_until_loop_plays_its_prompt_with_no_decision_while_the_checker_answers_no():
    stand_in = BrokerStandIn([LIFT, PLACE], answers=[NO, NO, YES])
    with _walk(stand_in) as walk:
        prompts = [walk.prompt(_now(1.5 + 2 * index), played=index > 0) for index in range(4)]

    lift = 'Now: lift the cup. Next: place the cup.'
    assert prompts == [lift, lift, lift, 'Now: place the cup.']
    assert len(stand_in.decision_requests) == 2
    questions = stand_in.checker_requests
    assert [question['question'] for question in questions] == ['Is the cup in the air?'] * 3
    assert {question['view'] for question in questions} == {'top'}
    assert {question['role'] for question in questions} == {'until'}
    assert list(questions[0]['images']) == ['top', 'left_wrist', 'right_wrist']
    until = _observation(stand_in.decision_requests[1])['previous_until_result']
    assert until['reason'] == 'yes' and until['completed_chunks'] == 3 and until['prompt'] == lift
    assert until['view'] == 'top' and until['until'] == 'Is the cup in the air?' and until['max_chunks'] == 5


@pytest.mark.parametrize(
    'answers, reason, chunks',
    [
        ([{'answer': 'uncertain', 'model': 'inkling-2-mini'}], 'uncertain', 1),
        ([{'error': 'RuntimeError: the checker is down'}], 'checker error', 1),
        ([{'answer': 'maybe'}], 'checker error', 1),
        ([NO, NO], 'chunk cap reached', 2),
    ],
    ids=['uncertain', 'checker_failure', 'bad_answer', 'chunk_cap'],
)
def test_any_other_end_of_a_loop_goes_back_to_the_planner(answers, reason, chunks):
    stand_in = BrokerStandIn([LIFT, PLACE], answers=answers)
    with _walk(stand_in, max_chunks=2) as walk:
        walk.prompt(_now(1.5), played=False)
        prompts = [walk.prompt(_now(3.5 + 2 * index), played=True) for index in range(chunks)]

    assert prompts[-1] == 'Now: place the cup.'
    until = _observation(stand_in.decision_requests[1])['previous_until_result']
    assert until['reason'] == reason and until['completed_chunks'] == chunks


def test_a_chunk_that_the_client_cuts_short_ends_the_loop_with_no_question():
    stand_in = BrokerStandIn([LIFT, PLACE])
    with _walk(stand_in) as walk:
        walk.prompt(_now(1.5), played=False)
        walk.cut_short()
        prompt = walk.prompt(_now(2.0), played=False)

    assert prompt == 'Now: place the cup.'
    assert stand_in.checker_requests == []
    observation = _observation(stand_in.decision_requests[1])
    assert observation['previous_until_result']['reason'] == 'chunk rejected or cut short'
    assert observation['previous_until_result']['completed_chunks'] == 0
    assert observation['previous_rig_result'] == {'executed_steps': None, 'planned_steps': 45, 'rejection': None}


def test_done_ends_the_walk():
    stand_in = BrokerStandIn([PLACE, DONE])
    with _walk(stand_in) as walk:
        walk.prompt(_now(1.5), played=False)
        assert not walk.done
        assert walk.prompt(_now(3.5), played=True) is None
        assert walk.done


def test_a_failed_decision_holds_the_arms_and_asks_again_after_the_retry_wait():
    stand_in = BrokerStandIn([{'error': 'RuntimeError: The planner exhausted its tool turns'}, PLACE])
    with _walk(stand_in) as walk:
        held = [walk.prompt(_now(seconds), played=False) for seconds in (1.5, 1.5 + RETRY_S / 2)]
        asked = len(stand_in.requests)
        prompt = walk.prompt(_now(1.5 + RETRY_S), played=False)

    assert held == [None, None] and not walk.done
    assert asked == 1
    assert prompt == 'Now: place the cup.'


def test_a_decision_that_takes_longer_than_the_budget_holds_the_arms():
    stand_in = BrokerStandIn([1.0])
    with _walk(stand_in, budget_s=0.3) as walk:
        started = time.monotonic()
        prompt = walk.prompt(_now(1.5), played=False)
        took = time.monotonic() - started

    assert prompt is None and not walk.done
    assert took < 0.9


def test_a_decision_past_the_budget_gives_its_prompt_at_the_next_call_with_no_second_decision():
    decision = Held(PLACE)
    stand_in = BrokerStandIn([decision])
    with _walk(stand_in, budget_s=0.3) as walk:
        held = walk.prompt(_now(1.5), played=False)
        decision.release.set()
        prompt = walk.prompt(_now(1.55), played=False)

    assert held is None
    assert prompt == 'Now: place the cup.'
    assert len(stand_in.decision_requests) == 1


def test_the_checker_and_the_decision_of_one_call_share_the_budget():
    stand_in = BrokerStandIn([LIFT, 0.5], answers=[0.4])
    with _walk(stand_in, budget_s=0.6) as walk:
        walk.prompt(_now(1.5), played=False)
        started = time.monotonic()
        prompt = walk.prompt(_now(3.5), played=True)
        took = time.monotonic() - started

    # The checker gives no answer in 0.4 s, which ends the loop; the decision has the 0.2 s left of the budget.
    assert prompt is None
    assert took < 0.75


def test_a_command_whose_prompt_is_not_the_text_of_its_steps_holds_the_arms():
    stand_in = BrokerStandIn([{**PLACE, 'prompt': 'Now: lift the cup.'}])
    with _walk(stand_in) as walk:
        assert walk.prompt(_now(1.5), played=False) is None
        assert not walk.done


def test_the_settings_probe_reads_the_label_of_the_broker():
    stand_in = BrokerStandIn([])
    with stand_in.serve() as path:
        label = Broker(path).settings(timeout_s=1.0)

    assert 'claude-opus' in label
    assert stand_in.requests == [{'kind': 'settings', 'set': {}}]
