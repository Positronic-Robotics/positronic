import re
from contextlib import closing

import pytest

from positronic import geom, keys
from positronic.drivers.roboarm.command import CartesianPosition
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry
from positronic.eval import InferenceCharge
from positronic.policy import control
from positronic.policy.base import Policy, PolicyEnd, Processor, Step
from positronic.policy.codecs import PolicyCommandError
from positronic.policy.dagger import BASE, MANAGER, Dagger
from positronic.policy.executor import Executor
from positronic.policy.help import (
    AnswerPress,
    Help,
    HelpAnswer,
    HelpKind,
    HelpOutcome,
    HelpResult,
    WaitingHelp,
    Withdraw,
)
from positronic.policy.keys import CALL
from positronic.policy.needs import Needs, UnmetNeeds, needs_entry
from positronic.policy.routines import (
    HOLD_NS,
    OperatorAnswer,
    OperatorControl,
    WithTimeout,
    ask,
    joined_meta,
    run_policy,
    wait_for,
)
from positronic.policy.selector import Role, Selector, Source
from positronic.policy.sequential import Sequential
from positronic.policy.tests.fakes import DueAnswer

SECOND = 1_000_000_000
SOURCE = control.CONTROL_SOURCE
LAST = control.CONTROL_LAST_HELP_ANSWER
HELPERS = {control.CONTROL_HAS_HELPER: True}
QUESTION = 'Is the cube in the gripper?'
INSTRUCTION = 'Finish the grasp'
APPROVE = Help(kind=HelpKind.APPROVE, reason=QUESTION)
TAKEOVER = Help(kind=HelpKind.TAKEOVER, reason=INSTRUCTION)
DONE = Help(kind=HelpKind.APPROVE, reason=f'Done? {INSTRUCTION}')
WRIST = needs_entry(Needs(observations=(keys.WRIST_IMAGE,)))
TCP = ee_frames_entry({keys.EE_POSE: EEFrame(site='tcp')})
FLANGE = ee_frames_entry({keys.EE_POSE: EEFrame(site='flange')})


class Steps(Policy):
    """Write ``started`` and ``writes`` as it starts, then yield ``steps`` in order until a ``PolicyEnd``. Count each
    close."""

    def __init__(self, *steps, meta=None, writes=None):
        self.steps, self.metadata, self.writes, self.closes = steps, meta or {}, writes or {}, 0

    def meta(self):
        return self.metadata

    def run(self, runtime):
        for name, value in {'started': True, **self.writes}.items():
            runtime.set_metadata(name, value)
        try:
            yield
            for step in self.steps:
                if isinstance(step, PolicyEnd):
                    return step
                yield step
            pytest.fail('Steps advanced past its last step')
        finally:
            self.closes += 1


class Program(Policy):
    def __init__(self, body, meta=None):
        self.body, self.metadata = body, meta or {}

    def meta(self):
        return self.metadata

    def run(self, runtime):
        obs = yield
        return (yield from self.body(runtime, obs))


class Locate(Processor):
    def run(self, runtime):
        obs = yield
        yield Step({}, 10, {'task': obs[keys.TASK]})
        return f'cube of {obs[keys.TASK]}'


class Returns(Processor):
    def __init__(self, value):
        self.value = value

    def run(self, runtime, question):
        yield
        return self.value


class Scripted(Policy):
    def __init__(self, *steps):
        self.steps = steps

    def run(self, runtime):
        yield
        steps = iter(self.steps)
        while True:
            yield next(steps, Step({}, 10))


class Presser(Policy):
    def __init__(self, answer):
        self.answer = answer

    def run(self, runtime):
        obs = yield
        while True:
            waiting = obs.get(control.CONTROL_WAITING_HELP)
            if waiting is None:
                obs = yield Step({}, 10)
            else:
                n = WaitingHelp.model_validate_json(waiting).n
                obs = yield Step(AnswerPress(answer=self.answer, time=1, n=n).to_commands(), 10)


def recorded(call, seen, *then, meta=None):
    def program(runtime, obs):
        result, obs = yield from call(runtime, obs)
        seen.append(result)
        for step in then:
            obs = yield step
        return PolicyEnd.COMPLETE

    return Program(program, meta)


def asks(by=None):
    return lambda runtime, obs: ask(runtime, QUESTION, obs, by=by, name='check')


def hands_over(by=None):
    return lambda runtime, obs: run_policy(runtime, by or OperatorControl(), obs, name='check', instruction=INSTRUCTION)


def result_json(request, outcome, n, answer=None):
    return HelpResult(request=request, outcome=outcome, answer=answer, n=n).model_dump_json()


@pytest.fixture
def clock():
    return [0]


@pytest.fixture
def runtime(clock):
    with closing(Executor(lambda: clock[0], simulated=True, charge=InferenceCharge.NONE)) as runtime:
        yield runtime


def test_run_policy_runs_a_policy_under_its_class_name_and_returns_its_end_and_the_obs_that_it_ended_on(runtime):
    seen = []

    def body(runtime, obs):
        end, obs = yield from run_policy(runtime, Steps(Step({'joint': 1}, 10, {'score': 2}), PolicyEnd.COMPLETE), obs)
        seen.append((end, obs))
        return end

    with closing(runtime.start(Program(body))) as run:
        assert run.send({'n': 1}) == Step({'joint': 1}, 10, {CALL: 'steps#1', 'steps.score': 2})
        with pytest.raises(StopIteration) as stop:
            run.send({'n': 2})
    assert stop.value.value is PolicyEnd.COMPLETE
    assert seen == [(PolicyEnd.COMPLETE, {'n': 2})]
    assert runtime.metadata_snapshot() == {'steps.started': True}


def test_run_policy_returns_the_result_of_a_processor_and_gives_the_call_the_instruction_as_its_task(runtime):
    seen = []

    def body(runtime, obs):
        cube, obs = yield from run_policy(runtime, Locate(), obs, instruction='the red cube')
        seen.append((cube, obs))
        yield Step({'cube': cube}, 10)
        return PolicyEnd.COMPLETE

    with closing(runtime.start(Program(body))) as run:
        assert run.send({keys.TASK: 'stack the cubes'}) == Step(
            {}, 10, {CALL: 'locate#1', 'locate.task': 'the red cube'}
        )
        assert run.send({keys.TASK: 'stack the cubes', 'n': 2}) == Step({'cube': 'cube of the red cube'}, 10)
    assert seen == [('cube of the red cube', {keys.TASK: 'stack the cubes', 'n': 2})]


def test_a_policy_that_gives_up_is_closed_before_the_next_call_starts(runtime):
    grip = Steps(Step({'grip': 1}, 10), PolicyEnd.GIVE_UP)
    seen = []

    def body(runtime, obs):
        end, obs = yield from run_policy(runtime, grip, obs)
        seen.append((end, grip.closes))
        end, obs = yield from run_policy(runtime, Steps(Step({'joint': 0}, 10), PolicyEnd.COMPLETE), obs, name='home')
        return end

    with closing(runtime.start(Program(body))) as run:
        assert run.send({}) == Step({'grip': 1}, 10, {CALL: 'steps#1'})
        assert run.send({}) == Step({'joint': 0}, 10, {CALL: 'home#1'})
    assert seen == [(PolicyEnd.GIVE_UP, 1)]


def test_the_call_tag_counts_the_calls_of_each_name_by_their_caller_and_joins_a_call_inside_a_call(runtime):
    def grip(value):
        return Steps(Step({'grip': value}, 10, {'score': value}), PolicyEnd.COMPLETE)

    def pick_body(runtime, obs):
        for value in (1, 2):
            _, obs = yield from run_policy(runtime, grip(value), obs, name='grip')
        return PolicyEnd.COMPLETE

    def body(runtime, obs):
        _, obs = yield from run_policy(runtime, grip(0), obs, name='grip')
        _, obs = yield from run_policy(runtime, Program(pick_body), obs, name='pick')
        _, obs = yield from run_policy(runtime, Program(pick_body), obs, name='pick')
        return PolicyEnd.COMPLETE

    with closing(runtime.start(Program(body))) as run:
        tags = [run.send({}).outputs for _ in range(5)]
    assert tags == [
        {CALL: 'grip#1', 'grip.score': 0},
        {CALL: 'pick#1/grip#1', 'pick.grip.score': 1},
        {CALL: 'pick#1/grip#2', 'pick.grip.score': 2},
        {CALL: 'pick#2/grip#1', 'pick.grip.score': 1},
        {CALL: 'pick#2/grip#2', 'pick.grip.score': 2},
    ]


@pytest.mark.parametrize('name', ['', 'arm.grip', 'grip#2', 'pick/grip'])
def test_run_policy_refuses_a_name_that_records_cannot_hold(runtime, name):
    call = recorded(lambda runtime, obs: run_policy(runtime, Steps(PolicyEnd.COMPLETE), obs, name=name), [])
    with closing(runtime.start(call)) as run, pytest.raises(ValueError, match='is not a call name'):
        run.send({})


@pytest.mark.parametrize(
    ('policy', 'missing'),
    [
        (Steps(PolicyEnd.COMPLETE, meta=WRIST), keys.WRIST_IMAGE),
        (Steps(PolicyEnd.COMPLETE, writes=WRIST), keys.WRIST_IMAGE),
        (Steps(PolicyEnd.COMPLETE, writes=TCP), keys.EE_POSE),
    ],
)
def test_run_policy_refuses_a_policy_whose_observation_or_pose_the_run_does_not_give(runtime, policy, missing):
    call = recorded(lambda runtime, obs: run_policy(runtime, policy, obs, name='grasp'), [])
    with closing(runtime.start(call)) as run, pytest.raises(UnmetNeeds, match=re.escape(missing)):
        run.send({})


def test_run_policy_refuses_a_policy_that_states_another_frame_than_the_source_that_runs_it(runtime):
    grasp = Steps(PolicyEnd.COMPLETE, writes=FLANGE)
    call = recorded(lambda runtime, obs: run_policy(runtime, grasp, obs, name='grasp'), [], meta=TCP)
    with closing(runtime.start(Dagger(call, Presser(HelpAnswer.YES)))) as run:
        with pytest.raises(ValueError, match='does not state the same frames'):
            run.send({keys.EE_POSE: geom.Transform3D.identity})


@pytest.mark.parametrize(
    ('checked', 'stated'),
    [
        ({keys.EE_POSE: EEFrame(site='tcp')}, FLANGE),
        ({}, TCP),
        ({keys.EE_POSE: EEFrame(site='tcp')}, ee_frames_entry({keys.TARGET_EE_POSE: EEFrame(site='tcp')})),
    ],
    ids=['another_frame', 'a_caller_with_no_frames', 'a_frame_that_the_caller_lacks'],
)
def test_run_policy_refuses_a_policy_that_states_a_frame_that_the_episode_does_not_state(runtime, checked, stated):
    remote = Steps(PolicyEnd.COMPLETE, writes=stated)
    call = recorded(lambda runtime, obs: run_policy(runtime, remote, obs, name='remote'), [])
    with closing(runtime.start(call)) as run:
        runtime.frames = checked  # The harness keeps the frames that it checked.
        with pytest.raises(ValueError, match='does not state the same frames'):
            run.send({keys.EE_POSE: geom.Transform3D.identity})


def test_run_policy_refuses_a_pose_command_on_a_channel_whose_frame_the_policy_does_not_state(runtime):
    move = Steps(Step({keys.ROBOT_COMMAND: CartesianPosition(geom.Transform3D.identity)}, 10), PolicyEnd.COMPLETE)
    call = recorded(lambda runtime, obs: run_policy(runtime, move, obs, name='move'), [])
    with closing(runtime.start(call)) as run, pytest.raises(PolicyCommandError, match='states no'):
        run.send({})


def test_run_policy_needs_no_observation_for_a_command_pose_that_the_policy_states(runtime):
    command_frames = {keys.TARGET_EE_POSE: EEFrame(site='tcp')}
    move_step = Step({keys.ROBOT_COMMAND: CartesianPosition(geom.Transform3D.identity)}, 10)
    move = Steps(move_step, PolicyEnd.COMPLETE, meta=ee_frames_entry(command_frames))
    call = recorded(lambda runtime, obs: run_policy(runtime, move, obs, name='move'), [])
    with closing(runtime.start(call)) as run:
        runtime.frames = command_frames
        assert run.send({}) == Step(move_step.commands, 10, {CALL: 'move#1'})


def test_wait_for_holds_the_rig_until_the_answer_is_done(runtime, clock):
    answer = DueAnswer(runtime, 'cube', SECOND // 10 + 1)

    def body(runtime, obs):
        found, obs = yield from wait_for(runtime, answer, obs)
        yield Step({'found': found}, runtime.time_ns, {'n': obs['n']})
        return PolicyEnd.COMPLETE

    with closing(runtime.start(Program(body))) as run:
        assert run.send({'n': 1}) == Step({}, HOLD_NS)
        clock[0] = HOLD_NS
        assert run.send({'n': 2}) == Step({}, 2 * HOLD_NS)
        clock[0] = 2 * HOLD_NS
        assert run.send({'n': 3}) == Step({'found': 'cube'}, 2 * HOLD_NS, {'n': 3})


@pytest.mark.parametrize(
    ('result', 'expected'), [(True, True), (False, False), (None, None), (PolicyEnd.GIVE_UP, None)]
)
def test_ask_by_a_processor_returns_its_answer_with_no_step_and_none_for_no_answer(runtime, result, expected):
    seen = []
    with closing(runtime.start(recorded(asks(Returns(result)), seen, Step({'joint': 1}, 10)))) as run:
        assert run.send({}) == Step({'joint': 1}, 10)
    assert seen == [expected]


def test_ask_refuses_a_result_that_is_not_a_bool_or_no_answer(runtime):
    with (
        closing(runtime.start(recorded(asks(Returns('yes')), []))) as run,
        pytest.raises(TypeError, match='not a bool'),
    ):
        run.send({})


@pytest.mark.parametrize(
    ('outcome', 'answer', 'expected'),
    [
        (HelpOutcome.ANSWERED, HelpAnswer.YES, True),
        (HelpOutcome.ANSWERED, HelpAnswer.NO, False),
        (HelpOutcome.HANDED_BACK, None, None),
    ],
)
def test_operator_answer_sends_no_request_first_then_the_request_until_its_result(runtime, outcome, answer, expected):
    old = result_json(TAKEOVER, HelpOutcome.HANDED_BACK, 1)
    new = result_json(APPROVE, outcome, 2, answer)
    seen = []
    tag = {CALL: 'operator_answer#1'}
    with closing(runtime.start(recorded(lambda runtime, obs: ask(runtime, QUESTION, obs), seen))) as run:
        assert run.send({**HELPERS, LAST: old}) == Step({}, 0, tag)
        assert run.send({**HELPERS, LAST: old}) == Step(APPROVE.to_commands(), HOLD_NS, tag)
        assert run.send({**HELPERS, LAST: old}) == Step(APPROVE.to_commands(), HOLD_NS, tag)
        with pytest.raises(StopIteration):
            run.send({**HELPERS, LAST: new})
    assert seen == [expected]


@pytest.mark.parametrize(('outcome', 'answer'), [(HelpOutcome.WITHDRAWN, None), (HelpOutcome.ANSWERED, HelpAnswer.NO)])
def test_operator_control_asks_again_after_a_result_of_another_request_and_returns_none_without_a_hand_back(
    runtime, outcome, answer
):
    other = result_json(APPROVE, HelpOutcome.ANSWERED, 1, HelpAnswer.YES)
    mine = result_json(TAKEOVER, outcome, 2, answer)
    seen = []
    tag = {CALL: 'operator_control#1'}
    finish = recorded(lambda runtime, obs: run_policy(runtime, OperatorControl(), obs, instruction=INSTRUCTION), seen)
    with closing(runtime.start(finish)) as run:
        assert run.send(HELPERS) == Step({}, 0, tag)
        assert run.send(HELPERS) == Step(TAKEOVER.to_commands(), HOLD_NS, tag)
        assert run.send({**HELPERS, LAST: other}) == Step({}, 0, tag)
        assert run.send({**HELPERS, LAST: other}) == Step(TAKEOVER.to_commands(), HOLD_NS, tag)
        with pytest.raises(StopIteration):
            run.send({**HELPERS, LAST: mine})
    assert seen == [None]


def test_operator_control_asks_whether_the_task_is_done_after_the_hand_back_and_returns_true_for_yes(runtime):
    handed_back = result_json(TAKEOVER, HelpOutcome.HANDED_BACK, 1)
    yes = result_json(DONE, HelpOutcome.ANSWERED, 2, HelpAnswer.YES)
    seen = []
    tag = {CALL: 'check#1'}
    with closing(runtime.start(recorded(hands_over(), seen))) as run:
        assert run.send(HELPERS) == Step({}, 0, tag)
        assert run.send(HELPERS) == Step(TAKEOVER.to_commands(), HOLD_NS, tag)
        assert run.send({**HELPERS, LAST: handed_back}) == Step({}, 0, tag)
        assert run.send({**HELPERS, LAST: handed_back}) == Step(DONE.to_commands(), HOLD_NS, tag)
        with pytest.raises(StopIteration):
            run.send({**HELPERS, LAST: yes})
    assert seen == [True]


def test_operator_control_does_not_end_at_a_hand_back_alone(runtime):
    handed_back = {**HELPERS, LAST: result_json(TAKEOVER, HelpOutcome.HANDED_BACK, 1)}
    seen = []
    tag = {CALL: 'check#1'}
    with closing(runtime.start(recorded(hands_over(), seen))) as run:
        run.send(HELPERS)
        run.send(HELPERS)
        assert run.send(handed_back) == Step({}, 0, tag)
        for _ in range(3):
            assert run.send(handed_back) == Step(DONE.to_commands(), HOLD_NS, tag)
    assert seen == []


def test_operator_control_asks_the_operator_to_take_control_again_after_no_and_returns_true_for_yes(runtime):
    first = result_json(TAKEOVER, HelpOutcome.HANDED_BACK, 1)
    no = result_json(DONE, HelpOutcome.ANSWERED, 2, HelpAnswer.NO)
    second = result_json(TAKEOVER, HelpOutcome.HANDED_BACK, 3)
    yes = result_json(DONE, HelpOutcome.ANSWERED, 4, HelpAnswer.YES)
    seen = []
    tag = {CALL: 'check#1'}
    with closing(runtime.start(recorded(hands_over(), seen))) as run:
        run.send(HELPERS)
        run.send(HELPERS)
        run.send({**HELPERS, LAST: first})
        assert run.send({**HELPERS, LAST: first}) == Step(DONE.to_commands(), HOLD_NS, tag)
        assert run.send({**HELPERS, LAST: no}) == Step({}, 0, tag)
        assert run.send({**HELPERS, LAST: no}) == Step(TAKEOVER.to_commands(), HOLD_NS, tag)
        assert run.send({**HELPERS, LAST: second}) == Step({}, 0, tag)
        assert run.send({**HELPERS, LAST: second}) == Step(DONE.to_commands(), HOLD_NS, tag)
        with pytest.raises(StopIteration):
            run.send({**HELPERS, LAST: yes})
    assert seen == [True]


def test_operator_control_asks_again_when_the_operator_drives_during_the_question(runtime):
    takeover = result_json(TAKEOVER, HelpOutcome.HANDED_BACK, 1)
    drove = result_json(DONE, HelpOutcome.HANDED_BACK, 2)
    yes = result_json(DONE, HelpOutcome.ANSWERED, 3, HelpAnswer.YES)
    seen = []
    tag = {CALL: 'check#1'}
    with closing(runtime.start(recorded(hands_over(), seen))) as run:
        run.send(HELPERS)
        run.send(HELPERS)
        run.send({**HELPERS, LAST: takeover})
        assert run.send({**HELPERS, LAST: takeover}) == Step(DONE.to_commands(), HOLD_NS, tag)
        assert run.send({**HELPERS, LAST: drove}) == Step({}, 0, tag)
        assert run.send({**HELPERS, LAST: drove}) == Step(DONE.to_commands(), HOLD_NS, tag)
        with pytest.raises(StopIteration):
            run.send({**HELPERS, LAST: yes})
    assert seen == [True]


def test_operator_control_returns_none_when_the_question_after_the_hand_back_gets_no_answer(runtime):
    handed_back = result_json(TAKEOVER, HelpOutcome.HANDED_BACK, 1)
    withdrawn = result_json(DONE, HelpOutcome.WITHDRAWN, 2)
    seen = []
    with closing(runtime.start(recorded(hands_over(), seen))) as run:
        run.send(HELPERS)
        run.send(HELPERS)
        run.send({**HELPERS, LAST: handed_back})
        run.send({**HELPERS, LAST: handed_back})
        with pytest.raises(StopIteration):
            run.send({**HELPERS, LAST: withdrawn})
    assert seen == [None]


@pytest.mark.parametrize('obs', [HELPERS, {**HELPERS, keys.TASK: ''}], ids=['no_task', 'an_empty_task'])
def test_operator_control_refuses_a_call_that_observes_no_task(runtime, obs):
    finish = recorded(lambda runtime, obs: run_policy(runtime, OperatorControl(), obs), [])
    with closing(runtime.start(finish)) as run, pytest.raises(ValueError, match='needs a task'):
        run.send(obs)


@pytest.mark.parametrize('helpers', [{}, {control.CONTROL_HAS_HELPER: False}])
@pytest.mark.parametrize('call', [asks(), hands_over()], ids=['operator_answer', 'operator_control'])
def test_an_operator_processor_returns_none_at_once_when_the_run_has_no_operator(runtime, helpers, call):
    seen = []
    with closing(runtime.start(recorded(call, seen, Step({'joint': 0}, 10)))) as run:
        assert run.send(helpers) == Step({'joint': 0}, 10)
    assert seen == [None]


def test_ask_does_not_return_the_result_of_the_request_of_another_driver(runtime):
    seen = {'a': [], 'b': []}

    def asker(name, body):
        def program(runtime, obs):
            result, obs = yield from body(runtime, obs)
            seen[name].append(result)
            while True:
                obs = yield Step({}, 10)

        return Program(program)

    sources = (
        Source('a', Role.DRIVER, asker('a', lambda runtime, obs: ask(runtime, QUESTION, obs))),
        Source(
            'b',
            Role.DRIVER,
            asker('b', lambda runtime, obs: run_policy(runtime, OperatorControl(), obs, instruction='x')),
        ),
        Source(MANAGER, Role.HELPER, Presser(HelpAnswer.YES)),
    )
    # Only the driver that drives starts a request, so the request of b never waits.
    with closing(runtime.start(Selector(*sources, pick=lambda steps: 'a'))) as run:
        for _ in range(6):
            run.send({})
    assert seen == {'a': [True], 'b': []}


def test_a_policy_gives_up_when_the_manager_of_a_dagger_answers_no(runtime):
    def body(runtime, obs):
        held, obs = yield from ask(runtime, QUESTION, obs)
        return PolicyEnd.COMPLETE if held else PolicyEnd.GIVE_UP

    refused = result_json(APPROVE, HelpOutcome.ANSWERED, 1, HelpAnswer.NO)
    tag = {f'{BASE}.{CALL}': 'operator_answer#1'}
    with closing(runtime.start(Dagger(Program(body), Presser(HelpAnswer.NO)))) as run:
        assert run.send({}) == Step({}, 0, {SOURCE: BASE, **tag})
        assert run.send({}) == Step(
            {}, 10, {SOURCE: control.NO_SOURCE, control.CONTROL_HELP: APPROVE.model_dump_json(), **tag}
        )
        assert run.send({}) == Step({}, 10, {SOURCE: BASE, control.CONTROL_HELP_ANSWER: refused, **tag})
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is PolicyEnd.GIVE_UP


def test_with_timeout_gives_up_at_the_first_step_after_the_limit_and_asks_for_no_later_call(runtime, clock):
    grips = (Step({'grip': value}, 5 * SECOND) for value in (1, 2, 3))
    grasp = Sequential(WithTimeout(1.0), Steps(*grips))

    def body(runtime, obs):
        end, obs = yield from run_policy(runtime, grasp, obs, name='grasp')
        return end

    with closing(runtime.start(Program(body))) as run:
        assert run.send({}) == Step({'grip': 1}, SECOND, {CALL: 'grasp#1'})
        clock[0] = SECOND // 2
        assert run.send({}) == Step({'grip': 2}, SECOND, {CALL: 'grasp#1'})
        clock[0] = SECOND
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is PolicyEnd.GIVE_UP


@pytest.mark.parametrize(
    ('call', 'help_request'),
    [
        (asks(Sequential(WithTimeout(1.0), OperatorAnswer())), APPROVE),
        (asks(Sequential(WithTimeout(1.0), WithTimeout(30.0), OperatorAnswer())), APPROVE),
        (hands_over(Sequential(WithTimeout(1.0), OperatorControl())), TAKEOVER),
    ],
    ids=['operator_answer', 'an_outer_and_an_inner_around_operator_answer', 'operator_control'],
)
def test_with_timeout_around_an_operator_processor_withdraws_its_request_returns_none_and_the_rig_no_longer_holds(
    runtime, clock, call, help_request
):
    seen = []
    program = recorded(call, seen, Step({'joint': 1}, 10))
    withdrawn = result_json(help_request, HelpOutcome.WITHDRAWN, 1)
    tag = {f'{BASE}.{CALL}': 'check#1'}
    with closing(runtime.start(Dagger(program, Scripted()))) as run:
        assert run.send({}) == Step({}, 0, {SOURCE: BASE, **tag})
        assert run.send({}) == Step(
            {}, 10, {SOURCE: control.NO_SOURCE, control.CONTROL_HELP: help_request.model_dump_json(), **tag}
        )
        clock[0] = SECOND
        assert run.send({}) == Step({}, 10, {SOURCE: BASE, control.CONTROL_HELP_ANSWER: withdrawn, **tag})
        assert run.send({}) == Step({'joint': 1}, 10, {SOURCE: BASE})
    assert seen == [None]


@pytest.mark.parametrize(
    ('call', 'help_request'), [(asks(), APPROVE), (hands_over(), TAKEOVER)], ids=['ask', 'operator_control']
)
def test_with_timeout_around_a_policy_withdraws_its_request_and_gives_up_before_its_next_motion(
    runtime, clock, call, help_request
):
    seen = []
    tag = {CALL: 'check#1'}
    waiting = {control.CONTROL_WAITING_HELP: WaitingHelp(request=help_request, n=1).model_dump_json()}
    withdrawn = result_json(help_request, HelpOutcome.WITHDRAWN, 1)
    timed = Sequential(WithTimeout(1.0), recorded(call, seen, Step({'joint': 1}, 10)))
    with closing(runtime.start(timed)) as run:
        assert run.send(HELPERS) == Step({}, 0, tag)
        assert run.send(HELPERS) == Step(help_request.to_commands(), HOLD_NS, tag)
        clock[0] = SECOND
        withdraw = {**help_request.to_commands(), **Withdraw(n=1).to_commands()}
        assert run.send({**HELPERS, **waiting}) == Step(withdraw, SECOND + HOLD_NS, tag)
        # The program moves after the result: its step is dropped, and one step holds for a lagging observation.
        assert run.send({**HELPERS, LAST: withdrawn}) == Step({}, SECOND + HOLD_NS)
        with pytest.raises(StopIteration) as stop:
            run.send({**HELPERS, LAST: withdrawn})
    assert stop.value.value is PolicyEnd.GIVE_UP
    assert seen == [None]


def test_with_timeout_adds_the_withdraw_once_the_observation_shows_the_request_waiting(runtime, clock):
    seen = []
    by = Sequential(WithTimeout(1.0), OperatorAnswer())
    tag = {CALL: 'check#1'}
    waiting = {control.CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json()}
    withdrawn = result_json(APPROVE, HelpOutcome.WITHDRAWN, 1)
    with closing(runtime.start(recorded(asks(by), seen, Step({'joint': 1}, 10)))) as run:
        assert run.send(HELPERS) == Step({}, 0, tag)
        assert run.send(HELPERS) == Step(APPROVE.to_commands(), HOLD_NS, tag)
        clock[0] = SECOND
        # The observation of this step was taken before the request reached the rig.
        assert run.send(HELPERS) == Step(APPROVE.to_commands(), SECOND + HOLD_NS, tag)
        withdraw = {**APPROVE.to_commands(), **Withdraw(n=1).to_commands()}
        assert run.send({**HELPERS, **waiting}) == Step(withdraw, SECOND + HOLD_NS, tag)
        assert run.send({**HELPERS, LAST: withdrawn}) == Step({'joint': 1}, 10)
    assert seen == [None]


def test_with_timeout_withdraws_the_request_that_waits_after_the_inner_run_stops_holding_it_then_gives_up(
    runtime, clock
):
    waiting = {control.CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json()}
    grasp = Steps(Step(APPROVE.to_commands(), 10), Step({'grip': 1}, 10))
    with closing(runtime.start(Sequential(WithTimeout(1.0), grasp))) as run:
        assert run.send({}) == Step(APPROVE.to_commands(), 10)
        clock[0] = SECOND
        # The observation of this step was taken before the request reached the rig, so one step holds.
        assert run.send({}) == Step({}, SECOND + HOLD_NS)
        assert run.send(waiting) == Step(Withdraw(n=1).to_commands(), SECOND + HOLD_NS)
        with pytest.raises(StopIteration) as stop:
            run.send({LAST: result_json(APPROVE, HelpOutcome.WITHDRAWN, 1)})
    assert stop.value.value is PolicyEnd.GIVE_UP
    assert grasp.closes == 1


def test_with_timeout_passes_on_only_the_help_of_a_step_after_the_limit_with_no_motion(runtime, clock):
    waiting = {control.CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json()}
    grasp = Steps(Step({'grip': 1}, 10), Step({**APPROVE.to_commands(), 'grip': 2}, 10, {'score': 2}))
    with closing(runtime.start(Sequential(WithTimeout(1.0), grasp))) as run:
        assert run.send({}) == Step({'grip': 1}, 10)
        clock[0] = SECOND
        withdraw = {**APPROVE.to_commands(), **Withdraw(n=1).to_commands()}
        assert run.send(waiting) == Step(withdraw, 10, {'score': 2})


def test_with_timeout_withdraws_the_request_that_waits_when_the_inner_run_sent_another_one_then_gives_up(
    runtime, clock
):
    waiting = {control.CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json()}
    grasp = Steps(Step(APPROVE.to_commands(), 10), Step(TAKEOVER.to_commands(), 10), Step({'grip': 1}, 10))
    with closing(runtime.start(Sequential(WithTimeout(1.0), grasp))) as run:
        assert run.send({}) == Step(APPROVE.to_commands(), 10)
        # The selector refuses the second request while the first one waits.
        assert run.send(waiting) == Step(TAKEOVER.to_commands(), 10)
        clock[0] = SECOND
        assert run.send(waiting) == Step(Withdraw(n=1).to_commands(), SECOND + HOLD_NS)
        with pytest.raises(StopIteration) as stop:
            run.send({LAST: result_json(APPROVE, HelpOutcome.WITHDRAWN, 1)})
    assert stop.value.value is PolicyEnd.GIVE_UP
    assert grasp.closes == 1


def test_with_timeout_withdraws_a_request_that_replaced_the_withdrawn_one_on_a_late_observation_then_gives_up(
    runtime, clock
):
    waiting = {control.CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json()}
    grasp = Steps(Step(APPROVE.to_commands(), 10), Step(TAKEOVER.to_commands(), 10), Step({'grip': 1}, 10))
    with closing(runtime.start(Sequential(WithTimeout(1.0), grasp))) as run:
        assert run.send({}) == Step(APPROVE.to_commands(), 10)
        clock[0] = SECOND
        assert run.send(waiting) == Step({**TAKEOVER.to_commands(), **Withdraw(n=1).to_commands()}, 10)
        # The selector withdrew the first request and took the second, but this observation was taken before.
        assert run.send(waiting) == Step(Withdraw(n=1).to_commands(), SECOND + HOLD_NS)
        replaced = {
            LAST: result_json(APPROVE, HelpOutcome.WITHDRAWN, 1),
            control.CONTROL_WAITING_HELP: WaitingHelp(request=TAKEOVER, n=2).model_dump_json(),
        }
        assert run.send(replaced) == Step(Withdraw(n=2).to_commands(), SECOND + HOLD_NS)
        with pytest.raises(StopIteration) as stop:
            run.send({LAST: result_json(TAKEOVER, HelpOutcome.WITHDRAWN, 2)})
    assert stop.value.value is PolicyEnd.GIVE_UP
    assert grasp.closes == 1


def test_with_timeout_at_a_takeover_that_runs_sends_a_withdraw_that_ends_nothing_and_gives_up_after_the_hand_back(
    runtime, clock
):
    seen = []
    timed = Sequential(WithTimeout(1.0), OperatorControl())
    finish = recorded(
        lambda runtime, obs: run_policy(runtime, timed, obs, name='finish', instruction=INSTRUCTION),
        seen,
        Step({'joint': 9}, 10),
    )
    manager = Scripted(Step({}, 10), Step({}, 10), Step({'joint': 1}, 10), Step({'joint': 2}, 10))
    handed_back = result_json(TAKEOVER, HelpOutcome.HANDED_BACK, 1)
    tag = {f'{BASE}.{CALL}': 'finish#1'}
    with closing(runtime.start(Dagger(finish, manager))) as run:
        assert run.send({}) == Step({}, 0, {SOURCE: BASE, **tag})
        assert run.send({}) == Step(
            {}, 10, {SOURCE: control.NO_SOURCE, control.CONTROL_HELP: TAKEOVER.model_dump_json(), **tag}
        )
        assert run.send({}) == Step({'joint': 1}, 10, {SOURCE: MANAGER, **tag})
        clock[0] = SECOND
        assert run.send({}) == Step({'joint': 2}, 10, {SOURCE: MANAGER, **tag})
        assert run.send({}) == Step({}, 10, {SOURCE: BASE, control.CONTROL_HELP_ANSWER: handed_back, **tag})
        # The limit ends the call at the step with no request before the question, so the question is never sent.
        assert run.send({}) == Step({}, 10, {SOURCE: BASE, **tag})
        assert run.send({}) == Step({'joint': 9}, 10, {SOURCE: BASE})
    assert seen == [PolicyEnd.GIVE_UP]


def test_with_timeout_returns_the_end_of_an_inner_run_that_ends_in_time(runtime):
    with closing(runtime.start(Sequential(WithTimeout(1.0), Steps(Step({}, 10), PolicyEnd.COMPLETE)))) as run:
        assert run.send({}) == Step({}, 10)
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is PolicyEnd.COMPLETE


def test_with_timeout_refuses_a_time_that_is_not_positive():
    with pytest.raises(ValueError, match='seconds'):
        WithTimeout(0.0)


def test_joined_meta_joins_the_needs_and_frames_of_the_calls_and_keeps_each_meta_under_its_name():
    move_meta = {**TCP, **needs_entry(Needs(pause_while_not_driving=True))}
    meta = joined_meta(Needs(helpers=(MANAGER,)), set_grippers=Steps(meta=WRIST), move_arms=Steps(meta=move_meta))
    assert meta == {
        **needs_entry(Needs(observations=(keys.WRIST_IMAGE,), helpers=(MANAGER,), pause_while_not_driving=True)),
        **TCP,
        'set_grippers': WRIST,
        'move_arms': move_meta,
    }


def test_joined_meta_refuses_two_frames_for_one_pose_signal():
    tcp, flange = (Steps(meta=ee_frames_entry({keys.EE_POSE: EEFrame(site=site)})) for site in ('tcp', 'flange'))
    with pytest.raises(ValueError, match='conflict'):
        joined_meta(Needs(), move=tcp, place=flange)


@pytest.mark.parametrize('name', ['', 'a.b', 'a#b', 'a/b', 'needs', 'ee_frames', 'type'])
def test_joined_meta_refuses_a_name_that_is_not_a_call_name(name):
    with pytest.raises(ValueError, match='call name'):
        joined_meta(Needs(), **{name: Steps()})
