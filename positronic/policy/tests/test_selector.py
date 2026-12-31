import json
from collections.abc import Callable, Mapping
from contextlib import closing
from typing import Any

import pytest

from pimm import Time
from positronic import keys
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.drivers.recording import HARNESS_STEP, HARNESS_WORLD
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import EEFrame
from positronic.eval import InferenceCharge
from positronic.policy import control
from positronic.policy import keys as policy_keys
from positronic.policy.base import (
    At,
    Capabilities,
    OnAnswer,
    Policy,
    PolicyEnd,
    PolicyGenerator,
    Runtime,
    Signature,
    Step,
    UnmetNeeds,
)
from positronic.policy.control import step_sources
from positronic.policy.executor import Executor
from positronic.policy.help import AnswerPress, Help, HelpAnswer, HelpKind, HelpOutcome, HelpResult, WaitingHelp
from positronic.policy.keys import OBS
from positronic.policy.processors import HoldLatestCommands
from positronic.policy.selector import Mix, Role, Selector, Source
from positronic.policy.sequential import Sequential
from positronic.policy.tests.fakes import start_policy

SOURCE = control.CONTROL_SOURCE


class Script(Policy):
    def __init__(self, name, calls, *steps, signature: Signature | None = None):
        self.name, self.calls, self.steps = name, calls, steps
        self.signature = signature

    def run(self, runtime, capabilities: Capabilities):
        yield self.signature
        for step in self.steps:
            self.calls.append(self.name)
            if isinstance(step, PolicyEnd):
                return step
            yield step
        pytest.fail('Script advanced past its last step')


def person_on_commands(steps):
    return 'person' if steps['person'].commands else 'model'


@pytest.fixture
def runtime():
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        yield runtime


def test_a_selector_combines_only_the_requests_of_active_sources(runtime: Executor):
    calls = []
    first, second = runtime.submit(lambda: 1), runtime.submit(lambda: 2)
    model = Script('model', calls, Step({}, At(10) | OnAnswer(first)))
    person = Script('person', calls, Step({}, At(30) | OnAnswer(second)))
    selector = Selector(
        Source('model', Role.DRIVER, model), Source('person', Role.HELPER, person), pick=person_on_commands
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}).wake == At(10) | OnAnswer(first) | OnAnswer(second)


def test_the_loop_calls_each_helper_before_each_driver(runtime):
    calls = []
    model = Script('model', calls, Step({'joint': 1}, At(10)), Step({'joint': 2}, At(20)))
    person = Script('person', calls, Step({}, At(30)), Step({'grip': 1}, At(30)))
    selector = Selector(
        Source('model', Role.DRIVER, model), Source('person', Role.HELPER, person), pick=person_on_commands
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 1}, At(10), {SOURCE: 'model'})
        assert run.send({}) == Step({'grip': 1}, At(20), {SOURCE: 'person', 'shadow.model.joint': 2})
    assert calls == ['person', 'model', 'person', 'model']


def test_helper_work_does_not_advance_the_decision_clock_of_the_driver():
    now = [0]

    class Helper(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield
            now[0] += 30_000_000
            yield Step({}, At(obs[OBS.TIME_NS] + 1_000_000_000))
            return PolicyEnd.COMPLETE

    class Driver(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            poll = HoldLatestCommands(fps=10, synchronous=True)
            return (yield from poll.run(runtime, capabilities, lambda request: [{'joint': 1}]))

    selector = Selector(
        Source('model', Role.DRIVER, Driver()), Source('person', Role.HELPER, Helper()), pick=person_on_commands
    )
    with closing(Executor(lambda: now[0], simulated=False, charge=InferenceCharge.WALL)) as runtime:
        with closing(start_policy(runtime, selector)) as run:
            step = run.send({})
            assert now[0] == 30_000_000
            assert step.wake.at_ns == 100_000_000


def test_a_helper_end_ends_the_run_at_once_whatever_the_rule_picks(runtime: Executor, statics: dict[str, Any]):
    calls = []
    model = Script('model', calls, Step({'joint': 1}, At(10)), Step({'joint': 2}, At(10)))
    person = Script('person', calls, Step({}, At(10)), PolicyEnd.GIVE_UP)
    selector = Selector(
        Source('model', Role.DRIVER, model), Source('person', Role.HELPER, person), pick=lambda steps: 'model'
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 1}, At(10), {SOURCE: 'model'})
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is PolicyEnd.GIVE_UP
    assert calls == ['person', 'model', 'person']
    assert statics == {policy_keys.TYPE: Selector.TYPE, f'{control.CONTROL_END}.person': 'give_up'}


def test_a_driver_end_ends_the_run_at_the_first_step_where_no_helper_drives(runtime: Executor, statics: dict[str, Any]):
    calls = []
    program = Script('program', calls, PolicyEnd.COMPLETE)
    model = Script('model', calls, Step({'joint': 1}, At(10)), Step({'joint': 2}, At(10)))
    person = Script('person', calls, Step({'grip': 1}, At(10)), Step({}, At(10)))
    selector = Selector(
        Source('program', Role.DRIVER, program),
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person),
        pick=person_on_commands,
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'grip': 1}, At(10), {SOURCE: 'person', 'shadow.model.joint': 1})
        assert run.send({}) == Step({}, At(0), {SOURCE: 'program', 'shadow.model.joint': 2})
        assert statics == {policy_keys.TYPE: Selector.TYPE}
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is PolicyEnd.COMPLETE
    assert calls == ['person', 'program', 'model', 'person', 'model']
    assert statics == {policy_keys.TYPE: Selector.TYPE, f'{control.CONTROL_END}.program': 'complete'}


def test_each_source_that_does_not_drive_records_its_outputs_and_its_commands_as_its_shadow(runtime):
    model = Script('model', [], Step({'joint': 1}, At(30), {'confidence': 0.4}))
    program = Script('program', [], Step({'joint': 2}, At(20)))
    person = Script('person', [], Step({'grip': 1}, At(40), {'button': 'b'}))
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('program', Role.DRIVER, program),
        Source('person', Role.HELPER, person),
        pick=lambda steps: 'program',
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step(
            {'joint': 2},
            At(20),
            {
                SOURCE: 'program',
                'model.confidence': 0.4,
                'person.button': 'b',
                'shadow.model.joint': 1,
                'shadow.person.grip': 1,
            },
        )


def test_a_source_that_pauses_is_not_called_while_another_drives_and_drives_on_from_where_it_stopped(runtime: Executor):
    calls = []
    program = Script(
        'program', calls, Step({'joint': 1}, At(10)), Step({'joint': 2}, At(10)), Step({'joint': 3}, At(10))
    )
    person = Script(
        'person', calls, Step({}, At(20)), Step({'grip': 1}, At(20)), Step({'grip': 2}, At(20)), Step({}, At(20))
    )
    selector = Selector(
        Source('program', Role.DRIVER, program, shadow=False),
        Source('person', Role.HELPER, person),
        pick=lambda steps: 'person' if steps['person'].commands else 'program',
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 1}, At(10), {SOURCE: 'program'})
        assert run.send({}) == Step({'grip': 1}, At(20), {SOURCE: 'person'})
        assert run.send({}) == Step({'grip': 2}, At(20), {SOURCE: 'person'})
        assert run.send({}) == Step({'joint': 2}, At(10), {SOURCE: 'program'})
    assert calls == ['person', 'program', 'person', 'person', 'person', 'program']


def test_a_source_that_pauses_in_a_sequence_is_not_called_while_another_drives(runtime: Executor):
    calls = []
    program = Script('program', calls, Step({'joint': 1}, At(10)), Step({'joint': 2}, At(10)))
    person = Script('person', calls, Step({}, At(20)), Step({'grip': 1}, At(20)), Step({}, At(20)))
    selector = Selector(
        Source('program', Role.DRIVER, Sequential(program), shadow=False),
        Source('person', Role.HELPER, person),
        pick=lambda steps: 'person' if steps['person'].commands else 'program',
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 1}, At(10), {SOURCE: 'program'})
        assert run.send({}) == Step({'grip': 1}, At(20), {SOURCE: 'person'})
        assert run.send({}) == Step({'joint': 2}, At(10), {SOURCE: 'program'})
    assert calls == ['person', 'program', 'person', 'person', 'program']


@pytest.mark.parametrize('weight, called', [(0.0, ['model']), (0.5, ['model', 'program']), (1.0, ['model', 'program'])])
def test_a_mix_calls_a_source_that_pauses_only_when_the_source_has_a_share(
    runtime: Executor, weight: float, called: list[str]
):
    calls = []
    model = Script('model', calls, Step({'joint': 1}, At(10)))
    program = Script('program', calls, Step({'joint': 3}, At(10)))

    def pick(steps: Mapping[str, Step]) -> Mix:
        assert set(steps) == {'model'}
        return Mix('model', 'program', weight)

    selector = Selector(
        Source('model', Role.DRIVER, model), Source('program', Role.DRIVER, program, shadow=False), pick=pick
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}).commands == {'joint': 1 + 2 * weight}
    assert calls == called


def test_a_mix_wakes_a_paused_helper_before_a_paused_driver_so_a_helper_end_stops_the_driver(runtime: Executor):
    calls = []
    program = Script('program', calls, Step({'joint': 1}, At(10)))
    person = Script('person', calls, PolicyEnd.COMPLETE)
    selector = Selector(
        Source('program', Role.DRIVER, program, shadow=False),
        Source('person', Role.HELPER, person, shadow=False),
        pick=lambda steps: Mix('program', 'person', 0.5),
    )
    with closing(start_policy(runtime, selector)) as run, pytest.raises(StopIteration) as stop:
        run.send({})
    assert stop.value.value is PolicyEnd.COMPLETE
    assert calls == ['person']


def test_by_default_the_selector_calls_each_source_and_records_its_shadow(runtime: Executor):
    calls = []
    model = Script('model', calls, Step({'joint': 1}, At(10)), Step({'joint': 2}, At(10)), Step({'joint': 3}, At(10)))
    person = Script('person', calls, Step({}, At(20)), Step({'grip': 1}, At(20)), Step({}, At(20)))
    selector = Selector(
        Source('model', Role.DRIVER, model), Source('person', Role.HELPER, person), pick=person_on_commands
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 1}, At(10), {SOURCE: 'model'})
        assert run.send({}) == Step({'grip': 1}, At(10), {SOURCE: 'person', 'shadow.model.joint': 2})
        assert run.send({}) == Step({'joint': 3}, At(10), {SOURCE: 'model'})
    assert calls == ['person', 'model'] * 3


def test_a_source_that_pauses_and_ends_when_the_rule_picks_it_ends_the_run(runtime: Executor, statics: dict[str, Any]):
    calls = []
    program = Script('program', calls, PolicyEnd.COMPLETE)
    person = Script('person', calls, Step({'grip': 1}, At(20)), Step({}, At(20)))
    selector = Selector(
        Source('program', Role.DRIVER, program, shadow=False),
        Source('person', Role.HELPER, person),
        pick=lambda steps: 'person' if steps['person'].commands else 'program',
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'grip': 1}, At(20), {SOURCE: 'person'})
        assert run.send({}) == Step({}, At(0), {SOURCE: 'program'})
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is PolicyEnd.COMPLETE
    assert calls == ['person', 'person', 'program']
    assert statics == {policy_keys.TYPE: Selector.TYPE, f'{control.CONTROL_END}.program': 'complete'}


def test_the_rule_picks_the_driver_when_each_source_pauses(runtime: Executor):
    calls = []
    first = Script('first', calls, Step({'joint': 1}, At(10)))
    second = Script('second', calls, Step({'joint': 2}, At(10)))
    selector = Selector(
        Source('first', Role.DRIVER, first, shadow=False),
        Source('second', Role.DRIVER, second, shadow=False),
        pick=lambda steps: 'second',
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 2}, At(10), {SOURCE: 'second'})
    assert calls == ['second']


def test_two_sources_with_one_name_fail():
    with pytest.raises(ValueError, match='one name'):
        Selector(Source('model', Role.DRIVER, Script('a', [])), Source('model', Role.HELPER, Script('b', [])), pick=min)


@pytest.mark.parametrize('name', [control.CONTROL, control.SHADOW, policy_keys.TYPE, policy_keys.NEEDS, EE_FRAMES])
def test_a_source_under_a_name_that_the_selector_writes_fails(name):
    with pytest.raises(ValueError, match='a name that the selector writes'):
        Selector(Source(name, Role.DRIVER, Script('a', [])), Source('model', Role.HELPER, Script('b', [])), pick=min)


@pytest.mark.parametrize('name', [f'{control.SHADOW}.model', f'{control.CONTROL_END}.person', 'model.arm'])
def test_a_source_name_with_a_dot_fails(name):
    with pytest.raises(ValueError, match='has a dot'):
        Selector(Source('model', Role.DRIVER, Script('a', [])), Source(name, Role.HELPER, Script('b', [])), pick=min)


@pytest.mark.parametrize(
    'weight, source, shadow',
    [
        (0.0, 'model', {'shadow.person.joint': 3}),
        (0.25, 'mix', {'shadow.model.joint': 1, 'shadow.person.joint': 3}),
        (1.0, 'person', {'shadow.model.joint': 1}),
    ],
)
def test_a_mix_gives_the_rig_the_mixed_commands_and_records_the_one_source_only_at_the_weights_zero_and_one(
    runtime, weight, source, shadow
):
    model = Script('model', [], Step({'joint': 1}, At(10)))
    person = Script('person', [], Step({'joint': 3}, At(10)))
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person),
        pick=lambda steps: Mix('model', 'person', weight),
    )
    uses = [name for name, share in (('model', 1 - weight), ('person', weight)) if share]
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step(
            {'joint': 1 + 2 * weight},
            At(10),
            {SOURCE: source, control.CONTROL_USES: json.dumps(uses), control.CONTROL_WEIGHT: weight, **shadow},
        )


def test_a_mix_with_a_driver_after_a_driver_end_ends_the_run(runtime):
    program = Script('program', [], PolicyEnd.COMPLETE)
    model = Script('model', [], Step({'joint': 1}, At(10)))
    person = Script('person', [], Step({'joint': 3}, At(10)))
    selector = Selector(
        Source('program', Role.DRIVER, program),
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person),
        pick=lambda steps: Mix('model', 'person', 0.5),
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({}, At(0), {SOURCE: 'program', 'shadow.model.joint': 1, 'shadow.person.joint': 3})
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is PolicyEnd.COMPLETE


def test_a_source_with_the_name_of_a_mixed_step_fails():
    with pytest.raises(ValueError, match='mixed step'):
        Selector(Source(control.MIX, Role.DRIVER, Script('a', [])), pick=min)


def test_a_mix_that_gives_an_ended_driver_no_share_gives_the_rig_the_other_source(runtime):
    model = Script('model', [], PolicyEnd.COMPLETE)
    person = Script('person', [], Step({'joint': 3}, At(10)))
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person),
        pick=lambda steps: Mix('model', 'person', 1.0),
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step(
            {'joint': 3}, At(10), {SOURCE: 'person', control.CONTROL_USES: '["person"]', control.CONTROL_WEIGHT: 1.0}
        )


@pytest.mark.parametrize('wrap', [lambda policy: policy, Sequential], ids=['bare', 'sequential'])
def test_a_suspended_source_cannot_require_a_pose_whose_frame_only_a_sibling_declares(
    runtime: Executor, wrap: Callable[[Policy], Policy]
):
    calls = []
    model = Script('model', calls, Step({'joint': 1}, At(10)), signature=Signature(required=(keys.EE_POSE,)))
    person_inputs = Signature(ee_frames={keys.EE_POSE: EEFrame(site='tcp')})
    person = Script('person', calls, Step({'grip': 1}, At(10)), signature=person_inputs)
    selector = Selector(
        Source('model', Role.DRIVER, wrap(model), shadow=False),
        Source('person', Role.HELPER, wrap(person)),
        pick=person_on_commands,
    )
    with pytest.raises(UnmetNeeds, match=f'model.*{keys.EE_POSE}'):
        start_policy(runtime, selector, offered=(keys.EE_POSE,))
    assert calls == []


def test_a_selector_checks_the_needs_of_all_sources_before_their_first_step(runtime: Executor):
    calls = []
    model = Script('model', calls, Step({'joint': 1}, At(10)), signature=Signature(required=(keys.WRIST_IMAGE,)))
    person = Script('person', calls, Step({}, At(10)), signature=Signature(required=(keys.GRIP,)))
    selector = Selector(
        Source('model', Role.DRIVER, model), Source('person', Role.HELPER, person), pick=person_on_commands
    )
    with closing(start_policy(runtime, selector, offered=(keys.WRIST_IMAGE, keys.GRIP))) as run:
        assert run.signature == Signature(required=(OBS.TIME_NS, keys.WRIST_IMAGE, keys.GRIP))
        with pytest.raises(UnmetNeeds) as error:
            run.send({})
    assert keys.WRIST_IMAGE in str(error.value)
    assert keys.GRIP in str(error.value)
    assert calls == []


def test_a_source_with_the_name_of_a_held_step_fails():
    with pytest.raises(ValueError, match='held step'):
        Selector(Source(control.NO_SOURCE, Role.DRIVER, Script('a', [])), pick=min)


class Watch(Policy):
    """Give ``steps``, one for each observation, and keep each observation."""

    def __init__(self, *steps):
        self.steps, self.seen = steps, []

    def run(self, runtime, capabilities: Capabilities):
        obs = yield
        for step in self.steps:
            self.seen.append(dict(obs))
            obs = yield step
        return PolicyEnd.COMPLETE


APPROVE = Help(kind=HelpKind.APPROVE, reason='Is the cup in the gripper?')
TAKEOVER = Help(kind=HelpKind.TAKEOVER, reason='The cup slipped')
YES = AnswerPress(answer=HelpAnswer.YES, time=1, n=1).to_commands()
HELP = control.CONTROL_HELP
ANSWER = control.CONTROL_HELP_ANSWER


def help_selector(model, person):
    return Selector(Source('model', Role.DRIVER, model), Source('person', Role.HELPER, person), pick=person_on_commands)


def test_a_request_holds_the_rig_until_an_answer_press_that_does_not_take_over(runtime):
    asks = APPROVE.to_commands()
    model = Watch(
        Step({'joint': 1}, At(10)),
        Step({'joint': 2, **asks}, At(10)),
        Step(asks, At(10)),
        Step(asks, At(10)),
        Step({}, At(10)),
    )
    person = Watch(Step({}, At(10)), Step({}, At(10)), Step({}, At(10)), Step(YES, At(10)), Step({}, At(10)))
    result = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)
    with closing(start_policy(runtime, help_selector(model, person))) as run:
        assert run.send({}) == Step({'joint': 1}, At(10), {SOURCE: 'model'})
        held = {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json(), 'shadow.model.joint': 2}
        assert run.send({}) == Step({}, At(10), held)
        assert run.send({}) == Step({}, At(10), {SOURCE: control.NO_SOURCE})
        assert run.send({}) == Step({}, At(10), {SOURCE: 'model', ANSWER: result.model_dump_json()})
        assert run.send({}) == Step({}, At(10), {SOURCE: 'model'})
    waits = {control.CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json()}
    answered = {control.CONTROL_LAST_HELP_ANSWER: result.model_dump_json()}
    decision = {OBS.TIME_NS: 0, OBS.TICK: 0}
    assert model.seen == person.seen == [decision | fields for fields in ({}, {}, waits, waits, answered)]


def test_a_hand_back_ends_a_request_and_a_new_request_at_once_holds_again(runtime):
    asks = TAKEOVER.to_commands()
    model = Watch(
        Step(asks, At(10)), Step(asks, At(10)), Step(APPROVE.to_commands(), At(10)), Step({'joint': 1}, At(10))
    )
    yes = AnswerPress(answer=HelpAnswer.YES, time=1, n=2).to_commands()
    person = Watch(Step({}, At(10)), Step({'grip': 1}, At(10)), Step({}, At(10)), Step(yes, At(10)))
    handed_back = HelpResult(request=TAKEOVER, outcome=HelpOutcome.HANDED_BACK, n=1)
    answered = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=2)
    with closing(start_policy(runtime, help_selector(model, person))) as run:
        assert run.send({}) == Step({}, At(10), {SOURCE: control.NO_SOURCE, HELP: TAKEOVER.model_dump_json()})
        assert run.send({}) == Step({'grip': 1}, At(10), {SOURCE: 'person'})
        handed = {SOURCE: control.NO_SOURCE, ANSWER: handed_back.model_dump_json(), HELP: APPROVE.model_dump_json()}
        assert run.send({}) == Step({}, At(10), handed)
        assert run.send({}) == Step({'joint': 1}, At(10), {SOURCE: 'model', ANSWER: answered.model_dump_json()})


def test_a_mix_that_gives_a_helper_a_share_drives_while_a_request_waits_and_a_step_of_the_driver_hands_back(runtime):
    asks = TAKEOVER.to_commands()
    model = Watch(Step(asks, At(10)), Step(asks, At(10)), Step(asks, At(10)), Step({'joint': 1}, At(10)))
    person = Watch(Step({}, At(10)), Step({'joint': 3}, At(10)), Step({}, At(10)), Step({}, At(10)))
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person),
        pick=lambda steps: Mix('model', 'person', 0.5) if steps['person'].commands else 'model',
    )
    handed_back = HelpResult(request=TAKEOVER, outcome=HelpOutcome.HANDED_BACK, n=1)
    mixed = {SOURCE: control.MIX, control.CONTROL_USES: '["model", "person"]', control.CONTROL_WEIGHT: 0.5}
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({}, At(10), {SOURCE: control.NO_SOURCE, HELP: TAKEOVER.model_dump_json()})
        assert run.send({}) == Step({'joint': 3}, At(10), {**mixed, 'shadow.person.joint': 3})
        assert run.send({}) == Step({}, At(10), {SOURCE: 'model', ANSWER: handed_back.model_dump_json()})
        assert run.send({}) == Step({'joint': 1}, At(10), {SOURCE: 'model'})


def test_the_same_request_of_another_driver_after_an_answer_holds_the_rig(runtime):
    asks = APPROVE.to_commands()
    model = Watch(Step(asks, At(10)), Step(asks, At(10)), Step(asks, At(10)))
    program = Watch(Step({}, At(10)), Step({}, At(10)), Step({'joint': 2, **asks}, At(10)))
    person = Watch(Step({}, At(10)), Step(YES, At(10)), Step({}, At(10)))
    picks = iter(['model', 'model', 'program'])
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('program', Role.DRIVER, program),
        Source('person', Role.HELPER, person),
        pick=lambda steps: next(picks),
    )
    answered = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({}, At(10), {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json()})
        assert run.send({}) == Step({}, At(10), {SOURCE: 'model', ANSWER: answered.model_dump_json()})
        held = {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json(), 'shadow.program.joint': 2}
        assert run.send({}) == Step({}, At(10), held)


def test_an_old_press_of_one_helper_does_not_answer_a_request_after_a_press_of_another_helper(runtime):
    model = Watch(Step({'joint': 1}, At(10)), Step(APPROVE.to_commands(), At(10)), Step(APPROVE.to_commands(), At(10)))
    no = AnswerPress(answer=HelpAnswer.NO, time=2, n=1).to_commands()
    person = Watch(*(Step(YES, At(10)) for _ in range(3)))
    remote = Watch(*(Step(no, At(10)) for _ in range(3)))
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person),
        Source('remote', Role.HELPER, remote),
        pick=lambda steps: 'model',
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 1}, At(10), {SOURCE: 'model'})
        assert run.send({}) == Step({}, At(10), {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json()})
        assert run.send({}) == Step({}, At(10), {SOURCE: control.NO_SOURCE})


def test_a_late_press_for_a_request_that_ended_does_not_answer_the_next_request_and_the_rig_holds(runtime):
    asks = APPROVE.to_commands()
    model = Watch(Step(asks, At(10)), Step({}, At(10)), *(Step(asks, At(10)) for _ in range(3)))
    late = AnswerPress(answer=HelpAnswer.YES, time=2, n=1).to_commands()
    no = AnswerPress(answer=HelpAnswer.NO, time=3, n=2).to_commands()
    person = Watch(Step({}, At(10)), Step(YES, At(10)), Step({}, At(10)), Step(late, At(10)), Step(no, At(10)))
    first = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)
    second = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.NO, n=2)
    with closing(start_policy(runtime, help_selector(model, person))) as run:
        assert run.send({}) == Step({}, At(10), {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json()})
        assert run.send({}) == Step({}, At(10), {SOURCE: 'model', ANSWER: first.model_dump_json()})
        assert run.send({}) == Step({}, At(10), {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json()})
        assert run.send({}) == Step({}, At(10), {SOURCE: control.NO_SOURCE})
        assert run.send({}) == Step({}, At(10), {SOURCE: 'model', ANSWER: second.model_dump_json()})
    waits = WaitingHelp(request=APPROVE, n=2).model_dump_json()
    assert person.seen[3][control.CONTROL_WAITING_HELP] == waits


def test_a_helper_end_ends_the_run_at_once_while_a_request_waits(runtime):
    model = Watch(Step(APPROVE.to_commands(), At(10)), Step(APPROVE.to_commands(), At(10)))
    person = Script('person', [], Step({}, At(10)), PolicyEnd.GIVE_UP)
    with closing(start_policy(runtime, help_selector(model, person))) as run:
        assert run.send({}).outputs[SOURCE] == control.NO_SOURCE
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is PolicyEnd.GIVE_UP


def test_a_paused_helper_that_the_pick_rule_wakes_answers_a_request_and_its_press_is_no_command(runtime: Executor):
    calls = []
    model = Watch(Step(APPROVE.to_commands(), At(10)), Step(APPROVE.to_commands(), At(10)))
    person = Script('person', calls, Step({'joint': 3, **YES}, At(10)))
    picks = iter(['model', 'person'])
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person, shadow=False),
        pick=lambda steps: next(picks),
    )
    answered = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({}, At(10), {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json()})
        assert run.send({}) == Step({'joint': 3}, At(10), {SOURCE: 'person', ANSWER: answered.model_dump_json()})
    assert calls == ['person']


def program_selector(program: Policy, person: Policy) -> Selector:
    return Selector(
        Source('program', Role.DRIVER, program, shadow=False),
        Source('person', Role.HELPER, person),
        pick=lambda steps: 'person' if steps['person'].commands else 'program',
    )


def test_a_driver_that_pauses_gets_no_call_while_its_request_holds_the_rig_and_drives_on_after_the_answer(
    runtime: Executor,
):
    calls = []
    program = Script('program', calls, Step({'joint': 1, **APPROVE.to_commands()}, At(10)), Step({'joint': 2}, At(10)))
    person = Script('person', calls, Step({}, At(10)), Step({}, At(10)), Step(YES, At(10)), Step({}, At(10)))
    answered = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)
    with closing(start_policy(runtime, program_selector(program, person))) as run:
        held = {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json(), 'shadow.program.joint': 1}
        assert run.send({}) == Step({}, At(10), held)
        assert run.send({}) == Step({}, At(10), {SOURCE: control.NO_SOURCE})
        assert run.send({}) == Step({}, At(10), {SOURCE: control.NO_SOURCE, ANSWER: answered.model_dump_json()})
        assert run.send({}) == Step({'joint': 2}, At(10), {SOURCE: 'program'})
    assert calls == ['person', 'program', 'person', 'person', 'person', 'program']


def test_a_driver_that_pauses_drives_on_the_step_that_hands_back_its_request(runtime: Executor):
    calls = []
    program = Script('program', calls, Step({'joint': 1, **TAKEOVER.to_commands()}, At(10)), Step({'joint': 2}, At(10)))
    person = Script('person', calls, Step({}, At(10)), Step({'grip': 1}, At(10)), Step({}, At(10)))
    handed_back = HelpResult(request=TAKEOVER, outcome=HelpOutcome.HANDED_BACK, n=1)
    with closing(start_policy(runtime, program_selector(program, person))) as run:
        held = {SOURCE: control.NO_SOURCE, HELP: TAKEOVER.model_dump_json(), 'shadow.program.joint': 1}
        assert run.send({}) == Step({}, At(10), held)
        assert run.send({}) == Step({'grip': 1}, At(10), {SOURCE: 'person'})
        assert run.send({}) == Step({'joint': 2}, At(10), {SOURCE: 'program', ANSWER: handed_back.model_dump_json()})
    assert calls == ['person', 'program', 'person', 'person', 'program']


def test_a_request_holds_the_rig_with_no_call_when_each_source_pauses(runtime: Executor):
    calls = []
    program = Script('program', calls, Step({'joint': 1, **APPROVE.to_commands()}, At(10)))
    selector = Selector(Source('program', Role.DRIVER, program, shadow=False), pick=lambda steps: 'program')
    with closing(start_policy(runtime, selector)) as run:
        held = {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json(), 'shadow.program.joint': 1}
        assert run.send({}) == Step({}, At(10), held)
        assert run.send({}) == Step({}, At(0), {SOURCE: control.NO_SOURCE})
    assert calls == ['program']


def test_step_sources_of_a_record_whose_source_misses_a_step_fails(tmp_path):
    name = f'{policy_keys.OUTPUT_PREFIX}{SOURCE}'
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as episode:
        for step in (0, 2):
            episode.append(name, 'manager', Time(**{HARNESS_WORLD: step, HARNESS_STEP: step}))

    with pytest.raises(ValueError, match=f'{name} has not one sample at {HARNESS_STEP}=1'):
        step_sources(LocalDataset(tmp_path)[-1])


def test_step_sources_of_a_record_with_no_step_numbers_fails(tmp_path):
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as episode:
        episode.append(f'{policy_keys.OUTPUT_PREFIX}{SOURCE}', 'manager', Time(**{HARNESS_WORLD: 1}))

    before = 'a harness wrote it before it numbered the steps'
    with pytest.raises(ValueError, match=f'no step numbers on {HARNESS_STEP}: {before}'):
        step_sources(LocalDataset(tmp_path)[-1])


def test_step_sources_of_a_record_with_no_source_has_no_steps(tmp_path):
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as episode:
        episode.append('motor', 1, Time(**{HARNESS_WORLD: 1, HARNESS_STEP: 0}))

    assert step_sources(LocalDataset(tmp_path)[-1]) == ()


def test_a_mixed_selector_preserves_the_offer_without_leaking_inputs_to_the_declared_source(runtime: Executor):
    seen = []

    class Inspect(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield Signature(required=(keys.GRIP,), optional=(keys.TASK,))
            seen.append(dict(obs))
            yield Step({}, At(10))
            return PolicyEnd.COMPLETE

    other = Watch(Step({}, At(10)))
    selector = Selector(Source('model', Role.DRIVER, Inspect()), Source('person', Role.HELPER, other), pick=min)
    offered = {keys.GRIP: 0.1, keys.TASK: 'move', keys.WRIST_IMAGE: object()}
    with closing(start_policy(runtime, selector, offered=offered)) as run:
        assert run.signature is not None
        with pytest.raises(UnmetNeeds, match=keys.GRIP):
            run.signature.resolve([OBS.TIME_NS])
        assert run.signature.resolve([*offered, OBS.TIME_NS]) >= offered.keys()
        run.send(offered)
    assert seen == [{keys.GRIP: 0.1, keys.TASK: 'move'}]
    assert other.seen[0].items() >= offered.items()
