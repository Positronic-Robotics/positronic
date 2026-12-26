import json
from contextlib import closing

import pytest

from pimm import Time
from positronic import keys
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.drivers.recording import HARNESS_STEP, HARNESS_WORLD
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry
from positronic.eval import InferenceCharge
from positronic.policy import control
from positronic.policy import keys as policy_keys
from positronic.policy.base import Policy, PolicyEnd, PolicyRun, Runtime, Step
from positronic.policy.control import step_sources
from positronic.policy.executor import Executor
from positronic.policy.help import AnswerPress, Help, HelpAnswer, HelpKind, HelpOutcome, HelpResult, WaitingHelp
from positronic.policy.keys import OBS
from positronic.policy.needs import Needs, UnmetNeeds, needs_entry
from positronic.policy.processors import HoldLatestCommands
from positronic.policy.selector import Mix, Role, Selector, Source
from positronic.policy.sequential import Sequential
from positronic.policy.tests.fakes import start_policy

SOURCE = control.CONTROL_SOURCE


class Script(Policy):
    def __init__(self, name, calls, *steps, meta=None):
        self.name, self.calls, self.steps, self.metadata = name, calls, steps, meta or {}

    def meta(self):
        return self.metadata

    def run(self, runtime):
        yield
        for step in self.steps:
            self.calls.append(self.name)
            if isinstance(step, PolicyEnd):
                return step
            yield step
        pytest.fail('Script advanced past its last step')


class PausedScript(Script):
    def meta(self):
        return needs_entry(Needs(pause_while_not_driving=True))


def person_on_commands(steps):
    return 'person' if steps['person'].commands else 'model'


@pytest.fixture
def runtime():
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)) as runtime:
        yield runtime


def ends(runtime):
    return {k: v for k, v in runtime.metadata_snapshot().items() if k.startswith(control.CONTROL_END)}


def test_the_loop_calls_each_helper_before_each_driver(runtime):
    calls = []
    model = Script('model', calls, Step({'joint': 1}, 10), Step({'joint': 2}, 20))
    person = Script('person', calls, Step({}, 30), Step({'grip': 1}, 30))
    selector = Selector(
        Source('model', Role.DRIVER, model), Source('person', Role.HELPER, person), pick=person_on_commands
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 1}, 10, {SOURCE: 'model'})
        assert run.send({}) == Step({'grip': 1}, 20, {SOURCE: 'person', 'shadow.model.joint': 2})
    assert calls == ['person', 'model', 'person', 'model']


def test_helper_work_does_not_advance_the_decision_clock_of_the_driver():
    now = [0]

    class Helper(Policy):
        def run(self, runtime: Runtime) -> PolicyRun:
            obs = yield
            now[0] += 30_000_000
            yield Step({}, obs[OBS.TIME_NS] + 1_000_000_000)
            return PolicyEnd.COMPLETE

    class Driver(Policy):
        def run(self, runtime: Runtime) -> PolicyRun:
            poll = HoldLatestCommands(fps=10, synchronous=True)
            return (yield from poll.run(runtime, lambda request: [{'joint': 1}]))

    selector = Selector(
        Source('model', Role.DRIVER, Driver()), Source('person', Role.HELPER, Helper()), pick=person_on_commands
    )
    with closing(Executor(lambda: now[0], simulated=False, charge=InferenceCharge.WALL)) as runtime:
        with closing(start_policy(runtime, selector)) as run:
            step = run.send({})
            assert now[0] == 30_000_000
            assert step.resume_at_ns == 100_000_000


def test_a_helper_end_ends_the_run_at_once_whatever_the_rule_picks(runtime):
    calls = []
    model = Script('model', calls, Step({'joint': 1}, 10), Step({'joint': 2}, 10))
    person = Script('person', calls, Step({}, 10), PolicyEnd.GIVE_UP)
    selector = Selector(
        Source('model', Role.DRIVER, model), Source('person', Role.HELPER, person), pick=lambda steps: 'model'
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 1}, 10, {SOURCE: 'model'})
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is PolicyEnd.GIVE_UP
    assert calls == ['person', 'model', 'person']
    assert ends(runtime) == {f'{control.CONTROL_END}.person': 'give_up'}


def test_a_driver_end_ends_the_run_at_the_first_step_where_no_helper_drives(runtime):
    calls = []
    program = Script('program', calls, PolicyEnd.COMPLETE)
    model = Script('model', calls, Step({'joint': 1}, 10), Step({'joint': 2}, 10))
    person = Script('person', calls, Step({'grip': 1}, 10), Step({}, 10))
    selector = Selector(
        Source('program', Role.DRIVER, program),
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person),
        pick=person_on_commands,
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'grip': 1}, 10, {SOURCE: 'person', 'shadow.model.joint': 1})
        assert run.send({}) == Step({}, 0, {SOURCE: 'program', 'shadow.model.joint': 2})
        assert ends(runtime) == {}
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is PolicyEnd.COMPLETE
    assert calls == ['person', 'program', 'model', 'person', 'model']
    assert ends(runtime) == {f'{control.CONTROL_END}.program': 'complete'}


def test_each_source_that_does_not_drive_records_its_outputs_and_its_commands_as_its_shadow(runtime):
    model = Script('model', [], Step({'joint': 1}, 30, {'confidence': 0.4}))
    program = Script('program', [], Step({'joint': 2}, 20))
    person = Script('person', [], Step({'grip': 1}, 40, {'button': 'b'}))
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('program', Role.DRIVER, program),
        Source('person', Role.HELPER, person),
        pick=lambda steps: 'program',
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step(
            {'joint': 2},
            20,
            {
                SOURCE: 'program',
                'model.confidence': 0.4,
                'person.button': 'b',
                'shadow.model.joint': 1,
                'shadow.person.grip': 1,
            },
        )


def test_a_source_that_pauses_is_not_called_while_another_drives_and_drives_on_from_where_it_stopped(runtime):
    calls = []
    program = PausedScript('program', calls, Step({'joint': 1}, 10), Step({'joint': 2}, 10), Step({'joint': 3}, 10))
    person = Script('person', calls, Step({}, 20), Step({'grip': 1}, 20), Step({'grip': 2}, 20), Step({}, 20))
    selector = Selector(
        Source('program', Role.DRIVER, program),
        Source('person', Role.HELPER, person),
        pick=lambda steps: 'person' if steps['person'].commands else 'program',
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 1}, 10, {SOURCE: 'program'})
        assert run.send({}) == Step({'grip': 1}, 20, {SOURCE: 'person'})
        assert run.send({}) == Step({'grip': 2}, 20, {SOURCE: 'person'})
        assert run.send({}) == Step({'joint': 2}, 10, {SOURCE: 'program'})
    assert calls == ['person', 'program', 'person', 'person', 'person', 'program']


def test_a_source_that_pauses_in_a_sequence_is_not_called_while_another_drives(runtime):
    calls = []
    program = PausedScript('program', calls, Step({'joint': 1}, 10), Step({'joint': 2}, 10))
    person = Script('person', calls, Step({}, 20), Step({'grip': 1}, 20), Step({}, 20))
    selector = Selector(
        Source('program', Role.DRIVER, Sequential(program)),
        Source('person', Role.HELPER, person),
        pick=lambda steps: 'person' if steps['person'].commands else 'program',
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 1}, 10, {SOURCE: 'program'})
        assert run.send({}) == Step({'grip': 1}, 20, {SOURCE: 'person'})
        assert run.send({}) == Step({'joint': 2}, 10, {SOURCE: 'program'})
    assert calls == ['person', 'program', 'person', 'person', 'program']


@pytest.mark.parametrize('weight, called', [(0.0, ['model']), (0.5, ['model', 'program']), (1.0, ['model', 'program'])])
def test_a_mix_calls_a_source_that_pauses_only_when_the_source_has_a_share(runtime, weight, called):
    calls = []
    model = Script('model', calls, Step({'joint': 1}, 10))
    program = PausedScript('program', calls, Step({'joint': 3}, 10))

    def pick(steps):
        assert set(steps) == {'model'}
        return Mix('model', 'program', weight)

    selector = Selector(Source('model', Role.DRIVER, model), Source('program', Role.DRIVER, program), pick=pick)
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}).commands == {'joint': 1 + 2 * weight}
    assert calls == called


def test_a_mix_wakes_a_paused_helper_before_a_paused_driver_so_a_helper_end_stops_the_driver(runtime):
    calls = []
    program = PausedScript('program', calls, Step({'joint': 1}, 10))
    person = PausedScript('person', calls, PolicyEnd.COMPLETE)
    selector = Selector(
        Source('program', Role.DRIVER, program),
        Source('person', Role.HELPER, person),
        pick=lambda steps: Mix('program', 'person', 0.5),
    )
    with closing(start_policy(runtime, selector)) as run, pytest.raises(StopIteration) as stop:
        run.send({})
    assert stop.value.value is PolicyEnd.COMPLETE
    assert calls == ['person']


def test_a_source_that_states_nothing_is_called_on_each_step_and_records_its_shadow(runtime):
    calls = []
    model = Script('model', calls, Step({'joint': 1}, 10), Step({'joint': 2}, 10), Step({'joint': 3}, 10))
    person = Script('person', calls, Step({}, 20), Step({'grip': 1}, 20), Step({}, 20))
    selector = Selector(
        Source('model', Role.DRIVER, model), Source('person', Role.HELPER, person), pick=person_on_commands
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 1}, 10, {SOURCE: 'model'})
        assert run.send({}) == Step({'grip': 1}, 10, {SOURCE: 'person', 'shadow.model.joint': 2})
        assert run.send({}) == Step({'joint': 3}, 10, {SOURCE: 'model'})
    assert calls == ['person', 'model'] * 3


def test_a_source_that_pauses_and_ends_when_the_rule_picks_it_ends_the_run(runtime):
    calls = []
    program = PausedScript('program', calls, PolicyEnd.COMPLETE)
    person = Script('person', calls, Step({'grip': 1}, 20), Step({}, 20))
    selector = Selector(
        Source('program', Role.DRIVER, program),
        Source('person', Role.HELPER, person),
        pick=lambda steps: 'person' if steps['person'].commands else 'program',
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'grip': 1}, 20, {SOURCE: 'person'})
        assert run.send({}) == Step({}, 0, {SOURCE: 'program'})
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is PolicyEnd.COMPLETE
    assert calls == ['person', 'person', 'program']
    assert ends(runtime) == {f'{control.CONTROL_END}.program': 'complete'}


def test_the_rule_picks_the_driver_when_each_source_pauses(runtime):
    calls = []
    first = PausedScript('first', calls, Step({'joint': 1}, 10))
    second = PausedScript('second', calls, Step({'joint': 2}, 10))
    selector = Selector(
        Source('first', Role.DRIVER, first), Source('second', Role.DRIVER, second), pick=lambda steps: 'second'
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 2}, 10, {SOURCE: 'second'})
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
    model = Script('model', [], Step({'joint': 1}, 10))
    person = Script('person', [], Step({'joint': 3}, 10))
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person),
        pick=lambda steps: Mix('model', 'person', weight),
    )
    uses = [name for name, share in (('model', 1 - weight), ('person', weight)) if share]
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step(
            {'joint': 1 + 2 * weight},
            10,
            {SOURCE: source, control.CONTROL_USES: json.dumps(uses), control.CONTROL_WEIGHT: weight, **shadow},
        )


def test_a_mix_with_a_driver_after_a_driver_end_ends_the_run(runtime):
    program = Script('program', [], PolicyEnd.COMPLETE)
    model = Script('model', [], Step({'joint': 1}, 10))
    person = Script('person', [], Step({'joint': 3}, 10))
    selector = Selector(
        Source('program', Role.DRIVER, program),
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person),
        pick=lambda steps: Mix('model', 'person', 0.5),
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({}, 0, {SOURCE: 'program', 'shadow.model.joint': 1, 'shadow.person.joint': 3})
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is PolicyEnd.COMPLETE


def test_a_source_with_the_name_of_a_mixed_step_fails():
    with pytest.raises(ValueError, match='mixed step'):
        Selector(Source(control.MIX, Role.DRIVER, Script('a', [])), pick=min)


def test_a_mix_that_gives_an_ended_driver_no_share_gives_the_rig_the_other_source(runtime):
    model = Script('model', [], PolicyEnd.COMPLETE)
    person = Script('person', [], Step({'joint': 3}, 10))
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person),
        pick=lambda steps: Mix('model', 'person', 1.0),
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step(
            {'joint': 3}, 10, {SOURCE: 'person', control.CONTROL_USES: '["person"]', control.CONTROL_WEIGHT: 1.0}
        )


def test_a_source_gets_each_other_helper_and_not_itself_as_a_helper(runtime):
    calls = []
    model = Script('model', calls, Step({'joint': 1}, 10), meta=needs_entry(Needs(helpers=('person', 'coach'))))
    person = Script('person', calls, Step({}, 10), meta=needs_entry(Needs(helpers=('coach',))))
    coach = Script('coach', calls, Step({}, 10))
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person),
        Source('coach', Role.HELPER, coach),
        pick=person_on_commands,
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 1}, 10, {SOURCE: 'model'})
    assert sorted(calls[:2]) == ['coach', 'person'] and calls[2:] == ['model']


@pytest.mark.parametrize('wrap', [lambda policy: policy, Sequential], ids=['bare', 'sequential'])
def test_one_error_names_each_unmet_need_of_each_source_before_any_source_runs(runtime, wrap):
    calls = []
    model_needs = Needs(observations=(keys.EE_POSE, keys.WRIST_IMAGE, keys.TASK), helpers=('person', 'coach'))
    model = Script('model', calls, Step({'joint': 1}, 10), meta=needs_entry(model_needs))
    person_meta = {**needs_entry(Needs(helpers=('person',))), **ee_frames_entry({keys.EE_POSE: EEFrame(site='tcp')})}
    person = Script('person', calls, Step({}, 10), meta=person_meta)
    selector = Selector(
        Source('model', Role.DRIVER, wrap(model)), Source('person', Role.HELPER, wrap(person)), pick=person_on_commands
    )
    with closing(start_policy(runtime, selector)) as run, pytest.raises(UnmetNeeds) as error:
        run.send({keys.EE_POSE: 0, keys.TASK: 'stack'})

    assert str(error.value) == (
        'This run does not give what the sources of the selector need.\n'
        f'  model: observation {keys.EE_POSE}: the run gives no {keys.EE_POSE}\n'
        f'  model: observation {keys.WRIST_IMAGE}: the run gives no {keys.WRIST_IMAGE}\n'
        '  model: helper coach: the run has no coach\n'
        '  person: helper person: the run has no person\n'
        f'The run gives the observations: {OBS.TICK}, {OBS.TIME_NS}, {keys.EE_POSE}, {keys.TASK}\n'
        'The selector gives the helpers: person'
    )
    assert calls == []


class RecordingNeeds(Script):
    """A ``Script`` whose run writes ``needs`` as its ``NEEDS`` before its first yield, as a remote run does once its
    session opens."""

    def __init__(self, name, calls, *steps, needs, meta=None):
        super().__init__(name, calls, *steps, meta=meta)
        self.needs = needs

    def run(self, runtime):
        runtime.set_metadata(policy_keys.NEEDS, needs_entry(self.needs)[policy_keys.NEEDS])
        return (yield from super().run(runtime))


def test_a_source_that_records_needs_as_it_starts_fails_on_a_first_observation_that_lacks_them(runtime):
    calls = []
    model = RecordingNeeds('model', calls, Step({'joint': 1}, 10), needs=Needs(observations=(keys.WRIST_IMAGE,)))
    person = Script('person', calls, Step({}, 10))
    selector = Selector(
        Source('model', Role.DRIVER, model), Source('person', Role.HELPER, person), pick=person_on_commands
    )
    with closing(start_policy(runtime, selector)) as run, pytest.raises(UnmetNeeds) as error:
        run.send({keys.TASK: 'stack'})

    assert str(error.value) == (
        'This run does not give what the sources of the selector need.\n'
        f'  model: observation {keys.WRIST_IMAGE}: the run gives no {keys.WRIST_IMAGE}\n'
        f'The run gives the observations: {OBS.TICK}, {OBS.TIME_NS}, {keys.TASK}\n'
        'The selector gives the helpers: person'
    )
    assert calls == []


def test_a_source_is_checked_for_the_needs_of_its_meta_and_the_needs_its_run_writes(runtime):
    model = RecordingNeeds(
        'model', [], needs=Needs(observations=(keys.WRIST_IMAGE,)), meta=needs_entry(Needs(observations=(keys.TASK,)))
    )
    selector = Selector(Source('model', Role.DRIVER, model), pick=min)
    with closing(start_policy(runtime, selector)) as run, pytest.raises(UnmetNeeds) as error:
        run.send({keys.TASK: 'stack'})
    assert f'model: observation {keys.WRIST_IMAGE}' in str(error.value)
    assert f'model: observation {keys.TASK}' not in str(error.value)


def test_a_source_whose_run_writes_a_pause_its_meta_does_not_state_is_refused_as_it_starts(runtime):
    model = RecordingNeeds('model', [], needs=Needs(pause_while_not_driving=True))
    with pytest.raises(ValueError, match='pause_while_not_driving as they start'):
        start_policy(runtime, Selector(Source('model', Role.DRIVER, model), pick=min))


def test_a_source_whose_meta_states_the_pause_its_run_writes_starts(runtime):
    pause = Needs(pause_while_not_driving=True)
    model = RecordingNeeds('model', [], needs=pause, meta=needs_entry(pause))
    start_policy(runtime, Selector(Source('model', Role.DRIVER, model), pick=min)).close()


def test_a_source_with_the_name_of_a_held_step_fails():
    with pytest.raises(ValueError, match='held step'):
        Selector(Source(control.NO_SOURCE, Role.DRIVER, Script('a', [])), pick=min)


class Watch(Policy):
    """Give ``steps``, one for each observation, and keep each observation."""

    def __init__(self, *steps):
        self.steps, self.seen = steps, []

    def run(self, runtime):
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
    model = Watch(Step({'joint': 1}, 10), Step({'joint': 2, **asks}, 10), Step(asks, 10), Step(asks, 10), Step({}, 10))
    person = Watch(Step({}, 10), Step({}, 10), Step({}, 10), Step(YES, 10), Step({}, 10))
    result = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)
    with closing(start_policy(runtime, help_selector(model, person))) as run:
        assert run.send({}) == Step({'joint': 1}, 10, {SOURCE: 'model'})
        held = {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json(), 'shadow.model.joint': 2}
        assert run.send({}) == Step({}, 10, held)
        assert run.send({}) == Step({}, 10, {SOURCE: control.NO_SOURCE})
        assert run.send({}) == Step({}, 10, {SOURCE: 'model', ANSWER: result.model_dump_json()})
        assert run.send({}) == Step({}, 10, {SOURCE: 'model'})
    waits = {control.CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json()}
    answered = {control.CONTROL_LAST_HELP_ANSWER: result.model_dump_json()}
    decision = {OBS.TIME_NS: 0, OBS.TICK: 0}
    assert model.seen == person.seen == [decision | fields for fields in ({}, {}, waits, waits, answered)]


def test_a_hand_back_ends_a_request_and_a_new_request_at_once_holds_again(runtime):
    asks = TAKEOVER.to_commands()
    model = Watch(Step(asks, 10), Step(asks, 10), Step(APPROVE.to_commands(), 10), Step({'joint': 1}, 10))
    yes = AnswerPress(answer=HelpAnswer.YES, time=1, n=2).to_commands()
    person = Watch(Step({}, 10), Step({'grip': 1}, 10), Step({}, 10), Step(yes, 10))
    handed_back = HelpResult(request=TAKEOVER, outcome=HelpOutcome.HANDED_BACK, n=1)
    answered = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=2)
    with closing(start_policy(runtime, help_selector(model, person))) as run:
        assert run.send({}) == Step({}, 10, {SOURCE: control.NO_SOURCE, HELP: TAKEOVER.model_dump_json()})
        assert run.send({}) == Step({'grip': 1}, 10, {SOURCE: 'person'})
        handed = {SOURCE: control.NO_SOURCE, ANSWER: handed_back.model_dump_json(), HELP: APPROVE.model_dump_json()}
        assert run.send({}) == Step({}, 10, handed)
        assert run.send({}) == Step({'joint': 1}, 10, {SOURCE: 'model', ANSWER: answered.model_dump_json()})


def test_a_mix_that_gives_a_helper_a_share_drives_while_a_request_waits_and_a_step_of_the_driver_hands_back(runtime):
    asks = TAKEOVER.to_commands()
    model = Watch(Step(asks, 10), Step(asks, 10), Step(asks, 10), Step({'joint': 1}, 10))
    person = Watch(Step({}, 10), Step({'joint': 3}, 10), Step({}, 10), Step({}, 10))
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person),
        pick=lambda steps: Mix('model', 'person', 0.5) if steps['person'].commands else 'model',
    )
    handed_back = HelpResult(request=TAKEOVER, outcome=HelpOutcome.HANDED_BACK, n=1)
    mixed = {SOURCE: control.MIX, control.CONTROL_USES: '["model", "person"]', control.CONTROL_WEIGHT: 0.5}
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({}, 10, {SOURCE: control.NO_SOURCE, HELP: TAKEOVER.model_dump_json()})
        assert run.send({}) == Step({'joint': 3}, 10, {**mixed, 'shadow.person.joint': 3})
        assert run.send({}) == Step({}, 10, {SOURCE: 'model', ANSWER: handed_back.model_dump_json()})
        assert run.send({}) == Step({'joint': 1}, 10, {SOURCE: 'model'})


def test_the_same_request_of_another_driver_after_an_answer_holds_the_rig(runtime):
    asks = APPROVE.to_commands()
    model = Watch(Step(asks, 10), Step(asks, 10), Step(asks, 10))
    program = Watch(Step({}, 10), Step({}, 10), Step({'joint': 2, **asks}, 10))
    person = Watch(Step({}, 10), Step(YES, 10), Step({}, 10))
    picks = iter(['model', 'model', 'program'])
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('program', Role.DRIVER, program),
        Source('person', Role.HELPER, person),
        pick=lambda steps: next(picks),
    )
    answered = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({}, 10, {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json()})
        assert run.send({}) == Step({}, 10, {SOURCE: 'model', ANSWER: answered.model_dump_json()})
        held = {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json(), 'shadow.program.joint': 2}
        assert run.send({}) == Step({}, 10, held)


def test_an_old_press_of_one_helper_does_not_answer_a_request_after_a_press_of_another_helper(runtime):
    model = Watch(Step({'joint': 1}, 10), Step(APPROVE.to_commands(), 10), Step(APPROVE.to_commands(), 10))
    no = AnswerPress(answer=HelpAnswer.NO, time=2, n=1).to_commands()
    person = Watch(*(Step(YES, 10) for _ in range(3)))
    remote = Watch(*(Step(no, 10) for _ in range(3)))
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person),
        Source('remote', Role.HELPER, remote),
        pick=lambda steps: 'model',
    )
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({'joint': 1}, 10, {SOURCE: 'model'})
        assert run.send({}) == Step({}, 10, {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json()})
        assert run.send({}) == Step({}, 10, {SOURCE: control.NO_SOURCE})


def test_a_late_press_for_a_request_that_ended_does_not_answer_the_next_request_and_the_rig_holds(runtime):
    asks = APPROVE.to_commands()
    model = Watch(Step(asks, 10), Step({}, 10), *(Step(asks, 10) for _ in range(3)))
    late = AnswerPress(answer=HelpAnswer.YES, time=2, n=1).to_commands()
    no = AnswerPress(answer=HelpAnswer.NO, time=3, n=2).to_commands()
    person = Watch(Step({}, 10), Step(YES, 10), Step({}, 10), Step(late, 10), Step(no, 10))
    first = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)
    second = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.NO, n=2)
    with closing(start_policy(runtime, help_selector(model, person))) as run:
        assert run.send({}) == Step({}, 10, {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json()})
        assert run.send({}) == Step({}, 10, {SOURCE: 'model', ANSWER: first.model_dump_json()})
        assert run.send({}) == Step({}, 10, {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json()})
        assert run.send({}) == Step({}, 10, {SOURCE: control.NO_SOURCE})
        assert run.send({}) == Step({}, 10, {SOURCE: 'model', ANSWER: second.model_dump_json()})
    waits = WaitingHelp(request=APPROVE, n=2).model_dump_json()
    assert person.seen[3][control.CONTROL_WAITING_HELP] == waits


def test_a_helper_end_ends_the_run_at_once_while_a_request_waits(runtime):
    model = Watch(Step(APPROVE.to_commands(), 10), Step(APPROVE.to_commands(), 10))
    person = Script('person', [], Step({}, 10), PolicyEnd.GIVE_UP)
    with closing(start_policy(runtime, help_selector(model, person))) as run:
        assert run.send({}).outputs[SOURCE] == control.NO_SOURCE
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is PolicyEnd.GIVE_UP


def test_a_paused_helper_that_the_pick_rule_wakes_answers_a_request_and_its_press_is_no_command(runtime):
    calls = []
    model = Watch(Step(APPROVE.to_commands(), 10), Step(APPROVE.to_commands(), 10))
    person = PausedScript('person', calls, Step({'joint': 3, **YES}, 10))
    picks = iter(['model', 'person'])
    selector = Selector(
        Source('model', Role.DRIVER, model), Source('person', Role.HELPER, person), pick=lambda steps: next(picks)
    )
    answered = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)
    with closing(start_policy(runtime, selector)) as run:
        assert run.send({}) == Step({}, 10, {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json()})
        assert run.send({}) == Step({'joint': 3}, 10, {SOURCE: 'person', ANSWER: answered.model_dump_json()})
    assert calls == ['person']


def program_selector(program, person):
    return Selector(
        Source('program', Role.DRIVER, program),
        Source('person', Role.HELPER, person),
        pick=lambda steps: 'person' if steps['person'].commands else 'program',
    )


def test_a_driver_that_pauses_gets_no_call_while_its_request_holds_the_rig_and_drives_on_after_the_answer(runtime):
    calls = []
    program = PausedScript('program', calls, Step({'joint': 1, **APPROVE.to_commands()}, 10), Step({'joint': 2}, 10))
    person = Script('person', calls, Step({}, 10), Step({}, 10), Step(YES, 10), Step({}, 10))
    answered = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)
    with closing(start_policy(runtime, program_selector(program, person))) as run:
        held = {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json(), 'shadow.program.joint': 1}
        assert run.send({}) == Step({}, 10, held)
        assert run.send({}) == Step({}, 10, {SOURCE: control.NO_SOURCE})
        assert run.send({}) == Step({}, 10, {SOURCE: control.NO_SOURCE, ANSWER: answered.model_dump_json()})
        assert run.send({}) == Step({'joint': 2}, 10, {SOURCE: 'program'})
    assert calls == ['person', 'program', 'person', 'person', 'person', 'program']


def test_a_driver_that_pauses_drives_on_the_step_that_hands_back_its_request(runtime):
    calls = []
    program = PausedScript('program', calls, Step({'joint': 1, **TAKEOVER.to_commands()}, 10), Step({'joint': 2}, 10))
    person = Script('person', calls, Step({}, 10), Step({'grip': 1}, 10), Step({}, 10))
    handed_back = HelpResult(request=TAKEOVER, outcome=HelpOutcome.HANDED_BACK, n=1)
    with closing(start_policy(runtime, program_selector(program, person))) as run:
        held = {SOURCE: control.NO_SOURCE, HELP: TAKEOVER.model_dump_json(), 'shadow.program.joint': 1}
        assert run.send({}) == Step({}, 10, held)
        assert run.send({}) == Step({'grip': 1}, 10, {SOURCE: 'person'})
        assert run.send({}) == Step({'joint': 2}, 10, {SOURCE: 'program', ANSWER: handed_back.model_dump_json()})
    assert calls == ['person', 'program', 'person', 'person', 'program']


def test_a_request_holds_the_rig_with_no_call_when_each_source_pauses(runtime):
    calls = []
    program = PausedScript('program', calls, Step({'joint': 1, **APPROVE.to_commands()}, 10))
    selector = Selector(Source('program', Role.DRIVER, program), pick=lambda steps: 'program')
    with closing(start_policy(runtime, selector)) as run:
        held = {SOURCE: control.NO_SOURCE, HELP: APPROVE.model_dump_json(), 'shadow.program.joint': 1}
        assert run.send({}) == Step({}, 10, held)
        assert run.send({}) == Step({}, 0, {SOURCE: control.NO_SOURCE})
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
