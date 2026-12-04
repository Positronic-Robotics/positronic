import json
from contextlib import closing

import pytest

from positronic import keys
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry
from positronic.eval import InferenceCharge
from positronic.policy import control
from positronic.policy import keys as policy_keys
from positronic.policy.base import Policy, PolicyEnd, Step
from positronic.policy.executor import Executor
from positronic.policy.needs import Needs, UnmetNeeds, needs_entry
from positronic.policy.selector import Mix, Role, Selector, Source
from positronic.policy.sequential import Sequential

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
    with closing(runtime.start(selector)) as run:
        assert run.send({}) == Step({'joint': 1}, 10, {SOURCE: 'model'})
        assert run.send({}) == Step({'grip': 1}, 20, {SOURCE: 'person', 'shadow.model.joint': 2})
    assert calls == ['person', 'model', 'person', 'model']


def test_a_helper_end_ends_the_run_at_once_whatever_the_rule_picks(runtime):
    calls = []
    model = Script('model', calls, Step({'joint': 1}, 10), Step({'joint': 2}, 10))
    person = Script('person', calls, Step({}, 10), PolicyEnd.GIVE_UP)
    selector = Selector(
        Source('model', Role.DRIVER, model), Source('person', Role.HELPER, person), pick=lambda steps: 'model'
    )
    with closing(runtime.start(selector)) as run:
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
    with closing(runtime.start(selector)) as run:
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
    with closing(runtime.start(selector)) as run:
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
    with closing(runtime.start(selector)) as run:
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
    with closing(runtime.start(selector)) as run:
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
    with closing(runtime.start(selector)) as run:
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
    with closing(runtime.start(selector)) as run, pytest.raises(StopIteration) as stop:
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
    with closing(runtime.start(selector)) as run:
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
    with closing(runtime.start(selector)) as run:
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
    with closing(runtime.start(selector)) as run:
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
    with closing(runtime.start(selector)) as run:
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
    with closing(runtime.start(selector)) as run:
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
    with closing(runtime.start(selector)) as run:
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
    with closing(runtime.start(selector)) as run:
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
    with closing(runtime.start(selector)) as run, pytest.raises(UnmetNeeds) as error:
        run.send({keys.EE_POSE: 0, keys.TASK: 'stack'})

    assert str(error.value) == (
        'This run does not give what the sources of the selector need.\n'
        f'  model: observation {keys.EE_POSE}: the run gives no {keys.EE_POSE}\n'
        f'  model: observation {keys.WRIST_IMAGE}: the run gives no {keys.WRIST_IMAGE}\n'
        '  model: helper coach: the run has no coach\n'
        '  person: helper person: the run has no person\n'
        f'The run gives the observations: {keys.EE_POSE}, {keys.TASK}\n'
        'The selector gives the helpers: person'
    )
    assert calls == []
