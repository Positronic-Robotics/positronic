import json
from contextlib import closing

import pytest

from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.eval import InferenceCharge
from positronic.policy import control, keys
from positronic.policy.base import Policy, PolicyEnd, Step
from positronic.policy.executor import Executor
from positronic.policy.selector import Mix, Role, Selector, Source

SOURCE = control.CONTROL_SOURCE
LAST = control.CONTROL_LAST_SOURCE


class Script(Policy):
    def __init__(self, name, calls, *steps):
        self.name, self.calls, self.steps = name, calls, steps

    def run(self, runtime):
        yield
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


def test_two_sources_with_one_name_fail():
    with pytest.raises(ValueError, match='one name'):
        Selector(Source('model', Role.DRIVER, Script('a', [])), Source('model', Role.HELPER, Script('b', [])), pick=min)


@pytest.mark.parametrize('name', [control.CONTROL, control.SHADOW, keys.TYPE, keys.NEEDS, EE_FRAMES])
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


def test_each_source_observes_the_source_that_drove_the_last_step_and_nothing_on_the_first_step(runtime):
    model = Watch(*(Step({'joint': i}, 10) for i in range(4)))
    program = Watch(*(Step({'joint': -i}, 10) for i in range(4)))
    person = Watch(Step({}, 10), Step({'grip': 1}, 10), Step({}, 10), Step({}, 10))
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('program', Role.DRIVER, program),
        Source('person', Role.HELPER, person),
        pick=person_on_commands,
    )
    with closing(runtime.start(selector)) as run:
        commands = [dict(run.send({'q': i}).commands) for i in range(4)]
    assert commands == [{'joint': 0}, {'grip': 1}, {'joint': 2}, {'joint': 3}]
    seen = [{'q': 0}, {'q': 1, LAST: 'model'}, {'q': 2, LAST: 'person'}, {'q': 3, LAST: 'model'}]
    assert model.seen == program.seen == person.seen == seen


def test_each_source_observes_mix_after_a_mixed_step(runtime):
    model = Watch(Step({'joint': 1}, 10), Step({'joint': 1}, 10))
    person = Watch(Step({'joint': 3}, 10), Step({'joint': 3}, 10))
    selector = Selector(
        Source('model', Role.DRIVER, model),
        Source('person', Role.HELPER, person),
        pick=lambda steps: Mix('model', 'person', 0.5),
    )
    with closing(runtime.start(selector)) as run:
        run.send({})
        run.send({})
    assert model.seen == person.seen == [{}, {LAST: control.MIX}]
