from contextlib import closing

import pytest

from positronic.eval import InferenceCharge
from positronic.policy import control, keys
from positronic.policy.base import Policy, PolicyEnd, Step
from positronic.policy.dagger import Dagger
from positronic.policy.executor import Executor
from positronic.policy.record import KEEP, Record

SOURCE = control.CONTROL_SOURCE
BASE_SHADOW = f'{control.SHADOW}.{Dagger.Role.BASE}'


class Script(Policy):
    def __init__(self, *steps, meta=None):
        self.steps = steps
        self.metadata = meta or {}

    def meta(self):
        return self.metadata

    def run(self, runtime):
        yield
        for step in self.steps:
            if isinstance(step, PolicyEnd):
                return step
            yield step
        pytest.fail('Script advanced past its last step')


@pytest.fixture
def runtime():
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)) as runtime:
        yield runtime


def dagger(*manager_steps):
    base = Script(Step({'joint': 0}, 20, {'confidence': 0.9}), Step({'joint': 1}, 20, {'confidence': 0.2}))
    return Dagger(base, Script(*manager_steps))


def steps(runtime, policy, count):
    with closing(runtime.start(policy)) as run:
        return [run.send({}) for _ in range(count)]


def test_the_default_keeps_every_output(runtime):
    manager = (Step({}, 10), Step({'joint': 5}, 10, {'button': 'b'}))
    assert steps(runtime, Record(dagger(*manager)), 2) == steps(runtime, dagger(*manager), 2)


def test_an_empty_keep_leaves_the_control_outputs_and_the_commands(runtime):
    recorded = steps(runtime, Record(dagger(Step({}, 10), Step({'joint': 5}, 10, {'button': 'b'})), keep=()), 2)
    assert recorded == [Step({'joint': 0}, 10, {SOURCE: 'base'}), Step({'joint': 5}, 10, {SOURCE: 'manager'})]


def test_a_pattern_keeps_the_shadow_and_drops_the_other_outputs(runtime):
    policy = Record(dagger(Step({'joint': 5}, 10, {'button': 'b'})), keep=(f'{BASE_SHADOW}.*',))
    assert steps(runtime, policy, 1) == [Step({'joint': 5}, 10, {SOURCE: 'manager', f'{BASE_SHADOW}.joint': 0})]


def test_the_meta_holds_the_keep_patterns_beside_the_meta_of_the_policy():
    policy = Record(Script(meta={keys.TYPE: 'script'}), keep=('base.*',))
    assert policy.meta() == {keys.TYPE: 'script', KEEP: ['base.*']}


def test_the_end_and_the_metadata_of_the_policy_pass_through(runtime):
    end = PolicyEnd.COMPLETE
    with closing(runtime.start(Record(dagger(end), keep=()))) as run:
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is end
    assert runtime.metadata_snapshot() == {f'{control.CONTROL_END}.{Dagger.Role.MANAGER}': end.value}


def test_a_policy_that_yields_no_step_fails(runtime):
    with closing(runtime.start(Record(Script(None)))) as run, pytest.raises(TypeError, match='must yield a Step'):
        run.send({})
