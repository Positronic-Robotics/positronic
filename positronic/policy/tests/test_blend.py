import json
from contextlib import closing

import numpy as np
import pytest

from positronic import geom
from positronic.drivers.roboarm.command import CartesianDelta, CartesianPosition, JointDelta, JointPosition
from positronic.eval import InferenceCharge
from positronic.keys import ROBOT_COMMAND, TARGET_GRIP
from positronic.policy import control
from positronic.policy.base import Policy, PolicyEnd, Step
from positronic.policy.blend import mix
from positronic.policy.dagger import Blend
from positronic.policy.executor import Executor
from positronic.policy.needs import Needs, needs_entry
from positronic.policy.tests.fakes import start_policy

LEFT = f'{ROBOT_COMMAND}.left'
SOURCE = control.CONTROL_SOURCE


def joints(*positions: float) -> JointPosition:
    return JointPosition(np.array(positions))


def test_the_weights_zero_and_one_give_one_child_s_commands_whole():
    base = {ROBOT_COMMAND: joints(0.0, 0.0), TARGET_GRIP: 1.0}
    manager = {ROBOT_COMMAND: joints(1.0, 2.0), LEFT: joints(3.0)}

    assert mix(base, manager, 0.0) == base
    assert mix(base, manager, 1.0) == manager


def test_a_channel_that_both_send_mixes_by_the_manager_weight():
    base = {ROBOT_COMMAND: joints(0.0, 0.0), TARGET_GRIP: 0.0}
    manager = {ROBOT_COMMAND: joints(1.0, 2.0), TARGET_GRIP: 1.0}

    commands = mix(base, manager, 0.25)

    np.testing.assert_allclose(commands[ROBOT_COMMAND].positions, [0.25, 0.5])
    assert commands[TARGET_GRIP] == pytest.approx(0.25)


def test_a_pose_mixes_its_position_on_a_line_and_its_rotation_on_the_shortest_arc():
    base = {ROBOT_COMMAND: CartesianPosition(geom.Transform3D(translation=np.zeros(3)))}
    turned = geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.pi / 2]))
    manager = {ROBOT_COMMAND: CartesianPosition(geom.Transform3D(np.array([0.0, 0.4, 0.0]), turned))}

    pose = mix(base, manager, 0.5)[ROBOT_COMMAND].pose

    np.testing.assert_allclose(pose.translation, [0.0, 0.2, 0.0], atol=1e-12)
    np.testing.assert_allclose(pose.rotation.as_rotvec, [0.0, 0.0, np.pi / 4], atol=1e-12)


def test_between_the_ends_a_channel_that_one_child_sends_keeps_its_command():
    base = {ROBOT_COMMAND: joints(0.0), TARGET_GRIP: 1.0}
    manager = {ROBOT_COMMAND: joints(1.0), LEFT: joints(3.0)}

    commands = mix(base, manager, 0.5)

    assert commands[TARGET_GRIP] == 1.0
    assert commands[LEFT] == manager[LEFT]


@pytest.mark.parametrize('weight', [0.0, 0.5, 1.0])
@pytest.mark.parametrize(
    'delta', [JointDelta(np.array([0.1])), CartesianDelta(geom.Transform3D(translation=np.array([0.0, 0.0, 0.1])))]
)
def test_a_delta_is_refused_at_each_weight(delta, weight):
    with pytest.raises(ValueError, match='delta'):
        mix({ROBOT_COMMAND: joints(0.0)}, {ROBOT_COMMAND: joints(0.0), LEFT: delta}, weight)


@pytest.mark.parametrize('weight', [0.0, 0.5, 1.0])
def test_two_command_types_on_one_channel_are_refused_at_each_weight(weight):
    base = {ROBOT_COMMAND: joints(0.0)}
    manager = {ROBOT_COMMAND: CartesianPosition(geom.Transform3D.identity)}

    with pytest.raises(ValueError, match='two command types'):
        mix(base, manager, weight)


@pytest.mark.parametrize('weight', [-0.1, 1.1])
def test_a_weight_outside_zero_to_one_is_refused(weight):
    with pytest.raises(ValueError, match='not in'):
        mix({}, {}, weight)


class Script(Policy):
    def __init__(self, *steps):
        self.steps = steps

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


def record(source, uses, weight, **shadow):
    values = {SOURCE: source, control.CONTROL_USES: json.dumps(uses), control.CONTROL_WEIGHT: weight}
    return values | {f'shadow.{name}': value for name, value in shadow.items()}


def test_blend_mixes_while_the_manager_sends_commands_and_gives_the_base_alone_otherwise(runtime):
    base = Script(Step({TARGET_GRIP: 0.0}, 10), Step({TARGET_GRIP: 0.2}, 10), Step({TARGET_GRIP: 0.4}, 10))
    manager = Script(Step({}, 10), Step({TARGET_GRIP: 1.0}, 10), Step({}, 10))
    with closing(start_policy(runtime, Blend(base, manager, weight=0.25))) as run:
        assert run.send({}) == Step({TARGET_GRIP: 0.0}, 10, record('base', ['base'], 0.0))
        mixed = run.send({})
        assert run.send({}) == Step({TARGET_GRIP: 0.4}, 10, record('base', ['base'], 0.0))
    assert mixed.commands[TARGET_GRIP] == pytest.approx(0.4)
    assert mixed.outputs == record(
        'mix', ['base', 'manager'], 0.25, **{f'base.{TARGET_GRIP}': 0.2, f'manager.{TARGET_GRIP}': 1.0}
    )


def test_blend_takes_the_weight_of_each_mixed_step_from_the_base_s_step(runtime):
    base = Script(*(Step({TARGET_GRIP: 0.0}, 10, {'doubt': d}) for d in (0.5, 0.25, 1.0)))
    manager = Script(Step({}, 10), Step({TARGET_GRIP: 1.0}, 10), Step({TARGET_GRIP: 1.0}, 10))
    with closing(start_policy(runtime, Blend(base, manager, weight=lambda step: step.outputs['doubt']))) as run:
        steps = [run.send({}) for _ in range(3)]
    assert [step.outputs[control.CONTROL_WEIGHT] for step in steps] == [0.0, 0.25, 1.0]
    assert [step.outputs[SOURCE] for step in steps] == ['base', 'mix', 'manager']
    assert [step.commands[TARGET_GRIP] for step in steps] == pytest.approx([0.0, 0.25, 1.0])


def test_blend_refuses_a_weight_from_the_base_s_step_outside_zero_to_one(runtime):
    manager = Script(Step({TARGET_GRIP: 1.0}, 10))
    with closing(
        start_policy(runtime, Blend(Script(Step({TARGET_GRIP: 0.0}, 10)), manager, weight=lambda _: 1.5))
    ) as run:
        with pytest.raises(ValueError, match='not in'):
            run.send({})


def test_after_the_base_ends_the_manager_drives_alone_until_it_sends_no_commands(runtime):
    base = Script(Step({TARGET_GRIP: 0.0}, 10), PolicyEnd.COMPLETE)
    manager = Script(Step({TARGET_GRIP: 1.0}, 10), Step({TARGET_GRIP: 0.8}, 10), Step({}, 10))
    with closing(start_policy(runtime, Blend(base, manager))) as run:
        run.send({})
        assert run.send({}) == Step({TARGET_GRIP: 0.8}, 10, {SOURCE: 'manager'})
        assert run.send({}) == Step({}, 0, {SOURCE: 'base'})
        with pytest.raises(StopIteration) as stop:
            run.send({})
    assert stop.value.value is PolicyEnd.COMPLETE


def test_blend_refuses_a_delta_on_the_first_step_while_the_manager_sends_no_commands(runtime):
    base = Script(Step({ROBOT_COMMAND: JointDelta(np.array([0.1]))}, 10))
    with closing(start_policy(runtime, Blend(base, Script(Step({}, 10))))) as run:
        with pytest.raises(ValueError, match='delta'):
            run.send({})


@pytest.mark.parametrize('weight', [-0.1, 1.1])
def test_blend_refuses_a_weight_outside_zero_to_one(weight):
    with pytest.raises(ValueError, match='not in'):
        Blend(Script(), Script(), weight=weight)


class PausedScript(Script):
    def meta(self):
        return needs_entry(Needs(pause_while_not_driving=True))


@pytest.mark.parametrize(
    ('base', 'manager'), [(PausedScript(), Script()), (Script(), PausedScript())], ids=['base', 'manager']
)
def test_blend_refuses_a_source_that_pauses(base, manager):
    with pytest.raises(ValueError, match='must not pause'):
        Blend(base, manager)
