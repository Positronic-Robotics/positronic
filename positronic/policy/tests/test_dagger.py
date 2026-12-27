from contextlib import closing
from typing import Any

import numpy as np
import pytest

from positronic import geom
from positronic import keys as robot_keys
from positronic.drivers.roboarm.command import CartesianPosition, JointPosition, PositionControl
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry
from positronic.eval import InferenceCharge
from positronic.policy import control, keys
from positronic.policy.base import Policy, PolicyEnd, Step
from positronic.policy.codecs import PolicyCommandError
from positronic.policy.dagger import BASE, HOLD, MANAGER, Dagger
from positronic.policy.executor import Executor
from positronic.policy.needs import Needs, needs_entry
from positronic.policy.processors import EndOnField
from positronic.policy.sequential import Sequential
from positronic.policy.tests.fakes import start_policy

SOURCE = control.CONTROL_SOURCE


class Script(Policy):
    def __init__(self, *steps, meta=None, runtime_meta=None):
        self.steps = steps
        self.metadata = meta or {}
        self.runtime_meta = runtime_meta or {}
        self.closed = False

    def meta(self):
        return self.metadata

    def run(self, runtime):
        try:
            for name, value in self.runtime_meta.items():
                runtime.set_metadata(name, value)
            yield
            for step in self.steps:
                if isinstance(step, PolicyEnd):
                    return step
                yield step
            pytest.fail('Script advanced past its last step')
        finally:
            self.closed = True


@pytest.fixture
def runtime():
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)) as runtime:
        yield runtime


def test_manager_owns_whole_robot_until_release_and_base_stays_current(runtime):
    base = Script(*(Step({'joint': i}, 20) for i in range(4)))
    manager = Script(
        Step({}, 10), Step({'left.pose': 2}, 10, {'grip_error': 0.1}), Step({'left.pose': 3}, 10), Step({}, 10)
    )
    with closing(start_policy(runtime, Dagger(base, manager))) as run:
        assert run.send({}) == Step({'joint': 0}, 10, {SOURCE: 'base'})
        assert run.send({}) == Step(
            {'left.pose': 2}, 10, {SOURCE: 'manager', 'manager.grip_error': 0.1, 'shadow.base.joint': 1}
        )
        assert run.send({}) == Step({'left.pose': 3}, 10, {SOURCE: 'manager', 'shadow.base.joint': 2})
        assert run.send({}) == Step({'joint': 3}, 10, {SOURCE: 'base'})
    assert base.closed and manager.closed


def test_the_hold_mark_of_a_manager_is_its_output_and_its_commands_drive(runtime: Executor):
    base = Script(*(Step({'joint': i}, 20) for i in range(3)))
    manager = Script(Step({'left.pose': 1, HOLD: True}, 10), Step({'left.pose': 2}, 10), Step({HOLD: True}, 10))
    with closing(start_policy(runtime, Dagger(base, manager))) as run:
        held = {SOURCE: MANAGER, 'manager.hold': True, 'shadow.base.joint': 0}
        assert run.send({}) == Step({'left.pose': 1}, 10, held)
        assert run.send({}) == Step({'left.pose': 2}, 10, {SOURCE: MANAGER, 'shadow.base.joint': 1})
        assert run.send({}) == Step({'joint': 2}, 10, {SOURCE: BASE, 'manager.hold': True})


def test_the_commands_of_a_base_that_is_not_selected_are_its_shadow_as_plain_values(runtime):
    command = JointPosition(np.array([0.1, 0.2]), mode=PositionControl(stiffness=(5.0, 6.0)))
    base_commands = {robot_keys.ROBOT_COMMAND: command, robot_keys.TARGET_GRIP: 0.5}
    base = Script(Step(base_commands, 20, {'confidence': 0.9}))
    manager = Script(Step({robot_keys.TARGET_GRIP: 1.0}, 10, {'button': 'b'}))
    with closing(start_policy(runtime, Dagger(base, manager))) as run:
        step = run.send({})
    shadow = {
        f'shadow.base.{robot_keys.ROBOT_COMMAND}{robot_keys.JOINT_TARGETS_SUFFIX}': [0.1, 0.2],
        f'shadow.base.{robot_keys.ROBOT_COMMAND}{robot_keys.CONTROL_MODE_SUFFIX}.position_control.stiffness': [5, 6],
        f'shadow.base.{robot_keys.TARGET_GRIP}': 0.5,
    }
    assert step.commands == {robot_keys.TARGET_GRIP: 1.0}
    assert step.outputs.keys() == {SOURCE, 'manager.button', 'base.confidence', *shadow}
    assert (step.outputs[SOURCE], step.outputs['manager.button'], step.outputs['base.confidence']) == (
        'manager',
        'b',
        0.9,
    )
    for name, value in shadow.items():
        np.testing.assert_array_equal(step.outputs[name], value)


def test_sibling_frame_declarations_do_not_grant_pose_access(runtime):
    class JointsOnly(Policy):
        def run(self, runtime):
            obs = yield
            assert robot_keys.EE_POSE not in obs
            yield Step({robot_keys.ROBOT_COMMAND: CartesianPosition(geom.Transform3D.identity)}, 10)
            return PolicyEnd.COMPLETE

    frames = ee_frames_entry(dict.fromkeys((robot_keys.EE_POSE, robot_keys.TARGET_EE_POSE), EEFrame(site='gripper')))
    manager = Script(Step({}, 10), runtime_meta=frames)
    with closing(start_policy(runtime, Dagger(JointsOnly(), manager))) as run:
        with pytest.raises(PolicyCommandError, match='states no'):
            run.send({robot_keys.EE_POSE: geom.Transform3D.identity})


def test_base_end_waits_until_handback(runtime: Executor, statics: dict[str, Any]):
    base = Script(PolicyEnd.COMPLETE)
    manager = Script(Step({'grip': 1}, 10), Step({'grip': 2}, 10), Step({}, 10))
    with closing(start_policy(runtime, Dagger(base, manager))) as run:
        assert run.send({}) == Step({'grip': 1}, 10, {SOURCE: 'manager'})
        assert run.send({}) == Step({'grip': 2}, 10, {SOURCE: 'manager'})
        assert run.send({}) == Step({}, 0, {SOURCE: 'base'})
        assert statics == {}
        with pytest.raises(StopIteration) as stop:
            run.send({})
        assert stop.value.value is PolicyEnd.COMPLETE
    assert statics == {f'{control.CONTROL_END}.{BASE}': PolicyEnd.COMPLETE.value}


def test_closing_on_the_handback_step_does_not_record_an_end(runtime: Executor, statics: dict[str, Any]):
    base = Script(PolicyEnd.COMPLETE)
    manager = Script(Step({'grip': 1}, 10), Step({}, 10))
    with closing(start_policy(runtime, Dagger(base, manager))) as run:
        assert run.send({}).outputs[SOURCE] == MANAGER
        assert run.send({}) == Step({}, 0, {SOURCE: BASE})
    assert statics == {}


def test_a_base_end_while_the_base_drives_keeps_the_last_manager_outputs(runtime):
    base = Script(Step({'motor': 1}, 20), PolicyEnd.COMPLETE)
    manager = Script(Step({}, 10, {'error': 0.2}), Step({}, 10, {'error': 0.1}))
    with closing(start_policy(runtime, Dagger(base, manager))) as run:
        assert run.send({}) == Step({'motor': 1}, 10, {SOURCE: 'base', 'manager.error': 0.2})
        assert run.send({}) == Step({}, 0, {SOURCE: 'base', 'manager.error': 0.1})
        with pytest.raises(StopIteration) as stop:
            run.send({})
        assert stop.value.value is PolicyEnd.COMPLETE


@pytest.mark.parametrize('engaged', [False, True])
@pytest.mark.parametrize('manager_end', list(PolicyEnd))
@pytest.mark.parametrize('base_ends', [False, True])
def test_manager_ending_wins(
    runtime: Executor, engaged: bool, manager_end: PolicyEnd, base_ends: bool, statics: dict[str, Any]
):
    base_end = PolicyEnd.GIVE_UP if manager_end == PolicyEnd.COMPLETE else PolicyEnd.COMPLETE
    base = Script(Step({'motor': 1}, 20), base_end if base_ends else Step({'motor': 2}, 20))
    manager = Sequential(
        EndOnField(), Script(Step({'grip': 1} if engaged else {}, 10), Step({keys.END: manager_end.value}, 10))
    )
    with closing(start_policy(runtime, Dagger(base, manager))) as run:
        run.send({})
        with pytest.raises(StopIteration) as stop:
            run.send({})
        assert stop.value.value is manager_end
    assert statics == {f'{control.CONTROL_END}.{MANAGER}': manager_end.value}


def test_handback_does_not_replay_a_suppressed_base_step(runtime):
    base = Script(Step({'motor': 5}, 10, {'sample': 0.1}), PolicyEnd.COMPLETE)
    manager = Script(Step({'grip': 1}, 10), Step({'grip': 2}, 10), Step({}, 10))
    with closing(start_policy(runtime, Dagger(base, manager))) as run:
        assert run.send({}) == Step({'grip': 1}, 10, {SOURCE: 'manager', 'base.sample': 0.1, 'shadow.base.motor': 5})
        assert run.send({}) == Step({'grip': 2}, 10, {SOURCE: 'manager'})
        assert run.send({}) == Step({}, 0, {SOURCE: 'base'})
        with pytest.raises(StopIteration) as stop:
            run.send({})
        assert stop.value.value is PolicyEnd.COMPLETE


def test_a_base_that_forbids_shadowing_requires_explicit_suspension(runtime: Executor):
    base = Script(Step({'motor': 1}, 10), meta=needs_entry(Needs(pause_while_not_driving=True)))
    manager = Script(Step({'grip': 1}, 20), Step({}, 20))
    with pytest.raises(ValueError, match='base.*pause_while_not_driving'):
        Dagger(base, manager)
    with closing(start_policy(runtime, Dagger(base, manager, shadow_base=False))) as run:
        assert run.send({}) == Step({'grip': 1}, 20, {SOURCE: MANAGER})
        assert run.send({}) == Step({'motor': 1}, 10, {SOURCE: BASE})


def test_a_manager_that_pauses_fails():
    with pytest.raises(ValueError, match='must not pause'):
        Dagger(Script(), Script(meta=needs_entry(Needs(pause_while_not_driving=True))))


@pytest.mark.parametrize('site', ['gripper', 'flange'])
def test_child_metadata_is_scoped_and_shared_pose_frames_must_agree(runtime, site):
    base = Script(meta=ee_frames_entry({'pose': EEFrame(site='gripper')}), runtime_meta={keys.SESSION_ID: 'model'})
    manager = Script(runtime_meta={**ee_frames_entry({'pose': EEFrame(site=site)}), keys.SESSION_ID: 'headset'})
    policy = Dagger(base, manager)
    if site == 'flange':
        with pytest.raises(ValueError, match='pose'):
            start_policy(runtime, policy)
    else:
        with closing(start_policy(runtime, policy)):
            meta = runtime.metadata_snapshot()
            assert meta['base.session_id'] == 'model'
            assert meta['manager.session_id'] == 'headset'
            assert meta[EE_FRAMES] == base.meta()[EE_FRAMES]
    assert base.closed and manager.closed
