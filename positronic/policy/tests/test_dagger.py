from contextlib import closing
from typing import Any

import numpy as np
import pytest

from positronic import geom, telemetry
from positronic import keys as robot_keys
from positronic.drivers.roboarm.command import CartesianPosition, JointPosition, PositionControl
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry
from positronic.eval import InferenceCharge
from positronic.policy import control, keys
from positronic.policy.base import At, Capabilities, Policy, PolicyEnd, Signature, Step
from positronic.policy.codecs import PolicyCommandError
from positronic.policy.dagger import BASE, MANAGER, Dagger
from positronic.policy.executor import Executor
from positronic.policy.processors import EndOnField
from positronic.policy.sequential import Sequential
from positronic.policy.tests.fakes import start_policy

SOURCE = control.CONTROL_SOURCE


class Script(Policy):
    def __init__(self, *steps: Step | PolicyEnd, frames: dict[str, EEFrame] | None = None, session: str | None = None):
        self.steps = steps
        self.frames = frames
        self.session = session
        self.closed = False

    def run(self, runtime, capabilities: Capabilities):
        try:
            if self.session:
                telemetry.set_static(keys.SESSION_ID, self.session)
            yield Signature(optional=capabilities.observations, ee_frames=self.frames) if self.frames else None
            for step in self.steps:
                if isinstance(step, PolicyEnd):
                    return step
                yield step
            pytest.fail('Script advanced past its last step')
        finally:
            self.closed = True


@pytest.fixture
def runtime():
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        yield runtime


def test_manager_owns_whole_robot_until_release_and_base_stays_current(runtime):
    base = Script(*(Step({'joint': i}, At(20)) for i in range(4)))
    manager = Script(
        Step({}, At(10)),
        Step({'left.pose': 2}, At(10), {'grip_error': 0.1}),
        Step({'left.pose': 3}, At(10)),
        Step({}, At(10)),
    )
    with closing(start_policy(runtime, Dagger(base, manager))) as run:
        assert run.send({}) == Step({'joint': 0}, At(10), {SOURCE: 'base'})
        assert run.send({}) == Step(
            {'left.pose': 2}, At(10), {SOURCE: 'manager', 'manager.grip_error': 0.1, 'shadow.base.joint': 1}
        )
        assert run.send({}) == Step({'left.pose': 3}, At(10), {SOURCE: 'manager', 'shadow.base.joint': 2})
        assert run.send({}) == Step({'joint': 3}, At(10), {SOURCE: 'base'})
    assert base.closed and manager.closed


def test_the_commands_of_a_base_that_is_not_selected_are_its_shadow_as_plain_values(runtime):
    command = JointPosition(np.array([0.1, 0.2]), mode=PositionControl(stiffness=(5.0, 6.0)))
    base_commands = {robot_keys.ROBOT_COMMAND: command, robot_keys.TARGET_GRIP: 0.5}
    base = Script(Step(base_commands, At(20), {'confidence': 0.9}))
    manager = Script(Step({robot_keys.TARGET_GRIP: 1.0}, At(10), {'button': 'b'}))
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
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            assert robot_keys.EE_POSE not in obs
            yield Step({robot_keys.ROBOT_COMMAND: CartesianPosition(geom.Transform3D.identity)}, At(10))
            return PolicyEnd.COMPLETE

    frames: dict[str, EEFrame] = dict.fromkeys((robot_keys.EE_POSE, robot_keys.TARGET_EE_POSE), EEFrame(site='gripper'))
    manager = Script(Step({}, At(10)), frames=frames)
    with closing(start_policy(runtime, Dagger(JointsOnly(), manager))) as run:
        with pytest.raises(PolicyCommandError, match='states no'):
            run.send({robot_keys.EE_POSE: geom.Transform3D.identity})


def test_base_end_waits_until_handback(runtime: Executor, statics: dict[str, Any]):
    base = Script(PolicyEnd.COMPLETE)
    manager = Script(Step({'grip': 1}, At(10)), Step({'grip': 2}, At(10)), Step({}, At(10)))
    with closing(start_policy(runtime, Dagger(base, manager))) as run:
        assert run.send({}) == Step({'grip': 1}, At(10), {SOURCE: 'manager'})
        assert run.send({}) == Step({'grip': 2}, At(10), {SOURCE: 'manager'})
        assert run.send({}) == Step({}, At(0), {SOURCE: 'base'})
        assert statics == {keys.TYPE: Dagger.TYPE}
        with pytest.raises(StopIteration) as stop:
            run.send({})
        assert stop.value.value is PolicyEnd.COMPLETE
    assert statics == {keys.TYPE: Dagger.TYPE, f'{control.CONTROL_END}.{BASE}': PolicyEnd.COMPLETE.value}


def test_closing_on_the_handback_step_does_not_record_an_end(runtime: Executor, statics: dict[str, Any]):
    base = Script(PolicyEnd.COMPLETE)
    manager = Script(Step({'grip': 1}, At(10)), Step({}, At(10)))
    with closing(start_policy(runtime, Dagger(base, manager))) as run:
        assert run.send({}).outputs[SOURCE] == MANAGER
        assert run.send({}) == Step({}, At(0), {SOURCE: BASE})
    assert statics == {keys.TYPE: Dagger.TYPE}


def test_a_base_end_while_the_base_drives_keeps_the_last_manager_outputs(runtime):
    base = Script(Step({'motor': 1}, At(20)), PolicyEnd.COMPLETE)
    manager = Script(Step({}, At(10), {'error': 0.2}), Step({}, At(10), {'error': 0.1}))
    with closing(start_policy(runtime, Dagger(base, manager))) as run:
        assert run.send({}) == Step({'motor': 1}, At(10), {SOURCE: 'base', 'manager.error': 0.2})
        assert run.send({}) == Step({}, At(0), {SOURCE: 'base', 'manager.error': 0.1})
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
    base = Script(Step({'motor': 1}, At(20)), base_end if base_ends else Step({'motor': 2}, At(20)))
    manager = Sequential(
        EndOnField(), Script(Step({'grip': 1} if engaged else {}, At(10)), Step({keys.END: manager_end.value}, At(10)))
    )
    with closing(start_policy(runtime, Dagger(base, manager))) as run:
        run.send({})
        with pytest.raises(StopIteration) as stop:
            run.send({})
        assert stop.value.value is manager_end
    assert statics == {keys.TYPE: Dagger.TYPE, f'{control.CONTROL_END}.{MANAGER}': manager_end.value}


def test_handback_does_not_replay_a_suppressed_base_step(runtime):
    base = Script(Step({'motor': 5}, At(10), {'sample': 0.1}), PolicyEnd.COMPLETE)
    manager = Script(Step({'grip': 1}, At(10)), Step({'grip': 2}, At(10)), Step({}, At(10)))
    with closing(start_policy(runtime, Dagger(base, manager))) as run:
        assert run.send({}) == Step(
            {'grip': 1}, At(10), {SOURCE: 'manager', 'base.sample': 0.1, 'shadow.base.motor': 5}
        )
        assert run.send({}) == Step({'grip': 2}, At(10), {SOURCE: 'manager'})
        assert run.send({}) == Step({}, At(0), {SOURCE: 'base'})
        with pytest.raises(StopIteration) as stop:
            run.send({})
        assert stop.value.value is PolicyEnd.COMPLETE


@pytest.mark.parametrize('site', ['gripper', 'flange'])
def test_child_metadata_is_scoped_and_shared_pose_frames_must_agree(
    runtime: Executor, site: str, statics: dict[str, Any]
):
    frames = {'pose': EEFrame(site='gripper')}
    base = Script(frames=frames, session='model')
    manager = Script(frames={'pose': EEFrame(site=site)}, session='headset')
    policy = Dagger(base, manager)
    if site == 'flange':
        with pytest.raises(ValueError, match='pose'):
            start_policy(runtime, policy)
    else:
        with closing(start_policy(runtime, policy)) as run:
            assert run.signature is not None and run.signature.ee_frames == frames
            assert statics['base.session_id'] == 'model'
            assert statics['manager.session_id'] == 'headset'
            assert statics[f'base.{EE_FRAMES}'] == ee_frames_entry(frames)[EE_FRAMES]
    assert base.closed and manager.closed
