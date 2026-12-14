from concurrent.futures import Future
from contextlib import closing

import pytest

from positronic import geom, keys
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry
from positronic.eval import InferenceCharge
from positronic.policy.base import Commands, Policy, PolicyEnd, Processor, Step
from positronic.policy.codecs import BaseHelpFields
from positronic.policy.codecs.action import AbsolutePositionAction
from positronic.policy.codecs.metadata import ACTION
from positronic.policy.control import CONTROL_HAS_HELPER, CONTROL_LAST_HELP_ANSWER, CONTROL_WAITING_HELP
from positronic.policy.executor import Executor, WaitStatus
from positronic.policy.help import Help, HelpKind
from positronic.policy.keys import CALL, END, HELP, OBS_TIME_NS, WITHDRAW
from positronic.policy.needs import Needs, UnmetNeeds, needs_entry, stated_needs
from positronic.policy.routines import run_policy, wait_for
from positronic.policy.serve import PolicyModel, PolicySession
from positronic.policy.spec import from_spec


def action(x):
    """The wire action of ``AbsolutePositionAction`` for a target at ``x`` on the x axis, with grip 0.5."""
    return [x, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5]


class Counted(Policy):
    """Yield one step for the action of each value in ``values``, with the time of the step, then return
    ``COMPLETE``. Count each start."""

    def __init__(self, *values, meta=None):
        self.values, self.starts, self.metadata = values, 0, meta or {'counted': True}

    def meta(self):
        return self.metadata

    def run(self, runtime):
        self.starts += 1
        yield
        for value in self.values:
            yield Step({ACTION: action(value), 'time': runtime.time_ns}, runtime.time_ns)
        return PolicyEnd.COMPLETE


class Caller(Policy):
    """Run ``call``, or ``Counted(1, 2)``, as a call named ``move``. State ``meta``."""

    def __init__(self, call=None, meta=None):
        self.call, self.metadata = call or Counted(1, 2), meta or {}

    def meta(self):
        return self.metadata

    def run(self, runtime):
        obs = yield
        end, _ = yield from run_policy(runtime, self.call, obs, name='move')
        return end


class Submits(Policy):
    """For each future in ``futures``, submit a function that returns its result, wait for it, and yield one step for
    its action. Keep each answer. Then return ``COMPLETE``."""

    def __init__(self, *futures):
        self.futures, self.answers = futures, []

    def run(self, runtime):
        obs = yield
        for future in self.futures:
            self.answers.append(runtime.submit(future.result, 2))
            result, obs = yield from wait_for(runtime, self.answers[-1], obs)
            obs = yield Step({ACTION: action(result)}, runtime.time_ns)
        return PolicyEnd.COMPLETE


class StatesFrames(Policy):
    """State the frames of ``entry`` as the run starts, as a ``Selector`` does, then complete. Keep whether the run
    closed."""

    def __init__(self, entry):
        self.entry, self.closed = entry, False

    def run(self, runtime):
        runtime.set_metadata(EE_FRAMES, self.entry[EE_FRAMES])
        try:
            yield
        finally:
            self.closed = True
        return PolicyEnd.COMPLETE


class FailsToStart(Policy):
    """Keep the runtime, then raise as the run starts."""

    def run(self, runtime):
        self.runtime = runtime
        raise ValueError('no cube')
        yield


def observation(time_ns):
    return {OBS_TIME_NS: time_ns, 'image': 'cube'}


def test_a_session_runs_the_policy_once_and_answers_its_end_on_this_and_each_later_call():
    policy = Counted(1, 2)
    with closing(PolicySession(policy, {})) as session:
        assert session.infer(observation(10)) == [{ACTION: action(1), 'time': 10}]
        assert session.infer(observation(20)) == [{ACTION: action(2), 'time': 20}]
        assert session.infer(observation(30)) == [{END: PolicyEnd.COMPLETE.value}]
        assert session.infer(observation(40)) == [{END: PolicyEnd.COMPLETE.value}]
    assert policy.starts == 1


def test_each_session_runs_its_own_run_of_the_policy():
    policy = Counted(1)
    model = PolicyModel(policy, AbsolutePositionAction('target', 'grip'), fps=10)
    with closing(model.prepare_session({})) as first, closing(model.prepare_session({})) as second:
        assert first.infer(observation(10)) == [{ACTION: action(1), 'time': 10}]
        assert second.infer(observation(50)) == [{ACTION: action(1), 'time': 50}]
    assert policy.starts == 2
    assert model.metadata == {'counted': True}


def test_the_handshake_states_only_the_helpers_of_the_needs_and_a_session_checks_the_observations_that_it_gets():
    needs = Needs(observations=('image', 'depth'), helpers=('manager',))
    model = PolicyModel(Counted(1, meta=needs_entry(needs)), AbsolutePositionAction('target', 'grip'), fps=10)
    assert stated_needs(model.metadata) == Needs(helpers=('manager',))
    with closing(model.prepare_session({})) as session, pytest.raises(UnmetNeeds, match='observation depth'):
        session.infer(observation(10))
    with closing(model.prepare_session({})) as session:
        assert session.infer({**observation(10), 'depth': 'far'}) == [{ACTION: action(1), 'time': 10}]


def test_the_handshake_carries_the_frames_that_the_run_states_as_it_starts_and_a_session_with_no_infer_closes_its_run():
    tcp = ee_frames_entry({keys.EE_POSE: EEFrame(site='tcp')})
    policy = StatesFrames(tcp)
    model = PolicyModel(policy, AbsolutePositionAction('target', 'grip'), fps=10)
    session = model.prepare_session({})
    assert {**model.metadata, **session.metadata}[EE_FRAMES] == tcp[EE_FRAMES]
    session.close()
    assert policy.closed


def test_a_session_whose_policy_fails_to_start_closes_its_runtime_and_raises_the_error():
    policy = FailsToStart()
    with pytest.raises(ValueError, match='no cube'):
        PolicySession(policy, {})
    with pytest.raises(RuntimeError, match='closed'):
        policy.runtime.submit(int)


def test_a_session_answers_the_call_tag_of_each_step_in_the_call_field():
    with closing(PolicySession(Caller(), {})) as session:
        assert session.infer(observation(10)) == [{ACTION: action(1), 'time': 10, CALL: 'move#1'}]
        assert session.infer(observation(20)) == [{ACTION: action(2), 'time': 20, CALL: 'move#1'}]
        assert session.infer(observation(30)) == [{END: PolicyEnd.COMPLETE.value}]


def test_a_session_checks_a_call_against_the_frames_that_the_policy_states():
    tcp, flange = (ee_frames_entry({keys.EE_POSE: EEFrame(site=site)}) for site in ('tcp', 'flange'))
    with closing(PolicySession(Caller(Counted(1, meta=flange), meta=tcp), {})) as session:
        with pytest.raises(ValueError, match='does not state the same frames'):
            session.infer({**observation(10), keys.EE_POSE: geom.Transform3D.identity})


def test_a_session_runs_a_policy_that_submits_functions_and_waits_for_each_result():
    futures = [Future() for _ in range(3)]
    policy = Submits(*futures)
    with closing(PolicySession(policy, {})) as session:
        for value, future in enumerate(futures, start=1):
            assert session.infer(observation(20 * value)) == [{}]
            future.set_result(value)
            policy.answers[-1].call.result(timeout=2)  # The worker has returned.
            assert session.infer(observation(20 * value + 10)) == [{ACTION: action(value)}]
        assert session.infer(observation(70)) == [{END: PolicyEnd.COMPLETE.value}]


def test_a_session_refuses_an_observation_that_is_not_a_mapping():
    with closing(PolicySession(Counted(1), {})) as session, pytest.raises(TypeError, match='mapping'):
        session.infer([1, 2])


class AsksHelp(Policy):
    """Keep the first observation, then yield one step for the action of 1 with ``request``, as the call ``grasp#1``,
    and return ``COMPLETE``."""

    def __init__(self, request: Commands):
        self.request, self.observations = request, []

    def run(self, runtime):
        obs = yield
        self.observations.append(obs)
        yield Step({ACTION: action(1), **self.request}, runtime.time_ns, {CALL: 'grasp#1'})
        return PolicyEnd.COMPLETE


def test_the_client_stack_sends_the_control_observations_and_puts_the_call_tag_in_the_outputs_and_help_in_commands():
    request = Help(kind=HelpKind.APPROVE, reason='Is the cube in the gripper?').to_commands()
    policy = AsksHelp(request)
    now = [0]
    stack = from_spec(PolicyModel.client_stack(AbsolutePositionAction('target', 'grip'), fps=10))
    assert isinstance(stack, Processor)
    runtime = Executor(lambda: now[0], simulated=True, charge=InferenceCharge.NONE)
    rig = {CONTROL_HAS_HELPER: True, 'image': 'cube'}
    with closing(PolicySession(policy, {})) as session, closing(runtime):
        with closing(runtime.start(stack, session.infer)) as run:
            run.send(rig)
            assert runtime.wait(timeout_sec=2).status is WaitStatus.ANSWERS_READY
            assert policy.observations == [{OBS_TIME_NS: 0, CONTROL_HAS_HELPER: True}]
            now[0] = 100_000_000
            step = run.send(rig)
            assert step is not None and step.outputs == {CALL: 'grasp#1'} and CALL not in step.commands
            assert step.commands[HELP] == request[HELP]
            assert step.commands[keys.ROBOT_COMMAND].pose.translation.tolist() == [1.0, 0.0, 0.0]


def test_the_client_stack_decodes_a_served_step_into_a_rig_command_and_ends_with_the_end_of_the_policy():
    now = [0]
    stack = from_spec(PolicyModel.client_stack(AbsolutePositionAction('target', 'grip'), fps=10))
    assert isinstance(stack, Processor)
    runtime = Executor(lambda: now[0], simulated=True, charge=InferenceCharge.NONE)
    with closing(PolicySession(Counted(1), {})) as session, closing(runtime):
        with closing(runtime.start(stack, session.infer)) as run:
            first = run.send({})
            assert first is not None and first.commands == {}
            assert runtime.wait(timeout_sec=2).status is WaitStatus.ANSWERS_READY
            now[0] = 100_000_000
            second = run.send({})
            assert second is not None
            commands = second.commands
            assert commands[keys.ROBOT_COMMAND].pose.translation.tolist() == [1.0, 0.0, 0.0]
            assert commands[keys.TARGET_GRIP] == 0.5
            assert runtime.wait(timeout_sec=2).status is WaitStatus.ANSWERS_READY
            now[0] = 200_000_000
            with pytest.raises(StopIteration) as stop:
                run.send({})
    assert stop.value.value is PolicyEnd.COMPLETE


def test_base_help_fields_carry_the_control_observations_out_and_the_help_fields_back():
    fields = from_spec(BaseHelpFields().to_spec())
    assert isinstance(fields, BaseHelpFields)
    control = {CONTROL_HAS_HELPER: True, CONTROL_LAST_HELP_ANSWER: '{}', CONTROL_WAITING_HELP: '{}'}
    assert fields.encode({**control, 'image': 'cube'}) == control
    assert fields.encode({'image': 'cube'}) == {}
    reserved = {HELP: '{}', WITHDRAW: '{}', CALL: 'grasp#1'}
    assert fields.decode([{**reserved, 'target': 1}, {'target': 2}]) == [reserved, {}]
