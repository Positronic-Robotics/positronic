from typing import assert_type

import pytest

from pimm.world import VirtualClock
from positronic import keys
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame
from positronic.policy.base import (
    At,
    Obs,
    OnAnswer,
    PolicyEnd,
    PolicyGenerator,
    PolicyRun,
    ProcessorGenerator,
    ProcessorRun,
    Signature,
    Step,
    UnmetNeeds,
    prepare,
    wait_for,
)
from positronic.policy.tests.fakes import DueAnswer
from positronic.utils.lazy import LazyDict


def test_a_signature_describes_sets_of_names_and_required_takes_precedence():
    signature = Signature(required=(keys.GRIP, keys.JOINTS, keys.GRIP), optional=(keys.TASK, keys.GRIP))
    assert signature.required == frozenset({keys.JOINTS, keys.GRIP})
    assert signature.optional == frozenset({keys.TASK})
    assert signature == Signature(required=(keys.JOINTS, keys.GRIP), optional=(keys.TASK,))


def test_a_command_frame_is_independent_of_observation_selection():
    frame = EEFrame(site=GRIPPER_SITE)
    frames = {keys.TARGET_EE_POSE: frame}
    signature = Signature(ee_frames=frames)
    frames.clear()
    assert signature.ee_frames == {keys.TARGET_EE_POSE: frame}
    assert not signature.resolve([keys.TARGET_EE_POSE])


def test_remapping_two_poses_to_one_signal_requires_agreement_on_the_frame():
    signature = Signature(ee_frames={'left': EEFrame(site='a'), 'right': EEFrame(site='b')})
    with pytest.raises(ValueError, match=keys.EE_POSE):
        Signature.remap(signature, {'left': keys.EE_POSE, 'right': keys.EE_POSE})


def test_resolve_selects_only_declared_names_without_reading_values():
    def unread():
        pytest.fail('Resolving a signature must not read the sensor')

    offered = LazyDict({}, dict.fromkeys((keys.JOINTS, keys.GRIP, keys.WRIST_IMAGE), unread))
    signature = Signature(required=(keys.JOINTS,), optional=(keys.GRIP, keys.EXTERIOR_IMAGE))
    assert signature.resolve(offered) == {keys.JOINTS, keys.GRIP}
    assert signature.resolve([keys.JOINTS]) == {keys.JOINTS}


def test_resolving_optional_inputs_does_not_read_values():
    def unread():
        pytest.fail('Resolving an input must not read the sensor')

    signature = Signature(required=(keys.GRIP,), optional=(keys.WRIST_IMAGE,))
    offered = LazyDict({}, dict.fromkeys((keys.GRIP, keys.WRIST_IMAGE, keys.TASK), unread))
    assert signature.resolve(offered) == {keys.GRIP, keys.WRIST_IMAGE}
    assert signature.resolve([keys.GRIP, keys.EXTERIOR_IMAGE]) == {keys.GRIP}
    with pytest.raises(UnmetNeeds, match=keys.GRIP):
        signature.resolve([keys.WRIST_IMAGE])


def test_a_bare_yield_leaves_the_choice_of_inputs_to_the_parent():
    def child() -> PolicyGenerator:
        obs = yield
        yield Step({keys.TARGET_GRIP: obs[keys.GRIP]}, At(10))
        return PolicyEnd.COMPLETE

    with prepare(child()) as run:
        assert run.signature is None
        step = run.send({keys.GRIP: 0.3})
        assert_type(step, Step)
        assert step == Step({keys.TARGET_GRIP: 0.3}, At(10))


def test_an_empty_signature_explicitly_selects_no_inputs():
    def child() -> PolicyGenerator:
        yield Signature()
        return PolicyEnd.COMPLETE

    with prepare(child()) as run:
        assert run.signature is not None
        assert not run.signature.resolve([keys.GRIP])


def test_missing_inputs_close_the_run_before_it_receives_an_observation():
    closed = []

    def child() -> PolicyGenerator:
        try:
            yield Signature(required=(keys.JOINTS, keys.WRIST_IMAGE))
            pytest.fail('The child must not run')
        finally:
            closed.append(True)

    with pytest.raises(UnmetNeeds) as error, prepare(child()) as run:
        assert run.signature is not None
        run.signature.resolve([keys.GRIP])
    assert keys.JOINTS in str(error.value) and keys.WRIST_IMAGE in str(error.value)
    assert closed == [True]


def test_the_caller_gets_a_typed_signature_and_steps_and_the_original_return():
    def child() -> PolicyGenerator:
        obs = yield Signature(required=(keys.GRIP,))
        yield Step({keys.TARGET_GRIP: obs[keys.GRIP]}, At(10))
        return PolicyEnd.GIVE_UP

    with prepare(child()) as run:
        assert_type(run.signature, Signature | None)
        assert run.signature == Signature(required=(keys.GRIP,))
        assert_type(run, PolicyRun)
        step = run.send({keys.GRIP: 0.3})
        assert_type(step, Step)
        assert step == Step({keys.TARGET_GRIP: 0.3}, At(10))
        with pytest.raises(StopIteration) as end:
            run.send({keys.GRIP: 0.4})
        assert end.value.value is PolicyEnd.GIVE_UP


def test_a_return_before_the_first_yield_reports_the_return_value():
    def child(ready: bool) -> PolicyGenerator:
        if ready:
            yield Signature()
        return PolicyEnd.GIVE_UP

    with pytest.raises(TypeError, match='before its first yield') as error, prepare(child(False)):
        pytest.fail('The child returned before its first yield')
    assert repr(PolicyEnd.GIVE_UP) in str(error.value)


def test_a_step_in_place_of_a_signature_closes_the_run():
    closed = []

    def child() -> PolicyGenerator:
        try:
            yield Step({}, At(0))
        finally:
            closed.append(True)
        return PolicyEnd.COMPLETE

    with pytest.raises(TypeError, match='Signature'), prepare(child()):
        pytest.fail('The child skipped preparation')
    assert closed == [True]


def test_throw_reaches_the_child_and_leaving_the_context_closes_it():
    closed = []

    def child() -> PolicyGenerator:
        try:
            try:
                yield Signature()
            except InterruptedError:
                yield Step({}, At(10))
        finally:
            closed.append(True)
        return PolicyEnd.COMPLETE

    with prepare(child()) as run:
        assert run.throw(InterruptedError()) == Step({}, At(10))
        assert not closed
    assert closed == [True]


def test_yield_from_delegates_the_signature_inputs_exceptions_and_final_result():
    signature = Signature(required=(keys.GRIP,))

    def child() -> PolicyGenerator:
        obs = yield signature
        try:
            yield Step({keys.TARGET_GRIP: obs[keys.GRIP]}, At(1))
        except InterruptedError:
            return PolicyEnd.GIVE_UP
        return PolicyEnd.COMPLETE

    def parent() -> PolicyGenerator:
        return (yield from child())

    with prepare(parent()) as run:
        assert run.signature is signature
        assert run.send({keys.GRIP: 0.3}) == Step({keys.TARGET_GRIP: 0.3}, At(1))
        with pytest.raises(StopIteration) as done:
            run.throw(InterruptedError())
        assert done.value.value is PolicyEnd.GIVE_UP
        with pytest.raises(StopIteration) as exhausted:
            run.send({})
        assert exhausted.value.value is None


def test_a_non_policy_run_has_its_own_input_output_and_return_types():
    def lengths() -> ProcessorGenerator[str, int, str]:
        text = yield
        yield len(text)
        return text

    with prepare(lengths()) as run:
        assert_type(run, ProcessorRun[str, int, str])
        length = run.send('abc')
        assert_type(length, int)
        assert length == 3
        with pytest.raises(StopIteration) as done:
            run.send('')
        assert done.value.value == 'abc'


def test_delegation_hands_the_finishing_observation_to_the_next_child_without_an_extra_decision():
    seen: list[Obs] = []

    def approach() -> PolicyGenerator:
        obs = yield Signature(required=(keys.JOINTS,))
        seen.append(obs)
        obs = yield Step({}, At(10))
        seen.append(obs)
        return PolicyEnd.COMPLETE

    def grasp() -> PolicyGenerator:
        obs = yield Signature(required=(keys.GRIP,))
        seen.append(obs)
        yield Step({keys.TARGET_GRIP: obs[keys.GRIP]}, At(20))
        return PolicyEnd.GIVE_UP

    def parent() -> PolicyGenerator:
        with prepare(approach()) as first, prepare(grasp()) as second:
            assert first.signature is not None and second.signature is not None
            obs = yield Signature(required=first.signature.required | second.signature.required)
            end, obs = yield from first.delegate(obs)
            assert_type(end, PolicyEnd)
            assert_type(obs, Obs)
            if end is not PolicyEnd.COMPLETE:
                return end
            end, obs = yield from second.delegate(obs)
            return end

    with prepare(parent()) as run:
        assert run.signature == Signature(required=(keys.JOINTS, keys.GRIP))
        initial = {keys.JOINTS: [0.1], keys.GRIP: 0.1}
        handoff = {keys.JOINTS: [0.2], keys.GRIP: 0.4}
        assert run.send(initial) == Step({}, At(10))
        assert run.send(handoff) == Step({keys.TARGET_GRIP: 0.4}, At(20))
        assert seen[0] is initial
        assert seen[1] is seen[2] is handoff
        with pytest.raises(StopIteration) as done:
            run.send(handoff)
        assert done.value.value is PolicyEnd.GIVE_UP


def test_a_child_can_finish_on_the_input_that_starts_delegation():
    def length() -> ProcessorGenerator[str, float, int]:
        text = yield
        return len(text)

    with prepare(length()) as run:
        with pytest.raises(StopIteration) as done:
            next(run.delegate('abc'))
        assert done.value.value == (3, 'abc')


def test_delegation_forwards_exceptions_and_returns_the_last_input_when_the_child_handles_one():
    def child() -> PolicyGenerator:
        yield
        try:
            yield Step({}, At(10))
        except ValueError:
            return PolicyEnd.GIVE_UP
        return PolicyEnd.COMPLETE

    with prepare(child()) as run:
        obs = {keys.GRIP: 0.1}
        delegated = run.delegate(obs)
        assert next(delegated) == Step({}, At(10))
        with pytest.raises(StopIteration) as done:
            delegated.throw(ValueError())
        end, last = done.value.value
        assert end is PolicyEnd.GIVE_UP
        assert last is obs


def test_closing_delegation_closes_the_active_child():
    closed = []

    def child() -> PolicyGenerator:
        try:
            yield
            yield Step({}, At(10))
        finally:
            closed.append(True)
        return PolicyEnd.COMPLETE

    with prepare(child()) as run:
        delegated = run.delegate({})
        assert next(delegated) == Step({}, At(10))
        delegated.close()
        assert closed == [True]
    assert closed == [True]


@pytest.mark.parametrize('already_visible', [False, True])
def test_wait_for_returns_the_result_and_latest_observation(already_visible: bool):
    clock = VirtualClock()
    answer = DueAnswer(clock, 42, 10)

    def child() -> PolicyGenerator:
        obs = yield
        result, obs = yield from wait_for(answer, obs)
        yield Step({keys.TARGET_GRIP: result + obs[keys.GRIP]}, At(20))
        return PolicyEnd.COMPLETE

    with prepare(child()) as run:
        if not already_visible:
            assert run.send({keys.GRIP: 1}) == Step({}, OnAnswer(answer))
            clock.advance_to_ns(5)
            assert run.send({keys.GRIP: 2}) == Step({}, OnAnswer(answer))
        clock.advance_to_ns(10)
        assert run.send({keys.GRIP: 3}) == Step({keys.TARGET_GRIP: 45}, At(20))
