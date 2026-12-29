from collections.abc import Generator
from typing import assert_type

import pytest

from positronic import keys
from positronic.policy.base import Obs, PolicyEnd, PolicyRun, Signature, SignatureRun, Step, UnmetNeeds, prepare
from positronic.utils.lazy import LazyDict


def test_resolve_selects_only_declared_names_without_reading_values():
    def unread():
        pytest.fail('Resolving a signature must not read the sensor')

    offered = LazyDict({}, dict.fromkeys((keys.JOINTS, keys.GRIP, keys.WRIST_IMAGE), unread))
    signature = Signature(required=(keys.JOINTS,), optional=(keys.GRIP, keys.EXTERIOR_IMAGE))
    assert signature.resolve(offered) == {keys.JOINTS, keys.GRIP}
    assert signature.resolve([keys.JOINTS]) == {keys.JOINTS}


def test_a_bare_yield_leaves_the_choice_of_inputs_to_the_parent():
    def child() -> PolicyRun:
        obs = yield
        yield Step({keys.TARGET_GRIP: obs[keys.GRIP]}, 10)
        return PolicyEnd.COMPLETE

    with prepare(child()) as (signature, run):
        assert signature is None
        assert run.send({keys.GRIP: 0.3}) == Step({keys.TARGET_GRIP: 0.3}, 10)


def test_an_empty_signature_explicitly_selects_no_inputs():
    def child() -> SignatureRun:
        yield Signature()
        return PolicyEnd.COMPLETE

    with prepare(child()) as (signature, _):
        assert signature is not None
        assert not signature.resolve([keys.GRIP])


def test_missing_inputs_close_the_run_before_it_receives_an_observation():
    closed = []

    def child() -> SignatureRun:
        try:
            yield Signature(required=(keys.JOINTS, keys.WRIST_IMAGE))
            pytest.fail('The child must not run')
        finally:
            closed.append(True)

    with pytest.raises(UnmetNeeds) as error, prepare(child()) as (signature, _):
        assert signature is not None
        signature.resolve([keys.GRIP])
    assert keys.JOINTS in str(error.value) and keys.WRIST_IMAGE in str(error.value)
    assert closed == [True]


def test_the_caller_gets_a_typed_signature_and_steps_and_the_original_return():
    def child() -> SignatureRun:
        obs = yield Signature(required=(keys.GRIP,))
        yield Step({keys.TARGET_GRIP: obs[keys.GRIP]}, 10)
        return PolicyEnd.GIVE_UP

    child_run = child()
    with prepare(child_run) as (signature, run):
        assert_type(signature, Signature | None)
        assert signature == Signature(required=(keys.GRIP,))
        assert_type(run, Generator[Step, Obs, PolicyEnd])
        assert run is child_run
        assert run.send({keys.GRIP: 0.3}) == Step({keys.TARGET_GRIP: 0.3}, 10)
        with pytest.raises(StopIteration) as end:
            run.send({keys.GRIP: 0.4})
        assert end.value.value is PolicyEnd.GIVE_UP


def test_a_return_before_the_first_yield_reports_the_return_value():
    def child(ready: bool) -> SignatureRun:
        if ready:
            yield Signature()
        return PolicyEnd.GIVE_UP

    with pytest.raises(TypeError, match='before its first yield') as error, prepare(child(False)):
        pytest.fail('The child returned before its first yield')
    assert repr(PolicyEnd.GIVE_UP) in str(error.value)


def test_a_step_in_place_of_a_signature_closes_the_run():
    closed = []

    def child() -> SignatureRun:
        try:
            yield Step({}, 0)
        finally:
            closed.append(True)
        return PolicyEnd.COMPLETE

    with pytest.raises(TypeError, match='Signature'), prepare(child()):
        pytest.fail('The child skipped preparation')
    assert closed == [True]


def test_throw_reaches_the_child_and_leaving_the_context_closes_it():
    closed = []

    def child() -> SignatureRun:
        try:
            try:
                yield Signature()
            except InterruptedError:
                yield Step({}, 10)
        finally:
            closed.append(True)
        return PolicyEnd.COMPLETE

    with prepare(child()) as (_, run):
        assert run.throw(InterruptedError()) == Step({}, 10)
        assert not closed
    assert closed == [True]
