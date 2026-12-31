"""Composition order, metadata, and execution of mixed processor and codec stacks."""

import json
import subprocess
import sys
import threading
from collections.abc import Callable
from contextlib import closing, nullcontext

import numpy as np
import pytest

from positronic import keys, telemetry, telemetry_keys
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame
from positronic.eval import InferenceCharge
from positronic.geom import Transform3D
from positronic.policy import keys as policy_keys
from positronic.policy.base import (
    At,
    Capabilities,
    Commands,
    Obs,
    Policy,
    PolicyEnd,
    Processor,
    Runtime,
    Signature,
    Step,
    UnmetNeeds,
    prepare,
)
from positronic.policy.codecs import (
    ChangeEEFrame,
    Codec,
    Metadata,
    RenameObservationFields,
    ResizeMode,
    SelectObservationFields,
    StateObservationCodec,
    TransformImages,
)
from positronic.policy.executor import Executor, WaitStatus
from positronic.policy.needs import Needs, needs_entry, stated_needs
from positronic.policy.processors import ChunkedSchedule, Periodic, TrajectoryPlayer
from positronic.policy.sequential import Sequential
from positronic.policy.spec import from_spec


def test_description_built_without_positronic_resolves_on_the_client():
    result = subprocess.run(
        [
            sys.executable,
            '-I',
            '-c',
            """
import json
import sys
from positronic_model_server.spec import component, parallel, sequence

description = sequence(
    component('trajectory_player', replan_on_error=True),
    component('inference_schedule', fps=20, request_timing={'reference': 'before_end'},
              merge={'start': 'after_previous'}, latency_estimate=0.0),
    parallel(
        component('transform_images', width=320, height=180, mode='bound'),
        component('metadata', values={'model': 'example'}),
    ),
)
assert not any(name == 'positronic' or name.startswith('positronic.') for name in sys.modules)
print(json.dumps(description))
""",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stack = from_spec(json.loads(result.stdout))
    assert isinstance(stack, Sequential)
    expected = Sequential(
        TrajectoryPlayer(replan_on_error=True),
        ChunkedSchedule(fps=20),
        TransformImages(320, 180, mode=ResizeMode.BOUND) & Metadata({'model': 'example'}),
    )
    assert stack.meta() == expected.meta()
    assert stack.to_spec() == expected.to_spec()


@pytest.mark.parametrize('nested', [False, True])
def test_codec_work_is_inside_submit(nested):
    caller_thread = threading.get_ident()
    threads = []

    class ThreadCodec(Codec):
        def encode(self, data):
            threads.append(threading.get_ident())
            return {**data, 'encoded': 42}

        def _decode_single(self, data):
            threads.append(threading.get_ident())
            return {'value': data['value'] + 10}

    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
    conversion = (
        Sequential(ThreadCodec(), TransformImages(640, 640, mode=ResizeMode.BOUND)) if nested else ThreadCodec()
    )
    stack = Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10), conversion)
    with prepare(stack.run(runtime, Capabilities(), lambda obs: [{'value': obs['encoded']}])) as run, closing(runtime):
        first = run.send(runtime.start_resumption())
        assert isinstance(first, Step)
        assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
        completed = run.send(runtime.start_resumption())
        assert isinstance(completed, Step)
        assert dict(first.commands) | dict(completed.commands) == {'value': 52}
        assert completed.wake.at_ns == 100_000_000
        assert len(threads) == 2
        assert all(thread != caller_thread for thread in threads)


def test_sequential_combines_component_metadata():
    class NamedSchedule(ChunkedSchedule):
        def meta(self):
            return {'config': {'fps': 10}}

    class NamedPlayer(TrajectoryPlayer):
        def meta(self):
            return {'config': {'fault_handling': True, 'fps': 20}}

    assert Sequential(NamedPlayer(), NamedSchedule(fps=10)).meta() == {'config.fault_handling': True, 'config.fps': 10}


def test_sequential_joins_the_needs_of_its_components():
    class NeedySchedule(ChunkedSchedule):
        def meta(self):
            return needs_entry(Needs(observations=(keys.TASK,)))

    stack = Sequential(TrajectoryPlayer(replan_on_error=True), NeedySchedule(fps=10))
    assert stated_needs(stack.meta()) == Needs(observations=(keys.TASK,))
    wrist = Metadata(needs_entry(Needs(observations=(keys.WRIST_IMAGE, keys.TASK))))
    assert stated_needs(Sequential(wrist, stack).meta()) == Needs(observations=(keys.WRIST_IMAGE, keys.TASK))


@pytest.mark.parametrize('with_codec', [False, True])
@pytest.mark.parametrize('timed', [False, True])
def test_sequence_preserves_normal_processor_completion_and_its_return(with_codec, timed):
    closed = []

    class Finite(Policy):
        def run(self, runtime, capabilities: Capabilities):
            try:
                yield
                yield Step({'value': 1}, At(123))
                return PolicyEnd.GIVE_UP
            finally:
                closed.append(True)

    stack = (
        Sequential(TransformImages(640, 640, mode=ResizeMode.BOUND), Finite()) if with_codec else Sequential(Finite())
    )
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
    with telemetry.timings_to(lambda *_: None) if timed else nullcontext():
        with prepare(stack.run(runtime, Capabilities())) as run, closing(runtime):
            assert run.send({}) == Step({'value': 1}, At(123))
            with pytest.raises(StopIteration) as end:
                run.send({})
            assert end.value.value is PolicyEnd.GIVE_UP
            assert closed == [True]


@pytest.mark.parametrize('translation', [0.1, 0.2])
def test_sequential_rejects_two_frame_conversions(translation):
    outer = ChangeEEFrame(EEFrame(site=GRIPPER_SITE, offset=Transform3D(np.array([0.1, 0.0, 0.0]))))
    inner = ChangeEEFrame(
        EEFrame(site=GRIPPER_SITE, offset=Transform3D(np.array([translation, 0.0, 0.0])))
    ) | TransformImages(640, 640, mode=ResizeMode.BOUND)
    schedule = Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))
    stack = Sequential(outer, schedule)
    assert stack.meta() == outer.meta() | schedule.meta()
    with pytest.raises(ValueError, match='Only one component'):
        Sequential(stack, inner).meta()


def test_mixed_sequence_preserves_order_step_timing_and_empty_commands(tmp_path):
    events = []
    outputs = {'sample': object()}
    caller_thread = threading.get_ident()

    class TraceCodec(Codec):
        def __init__(self, name, factor):
            self.name = name
            self.factor = factor

        def encode(self, data):
            assert threading.get_ident() == caller_thread
            events.append(f'{self.name}.encode')
            return {**data, 'value': data['value'] * self.factor}

        def _decode_single(self, data):
            events.append(f'{self.name}.decode')
            return {name: value + self.factor for name, value in data.items()}

        def meta(self):
            return {'codec': {self.name: self.factor}}

    class Forward(Policy):
        @telemetry.instrument(profile=telemetry.Level.STEP)
        def run(self, runtime, capabilities: Capabilities, infer: Callable[[Obs], Commands]):
            obs = yield
            try:
                while True:
                    events.append('processor')
                    obs = yield Step(infer(obs) if not obs.get('skip') else {}, At(123), outputs=outputs)
            finally:
                events.append('processor.close')

    def infer(obs):
        events.append('infer')
        return {'value': obs['value']}

    stack = Sequential(TraceCodec('outer', 2), Forward(), TraceCodec('inner', 3))
    assert stack.meta() == {'codec.outer': 2, 'codec.inner': 3}
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'mixed-stack'):
        with prepare(stack.run(runtime, Capabilities(), infer)) as run, closing(runtime):
            assert run.send({'value': 1}) == Step({'value': 11}, At(123), outputs=outputs)
            assert events == ['outer.encode', 'processor', 'inner.encode', 'infer', 'inner.decode', 'outer.decode']
            with telemetry.span('between_calls'):
                events.clear()
            assert run.send({'value': 1, 'skip': True}) == Step({}, At(123), outputs=outputs)
            assert events == ['outer.encode', 'processor', 'outer.decode']
    assert events[-1] == 'processor.close'
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    roots = sorted((s for s in spans if s.parent_id is None), key=lambda s: s.start_ns)
    assert [s.name for s in roots] == ['sequential', 'between_calls', 'sequential']
    assert roots[0].end_ns <= roots[1].start_ns <= roots[1].end_ns <= roots[2].start_ns
    parent = roots[0]
    for name in ('trace_codec', 'forward', 'trace_codec'):
        [child] = [s for s in spans if s.parent_id == parent.span_id and s.name == name]
        assert parent.start_ns <= child.start_ns <= child.end_ns <= parent.end_ns
        parent = child


@pytest.mark.parametrize('finish', ['close', 'return', 'error'])
@pytest.mark.parametrize('timed', [False, True])
@pytest.mark.parametrize('wrapped', [False, True])
def test_generator_forwards_signature_exceptions_and_close(finish: str, timed: bool, wrapped: bool):
    signature = Signature()
    closed = []

    class Recover(Policy):
        @telemetry.instrument(profile=telemetry.Level.STEP)
        def run(self, runtime, capabilities: Capabilities):
            try:
                yield signature
                try:
                    yield Step({}, At(1))
                except ValueError:
                    yield Step({}, At(2))
                return PolicyEnd.COMPLETE
            finally:
                closed.append(True)

    policy = Sequential(Recover()) if wrapped else Recover()
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
    with telemetry.timings_to(lambda *_: None) if timed else nullcontext():
        with prepare(policy.run(runtime, Capabilities())) as run, closing(runtime):
            assert run.signature is signature
            if finish != 'close':
                assert run.send({}) == Step({}, At(1))
                assert run.throw(ValueError('recover')) == Step({}, At(2))
                if finish == 'return':
                    with pytest.raises(StopIteration) as done:
                        run.send({})
                    assert done.value.value is PolicyEnd.COMPLETE
                else:
                    with pytest.raises(RuntimeError, match='failed'):
                        run.throw(RuntimeError('failed'))
    assert closed == [True]


def test_parent_offers_names_before_starting_a_child_and_owns_its_lifetime():
    events = []
    signature = Signature(required=(keys.GRIP,))

    class Parent(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities, child: Policy):
            assert isinstance(child, Processor)
            events.append('parent')
            offered = Capabilities(capabilities.observations | {keys.GRIP})
            with prepare(child.run(runtime, offered)) as inner:
                assert inner.signature == signature
                yield Signature()
                return (yield from inner.delegate({keys.GRIP: 1}))[0]

    class Child(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities, infer: Callable[[Obs], Commands]):
            events.append(capabilities.observations)
            try:
                obs = yield signature
                yield Step(infer(obs), At(1))
                return PolicyEnd.COMPLETE
            finally:
                events.append('closed')

    stack = Sequential(Parent(), Child())
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(stack.run(runtime, Capabilities(frozenset({keys.JOINTS})), dict)) as run:
            assert events == ['parent', {keys.JOINTS, keys.GRIP}]
            assert run.signature == Signature()
            assert run.send({}) == Step({keys.GRIP: 1}, At(1))
        assert events[-1] == 'closed'


def test_parallel_codec_offers_only_possible_outputs_after_renaming():
    class Consumer(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities):
            assert capabilities.observations == {'position', 'gripper'}
            obs = yield
            yield Step({}, At(1), outputs=obs)
            return PolicyEnd.COMPLETE

    fields = SelectObservationFields({'position': keys.JOINTS, 'camera': keys.WRIST_IMAGE}, optional=('camera',))
    grip = SelectObservationFields({'grip': keys.GRIP}) | RenameObservationFields({'grip': 'gripper'})
    stack = Sequential(fields & grip, Consumer())
    capabilities = Capabilities(frozenset({keys.JOINTS, keys.GRIP, keys.TASK}))
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(stack.run(runtime, capabilities)) as run:
            assert run.send({keys.JOINTS: 1, keys.GRIP: 2}).outputs == {'position': 1, 'gripper': 2}


def test_a_child_can_choose_a_generated_field_before_the_first_sample():
    offered = Capabilities(frozenset({keys.GRIP, *policy_keys.OBS.TIME_KEYS}))

    class Consumer(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities):
            assert capabilities.observations == offered.observations | {
                policy_keys.SAMPLE_INDEX,
                'sampled_at',
                'remaining',
                policy_keys.REPLAN_NOW,
            }
            field = 'sampled_at' if 'sampled_at' in capabilities.observations else policy_keys.OBS.TIME_NS
            obs = yield Signature(required=(field,))
            yield Step({}, At(1), outputs={field: obs[field]})
            return PolicyEnd.COMPLETE

    stack = Sequential(
        TrajectoryPlayer(plan_key='remaining', replan_on_error=True),
        Periodic(10, obs_time_key='sampled_at'),
        Consumer(),
    )
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(stack.run(runtime, offered)) as run:
            assert run.send(runtime.start_resumption()).outputs == {'sampled_at': 0}


def test_a_parent_can_decline_to_start_its_child():
    class Stop(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities, child: Policy):
            yield Signature()
            return PolicyEnd.GIVE_UP

    class Unavailable(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities):
            pytest.fail('A child must not start until its parent asks for it')
            yield

    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(Sequential(Stop(), Unavailable()).run(runtime, Capabilities())) as run:
            with pytest.raises(StopIteration) as end:
                run.send({})
            assert end.value.value is PolicyEnd.GIVE_UP


def test_declared_inputs_are_translated_through_a_rename_and_an_optional_selection():
    class Inspect(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities):
            obs = yield Signature(required=('view',), optional=('extra',))
            yield Step({keys.TARGET_GRIP: obs['view']}, At(42))
            return PolicyEnd.COMPLETE

    depth = keys.camera_output(keys.EXTERIOR_IMAGE, keys.DEPTH)
    stack = Sequential(
        RenameObservationFields({keys.WRIST_IMAGE: 'renamed'}),
        SelectObservationFields({'view': 'renamed', 'extra': depth}, optional=('extra',)),
        Inspect(),
    )
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(stack.run(runtime, Capabilities(frozenset({keys.WRIST_IMAGE, depth})))) as run:
            assert run.signature is not None
            assert run.signature.resolve([keys.WRIST_IMAGE]) == {keys.WRIST_IMAGE}
            assert run.signature.resolve([keys.WRIST_IMAGE, depth, keys.GRIP]) == {keys.WRIST_IMAGE, depth}
            with pytest.raises(UnmetNeeds, match=keys.WRIST_IMAGE):
                run.signature.resolve([keys.GRIP])


def test_a_schedule_supplies_its_own_request_fields_to_the_wrapped_function():
    seen = []

    def infer(obs: Obs):
        seen.append(obs)
        return [{}]

    stack = Sequential(
        Periodic(10),
        ChunkedSchedule(fps=10),
        StateObservationCodec({'state': {keys.JOINTS: 2, keys.GRIP: 1}})
        & SelectObservationFields({'index': policy_keys.SAMPLE_INDEX, 'call': policy_keys.CALL_ID}),
    )
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(
            stack.run(runtime, Capabilities(frozenset({*policy_keys.OBS.TIME_KEYS, keys.JOINTS, keys.GRIP})), infer)
        ) as run:
            assert run.signature is not None
            offered = {**runtime.start_resumption(), keys.JOINTS: [1, 2], keys.GRIP: 0.5}
            assert run.signature.resolve(offered) == offered.keys()
            assert not seen
            run.send(offered)
            assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
    assert len(seen) == 1
    np.testing.assert_equal(seen[0]['state'], [1, 2, 0.5])
    assert seen[0]['index'] == 0
    assert 'call' in seen[0]


def test_parallel_field_selectors_can_supply_different_required_inputs_of_the_same_child():
    class Inspect(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities):
            obs = yield Signature(required=('view', 'state'))
            yield Step({}, At(1), outputs=obs)
            return PolicyEnd.COMPLETE

    views = SelectObservationFields({'view': keys.WRIST_IMAGE}, optional=('view',))
    state = SelectObservationFields({'state': keys.JOINTS})
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(
            Sequential(views & state, Inspect()).run(runtime, Capabilities(frozenset({keys.WRIST_IMAGE, keys.JOINTS})))
        ) as run:
            assert run.signature is not None
            assert run.signature.required == {keys.JOINTS, keys.WRIST_IMAGE}
            assert run.send({keys.WRIST_IMAGE: 1, keys.JOINTS: 2}).outputs == {'view': 1, 'state': 2}


def test_a_pass_through_branch_cannot_require_a_field_only_its_sibling_produces():
    class Inspect(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities):
            assert capabilities.observations == {keys.JOINTS, 'position'}
            obs = yield Signature(required=('position',))
            yield Step({}, At(1), outputs=obs)
            return PolicyEnd.COMPLETE

    codec = Metadata({}) & SelectObservationFields({'position': keys.JOINTS})
    offered = Capabilities(frozenset({keys.JOINTS}))
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
        with prepare(Sequential(codec, Inspect()).run(runtime, offered)) as run:
            assert run.signature == Signature(required=(keys.JOINTS,))
            assert run.send({keys.JOINTS: 7}).outputs == {'position': 7}
