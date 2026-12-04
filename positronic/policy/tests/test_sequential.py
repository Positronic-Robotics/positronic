"""Composition order, metadata, and execution of mixed processor and codec stacks."""

import json
import subprocess
import sys
import threading
from contextlib import nullcontext

import numpy as np
import pytest

from positronic import keys, telemetry, telemetry_keys
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame
from positronic.eval import InferenceCharge
from positronic.geom import Transform3D
from positronic.policy.base import Policy, PolicyEnd, Step
from positronic.policy.codecs import ChangeEEFrame, Codec, Metadata, ResizeMode, TransformImages
from positronic.policy.executor import Executor, WaitStatus
from positronic.policy.needs import Needs, needs_entry, stated_needs
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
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

    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    conversion = (
        Sequential(ThreadCodec(), TransformImages(640, 640, mode=ResizeMode.BOUND)) if nested else ThreadCodec()
    )
    run = runtime.start(
        Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10), conversion),
        lambda obs: [{'value': obs['encoded']}],
    )
    try:
        first = run.send({})
        assert isinstance(first, Step)
        assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
        completed = run.send({})
        assert isinstance(completed, Step)
        assert dict(first.commands) | dict(completed.commands) == {'value': 52}
        assert completed.resume_at_ns == 100_000_000
        assert len(threads) == 2
        assert all(thread != caller_thread for thread in threads)
    finally:
        runtime.close()
        run.close()


def test_sequential_combines_component_metadata():
    class NamedSchedule(ChunkedSchedule):
        def meta(self):
            return {'config': {'fps': 10}}

    class NamedPlayer(TrajectoryPlayer):
        def meta(self):
            return {'config': {'fault_handling': True, 'fps': 20}}

    assert Sequential(NamedPlayer(), NamedSchedule(fps=10)).meta() == {'config.fault_handling': True, 'config.fps': 10}


def test_a_sequence_with_a_real_time_processor_is_real_time():
    class Person(Policy):
        @property
        def real_time(self):
            return True

        def run(self, runtime):
            yield
            return PolicyEnd.COMPLETE

    codec = TransformImages(640, 640, mode=ResizeMode.BOUND)
    assert Sequential(codec, Person()).real_time
    assert Sequential(Sequential(codec, Person()), ChunkedSchedule(fps=10)).real_time
    assert not Sequential(codec, ChunkedSchedule(fps=10)).real_time


def test_sequential_joins_the_needs_of_its_components():
    class NeedySchedule(ChunkedSchedule):
        def meta(self):
            return needs_entry(Needs(observations=(keys.TASK,), pause_while_not_driving=True))

    stack = Sequential(TrajectoryPlayer(replan_on_error=True), NeedySchedule(fps=10))
    assert stated_needs(stack.meta()) == Needs(observations=(keys.TASK,), pause_while_not_driving=True)
    wrist = Metadata(needs_entry(Needs(observations=(keys.WRIST_IMAGE, keys.TASK))))
    assert stated_needs(Sequential(wrist, stack).meta()) == Needs(
        observations=(keys.WRIST_IMAGE, keys.TASK), pause_while_not_driving=True
    )


@pytest.mark.parametrize('with_codec', [False, True])
@pytest.mark.parametrize('timed', [False, True])
def test_sequence_preserves_normal_processor_completion_and_its_return(with_codec, timed):
    closed = []

    class Finite(Policy):
        def run(self, runtime):
            try:
                yield
                yield Step({'value': 1}, 123)
                return PolicyEnd.GIVE_UP
            finally:
                closed.append(True)

    stack = (
        Sequential(TransformImages(640, 640, mode=ResizeMode.BOUND), Finite()) if with_codec else Sequential(Finite())
    )
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    with telemetry.timings_to(lambda *_: None) if timed else nullcontext():
        run = runtime.start(stack)
        try:
            assert run.send({}) == Step({'value': 1}, 123)
            with pytest.raises(StopIteration) as end:
                run.send({})
            assert end.value.value is PolicyEnd.GIVE_UP
            assert closed == [True]
        finally:
            runtime.close()
            run.close()


@pytest.mark.parametrize('translation', [0.1, 0.2])
def test_sequential_rejects_two_frame_conversions(translation):
    outer = ChangeEEFrame(EEFrame(site=GRIPPER_SITE, offset=Transform3D(np.array([0.1, 0.0, 0.0]))))
    inner = ChangeEEFrame(
        EEFrame(site=GRIPPER_SITE, offset=Transform3D(np.array([translation, 0.0, 0.0])))
    ) | TransformImages(640, 640, mode=ResizeMode.BOUND)
    schedule = Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))
    stack = Sequential(outer, schedule)
    assert stack.meta() == outer.meta | schedule.meta()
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

        @property
        def meta(self):
            return {'codec': {self.name: self.factor}}

    class Forward(Policy):
        def run(self, runtime, infer):
            obs = yield
            try:
                while True:
                    events.append('processor')
                    obs = yield Step(infer(obs) if not obs.get('skip') else {}, 123, outputs=outputs)
            finally:
                events.append('processor.close')

    def infer(obs):
        events.append('infer')
        return {'value': obs['value']}

    stack = Sequential(TraceCodec('outer', 2), Forward(), TraceCodec('inner', 3))
    assert stack.meta() == {'codec.outer': 2, 'codec.inner': 3}
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'mixed-stack'):
        run = runtime.start(stack, infer)
        try:
            assert run.send({'value': 1}) == Step({'value': 11}, 123, outputs=outputs)
            assert events == ['outer.encode', 'processor', 'inner.encode', 'infer', 'inner.decode', 'outer.decode']
            with telemetry.span('between_calls'):
                events.clear()
            assert run.send({'value': 1, 'skip': True}) == Step({}, 123, outputs=outputs)
            assert events == ['outer.encode', 'processor', 'outer.decode']
        finally:
            runtime.close()
            run.close()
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
def test_generator_forwards_exceptions_and_closes(finish, timed):
    closed = []

    class Recover(Policy):
        def run(self, runtime):
            try:
                yield
                try:
                    yield Step({}, 1)
                except ValueError:
                    yield Step({}, 2)
                return PolicyEnd.COMPLETE
            finally:
                closed.append(True)

    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    with telemetry.timings_to(lambda *_: None) if timed else nullcontext():
        run = runtime.start(Recover())
        try:
            if finish != 'close':
                assert run.send({}) == Step({}, 1)
                assert run.throw(ValueError('recover')) == Step({}, 2)
                if finish == 'return':
                    with pytest.raises(StopIteration):
                        run.send({})
                else:
                    with pytest.raises(RuntimeError, match='failed'):
                        run.throw(RuntimeError('failed'))
        finally:
            runtime.close()
            run.close()
    assert closed == [True]
