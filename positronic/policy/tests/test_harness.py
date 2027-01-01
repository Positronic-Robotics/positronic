"""Timing contracts for processor execution and simulated chunk playback."""

import gc
import json
import re
import threading
import time
import traceback
from contextlib import closing, contextmanager
from contextvars import copy_context
from dataclasses import asdict, replace
from enum import Enum
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import numpy as np
import pytest
from pydantic import ValidationError

import pimm
from pimm.shared_memory import NumpySMAdapter
from pimm.tests.testing import Passive, wire_call
from pimm.time import EMITTED_WALL, EMITTED_WORLD, RECEIVED_WALL, RECEIVED_WORLD
from pimm.world import TransportMode, VirtualClock
from positronic import keys, telemetry, telemetry_keys, wire
from positronic.cli.eval.timing_report import WaypointReport, timing_report
from positronic.dataset.dataset import DatasetWriter
from positronic.dataset.episode import Episode, EpisodeWriter
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.dataset.serializers import Serializers
from positronic.drivers.camera import CAMERA_MATRIX, CAMERAS, CAPTURE_TIME, HANDOFF_TIME, CameraFrame
from positronic.drivers.faults import DeviceFault, FaultKind
from positronic.drivers.recording import (
    COMMAND_EMITTED_WALL,
    HARNESS_STEP,
    HARNESS_WALL,
    HARNESS_WORLD,
    REQUESTED_JOINTS,
)
from positronic.drivers.roboarm import RobotStatus
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.command import CartesianDelta, CartesianPosition, JointPosition, from_wire, to_wire
from positronic.drivers.roboarm.models import EE_LINK, GRIPPER_SITE, EEFrame, bundled_franka_model, ee_frames_entry
from positronic.drivers.roboarm.tests.fakes import make_robot_state
from positronic.eval import (
    NO_MODEL_ROBOT_META,
    ROBOT_STATIC_META,
    Command,
    Embodiment,
    InferenceCharge,
    Observation,
    Task,
)
from positronic.eval import keys as eval_keys
from positronic.geom import Rotation, Transform3D
from positronic.offboard.client import Reply
from positronic.policy import control
from positronic.policy import dagger as dagger_module
from positronic.policy import executor as executor_module
from positronic.policy import harness as harness_module
from positronic.policy import keys as policy_keys
from positronic.policy.base import (
    At,
    Capabilities,
    Obs,
    OnAnswer,
    Policy,
    PolicyEnd,
    PolicyGenerator,
    PolicyRun,
    Processor,
    Runtime,
    Sample,
    Signature,
    Step,
    UnmetNeeds,
    prepare,
)
from positronic.policy.codecs import ChangeEEFrame, PolicyCommandError, SelectObservationFields, UnpackSamples
from positronic.policy.dagger import MANAGER, Dagger
from positronic.policy.executor import Executor, _WorkerAnswer
from positronic.policy.harness import POLL_PERIOD_SEC, Harness, Rollout, _GcSteps
from positronic.policy.keys import OBS
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
from positronic.policy.remote import round_trip
from positronic.policy.sequential import Sequential
from positronic.policy.tests.fakes import DueAnswer
from positronic.utils.lazy import LazyDict
from positronic.utils.opening import opening_cancellation

MOTOR = 'motor'
POSITION = 'position'
RESET = 'reset'
CAMERA = 'camera'
ARM = 'arm'
GROUND_TRUTH = 'ground_truth'
DEPTH = 'depth'
FRAME_NS = 33_333_333


class StubPolicy(Policy):
    """Emit a fixed command and retain observations for harness and environment integration tests."""

    def __init__(self, command=None, target_grip=0.33, *, signature: Signature | None = None):
        self.signature = signature
        self.command = (
            command
            if command is not None
            else CartesianPosition(pose=Transform3D(translation=np.array([0.4, 0.5, 0.6]), rotation=Rotation.identity))
        )
        self.target_grip = target_grip
        self.observations = []

    def inputs(self, capabilities: Capabilities) -> Signature | None:
        return self.signature

    def run(self, runtime, capabilities: Capabilities) -> PolicyGenerator:
        unpack = UnpackSamples()
        obs = yield self.inputs(capabilities)
        while True:
            self.observations.append(unpack.encode(obs))
            obs = yield Step(
                {keys.ROBOT_COMMAND: self.command, keys.TARGET_GRIP: self.target_grip},
                At(obs[OBS.TIME_NS] + 100_000_000),
            )


# The frame of each pose signal that ``ROBOT_STATIC_META`` states: the pose a policy reads and the pose it commands.
RIG_FRAMES = {signal: EEFrame(site=GRIPPER_SITE) for signal in (keys.EE_POSE, keys.TARGET_EE_POSE)}


class FramedPolicy(StubPolicy):
    """A ``StubPolicy`` that states ``frames`` as its ``EE_FRAMES``."""

    def __init__(self, frames, command=None):
        super().__init__(command)
        self.frames = frames

    def inputs(self, capabilities: Capabilities) -> Signature:
        return Signature(optional=capabilities.observations, ee_frames=self.frames)


class RemoteStubPolicy(StubPolicy):
    """Exercise round-trip telemetry without a network or model dependency."""

    def run(self, runtime: Runtime, capabilities: Capabilities):
        answer = [{keys.ROBOT_COMMAND: self.command, keys.TARGET_GRIP: self.target_grip}]
        reply = Mock(return_value=Reply(answer, b''))
        session = Mock(infer_reply=reply, served_timing={}, wire_timing={}, sent_alone=True)
        return Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10), UnpackSamples()).run(
            runtime,
            capabilities,
            lambda obs: cast(list[dict[str, Any]], round_trip(session, obs, compress_images=False).reply.result),
        )


class Motion(pimm.ControlSystem):
    """Integrate the commanded velocity once per two-millisecond physics step."""

    def __init__(self):
        self.command = pimm.ControlSystemReceiver[int](self)
        self.position = pimm.ControlSystemEmitter[int](self)
        self.reset = pimm.calls.ControlSystemHandler[Any, None](self)
        self.resets = 0
        self.positions = []

    def run(self, should_stop, clock):
        position, velocity = 0, 0
        while not should_stop.value:
            yield pimm.Sleep(0.002)
            for call in self.reset.incoming():
                self.resets += 1
                yield pimm.Sleep(0.004)
                position = 0
                call.set_result(None)
            if (command := pimm.read_updated(self.command)) is not None:
                velocity = command.data
            position += velocity
            self.positions.append((clock.now_ns(), position))
            self.position.emit(position)


class Trace(pimm.SignalEmitter):
    def __init__(self, clock, forward=None):
        self.clock = clock
        self.forward = forward
        self.values = []

    def _emit(self, data, time: pimm.Time):
        self.values.append((self.clock.now_ns(), data))
        if self.forward is not None:
            self.forward._emit(data, time)


def _first_wake(
    world: pimm.World, harness: Harness, runtime: Executor, run: PolicyRun, stated_poses: frozenset[str] = frozenset()
) -> pimm.Command:
    """Run the policy until the harness first gives the world a turn."""
    harness._clock = world.clock
    with closing(
        harness._rollout(
            world.should_stop_reader(), frozenset(), stated_poses, runtime, run, None, _GcSteps(harness._gc), None
        )
    ) as loop:
        return next(loop)


@pytest.fixture
def observed_harness():
    calls = []

    class Observe(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                calls.append(obs)
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 100_000_000))

    serializers = {name: Mock(side_effect=lambda value: value) for name in (keys.WRIST_IMAGE, POSITION)}
    with pimm.World(virtual_time=True) as world:
        source = Passive()
        embodiment = Embodiment(
            descriptor='test',
            observations={
                name: Observation(pimm.ControlSystemEmitter(source), serializer)
                for name, serializer in serializers.items()
            },
            commands={},
            prepare_handlers={},
            static_meta={},
            meta_source=None,
            simulated=True,
        )
        harness = Harness(embodiment)
        emitters = {}
        for name, receiver in harness.observations.items():
            emitters[name], physical_receiver = world.local_pipe()
            receiver._bind(physical_receiver)
        harness.deadline_ns._bind(Trace(world.clock), clock=world.clock)
        runtime = Executor(world.clock.now_ns, simulated=True, charge=InferenceCharge.ZERO)
        with prepare(Observe().run(runtime, Capabilities())) as policy_run, closing(runtime):
            step = partial(_first_wake, world, harness, runtime, policy_run)
            yield world, harness, emitters, serializers, calls, step


def test_observations_refresh_on_signal_updates_independently_of_time(observed_harness):
    world, _, emitters, serializers, calls, step = observed_harness
    frame = np.array([1, 2])
    emitters[keys.WRIST_IMAGE].emit(frame)
    assert isinstance(step(), pimm.Yield)
    assert calls == []

    emitters[POSITION].emit(3)
    step()
    first = calls[-1]
    delivery = keys.camera_output(keys.WRIST_IMAGE, keys.DELIVERY)
    assert set(first) == {keys.WRIST_IMAGE, POSITION, keys.DESCRIPTOR, delivery, *OBS.TIME_KEYS}
    assert first[OBS.TIME_NS] == first[OBS.TICK] == 0
    assert first[keys.DESCRIPTOR] == 'test'
    np.testing.assert_array_equal(first[keys.WRIST_IMAGE].value, [1, 2])
    assert all(serializer.call_count == 1 for serializer in serializers.values())

    step()
    assert calls[-1][keys.WRIST_IMAGE] is first[keys.WRIST_IMAGE]
    assert all(serializer.call_count == 1 for serializer in serializers.values())
    assert calls[-1][delivery] == first[delivery]
    emitters[keys.WRIST_IMAGE].emit(frame)
    step()
    repeated = calls[-1]
    np.testing.assert_array_equal(repeated[keys.WRIST_IMAGE].value, first[keys.WRIST_IMAGE].value)
    assert repeated[delivery] > first[delivery]

    frame[:] = [4, 5]
    emitters[keys.WRIST_IMAGE].emit(frame)
    step()
    current = calls[-1]
    assert current[OBS.TIME_NS] == current[OBS.TICK] == 0
    assert current[POSITION] == Sample(3, 0, 0)
    np.testing.assert_array_equal(current[keys.WRIST_IMAGE].value, [4, 5])
    np.testing.assert_array_equal(first[keys.WRIST_IMAGE].value, [1, 2])
    assert serializers[keys.WRIST_IMAGE].call_count == 3
    assert serializers[POSITION].call_count == 1

    cast(VirtualClock, world.clock).advance_to_ns(1_000_000)
    step()
    assert calls[-1][OBS.TIME_NS] == 1_000_000
    assert calls[-1][OBS.TICK] == 1
    assert first[OBS.TIME_NS] == first[OBS.TICK] == 0
    assert calls[-1][keys.WRIST_IMAGE] is current[keys.WRIST_IMAGE]
    assert serializers[keys.WRIST_IMAGE].call_count == 3
    assert serializers[POSITION].call_count == 1


def test_policy_gets_the_message_times_across_reads_and_serialized_fields(observed_harness: tuple):
    world, _, emitters, _, calls, step = observed_harness
    clock = cast(VirtualClock, world.clock)
    emitters[keys.WRIST_IMAGE].emit(np.array([1]))
    clock.advance_to_ns(15)
    emitters[POSITION].emit({'': 2, '.extra': 3})
    clock.advance_to_ns(23)
    step()
    first = calls[-1]
    assert first[OBS.TIME_NS] == 23
    frame = first[keys.WRIST_IMAGE]
    assert (frame.emitted_ns, frame.received_ns) == (0, 23)
    assert first[POSITION] == Sample(2, 15, 23)
    assert first[POSITION + '.extra'] == Sample(3, 15, 23)
    assert first[keys.DESCRIPTOR] == 'test'
    assert isinstance(first[keys.camera_delivery(keys.WRIST_IMAGE)], int)

    clock.advance_to_ns(41)
    emitters[POSITION].emit(4)
    step()
    second = calls[-1]
    assert second[OBS.TIME_NS] == 41
    assert second[keys.WRIST_IMAGE] is frame
    assert second[POSITION] == Sample(4, 41, 41)
    assert first[POSITION] == Sample(2, 15, 23)


@pytest.mark.parametrize('simulated', [True, False])
def test_read_obs_uses_only_the_episode_clock_and_leaves_unstamped_fields_plain(
    observed_harness: tuple, simulated: bool
):
    _, harness, _, _, _, _ = observed_harness
    harness._embodiment = replace(harness._embodiment, simulated=simulated)
    stamp = pimm.Time(**{EMITTED_WORLD: 15, RECEIVED_WALL: 123})
    harness.observations[POSITION] = Mock(read=Mock(return_value=pimm.Message(7, stamp)))
    capture_only = pimm.Time(**{CAPTURE_TIME: 1234})
    harness.observations[keys.WRIST_IMAGE] = Mock(read=Mock(return_value=pimm.Message(8, capture_only)))
    obs = harness.read_obs(frozenset(), {})
    assert obs is not None
    assert obs[POSITION] == (Sample(7, 15, None) if simulated else Sample(7, None, 123))
    assert obs[keys.WRIST_IMAGE] == 8


def test_stamping_the_decision_does_not_read_an_unused_image(
    observed_harness: tuple, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _, harness, _, _, calls, step = observed_harness
    image = Mock(return_value=np.array([42]))
    snapshot = LazyDict({}, {keys.WRIST_IMAGE: image})
    monkeypatch.setattr(harness, 'read_obs', Mock(return_value=snapshot))
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'lazy'):
        step()
    obs = calls[-1]
    assert obs[OBS.TIME_NS] == obs[OBS.TICK] == 0
    image.assert_not_called()
    np.testing.assert_array_equal(obs[keys.WRIST_IMAGE], [42])


def test_observation_cache_initializes_from_already_read_signals(observed_harness):
    _, harness, emitters, serializers, calls, step = observed_harness
    for name, emitter in emitters.items():
        emitter.emit(1)
        harness.observations[name].read()
    step()
    assert len(calls) == 1
    assert all(serializer.call_count == 1 for serializer in serializers.values())


def test_updated_observations_remove_fields_the_serializer_no_longer_returns(observed_harness):
    _, _, emitters, _, calls, step = observed_harness
    emitters[keys.WRIST_IMAGE].emit(np.array([1]))
    emitters[POSITION].emit({'': 2, '.extra': 3})
    step()
    first = calls[-1]
    assert first[POSITION + '.extra'].value == 3

    emitters[POSITION].emit({'': 4, '.extra': None})
    step()
    assert calls[-1][POSITION].value == 4
    assert POSITION + '.extra' not in calls[-1]
    assert first[POSITION].value == 2
    assert first[POSITION + '.extra'].value == 3

    emitters[POSITION].emit(None)
    step()
    assert POSITION not in calls[-1]
    assert calls[-1][keys.WRIST_IMAGE] is first[keys.WRIST_IMAGE]


def test_observation_conversion_errors_propagate(observed_harness):
    _, _, emitters, serializers, calls, step = observed_harness
    emitters[keys.WRIST_IMAGE].emit(np.array([1]))
    emitters[POSITION].emit(1)
    step()
    serializers[POSITION].side_effect = pimm.NoValueException('conversion failed')
    emitters[POSITION].emit(2)
    with pytest.raises(pimm.NoValueException, match='conversion failed'):
        step()
    assert len(calls) == 1


class MemoryEpisode(EpisodeWriter):
    def __init__(self):
        self.records = []
        self.static = {}
        self.closed = False
        self.aborted = False

    def append(self, signal_name, data, timestamps):
        self.records.append((signal_name, data, timestamps))

    def set_static(self, name, data):
        self.static[name] = data

    def abort(self):
        self.aborted = True

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.abort()
        self.closed = True


class MemoryDataset(DatasetWriter):
    def __init__(self):
        self.episodes = []

    def new_episode(self):
        episode = MemoryEpisode()
        self.episodes.append(episode)
        return episode

    def __exit__(self, exc_type, exc, tb):
        pass


@contextmanager
def _episode_ports(
    devices: tuple[str, ...] = (),
    observed: tuple[str, ...] = (),
    privileged: tuple[str, ...] = (),
    cameras: tuple[str, ...] = (),
):
    """A harness whose loop the test drives, with a ready handler for each of ``devices``, and an observation of the
    same name for each of ``observed``. Each of ``cameras`` is an observation of camera images, which comes through
    shared memory as from a camera process. Inline work costs zero unless the test advances ``wall``."""
    wall = VirtualClock()
    with (
        pimm.World(virtual_time=True) as world,
        patch.object(executor_module, 'time', SimpleNamespace(monotonic_ns=wall.now_ns)),
    ):
        source = Passive()
        serializer = Mock(side_effect=lambda value: value)
        preparation = {name: pimm.calls.ControlSystemHandler(source) for name in (RESET, eval_keys.SCENE)}
        readiness = {name: pimm.calls.ControlSystemHandler[None, None](source) for name in devices}
        embodiment = Embodiment(
            descriptor='test',
            observations={
                POSITION: Observation(pimm.ControlSystemEmitter(source), serializer),
                **{name: Observation(pimm.ControlSystemEmitter(source), None) for name in observed},
                **{name: Observation(pimm.ControlSystemEmitter(source), Serializers.camera_images) for name in cameras},
            },
            commands={MOTOR: Command(pimm.ControlSystemReceiver(source), None)},
            prepare_handlers=preparation,
            static_meta={},
            meta_source=None,
            ready_handlers=readiness,
            simulated=True,
        )
        dataset = MemoryDataset()
        harness = Harness(embodiment)
        for name, handler in readiness.items():
            wire_call(world, harness.ready[name], handler)
        for name, handler in preparation.items():
            wire_call(world, harness.prepare[name], handler)
        caller = pimm.calls.ControlSystemCaller[Rollout, dict[str, Any]](source)
        wire_call(world, caller, harness.perform_task)
        emitters = []
        for receiver in (harness.manual_command, harness.done, harness.observations[POSITION], harness.instruction):
            emitter, physical_receiver = world.local_pipe()
            receiver._bind(physical_receiver)
            emitters.append(emitter)
        manual, done, observation, instruction = emitters
        device_observations = {}
        for name in observed:
            emitter, physical_receiver = world.local_pipe()
            harness.observations[name]._bind(physical_receiver)
            device_observations[name] = emitter
        for name in cameras:
            emitter, physical_receiver = world.mp_pipes(transport=TransportMode.SHARED_MEMORY)
            assert isinstance(physical_receiver, pimm.SignalReceiver), 'one receiver'
            harness.observations[name]._bind(physical_receiver)
            device_observations[name] = emitter
        privileged_emitters = {}
        for name in privileged:
            emitter, physical_receiver = world.local_pipe()
            harness.privileged[name]._bind(physical_receiver)
            privileged_emitters[name] = emitter
        ports = SimpleNamespace(
            world=world,
            wall=wall,
            harness=harness,
            embodiment=embodiment,
            ready=readiness,
            prepare=preparation,
            loop=harness.run(world.should_stop_reader(), world.clock),
            caller=caller,
            manual=manual,
            done=done,
            observation=observation,
            instruction=instruction,
            device_observations=device_observations,
            privileged=privileged_emitters,
            serializer=serializer,
            dataset=dataset,
            deadlines=Trace(world.clock),
            commands=Trace(world.clock),
            between_episodes=Trace(world.clock),
        )
        harness.deadline_ns._bind(ports.deadlines, clock=world.clock)
        harness.between_episodes._bind(ports.between_episodes, clock=world.clock)
        harness.commands[MOTOR]._bind(ports.commands, clock=world.clock)
        try:
            yield ports
        finally:
            world.request_stop()
            list(ports.loop)


@pytest.fixture
def episode_harness():
    with _episode_ports() as ports:
        yield ports


@pytest.fixture
def ready_harness():
    with _episode_ports(devices=(CAMERA, ARM)) as ports:
        yield ports


@pytest.fixture
def repair_harness():
    with _episode_ports(devices=(CAMERA, ARM), observed=(CAMERA,)) as ports:
        yield ports


def test_preparation_offers_all_declared_fields_without_serializing_a_sample(episode_harness: SimpleNamespace):
    h = episode_harness
    h.embodiment.observations[POSITION].suffixes = ('', '.extra')
    seen = []

    class Observe(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            h.serializer.assert_not_called()
            assert capabilities.observations == {
                POSITION,
                POSITION + '.extra',
                keys.TASK,
                keys.DESCRIPTOR,
                *OBS.TIME_KEYS,
            }
            seen.append((yield))
            return PolicyEnd.COMPLETE

    h.observation.emit({'': 1, '.extra': None})
    answer = h.caller(Rollout(Task('test', 1.0), Observe(), None))
    _until_answered(h, answer)
    assert POSITION in seen[0] and POSITION + '.extra' not in seen[0]
    h.serializer.assert_called_once()


def test_episode_completion_then_shutdown_with_fresh_observations(episode_harness):
    h = episode_harness
    observations, closed = [], []

    class Observe(Policy):
        def run(self, runtime, capabilities: Capabilities):
            try:
                obs = yield
                while True:
                    observations.append(obs)
                    obs = yield Step({MOTOR: int(obs[POSITION].value[0])}, At(obs[OBS.TIME_NS] + 100_000_000))
            finally:
                closed.append(True)

    frame = np.array([1])
    h.observation.emit(frame)
    h.done.emit({'stale': True})
    first = h.caller(Rollout(Task('first', 0.01), Observe(), h.dataset))
    h.instruction.emit('first')
    next(h.loop)
    assert h.deadlines.values == [(0, 10_000_000)]

    h.manual.emit({MOTOR: 99})
    overlapping = h.caller(Rollout(Task('overlapping', None), Observe(), h.dataset))
    h.world.clock.advance_to_ns(5_000_000)
    h.done.emit({eval_keys.SUCCESS: True})
    h.world.clock.advance_to_ns(12_000_000)
    next(h.loop)
    assert first.done()
    assert h.dataset.episodes[0].closed
    assert closed == [True]
    assert h.deadlines.values[-1] == (12_000_000, None)
    with pytest.raises(RuntimeError, match='already running'):
        overlapping.result()
    next(h.loop)
    assert first.result() == {eval_keys.SUCCESS: True, eval_keys.TERMINATED: True}
    assert h.dataset.episodes[-1].static[keys.TASK] == 'first'

    frame[0] = 2  # No new signal: the next episode must rebuild its observation cache.
    second = h.caller(Rollout(Task('second', None), Observe(), h.dataset))
    next(h.loop)
    assert h.serializer.call_count == 2
    assert [obs[POSITION].value[0] for obs in observations] == [1, 2]
    assert h.commands.values == [(0, 1), (12_000_000, 2)]
    assert not second.done()

    h.world.request_stop()
    list(h.loop)
    with pytest.raises(pimm.calls.HandlerStopped):
        second.result()
    assert closed == [True, True]
    assert h.deadlines.values[-1][1] is None
    assert len(h.dataset.episodes) == 2
    assert all(episode.closed and not episode.aborted for episode in h.dataset.episodes)


@pytest.mark.parametrize('done_at_ns, terminated', [(10_000_000, True), (11_000_000, False)])
def test_episode_deadline_uses_the_done_signal_timestamp(episode_harness, done_at_ns, terminated):
    h = episode_harness

    class Wait(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 100_000_000))

    h.observation.emit(1)
    answer = h.caller(Rollout(Task('test', 0.01), Wait(), None))
    next(h.loop)
    h.world.clock.advance_to_ns(done_at_ns)
    h.done.emit({eval_keys.SUCCESS: True})
    h.world.clock.advance_to_ns(12_000_000)
    next(h.loop)
    next(h.loop)
    assert answer.result()[eval_keys.TERMINATED] is terminated


class EndAfter(Policy):
    """Command each call's number, and return ``end`` on call ``calls``. ``clock`` and ``slow_to_ns`` make that call
    take until ``slow_to_ns``."""

    def __init__(
        self, calls: int, end: PolicyEnd = PolicyEnd.COMPLETE, clock: VirtualClock | None = None, slow_to_ns: int = 0
    ):
        self.end_call = calls
        self.end = end
        self.clock = clock
        self.slow_to_ns = slow_to_ns
        self.calls = 0

    def run(self, runtime, capabilities: Capabilities):
        obs = yield
        while True:
            self.calls += 1
            if self.calls < self.end_call:
                obs = yield Step({MOTOR: self.calls}, At(obs[OBS.TIME_NS] + 1_000_000))
                continue
            if self.clock is not None:
                self.clock.advance_to_ns(self.slow_to_ns)
            return self.end


def _until_answered(h, answer) -> dict[str, Any]:
    """Run the harness loop, with the clock one poll period on at each turn, until it answers ``answer``."""
    while not answer.done():
        next(h.loop)
        h.world.clock.advance_to_ns(h.world.clock.now_ns() + round(POLL_PERIOD_SEC * 1e9))
    return answer.result()


def test_a_parent_can_rename_an_observation_requested_by_a_child(episode_harness: SimpleNamespace):
    h = episode_harness
    seen = []

    def child() -> PolicyGenerator:
        obs = yield Signature(required=(keys.JOINTS,), optional=(keys.GRIP,))
        seen.append(obs)
        yield Step({MOTOR: obs[keys.JOINTS].value}, At(10))
        return PolicyEnd.COMPLETE

    class Parent(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            sources = {keys.JOINTS: POSITION}
            with prepare(child()) as run:
                inputs = sources.keys() if run.signature is None else run.signature.resolve(sources)
                obs = yield
                while True:
                    child_obs = {name: obs[sources[name]] for name in inputs}
                    try:
                        step = run.send(child_obs)
                    except StopIteration as end:
                        return end.value
                    obs = yield step

    h.observation.emit(7)
    answer = h.caller(Rollout(Task('move', None), Parent(), None))
    assert _until_answered(h, answer)[eval_keys.POLICY_END] == PolicyEnd.COMPLETE
    assert h.commands.values == [(0, 7)]
    assert set(seen[0]) == {keys.JOINTS}


@pytest.mark.parametrize('end', list(PolicyEnd))
def test_a_return_inside_the_budget_ends_the_episode_and_records_the_policy_and_its_end(episode_harness, end):
    h = episode_harness
    policy = EndAfter(calls=3, end=end)
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('test', 1.0), policy, h.dataset))
    ended = {eval_keys.ENDED_BY: eval_keys.EndedBy.POLICY, eval_keys.POLICY_END: end, eval_keys.TERMINATED: True}
    assert _until_answered(h, answer) == ended
    assert policy.calls == 3
    assert [value for _, value in h.commands.values] == [1, 2]
    [episode] = h.dataset.episodes
    assert episode.static.items() >= ended.items()
    assert eval_keys.SUCCESS not in episode.static


def test_an_env_done_in_the_iteration_of_a_return_ends_the_episode(episode_harness):
    h = episode_harness
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('test', 1.0), EndAfter(calls=1), h.dataset))
    next(h.loop)
    h.done.emit({eval_keys.SUCCESS: True})
    assert _until_answered(h, answer) == {eval_keys.SUCCESS: True, eval_keys.TERMINATED: True}


def test_a_return_after_the_deadline_counts_as_a_timeout(episode_harness):
    h = episode_harness
    h.observation.emit(1)
    policy = EndAfter(calls=1, clock=h.world.clock, slow_to_ns=11_000_000)
    answer = h.caller(Rollout(Task('test', 0.01), policy, h.dataset))
    assert _until_answered(h, answer) == {eval_keys.TERMINATED: False}
    assert eval_keys.ENDED_BY not in h.dataset.episodes[0].static


@pytest.mark.parametrize('returned', [None, PolicyEnd.COMPLETE.value])
def test_a_return_that_is_not_a_policy_end_fails_the_episode(episode_harness, returned):
    h = episode_harness

    class ReturnsSomethingElse(Processor[Obs, Step, object]):
        def run(self, runtime, capabilities: Capabilities):
            yield
            return returned

    h.observation.emit(1)
    answer = h.caller(Rollout(Task('test', 1.0), cast(Policy, ReturnsSomethingElse()), h.dataset))
    with pytest.raises(ValueError, match='PolicyEnd'):
        _until_answered(h, answer)


def test_nested_policy_sees_rollout_cancellation_only_until_first_yield(episode_harness):
    h = episode_harness
    observed = []

    class ReadCancellation(Policy):
        def run(self, runtime, capabilities: Capabilities):
            signal = opening_cancellation()
            at_start = signal is not None and signal()
            startup_context = copy_context()
            yield
            observed.append((at_start, opening_cancellation(), startup_context.run(opening_cancellation)))
            assert signal is None or not signal()
            return PolicyEnd.COMPLETE

    policy = Dagger(ReadCancellation(), Hold())
    h.observation.emit(1)
    for cancelled in (lambda: True, None):
        _until_answered(h, h.caller(Rollout(Task('test', None), policy, None, cancelled=cancelled)))
    assert observed == [(True, None, None), (False, None, None)]


@pytest.mark.parametrize('failure', ['startup', 'policy', 'conversion'])
def test_a_failed_episode_closes_the_generator_answers_its_call_and_the_next_call_runs(episode_harness, failure):
    h = episode_harness
    closed = []

    class Failing(Policy):
        def run(self, runtime, capabilities: Capabilities):
            try:
                if failure == 'startup':
                    raise ValueError('startup failed')
                yield
                raise ValueError('policy failed')
            finally:
                closed.append(True)

    h.observation.emit(1)
    error = ValueError
    if failure == 'conversion':
        error = pimm.NoValueException
        h.serializer.side_effect = error('conversion failed')
    answer = h.caller(Rollout(Task('test', 0.01), Failing(), h.dataset))
    next(h.loop)
    assert closed == [True]
    with pytest.raises(error, match=f'{failure} failed'):
        answer.result()
    opened = failure != 'startup'
    assert len(h.dataset.episodes) == int(opened)
    assert all(episode.closed and episode.aborted for episode in h.dataset.episodes)
    assert [deadline for _, deadline in h.deadlines.values] == ([10_000_000, None] if opened else [])

    h.serializer.side_effect = lambda value: value
    h.caller(Rollout(Task('next', None), Hold(), h.dataset))
    next(h.loop)
    assert not h.dataset.episodes[-1].closed


@pytest.mark.parametrize('ending', ['stop', 'interrupt'])
def test_an_episode_that_does_not_fail_on_its_own_answers_handler_stopped(episode_harness, ending):
    h = episode_harness

    class Interrupted(Policy):
        def run(self, runtime, capabilities: Capabilities):
            yield
            raise KeyboardInterrupt

    h.observation.emit(1)
    if ending == 'stop':
        answer = h.caller(Rollout(Task('move', None, prepare_args={RESET: 'home'}), Hold(), None))
        next(h.loop)
        assert next(h.prepare[RESET].incoming()).request == 'home'
        h.world.request_stop()
        list(h.loop)
    else:
        answer = h.caller(Rollout(Task('move', None), Interrupted(), None))
        with pytest.raises(KeyboardInterrupt):
            next(h.loop)
    with pytest.raises(pimm.calls.HandlerStopped):
        answer.result()


class Positions(Policy):
    """Record the position each step observes."""

    def __init__(self):
        self.seen = []
        self.observations = []
        self.closed = False

    def run(self, runtime, capabilities: Capabilities):
        try:
            obs = yield
            while True:
                self.seen.append(obs[POSITION].value)
                self.observations.append(obs)
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 100_000_000))
        finally:
            self.closed = True


@pytest.mark.parametrize('lost', [True, False])
def test_an_observation_error_discards_the_episode_and_an_old_value_does_not(episode_harness, lost):
    h = episode_harness
    h.harness._embodiment = replace(h.embodiment, simulated=False)
    policy = Positions()
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('move', None), policy, h.dataset))
    next(h.loop)
    error = pimm.SignalError('camera lost')
    if lost:
        h.observation.emit(error)
    h.world.clock.advance_to_ns(5_000_000_000)  # no new data for 5 s either way
    next(h.loop)
    episode = h.dataset.episodes[-1]
    if not lost:
        assert not answer.done()
        assert policy.seen == [1, 1]
        assert not episode.closed
        return
    with pytest.raises(pimm.SignalError) as raised:
        answer.result()
    assert raised.value is error
    assert policy.seen == [1]
    assert policy.closed
    assert episode.closed and episode.aborted
    assert h.deadlines.values[-1][1] is None
    assert isinstance(next(h.loop), pimm.Sleep)


@pytest.mark.parametrize('record', [False, True])
@pytest.mark.parametrize('finish', [False, True])
def test_recorder_polls_do_not_fail_on_errors_between_policy_calls(episode_harness, record, finish):
    h = episode_harness
    policy = Positions()
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('move', None), policy, h.dataset if record else None))
    next(h.loop)

    h.world.clock.advance_to_ns(1_000_000)
    h.observation.emit(pimm.SignalError('transient'))
    if finish:
        h.done.emit({eval_keys.SUCCESS: True})
    next(h.loop)
    if finish:
        assert answer.result() == {eval_keys.SUCCESS: True, eval_keys.TERMINATED: True}
        assert policy.seen == [1]
    else:
        assert not answer.done()
        h.world.clock.advance_to_ns(2_000_000)
        h.observation.emit(2)
        next(h.loop)
        h.world.clock.advance_to_ns(100_000_000)
        next(h.loop)
        assert not answer.done()
        assert policy.seen == [1, 2]
    if record:
        assert [value for name, value, _ in h.dataset.episodes[0].records if name == POSITION] == policy.seen


def test_an_ask_while_an_observation_carries_an_error_is_refused_and_the_next_one_runs(episode_harness):
    h = episode_harness
    policy = Positions()
    h.observation.emit(pimm.SignalError('camera absent'))
    refused = h.caller(Rollout(Task('move', None), policy, None))
    next(h.loop)
    with pytest.raises(pimm.SignalError, match='camera absent'):
        refused.result()
    assert policy.seen == []

    h.observation.emit(1)
    accepted = h.caller(Rollout(Task('move', None), policy, None))
    next(h.loop)
    assert policy.seen == [1]
    assert not accepted.done()


def test_each_ask_refused_on_one_error_starts_a_new_traceback(episode_harness):
    h = episode_harness
    error = pimm.SignalError('camera absent')
    h.observation.emit(error)
    depths = []
    for _ in range(3):
        refused = h.caller(Rollout(Task('move', None), Positions(), None))
        next(h.loop)
        with pytest.raises(pimm.SignalError):
            refused.result()
        depths.append(len(traceback.extract_tb(error.__traceback__)))
    assert depths[0] == depths[-1]


PRESSED = 'the emergency stop is pressed'
ESTOP = DeviceFault(PRESSED, FaultKind.E_STOP)
ENDED_BY_ESTOP = {eval_keys.ENDED_BY: eval_keys.EndedBy.OPERATOR, eval_keys.TERMINATED: True}


class Counts(Policy):
    """Command ``MOTOR`` with the count of its steps, one step each 100 ms."""

    def run(self, runtime, capabilities: Capabilities):
        obs = yield
        count = 0
        while True:
            count += 1
            obs = yield Step({MOTOR: count}, At(obs[OBS.TIME_NS] + 100_000_000))


def test_an_e_stop_ends_the_episode_with_its_record_and_the_rig_gets_no_command_and_no_move_back_after_it(
    episode_harness, tmp_path
):
    h = episode_harness
    h.observation.emit(np.array([1]))
    task = Task('move', None, prepare_args={RESET: 'home'})
    answer = h.caller(Rollout(task, Counts(), LocalDatasetWriter(tmp_path)))
    next(h.loop)
    next(h.prepare[RESET].incoming()).set_result(None)
    for tick in range(1, 3):
        next(h.loop)
        h.world.clock.advance_to_ns(tick * 100_000_000)
    next(h.loop)
    h.observation.emit(ESTOP)
    pressed_ns = h.world.clock.now_ns()
    for tick in range(1, 5):
        h.world.clock.advance_to_ns(pressed_ns + tick * 1_000_000)
        next(h.loop)
        # The rig operator releases the e-stop, and the arm sends its state again.
        h.observation.emit(np.array([1]))
    assert answer.result() == ENDED_BY_ESTOP
    assert [command for _, command in h.commands.values] == [1, 2, 3]
    assert all(time_ns <= pressed_ns for time_ns, _ in h.commands.values)
    for _ in range(3):
        next(h.loop)
    assert list(h.prepare[RESET].incoming()) == []
    [episode] = LocalDataset(tmp_path)
    assert list(episode[MOTOR].values()) == [1, 2, 3]
    assert episode.static[eval_keys.ENDED_BY] == eval_keys.EndedBy.OPERATOR
    assert episode.static[eval_keys.TERMINATED] is True


OVERHEAT = DeviceFault('the arm parks and powers off to cool', FaultKind.OVERHEAT)


@pytest.mark.parametrize(
    'fault, ended_by', [(ESTOP, eval_keys.EndedBy.OPERATOR), (OVERHEAT, eval_keys.EndedBy.STATION)]
)
def test_a_device_fault_ends_an_unrecorded_answer_only_wait(
    episode_harness: SimpleNamespace, fault: DeviceFault, ended_by: eval_keys.EndedBy
):
    h = episode_harness
    h.embodiment.simulated = False
    pending = DueAnswer(h.world.clock, None, 1_000_000_000)

    class Waiting(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            yield
            yield Step({}, OnAnswer(pending))
            pytest.fail('A fault must end the episode without calling the waiting policy')

    h.observation.emit(1)
    trial = h.caller(Rollout(Task('move', None), Waiting(), None))
    next(h.loop)
    h.observation.emit(fault)
    h.world.clock.advance_to_ns(round(POLL_PERIOD_SEC * 1e9))
    next(h.loop)
    assert not pending.done()
    assert trial.done() and trial.result()[eval_keys.ENDED_BY] == ended_by


def test_an_overheat_ends_the_episode_with_its_record_and_the_rig_gets_no_command_and_no_move_back_after_it(
    episode_harness, tmp_path
):
    h = episode_harness
    h.observation.emit(np.array([1]))
    task = Task('move', None, prepare_args={RESET: 'home'})
    answer = h.caller(Rollout(task, Counts(), LocalDatasetWriter(tmp_path)))
    next(h.loop)
    next(h.prepare[RESET].incoming()).set_result(None)
    for tick in range(1, 3):
        next(h.loop)
        h.world.clock.advance_to_ns(tick * 100_000_000)
    next(h.loop)
    h.observation.emit(OVERHEAT)
    hot_ns = h.world.clock.now_ns()
    for tick in range(1, 5):
        h.world.clock.advance_to_ns(hot_ns + tick * 1_000_000)
        next(h.loop)
    ended_by_overheat = {
        eval_keys.ENDED_BY: eval_keys.EndedBy.STATION,
        eval_keys.TERMINATED: True,
        eval_keys.FAULT: FaultKind.OVERHEAT.value,
    }
    assert answer.result() == ended_by_overheat
    assert [command for _, command in h.commands.values] == [1, 2, 3]
    assert all(time_ns <= hot_ns for time_ns, _ in h.commands.values)
    for _ in range(3):
        next(h.loop)
    assert list(h.prepare[RESET].incoming()) == []
    [episode] = LocalDataset(tmp_path)
    assert list(episode[MOTOR].values()) == [1, 2, 3]
    assert {name: episode.static[name] for name in ended_by_overheat} == ended_by_overheat


def test_an_e_stop_wins_over_the_error_of_another_device_in_the_same_read(repair_harness, tmp_path):
    h = repair_harness
    h.observation.emit(np.array([1]))
    h.device_observations[CAMERA].emit(np.array([2]))
    answer = h.caller(Rollout(Task('move', None), Counts(), LocalDatasetWriter(tmp_path)))
    next(h.loop)
    for handler in h.ready.values():
        next(handler.incoming()).set_result(None)
    next(h.loop)
    next(h.loop)
    assert [command for _, command in h.commands.values] == [1]
    h.observation.emit(DeviceFault('the arm lost its bus', FaultKind.ARM))
    h.device_observations[CAMERA].emit(ESTOP)
    h.world.clock.advance_to_ns(100_000_000)
    for _ in range(3):
        next(h.loop)
    assert answer.result() == ENDED_BY_ESTOP
    assert [command for _, command in h.commands.values] == [1]
    [episode] = LocalDataset(tmp_path)
    assert episode.static[eval_keys.ENDED_BY] == eval_keys.EndedBy.OPERATOR


def test_an_e_stop_before_the_first_step_ends_the_episode_with_no_step(episode_harness, tmp_path):
    h = episode_harness
    h.observation.emit(ESTOP)
    answer = h.caller(Rollout(Task('move', None), Counts(), LocalDatasetWriter(tmp_path)))
    for _ in range(3):
        next(h.loop)
    assert answer.result() == ENDED_BY_ESTOP
    assert h.commands.values == []
    [episode] = LocalDataset(tmp_path)
    assert MOTOR not in episode.keys()


def test_an_e_stop_that_a_sample_of_the_record_reads_wins_over_the_deadline_and_the_rig_gets_no_move_back(
    episode_harness, tmp_path
):
    h = episode_harness
    h.observation.emit(np.array([1]))
    task = Task('move', 0.15, prepare_args={RESET: 'home'})
    answer = h.caller(Rollout(task, Counts(), LocalDatasetWriter(tmp_path)))
    next(h.loop)
    next(h.prepare[RESET].incoming()).set_result(None)
    for ms in (1, 50, 100, 101):
        h.world.clock.advance_to_ns(ms * 1_000_000)
        next(h.loop)
    assert [command for _, command in h.commands.values] == [1, 2]
    # A sample of the record reads the press, and the deadline comes before the next step.
    h.world.clock.advance_to_ns(150_500_000)
    h.observation.emit(ESTOP)
    next(h.loop)
    h.world.clock.advance_to_ns(151_000_000)
    h.observation.emit(np.array([1]))
    for _ in range(3):
        next(h.loop)
    assert answer.result() == ENDED_BY_ESTOP
    assert list(h.prepare[RESET].incoming()) == []
    assert [command for _, command in h.commands.values] == [1, 2]
    [episode] = LocalDataset(tmp_path)
    assert episode.static[eval_keys.ENDED_BY] == eval_keys.EndedBy.OPERATOR


@pytest.mark.parametrize('record', [False, True])
def test_an_e_stop_wins_over_a_done_in_the_same_read_and_the_rig_gets_no_move_back(episode_harness, tmp_path, record):
    h = episode_harness
    h.observation.emit(np.array([1]))
    task = Task('move', None, prepare_args={RESET: 'home'})
    answer = h.caller(Rollout(task, Counts(), LocalDatasetWriter(tmp_path) if record else None))
    next(h.loop)
    next(h.prepare[RESET].incoming()).set_result(None)
    for ms in (1, 50):
        h.world.clock.advance_to_ns(ms * 1_000_000)
        next(h.loop)
    h.world.clock.advance_to_ns(60_500_000)
    h.observation.emit(ESTOP)
    h.done.emit({eval_keys.SUCCESS: True})
    for _ in range(3):
        next(h.loop)
    assert answer.result() == ENDED_BY_ESTOP
    assert list(h.prepare[RESET].incoming()) == []
    assert [command for _, command in h.commands.values] == [1]
    if record:
        [episode] = LocalDataset(tmp_path)
        assert eval_keys.SUCCESS not in episode.static


def test_an_e_stop_after_the_policy_run_returns_ends_the_episode(episode_harness, tmp_path):
    h = episode_harness
    h.observation.emit(np.array([1]))
    policy = EndAfter(calls=2)
    answer = h.caller(Rollout(Task('move', 1.0), policy, LocalDatasetWriter(tmp_path)))
    while policy.calls < 2:
        next(h.loop)
        h.world.clock.advance_to_ns(h.world.clock.now_ns() + 1_000_000)
    h.observation.emit(ESTOP)
    assert _until_answered(h, answer) == ENDED_BY_ESTOP
    assert [command for _, command in h.commands.values] == [1]
    [episode] = LocalDataset(tmp_path)
    assert episode.static[eval_keys.ENDED_BY] == eval_keys.EndedBy.OPERATOR


@contextmanager
def policy_world(policy, *, simulated=True, charge=InferenceCharge.ZERO):
    """Drive the harness and its worker threads against a deterministic one-millisecond world clock."""
    with pimm.World(virtual_time=True) as world:
        timer = Passive()
        embodiment = Embodiment(
            descriptor='test',
            observations={},
            commands={MOTOR: Command(pimm.ControlSystemReceiver(timer), None)},
            prepare_handlers={},
            static_meta={},
            meta_source=None,
            simulated=simulated,
        )
        harness = Harness(embodiment)
        caller = world.pair(harness.perform_task)
        world.pair(harness.manual_command)
        world.pair(harness.done)
        commands = Trace(world.clock)
        harness.commands[MOTOR]._bind(commands, clock=world.clock)
        harness.deadline_ns._bind(Trace(world.clock), clock=world.clock)
        loop = world.start([harness, timer])
        caller(Rollout(Task('test', None, inference_charge=charge), policy, None))
        try:
            yield world, loop, commands
        finally:
            world.request_stop()
            list(loop)


def test_completion_chains_reenter_the_stack_without_advancing_time():
    calls = []
    results = []

    class Outer(Policy):
        def run(self, runtime, capabilities: Capabilities, child: Policy):
            with prepare(child.run(runtime, capabilities)) as inner:
                obs = yield inner.signature
                while True:
                    calls.append(obs)
                    step = inner.send(obs)
                    assert not step.wake.ready(obs[OBS.TIME_NS])
                    obs = yield step

    class Chain(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            for i in range(50):
                answer = cast(_WorkerAnswer[int], runtime.submit(lambda value=i: value))
                assert answer.call.result(timeout=1) == i
                assert not answer.done()
                obs = yield Step({}, OnAnswer(answer))
                assert answer.done()
                results.append(answer.result())
            obs = yield Step({MOTOR: len(results)}, At(obs[OBS.TIME_NS] + 1_000_000_000))
            while True:
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 1_000_000_000))

    with policy_world(Sequential(Outer(), Chain())) as (world, loop, commands):
        next(loop)
        assert results == list(range(50))
        assert commands.values == [(0, 50)]
        assert len(calls) == 51
        assert all(obs == calls[0] and obs[OBS.TIME_NS] == obs[OBS.TICK] == 0 for obs in calls)
        assert world.clock.now_ns() == 1_000_000


def test_an_unrequested_completion_becomes_visible_without_scheduling_a_call():
    calls = []

    class IgnoreResult(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            answer = runtime.submit(lambda: 42)
            while True:
                calls.append((obs[OBS.TIME_NS], answer.done()))
                wake = OnAnswer(answer) if len(calls) == 2 else At(obs[OBS.TIME_NS] + 10_000_000)
                obs = yield Step({}, wake)

    with policy_world(IgnoreResult()) as (world, loop, _):
        while world.clock.now_ns() <= 11_000_000:
            next(loop)
        assert calls == [(0, False), (10_000_000, True), (10_000_000, True)]


@pytest.mark.parametrize('simulated', [False, True])
def test_overdue_decisions_give_other_loops_a_turn(episode_harness: SimpleNamespace, simulated: bool):
    h = episode_harness
    h.embodiment.simulated = simulated
    seen = []

    class Slow(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield
            while True:
                seen.append(obs[POSITION].value)
                now_ns = obs[OBS.TIME_NS]
                h.world.clock.advance_to_ns(now_ns + 10_000_000)
                obs = yield Step({}, At(now_ns + 5_000_000))

    h.observation.emit(1)
    h.caller(Rollout(Task('move', 0.03), Slow(), None))
    wake = next(h.loop)
    assert seen == [1]
    assert wake == pimm.Sleep(0)
    h.observation.emit(2)
    next(h.loop)
    assert seen == [1, 2]


def test_real_completion_wakes_before_the_policy_deadline():
    release = threading.Event()
    answers = []
    calls = []

    class Waiting(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            answer = runtime.submit(lambda: (release.wait(timeout=2), 42)[1])
            answers.append(answer)
            calls.append(obs[OBS.TIME_NS])
            obs = yield Step({}, OnAnswer(answer))
            calls.append(obs[OBS.TIME_NS])
            obs = yield Step({MOTOR: answer.result()}, At(obs[OBS.TIME_NS] + 1_000_000_000))
            while True:
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 1_000_000_000))

    with policy_world(Waiting(), simulated=False) as (world, loop, commands):
        try:
            next(loop)
            assert calls == [0]
            release.set()
            assert cast(_WorkerAnswer[int], answers[0]).call.result(timeout=1) == 42
            while world.clock.now_ns() <= 6_000_000:
                next(loop)
            assert calls == [0, 5_000_000]
            assert commands.values == [(5_000_000, 42)]
        finally:
            release.set()


@pytest.mark.parametrize('submit_ms, worker_ms, ready_ms', [(30, 50, 80), (0, 50, 50), (0, 10, 30)])
def test_wall_charges_the_outer_call_and_overlaps_workers(
    monkeypatch: pytest.MonkeyPatch, submit_ms: int, worker_ms: int, ready_ms: int
):
    control, worker = VirtualClock(), VirtualClock()
    worker.advance_to_ns(submit_ms * 10**6)
    caller = threading.current_thread()

    def wall_ns() -> int:
        return (control if threading.current_thread() is caller else worker).now_ns()

    monkeypatch.setattr(executor_module, 'time', SimpleNamespace(monotonic_ns=wall_ns))
    calls = []

    def infer():
        worker.advance_to_ns((submit_ms + worker_ms) * 10**6)
        return 42

    class Waiting(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield
            calls.append(obs[OBS.TIME_NS])
            control.advance_to_ns(submit_ms * 10**6)
            answer = cast(_WorkerAnswer[int], runtime.submit(infer))
            assert answer.call.result(timeout=1) == 42
            control.advance_to_ns(30_000_000)
            obs = yield Step({MOTOR: 1}, At(1_000_000_000) | OnAnswer(answer))
            calls.append(obs[OBS.TIME_NS])
            assert answer.elapsed_sec == worker_ms / 1000
            while True:
                yield Step({MOTOR: answer.result()}, At(1_000_000_000))

    with policy_world(Waiting(), charge=InferenceCharge.WALL) as (world, loop, commands):
        while world.clock.now_ns() <= ready_ms * 10**6:
            next(loop)
        assert calls == [0, ready_ms * 10**6]
        assert commands.values == [(30_000_000, 1), (ready_ms * 10**6, 42)]


@pytest.mark.parametrize('charge', list(InferenceCharge))
def test_inline_work_can_finish_between_simulator_updates(monkeypatch: pytest.MonkeyPatch, charge: InferenceCharge):
    wall = [0]
    monkeypatch.setattr(executor_module, 'time', SimpleNamespace(monotonic_ns=lambda: wall[0]))

    class Move(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            yield
            wall[0] += 50_000
            while True:
                yield Step({MOTOR: 1}, At(1_000_000_000))

    with policy_world(Move(), charge=charge) as (world, loop, commands):
        while world.clock.now_ns() < 1_000_000:
            next(loop)
        assert commands.values == [(50_000 if charge is InferenceCharge.WALL else 0, 1)]


def test_wall_keeps_the_previous_command_during_the_next_decision(monkeypatch: pytest.MonkeyPatch):
    wall = VirtualClock()
    monkeypatch.setattr(executor_module, 'time', SimpleNamespace(monotonic_ns=wall.now_ns))

    class Move(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            yield
            obs = yield Step({MOTOR: 1}, At(5_000_000))
            assert obs[OBS.TIME_NS] == 6_000_000
            wall.advance_to_ns(5_000_000)
            while True:
                yield Step({MOTOR: 10}, At(1_000_000_000))

    with pimm.World(virtual_time=True) as world:
        motion = Motion()
        embodiment = Embodiment(
            descriptor='motion',
            observations={},
            commands={MOTOR: Command(motion.command, None)},
            prepare_handlers={},
            static_meta={},
            meta_source=None,
            simulated=True,
        )
        harness = Harness(embodiment)
        wire.wire_embodiment(world, harness, embodiment)
        caller = world.pair(harness.perform_task)
        loop = world.start([harness, motion])
        answer = caller(Rollout(Task('move', 0.014), Move(), None))
        try:
            while not answer.done():
                next(loop)
            assert answer.result() == {eval_keys.TERMINATED: False}
            assert dict(motion.positions)[10_000_000] == 5
            assert dict(motion.positions)[12_000_000] == 15
        finally:
            world.request_stop()
            list(loop)


@pytest.mark.parametrize('returns', [False, True])
@pytest.mark.parametrize('env_ends', [False, True])
def test_wall_scores_the_episode_at_the_tick_boundary(episode_harness: SimpleNamespace, returns: bool, env_ends: bool):
    h = episode_harness

    class Slow(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            yield
            h.wall.advance_to_ns(30_000_000)
            if returns:
                return PolicyEnd.COMPLETE
            yield Step({MOTOR: 1}, At(50_000_000))
            return PolicyEnd.COMPLETE

    h.observation.emit(1)
    answer = h.caller(Rollout(Task('move', 0.02), Slow(), None))
    assert next(h.loop) == pimm.Sleep(0.03)
    if env_ends:
        h.world.clock.advance_to_ns(10_000_000)
        h.done.emit({eval_keys.SUCCESS: True})
    h.world.clock.advance_to_ns(30_000_000)
    next(h.loop)
    expected = {eval_keys.SUCCESS: True, eval_keys.TERMINATED: True} if env_ends else {eval_keys.TERMINATED: False}
    assert answer.result() == expected
    assert h.commands.values == ([] if returns else [(30_000_000, 1)])


def test_wall_samples_during_computation_and_resumes_an_overdue_step_at_emission(episode_harness: SimpleNamespace):
    h = episode_harness
    decisions = []

    class Move(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield
            decisions.append(obs[OBS.TIME_NS])
            h.wall.advance_to_ns(6_500_000)
            obs = yield Step({MOTOR: 1}, At(5_000_000), outputs={POSITION: 1})
            decisions.append(obs[OBS.TIME_NS])
            h.wall.advance_to_ns(7_500_000)
            return PolicyEnd.COMPLETE

    h.observation.emit(0)
    answer = h.caller(Rollout(Task('move', 0.1), Move(), h.dataset))
    for ms in range(1, 7):
        assert next(h.loop) == pimm.Sleep(0.001)
        h.world.clock.advance_to_ns(ms * 1_000_000)
        h.observation.emit(ms)
    assert next(h.loop) == pimm.Sleep(0.0005)
    assert h.commands.values == []
    h.world.clock.advance_to_ns(6_500_000)
    assert next(h.loop) == pimm.Sleep(0.001)
    assert h.commands.values == [(6_500_000, 1)]
    assert decisions == [0, 6_500_000]
    h.world.clock.advance_to_ns(7_500_000)
    next(h.loop)
    assert answer.result()[eval_keys.POLICY_END] == PolicyEnd.COMPLETE
    records = h.dataset.episodes[0].records
    # A reader matching the last position by step number must recover the policy's input, not a later sample.
    positions = [(value, stamp[HARNESS_STEP]) for name, value, stamp in records if name == POSITION]
    assert positions == [(0, 0), *((ms, 1) for ms in range(1, 7))]
    assert [
        (name, stamp[EMITTED_WORLD], stamp[HARNESS_STEP])
        for name, _, stamp in records
        if name in (MOTOR, policy_keys.OUTPUT_PREFIX + POSITION)
    ] == [(policy_keys.OUTPUT_PREFIX + POSITION, 6_500_000, 0), (MOTOR, 6_500_000, 0)]


def test_a_fault_during_a_wall_step_suppresses_its_command(episode_harness: SimpleNamespace):
    h = episode_harness

    class Move(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            yield
            h.wall.advance_to_ns(1_000_000)
            yield Step({MOTOR: 1}, At(5_000_000))
            return PolicyEnd.COMPLETE

    h.observation.emit(0)
    answer = h.caller(Rollout(Task('move', None), Move(), None))
    assert next(h.loop) == pimm.Sleep(0.001)
    h.observation.emit(ESTOP)
    h.world.clock.advance_to_ns(1_000_000)
    next(h.loop)
    assert answer.result() == ENDED_BY_ESTOP
    assert h.commands.values == []


def test_uncharged_failures_reach_the_policy_at_the_same_time():
    calls = []

    def infer():
        raise ValueError('model failed')

    class Waiting(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            answer = runtime.submit(infer)
            calls.append(obs[OBS.TIME_NS])
            obs = yield Step({}, OnAnswer(answer))
            with pytest.raises(ValueError, match='model failed'):
                answer.result()
            calls.append(obs[OBS.TIME_NS])
            while True:
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 1_000_000_000))

    with policy_world(Waiting()) as (_, loop, _):
        next(loop)
        assert calls == [0, 0]


@pytest.mark.parametrize('delay', [0.0, 0.003, 0.025])
@pytest.mark.parametrize('prepare', [False, True])
def test_simulated_act_cadence_and_uncharged_boundaries(delay, prepare):
    requests = []

    class CompletePolicy(Policy):
        def run(self, runtime, capabilities: Capabilities):
            def infer(obs):
                requests.append((world.clock.now_ns(), obs[POSITION].value))
                time.sleep(delay)
                return [{MOTOR: i} for i in range(1, 51)]

            return Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=15, horizon_sec=1.0)).run(
                runtime, capabilities, infer
            )

    definition = CompletePolicy()
    with pimm.World(virtual_time=True) as world:
        motion = Motion()
        embodiment = Embodiment(
            descriptor='test',
            observations={POSITION: Observation(motion.position, None)},
            commands={MOTOR: Command(motion.command, None)},
            prepare_handlers={RESET: motion.reset},
            static_meta={},
            meta_source=None,
            simulated=True,
        )
        harness = Harness(embodiment)
        caller = world.pair(harness.perform_task)
        world.pair(harness.manual_command)
        world.pair(harness.done)
        observations = world.pair(harness.observations[POSITION])
        motion.position._bind(observations, clock=world.clock)
        commands = Trace(world.clock, world.pair(motion.command))
        harness.commands[MOTOR]._bind(commands, clock=world.clock)
        deadlines = Trace(world.clock)
        harness.deadline_ns._bind(deadlines, clock=world.clock)
        world.connect(harness.prepare[RESET], motion.reset)
        loop = world.start([harness, motion])
        observations.emit(0)
        answer = caller(
            Rollout(
                Task('move', 2.0, prepare_args={RESET: None} if prepare else {}, inference_charge=InferenceCharge.ZERO),
                definition,
                None,
            )
        )
        try:
            for _ in range(1100):
                next(loop)
                if answer.done():
                    break
            assert answer.done()
            assert motion.resets == (2 if prepare else 0)
            start_ns = deadlines.values[0][0]
            assert start_ns == (8_000_000 if prepare else 0)
            fixture = Path(__file__).resolve().parents[3] / 'integration_tests/fixtures/act_stack/seed_4.npz'
            with np.load(fixture, allow_pickle=False) as reference:
                chunk_ns = reference[keys.TARGET_GRIP + '.time_ns'][:15]
            expected_ns = np.concatenate((chunk_ns, chunk_ns + 1_000_000_000))
            assert [timestamp - start_ns for timestamp, _ in commands.values] == expected_ns.tolist()
            assert [command for _, command in commands.values] == list(range(1, 16)) * 2
            assert [timestamp - start_ns for timestamp, _ in requests] == [0, 1_000_000_000]
            boundary_ns = start_ns + 1_000_000_000
            before_boundary = [position for ns, position in motion.positions if ns < boundary_ns]
            # Inference reads the last completed physics step, then its first command applies immediately.
            assert requests[1][1] == before_boundary[-1]
            assert dict(motion.positions)[boundary_ns] == requests[1][1] + commands.values[15][1]
        finally:
            world.request_stop()
            list(loop)


class Hold(Policy):
    def run(self, runtime, capabilities: Capabilities):
        telemetry.set_static('config', {'name': 'hold'})
        obs = yield
        while True:
            obs = yield Step({}, At(obs[OBS.TIME_NS] + 100_000_000))


@pytest.mark.parametrize('record', [False, True])
def test_recording_writer_and_final_metadata(episode_harness, record):
    h = episode_harness
    h.embodiment.static_meta['rig'] = 'test-rig'
    writer = h.dataset if record else None
    task = Task('move', None, meta={'seed': 42})
    answer = h.caller(Rollout(task, Hold(), writer))
    h.instruction.emit('move')
    next(h.loop)
    assert bool(h.dataset.episodes) is record
    h.done.emit({eval_keys.SUCCESS: True})
    next(h.loop)
    next(h.loop)
    assert answer.result()[eval_keys.TERMINATED] is True
    if not record:
        assert h.dataset.episodes == []
        return
    meta = h.dataset.episodes[-1].static
    assert meta['rig'] == 'test-rig'
    assert meta['seed'] == 42
    assert meta['inference.policy.config.name'] == 'hold'
    assert meta[keys.TASK] == 'move'
    assert meta[eval_keys.UNIVERSE] == 'sim'
    assert eval_keys.TIMEOUT not in meta
    assert meta[eval_keys.SUCCESS] is True
    assert answer.result()[eval_keys.TERMINATED] is True


class ReadInstruction(Policy):
    """Keep each instruction that the policy gets, and ask for the next observation 5 ms later."""

    def __init__(self):
        self.instructions: list[str | None] = []

    def run(self, runtime, capabilities: Capabilities):
        obs = yield
        while True:
            self.instructions.append(obs.get(keys.TASK))
            obs = yield Step({}, At(obs[OBS.TIME_NS] + 5_000_000))


def test_initial_instruction_and_each_update_follow_the_source_and_are_recorded_on_each_change(
    episode_harness, tmp_path
):
    h = episode_harness
    policy = ReadInstruction()
    h.observation.emit(np.array([0]))
    answer = h.caller(Rollout(Task('open the top drawer', None), policy, LocalDatasetWriter(tmp_path)))
    h.instruction.emit('open the top drawer')
    next(h.loop)
    for at_ns, goal in [
        (5_000_000, None),
        (10_000_000, 'open the middle drawer'),
        (15_000_000, None),
        (20_000_000, 'open the bottom drawer'),
    ]:
        h.world.clock.advance_to_ns(at_ns)
        if goal is not None:
            h.instruction.emit(goal)
        next(h.loop)
    h.done.emit({eval_keys.SUCCESS: True})
    next(h.loop)
    assert answer.result()[eval_keys.TERMINATED]
    assert policy.instructions == [
        'open the top drawer',
        'open the top drawer',
        'open the middle drawer',
        'open the middle drawer',
        'open the bottom drawer',
    ]
    episode = LocalDataset(tmp_path)[0]
    assert [(value, ts[HARNESS_WORLD]) for value, ts in episode[eval_keys.INSTRUCTION]] == [
        ('open the top drawer', 0),
        ('open the middle drawer', 10_000_000),
        ('open the bottom drawer', 20_000_000),
    ]
    assert episode.static[keys.TASK] == 'open the bottom drawer'


def test_a_goal_published_while_the_scene_resets_replaces_the_instruction_from_the_first_observation(episode_harness):
    h = episode_harness
    policy = ReadInstruction()
    h.observation.emit(np.array([0]))
    task = Task('put the objects in the box', None, prepare_args={eval_keys.SCENE: 7})
    answer = h.caller(Rollout(task, policy, h.dataset))
    next(h.loop)
    scene = next(h.prepare[eval_keys.SCENE].incoming())
    h.instruction.emit('put all red objects in the box')
    scene.set_result(None)
    for at_ns in (1_000_000, 6_000_000):
        h.world.clock.advance_to_ns(at_ns)
        next(h.loop)
    h.done.emit({eval_keys.SUCCESS: True})
    next(h.loop)
    assert answer.result()[eval_keys.TERMINATED]
    assert policy.instructions == ['put all red objects in the box', 'put all red objects in the box']


def test_a_done_signal_while_the_scene_resets_does_not_end_the_episode(episode_harness):
    h = episode_harness
    policy = Positions()
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('move', None, prepare_args={eval_keys.SCENE: 'two cubes'}), policy, h.dataset))
    next(h.loop)
    scene = next(h.prepare[eval_keys.SCENE].incoming())
    h.done.emit({eval_keys.SUCCESS: True})
    scene.set_result(None)
    for at_ns in (1_000_000, 200_000_000):
        h.world.clock.advance_to_ns(at_ns)
        next(h.loop)
    assert not answer.done()
    assert policy.seen == [1, 1]
    h.done.emit({eval_keys.SUCCESS: False})
    next(h.loop)
    assert answer.result() == {eval_keys.SUCCESS: False, eval_keys.TERMINATED: True}


@pytest.mark.parametrize('next_instruction', [None, 'published before Start'])
def test_episode_end_clears_used_and_unread_instructions_before_the_next_start(episode_harness, next_instruction):
    h = episode_harness
    h.observation.emit(np.array([0]))
    first = h.caller(Rollout(Task('first', None), ReadInstruction(), h.dataset))
    next(h.loop)
    h.world.clock.advance_to_ns(1_000_000)
    h.instruction.emit('first, moved')
    h.world.clock.advance_to_ns(5_000_000)
    next(h.loop)
    h.instruction.emit('unread update from the first episode')
    h.done.emit({eval_keys.SUCCESS: True})
    next(h.loop)
    assert first.result()[eval_keys.TERMINATED]
    assert h.dataset.episodes[0].static[keys.TASK] == 'first, moved'

    if next_instruction is not None:
        h.instruction.emit(next_instruction)
    h.world.clock.advance_to_ns(6_000_000)
    next(h.loop)
    policy = ReadInstruction()
    second = h.caller(Rollout(Task('second', None), policy, h.dataset))
    for at_ns in (7_000_000, 12_000_000):
        h.world.clock.advance_to_ns(at_ns)
        next(h.loop)
    h.done.emit({eval_keys.SUCCESS: True})
    next(h.loop)
    assert second.result()[eval_keys.TERMINATED]
    assert policy.instructions == [next_instruction, next_instruction]
    episode = h.dataset.episodes[1]
    if next_instruction is None:
        assert keys.TASK not in episode.static
    else:
        assert episode.static[keys.TASK] == next_instruction
    assert [value for name, value, _ in episode.records if name == eval_keys.INSTRUCTION] == (
        [] if next_instruction is None else [next_instruction]
    )


def test_an_initial_instruction_is_recorded_once_at_the_first_observation(episode_harness):
    h = episode_harness
    h.world.clock.advance_to_ns(1_000_000)
    answer = h.caller(Rollout(Task('move', None), ReadInstruction(), h.dataset))
    h.instruction.emit('retained instruction')
    next(h.loop)  # no observation yet: the policy gets nothing, so nothing is recorded
    h.world.clock.advance_to_ns(2_000_000)
    h.observation.emit(0)
    for at_ns in (3_000_000, 8_000_000, 13_000_000):
        h.world.clock.advance_to_ns(at_ns)
        next(h.loop)
    h.done.emit({eval_keys.SUCCESS: True})
    next(h.loop)
    assert answer.result()[eval_keys.TERMINATED]
    episode = h.dataset.episodes[0]
    recorded = [(data, ts[HARNESS_WORLD]) for name, data, ts in episode.records if name == eval_keys.INSTRUCTION]
    assert recorded == [('retained instruction', 3_000_000)]
    assert episode.static[keys.TASK] == 'retained instruction'


def test_static_telemetry_is_snapshotted_before_cleanup(episode_harness: SimpleNamespace):
    class Record(Policy):
        def run(self, runtime, capabilities: Capabilities):
            events = []
            telemetry.set_static('config', {'name': 'record', 'status': 'active'})
            try:
                obs = yield
                events.append('started')
                telemetry.set_static('events', list(events))
                while True:
                    obs = yield Step({}, At(obs[OBS.TIME_NS] + 100_000_000))
            finally:
                events.append('closed')
                telemetry.set_static('events', list(events))

    h = episode_harness
    policy = Record()
    h.observation.emit(0)
    for _ in range(2):
        answer = h.caller(Rollout(Task('move', None), policy, h.dataset))
        next(h.loop)
        h.done.emit({eval_keys.SUCCESS: True})
        next(h.loop)
        next(h.loop)
        assert answer.done()
        meta = h.dataset.episodes[-1].static
        assert meta['inference.policy.config.name'] == 'record'
        assert meta['inference.policy.config.status'] == 'active'
        assert meta['inference.policy.events'] == ['started']


@pytest.mark.parametrize('record', [False, True])
def test_timeout_keeps_the_last_schedule_summary_before_cleanup(episode_harness: Any, tmp_path: Path, record: bool):
    class Report(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            telemetry.set_static(eval_keys.SCHEDULE, {eval_keys.EMITTED: 0})
            try:
                obs = yield
                telemetry.set_static(eval_keys.SCHEDULE, {eval_keys.EMITTED: 1})
                yield Step({}, At(obs[OBS.TIME_NS] + 100_000_000))
                return PolicyEnd.COMPLETE
            finally:
                telemetry.set_static(eval_keys.SCHEDULE, {eval_keys.EMITTED: 2})

    h = episode_harness
    h.observation.emit(1)
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'summaries'):
        answer = h.caller(Rollout(Task('record', 0.01), Report(), h.dataset if record else None))
        _until_answered(h, answer)
        answer = h.caller(Rollout(Task('next', 1.0), EndAfter(calls=1), None))
        _until_answered(h, answer)
    spans = telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS))
    first, second = sorted((s for s in spans if s.name == telemetry_keys.SPAN_EPISODE), key=lambda s: s.start_ns)
    emitted = f'{policy_keys.POLICY_META}.{eval_keys.SCHEDULE}.{eval_keys.EMITTED}'
    assert first.attrs[emitted] == 1
    assert emitted not in second.attrs
    if record:
        [episode] = h.dataset.episodes
        assert episode.static[emitted] == 1


def test_policy_cleanup_failure_keeps_recording_and_next_episode_inputs(episode_harness, tmp_path):
    class FailsOnClose(Hold):
        def run(self, runtime, capabilities: Capabilities):
            try:
                yield from super().run(runtime, capabilities)
            finally:
                raise RuntimeError('policy cleanup failed')

    h = episode_harness
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('move', None), FailsOnClose(), LocalDatasetWriter(tmp_path)))
    next(h.loop)
    h.done.emit({eval_keys.SUCCESS: True})
    next(h.loop)
    with pytest.raises(RuntimeError, match='policy cleanup failed'):
        answer.result()
    episode = LocalDataset(tmp_path)[0]
    assert episode.static[eval_keys.SUCCESS] is True
    assert list(episode[POSITION].values()) == [1]

    answer = h.caller(Rollout(Task('again', None), Hold(), LocalDatasetWriter(tmp_path)))
    next(h.loop)
    h.done.emit({eval_keys.SUCCESS: True})
    next(h.loop)
    assert answer.result()[eval_keys.SUCCESS] is True
    dataset = LocalDataset(tmp_path)
    assert len(dataset) == 2
    assert list(dataset[1][POSITION].values()) == [1]


def test_preparation_precedes_budget_and_return_skips_scene(episode_harness):
    h = episode_harness
    task = Task('move', 0.01, prepare_args={RESET: 'home', eval_keys.SCENE: 42})
    answer = h.caller(Rollout(task, Hold(), None))
    next(h.loop)
    assert h.deadlines.values == h.dataset.episodes == []
    for name, request in task.prepare_args.items():
        call = next(h.prepare[name].incoming())
        assert call.request == request
        call.set_result(None)
    h.world.clock.advance_to_ns(1_000_000_000)
    next(h.loop)
    assert h.deadlines.values == [(1_000_000_000, 1_010_000_000)]
    h.world.clock.advance_to_ns(1_010_000_000)
    next(h.loop)
    next(h.loop)
    assert not answer.done()
    back = next(h.prepare[RESET].incoming())
    assert back.request == 'home'
    assert list(h.prepare[eval_keys.SCENE].incoming()) == []
    back.set_result(None)
    next(h.loop)
    assert answer.result() == {eval_keys.TERMINATED: False}


@pytest.mark.parametrize('failure', ['unknown', 'prepare', 'return'])
def test_preparation_errors_and_failed_return(episode_harness, failure, caplog):
    h = episode_harness
    name = 'unknown' if failure == 'unknown' else RESET
    answer = h.caller(Rollout(Task('move', 0.01, prepare_args={name: None}), Hold(), None))
    if failure == 'unknown':
        next(h.loop)
        with pytest.raises(ValueError, match='unknown'):
            answer.result()
    else:
        next(h.loop)
        call = next(h.prepare[RESET].incoming())
        if failure == 'prepare':
            call.set_exception(ValueError('prepare failed'))
            next(h.loop)
            with pytest.raises(ValueError, match='prepare failed'):
                answer.result()
            h.caller(Rollout(Task('move', 0.01, prepare_args={RESET: 'again'}), Hold(), None))
            next(h.loop)
            assert next(h.prepare[RESET].incoming()).request == 'again'
        else:
            call.set_result(None)
            next(h.loop)
            h.done.emit({eval_keys.SUCCESS: True})
            next(h.loop)
            next(h.loop)
            back = next(h.prepare[RESET].incoming())
            back.set_exception(ValueError('return failed'))
            next(h.loop)
            assert answer.result()[eval_keys.SUCCESS] is True
            assert 'return failed' in caplog.text
            return
    assert h.dataset.episodes == []


def test_every_device_is_asked_to_be_ready_before_each_episode_and_before_its_preparation(ready_harness):
    h = ready_harness
    task = Task('move', 0.01, prepare_args={RESET: 'home'})
    for episode in range(2):
        answer = h.caller(Rollout(task, Hold(), None))
        next(h.loop)
        asked = [next(handler.incoming()) for handler in h.ready.values()]
        assert [call.request for call in asked] == [None, None]
        assert list(h.prepare[RESET].incoming()) == []
        for call in asked:
            call.set_result(None)
        next(h.loop)
        next(h.prepare[RESET].incoming()).set_result(None)
        start_ns = (episode + 1) * 1_000_000_000
        h.world.clock.advance_to_ns(start_ns)
        next(h.loop)
        h.world.clock.advance_to_ns(start_ns + 10_000_000)
        next(h.loop)
        next(h.loop)
        next(h.prepare[RESET].incoming()).set_result(None)
        next(h.loop)
        assert answer.result() == {eval_keys.TERMINATED: False}


def _between_episodes(h) -> list[bool]:
    return [value for _, value in h.between_episodes.values]


def test_between_episodes_is_false_from_the_ready_call_of_each_episode_to_the_end_of_its_move_back(ready_harness):
    h = ready_harness
    task = Task('move', 0.01, prepare_args={RESET: 'home'})
    for episode in range(2):
        answer = h.caller(Rollout(task, Hold(), None))
        next(h.loop)
        asked = [next(handler.incoming()) for handler in h.ready.values()]
        assert _between_episodes(h) == [False, True] * episode + [False]
        for call in asked:
            call.set_result(None)
        next(h.loop)
        next(h.prepare[RESET].incoming()).set_result(None)
        start_ns = (episode + 1) * 1_000_000_000
        h.world.clock.advance_to_ns(start_ns)
        next(h.loop)
        h.world.clock.advance_to_ns(start_ns + 10_000_000)
        next(h.loop)
        next(h.loop)
        back = next(h.prepare[RESET].incoming())
        assert _between_episodes(h) == [False, True] * episode + [False]
        back.set_result(None)
        next(h.loop)
        assert answer.result() == {eval_keys.TERMINATED: False}
        assert _between_episodes(h) == [False, True] * (episode + 1)


@pytest.mark.parametrize('ending', ['error', 'stop'])
def test_between_episodes_is_true_again_after_an_episode_that_fails_or_stops(ready_harness, ending):
    h = ready_harness
    answer = h.caller(Rollout(Task('move', None, prepare_args={RESET: 'home'}), Hold(), None))
    next(h.loop)
    for handler in h.ready.values():
        next(handler.incoming()).set_result(None)
    next(h.loop)
    call = next(h.prepare[RESET].incoming())
    if ending == 'error':
        call.set_exception(ValueError('prepare failed'))
        next(h.loop)
    else:
        h.world.request_stop()
        list(h.loop)
    assert answer.done()
    assert _between_episodes(h) == [False, True]


@pytest.mark.parametrize(
    'error',
    [
        pimm.SignalError('camera lost'),
        DeviceFault('camera lost', FaultKind.CAMERA),
        RuntimeError('the arm holds a fault'),
    ],
)
def test_a_device_that_answers_ready_with_an_error_fails_the_ask_and_is_asked_again(ready_harness, error):
    h = ready_harness
    task = Task('move', None, prepare_args={RESET: 'home'})
    refused = h.caller(Rollout(task, Hold(), None))
    next(h.loop)
    next(h.ready[CAMERA].incoming()).set_exception(error)
    next(h.ready[ARM].incoming()).set_result(None)
    next(h.loop)
    with pytest.raises(type(error)) as raised:
        refused.result()
    assert raised.value is error
    assert list(h.prepare[RESET].incoming()) == []
    assert h.dataset.episodes == []

    h.caller(Rollout(task, Hold(), None))
    next(h.loop)
    assert [call.request for handler in h.ready.values() for call in handler.incoming()] == [None, None]


def _record_with_a_recording_only_camera(h: SimpleNamespace, camera: str, ready_error: DeviceFault | None):
    """Run one episode in which ``camera`` answers ready with ``ready_error``, or sends one image and is ready."""
    answer = h.caller(Rollout(Task('record', None), Positions(), h.dataset))
    next(h.loop)
    next(h.ready[ARM].incoming()).set_result(None)
    calls = list(h.ready[camera].incoming())  # after an error, a repair call comes before the call of the ask
    assert calls
    if ready_error is None:
        h.privileged[camera].emit(np.array([7]))
    for call in calls:
        if ready_error is None:
            call.set_result(None)
        else:
            call.set_exception(ready_error)
    next(h.loop)
    h.world.clock.advance_to_ns(h.world.clock.now_ns() + FRAME_NS)
    next(h.loop)
    h.done.emit({eval_keys.SUCCESS: True})
    next(h.loop)
    assert answer.result()[eval_keys.SUCCESS]
    return h.dataset.episodes[-1]


def test_a_recording_only_camera_that_is_not_ready_misses_its_episode_and_records_the_next_after_repair():
    camera = keys.EXTERIOR_IMAGE_2
    faults, fault_ns = (f'{key}.{camera}' for key in (policy_keys.PRIVILEGED_FAULTS, policy_keys.PRIVILEGED_FAULT_NS))
    with _episode_ports(devices=(camera, ARM), privileged=(camera,)) as h:
        h.observation.emit(0)
        lost = DeviceFault('camera lost', FaultKind.CAMERA)
        h.privileged[camera].emit(lost)
        missed = _record_with_a_recording_only_camera(h, camera, lost)
        repaired = _record_with_a_recording_only_camera(h, camera, None)
    assert [name for name, _, _ in missed.records if name == camera] == []
    assert missed.static[faults] == 1
    assert missed.static[fault_ns] > 0
    assert [data.tolist() for name, data, _ in repaired.records if name == camera] == [[7]]
    assert repaired.static[faults] == 0
    assert repaired.static[fault_ns] == 0


def test_an_ask_that_a_device_fails_ends_after_a_recording_only_camera_answers_and_leaves_it_no_open_call():
    camera = keys.EXTERIOR_IMAGE_2
    with _episode_ports(devices=(ARM, camera), privileged=(camera,)) as h:
        refused = h.caller(Rollout(Task('move', None), Hold(), None))
        next(h.loop)
        error = DeviceFault('arm lost', FaultKind.ARM)
        next(h.ready[ARM].incoming()).set_exception(error)
        pending = next(h.ready[camera].incoming())
        next(h.loop)
        assert not refused.done()
        pending.set_exception(DeviceFault('camera lost', FaultKind.CAMERA))
        next(h.loop)
        with pytest.raises(DeviceFault) as raised:
            refused.result()
        assert raised.value is error

        h.caller(Rollout(Task('move', None), Hold(), None))
        next(h.loop)
        assert _ready_calls(h) == {ARM: 1, camera: 1}


def test_an_idle_recording_only_camera_in_error_repairs_and_the_next_episode_records_it():
    camera = keys.EXTERIOR_IMAGE_2
    with _episode_ports(devices=(camera, ARM), privileged=(camera,)) as h:
        h.observation.emit(0)
        h.privileged[camera].emit(DeviceFault('camera lost', FaultKind.CAMERA))
        next(h.loop)
        repair = next(h.ready[camera].incoming())
        next(h.loop)
        assert _ready_calls(h) == {camera: 0, ARM: 0}  # one call at a time
        h.privileged[camera].emit(np.array([1]))
        repair.set_result(None)
        next(h.loop)
        assert _ready_calls(h) == {camera: 0, ARM: 0}

        episode = _record_with_a_recording_only_camera(h, camera, None)
    assert [data.tolist() for name, data, _ in episode.records if name == camera] == [[7]]
    assert episode.static[f'{policy_keys.PRIVILEGED_FAULTS}.{camera}'] == 0


def _ready_calls(h) -> dict[str, int]:
    return {name: len(list(handler.incoming())) for name, handler in h.ready.items()}


def test_an_idle_device_in_error_is_asked_to_be_ready_with_no_ask_until_it_repairs(repair_harness):
    h = repair_harness
    h.device_observations[CAMERA].emit(pimm.SignalError('camera lost'))
    next(h.loop)
    first = next(h.ready[CAMERA].incoming())
    next(h.loop)
    assert _ready_calls(h) == {CAMERA: 0, ARM: 0}  # one call at a time

    first.set_exception(pimm.SignalError('camera did not open'))
    next(h.loop)
    second = next(h.ready[CAMERA].incoming())  # the error stays, so the harness asks again

    h.device_observations[CAMERA].emit(np.array([1]))
    second.set_result(None)
    next(h.loop)
    next(h.loop)
    assert _ready_calls(h) == {CAMERA: 0, ARM: 0}


def test_a_healthy_idle_device_is_not_asked_to_be_ready(repair_harness):
    h = repair_harness
    h.device_observations[CAMERA].emit(np.array([1]))
    for _ in range(3):
        next(h.loop)
    assert _ready_calls(h) == {CAMERA: 0, ARM: 0}


def test_an_idle_error_on_an_observation_with_no_ready_handler_of_its_name_asks_no_device(repair_harness):
    h = repair_harness
    h.device_observations[CAMERA].emit(np.array([1]))
    h.observation.emit(pimm.SignalError('no position'))
    for _ in range(3):
        next(h.loop)
    assert _ready_calls(h) == {CAMERA: 0, ARM: 0}


def test_idle_manual_commands_pass_through(episode_harness):
    h = episode_harness
    h.manual.emit({MOTOR: 3})
    next(h.loop)
    assert h.commands.values == [(0, 3)]


@pytest.mark.parametrize('ending', ['done', 'shutdown', 'failure'])
def test_episode_spans_include_reset_and_recorder_flush(episode_harness, tmp_path, ending):
    h = episode_harness
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-episode'):
        h.caller(Rollout(Task('move', None), Hold(), h.dataset))
        next(h.loop)
        h.world.clock.advance_to_ns(100_000_000)
        if ending == 'failure':
            h.observation.emit(1)
            h.serializer.side_effect = ValueError('failed')
            next(h.loop)
        else:
            if ending == 'shutdown':
                h.world.request_stop()
            else:
                h.done.emit({eval_keys.SUCCESS: True})
            if ending == 'shutdown':
                list(h.loop)
            else:
                next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    episode = next(s for s in spans if s.name == telemetry_keys.SPAN_EPISODE)
    reset = next(s for s in spans if s.name == telemetry_keys.SPAN_RESET)
    assert reset.parent_id == episode.span_id
    assert episode.attrs[telemetry_keys.ATTR_EPISODE_VIRTUAL_S] == pytest.approx(0.1)
    if ending == 'failure':
        assert episode.attrs[telemetry_keys.ATTR_EPISODE_PARTIAL] is True
    else:
        flush = next(s for s in spans if s.name == telemetry_keys.SPAN_RECORD_IO)
        assert flush.parent_id == episode.span_id


class SetsServerMetaOnFirstStep(Hold):
    """Reports static telemetry once it runs, as a remote policy does when its session opens."""

    def run(self, runtime, capabilities: Capabilities):
        obs = yield
        telemetry.set_static('config', {'name': 'hold'})
        telemetry.set_static(policy_keys.SERVER, {policy_keys.TYPE: 'stub', 'stack': [{'name': 'x'}]})
        while True:
            obs = yield Step({}, At(obs[OBS.TIME_NS] + 100_000_000))


class FailsOnCloseAfterServerMeta(SetsServerMetaOnFirstStep):
    def run(self, runtime, capabilities: Capabilities):
        try:
            yield from super().run(runtime, capabilities)
        finally:
            raise RuntimeError('policy cleanup failed')


class Ending(Enum):
    DONE = 'done'
    FAILURE = 'failure'
    CLEANUP_FAILURE = 'cleanup_failure'


@pytest.mark.parametrize('ending', list(Ending))
def test_the_episode_span_names_the_policy_under_its_recorded_keys(episode_harness, tmp_path, ending):
    h = episode_harness
    policy = FailsOnCloseAfterServerMeta() if ending is Ending.CLEANUP_FAILURE else SetsServerMetaOnFirstStep()
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-episode-policy'):
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), policy, h.dataset))
        next(h.loop)
        h.world.clock.advance_to_ns(100_000_000)
        if ending is Ending.FAILURE:
            h.serializer.side_effect = ValueError('failed')
            h.observation.emit(2)
        else:
            h.done.emit({eval_keys.SUCCESS: True})
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    episode = next(s for s in spans if s.name == telemetry_keys.SPAN_EPISODE)
    assert episode.attrs[f'{policy_keys.POLICY_META}.config.name'] == 'hold'
    assert episode.attrs[f'{policy_keys.SERVER_META}.{policy_keys.TYPE}'] == 'stub'
    # A list field stays on the recording only: the span keeps the scalar fields.
    assert f'{policy_keys.SERVER_META}.stack' not in episode.attrs


def test_an_episode_stopped_in_its_reset_still_names_the_policy(episode_harness, tmp_path):
    h = episode_harness
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-episode-policy-reset'):
        h.caller(Rollout(Task('move', None, prepare_args={RESET: 'home'}), Hold(), h.dataset))
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    episode = next(s for s in spans if s.name == telemetry_keys.SPAN_EPISODE)
    assert episode.attrs[f'{policy_keys.POLICY_META}.{policy_keys.TYPE}'] == 'hold'


class HoldWithSchedule(Hold):
    """States the metadata of an inference schedule, as a policy stack with a schedule does."""

    def meta(self):
        return ChunkedSchedule(fps=10, horizon_sec=0.5).meta()


def test_the_episode_span_carries_the_schedule_settings_at_the_call_level(
    episode_harness: SimpleNamespace, tmp_path: Path
):
    h = episode_harness
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-schedule-meta', level=telemetry.Level.CALL):
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), HoldWithSchedule(), h.dataset))
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    episode = next(s for s in spans if s.name == telemetry_keys.SPAN_EPISODE)
    prefix = f'{policy_keys.POLICY_META}.{policy_keys.REQUEST_TIMING}'
    assert episode.attrs[f'{prefix}.reference'] == 'before_end'
    assert episode.attrs[f'{prefix}.seconds'] == 0.0
    assert episode.attrs[f'{policy_keys.POLICY_META}.{policy_keys.LATENCY_ESTIMATE}'] == 0.0
    assert episode.attrs[f'{policy_keys.POLICY_META}.{policy_keys.ACTION_HORIZON_SEC}'] == 0.5


@pytest.mark.parametrize('level', list(telemetry.Level))
def test_the_episode_span_counts_its_late_steps_and_its_slow_encodes_in_the_policy_workers(
    episode_harness, tmp_path, level
):
    h = episode_harness
    encoded = threading.Event()

    def encode_twice() -> None:
        start_ns = time.time_ns()
        telemetry.record_span(telemetry_keys.SPAN_POLICY_ENCODE, start_ns, start_ns + 16_000_000)
        telemetry.record_span(telemetry_keys.SPAN_POLICY_ENCODE, start_ns, start_ns + 15_000_000)
        telemetry.record_span(telemetry_keys.SPAN_POLICY_SUBMIT, start_ns, start_ns + 16_000_000)
        encoded.set()

    class EncodesInAWorker(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            runtime.submit(encode_twice)
            assert encoded.wait(5.0)
            while True:
                obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS] + 10_000_000))

    # The counts need no step spans, so they record at the call level too.
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-episode-counts', level=level):
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), EncodesInAWorker(), None))
        next(h.loop)
        # The steps are due at 10, 23 and 38 ms; each starts 3, 5 and 27 ms late.
        for now_ns in (13_000_000, 28_000_000, 65_000_000):
            h.world.clock.advance_to_ns(now_ns)
            next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    episode = next(s for s in spans if s.name == telemetry_keys.SPAN_EPISODE)
    counts = {k: v for k, v in episode.attrs.items() if k.startswith(('episode.steps_late_', 'episode.encodes'))}
    assert counts == {
        telemetry_keys.ATTR_EPISODE_STEPS_LATE_GE_1MS: 3,
        telemetry_keys.ATTR_EPISODE_STEPS_LATE_GE_2MS: 3,
        telemetry_keys.ATTR_EPISODE_STEPS_LATE_GE_5MS: 2,
        telemetry_keys.ATTR_EPISODE_STEPS_LATE_GE_10MS: 1,
        telemetry_keys.ATTR_EPISODE_STEPS_LATE_GE_20MS: 1,
        telemetry_keys.ATTR_EPISODE_STEPS_LATE_GE_50MS: 0,
        telemetry_keys.ATTR_EPISODE_ENCODES: 2,
        telemetry_keys.ATTR_EPISODE_ENCODES_GT_5MS: 2,
        telemetry_keys.ATTR_EPISODE_ENCODES_GT_10MS: 2,
        telemetry_keys.ATTR_EPISODE_ENCODES_GT_15MS: 1,
        telemetry_keys.ATTR_EPISODE_ENCODES_GT_30MS: 0,
        telemetry_keys.ATTR_EPISODE_ENCODES_GT_60MS: 0,
        telemetry_keys.ATTR_EPISODE_ENCODES_SUM_MS: pytest.approx(31.0),
    }


def test_the_episode_span_counts_an_encode_that_the_policy_submits_before_its_first_step(episode_harness, tmp_path):
    h = episode_harness
    encoded = threading.Event()

    def encode() -> None:
        start_ns = time.time_ns()
        telemetry.record_span(telemetry_keys.SPAN_POLICY_ENCODE, start_ns, start_ns + 1_000_000)
        encoded.set()

    class EncodesAtStart(Policy):
        def run(self, runtime, capabilities: Capabilities):
            runtime.submit(encode)
            assert encoded.wait(5.0)
            obs = yield
            while True:
                obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS] + 10_000_000))

    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-encode-at-start'):
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), EncodesAtStart(), None))
        next(h.loop)
        h.world.clock.advance_to_ns(10_000_000)
        next(h.loop)
        h.done.emit({eval_keys.SUCCESS: True})
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    episode = next(s for s in spans if s.name == telemetry_keys.SPAN_EPISODE)
    assert episode.attrs[telemetry_keys.ATTR_EPISODE_ENCODES] == 1


def test_an_encode_that_outlives_its_episode_does_not_count_for_the_next_episode(episode_harness, tmp_path):
    h = episode_harness
    release, encoded = threading.Event(), threading.Event()

    def encode_when_released() -> None:
        assert release.wait(5.0)
        start_ns = time.time_ns()
        telemetry.record_span(telemetry_keys.SPAN_POLICY_ENCODE, start_ns, start_ns + 1_000_000)
        encoded.set()

    class StartsBackgroundEncode(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            threading.Thread(target=copy_context().run, args=(encode_when_released,)).start()
            while True:
                obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS] + 10_000_000))

    class EveryTenMs(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS] + 10_000_000))

    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-encode-outlives-episode'):
        for start_ns, policy in ((0, StartsBackgroundEncode()), (1_000_000_000, EveryTenMs())):
            h.observation.emit(1)
            h.caller(Rollout(Task('move', None), policy, None))
            h.world.clock.advance_to_ns(start_ns)
            next(h.loop)
            h.world.clock.advance_to_ns(start_ns + 10_000_000)
            next(h.loop)
            if isinstance(policy, EveryTenMs):
                # The worker of the first episode ends while the second episode runs.
                release.set()
                assert encoded.wait(5.0)
            h.done.emit({eval_keys.SUCCESS: True})
            next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    episodes = sorted((s for s in spans if s.name == telemetry_keys.SPAN_EPISODE), key=lambda s: s.start_ns)
    assert [e.attrs[telemetry_keys.ATTR_EPISODE_ENCODES] for e in episodes] == [0, 0]
    assert [e.attrs[telemetry_keys.ATTR_EPISODE_ENCODES_SUM_MS] for e in episodes] == [0.0, 0.0]


def test_each_episode_span_counts_only_its_own_late_steps(episode_harness, tmp_path):
    h = episode_harness

    class EveryTenMs(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS] + 10_000_000))

    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-episode-counts-reset'):
        for start_ns, late_ns in ((0, 25_000_000), (1_000_000_000, 0)):
            h.observation.emit(1)
            h.caller(Rollout(Task('move', None), EveryTenMs(), None))
            h.world.clock.advance_to_ns(start_ns)
            next(h.loop)
            h.world.clock.advance_to_ns(start_ns + 10_000_000 + late_ns)
            next(h.loop)
            h.done.emit({eval_keys.SUCCESS: True})
            next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    episodes = sorted((s for s in spans if s.name == telemetry_keys.SPAN_EPISODE), key=lambda s: s.start_ns)
    assert [e.attrs[telemetry_keys.ATTR_EPISODE_STEPS_LATE_GE_20MS] for e in episodes] == [1, 0]
    assert [e.attrs[telemetry_keys.ATTR_EPISODE_ENCODES] for e in episodes] == [0, 0]


@pytest.mark.parametrize('level', list(telemetry.Level))
def test_the_harness_records_its_step_spans_only_at_the_step_level(episode_harness, tmp_path, level):
    h = episode_harness

    class EveryTenMs(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS] + 10_000_000))

    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-levels', level=level):
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), EveryTenMs(), h.dataset))
        next(h.loop)
        h.world.clock.advance_to_ns(13_000_000)
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    episode = next(s for s in spans if s.name == telemetry_keys.SPAN_EPISODE)
    names = [s.name for s in spans]
    assert telemetry_keys.SPAN_RESET in names
    assert (telemetry_keys.SPAN_HARNESS_STEP in names) is (level is telemetry.Level.STEP)
    record_io = [s for s in spans if s.name == telemetry_keys.SPAN_RECORD_IO]
    if level is telemetry.Level.CALL:
        # The writer opens and closes once per episode; the samples between steps record no span.
        assert len(record_io) == 2
        assert all(s.parent_id == episode.span_id for s in record_io)
    else:
        assert len(record_io) > 2


def test_step_spans_carry_the_step_durations_and_parent_the_policy(episode_harness, tmp_path):
    h = episode_harness

    class EveryTenMs(Policy):
        @telemetry.instrument(profile=telemetry.Level.STEP)
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS] + 10_000_000))

    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-steps'):
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), EveryTenMs(), None))
        next(h.loop)
        h.world.clock.advance_to_ns(13_000_000)
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    episode = next(s for s in spans if s.name == telemetry_keys.SPAN_EPISODE)
    first, second = sorted((s for s in spans if s.name == telemetry_keys.SPAN_HARNESS_STEP), key=lambda s: s.start_ns)
    read_key = telemetry_keys.ATTR_STEP_READ_MS_PREFIX + POSITION
    convert_key = telemetry_keys.ATTR_STEP_CONVERT_MS_PREFIX + POSITION
    durations = (
        telemetry_keys.ATTR_STEP_OBSERVE_MS,
        telemetry_keys.ATTR_STEP_POLICY_MS,
        telemetry_keys.ATTR_STEP_EMIT_MS,
    )
    for step in (first, second):
        assert step.parent_id == episode.span_id
        assert all(step.attrs[key] >= 0 for key in (*durations, read_key))
    assert telemetry_keys.ATTR_STEP_LATE_MS not in first.attrs
    assert second.attrs[telemetry_keys.ATTR_STEP_LATE_MS] == pytest.approx(3.0)
    assert convert_key in first.attrs and convert_key not in second.attrs
    policy_spans = [s for s in spans if s.name == telemetry.component_name(EveryTenMs())]
    assert {s.parent_id for s in policy_spans} == {first.span_id, second.span_id}


@pytest.fixture
def explicit_gc_only():
    """Stop automatic collections, so that only the test's own ``gc.collect`` calls run."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def test_step_spans_carry_the_collections_before_and_inside_the_step(episode_harness, tmp_path, explicit_gc_only):
    h = episode_harness

    class CollectOnThirdCall(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            calls = 0
            while True:
                calls += 1
                if calls == 3:
                    gc.collect(1)
                obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS] + 10_000_000))

    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-step-gc'):
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), CollectOnThirdCall(), None))
        next(h.loop)
        gc.collect()
        h.world.clock.advance_to_ns(10_000_000)
        next(h.loop)
        h.world.clock.advance_to_ns(20_000_000)
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    first, second, third = sorted(
        (s for s in spans if s.name == telemetry_keys.SPAN_HARNESS_STEP), key=lambda s: s.start_ns
    )[:3]
    gc_keys = (
        telemetry_keys.ATTR_STEP_GC_WAIT_MS,
        telemetry_keys.ATTR_STEP_GC_MS,
        telemetry_keys.ATTR_STEP_GC_GENERATION,
    )
    assert not any(key in first.attrs for key in gc_keys)
    assert second.attrs[telemetry_keys.ATTR_STEP_GC_WAIT_MS] > 0
    assert second.attrs[telemetry_keys.ATTR_STEP_GC_MS] == 0
    assert second.attrs[telemetry_keys.ATTR_STEP_GC_GENERATION] == 2
    assert third.attrs[telemetry_keys.ATTR_STEP_GC_WAIT_MS] == 0
    assert third.attrs[telemetry_keys.ATTR_STEP_GC_MS] > 0
    assert third.attrs[telemetry_keys.ATTR_STEP_GC_GENERATION] == 1


class CollectingDataset(MemoryDataset):
    """A dataset whose episode opening runs a full collection."""

    def new_episode(self):
        gc.collect()
        return super().new_episode()


class HoldAfterCollecting(Policy):
    """A policy that runs a full collection before it takes its first observation."""

    def run(self, runtime, capabilities: Capabilities):
        gc.collect()
        obs = yield
        while True:
            obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS] + 10_000_000))


def _first_step_span(tmp_path, h, policy, dataset):
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-first-step-gc'):
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), policy, dataset))
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    return min((s for s in spans if s.name == telemetry_keys.SPAN_HARNESS_STEP), key=lambda s: s.start_ns)


def test_the_first_step_carries_a_collection_that_opening_the_recording_ran(
    episode_harness, tmp_path, explicit_gc_only
):
    first = _first_step_span(tmp_path, episode_harness, Hold(), CollectingDataset())
    assert first.attrs[telemetry_keys.ATTR_STEP_GC_WAIT_MS] > 0
    assert first.attrs[telemetry_keys.ATTR_STEP_GC_GENERATION] == 2


def test_the_first_step_leaves_out_a_collection_that_the_policy_start_ran(episode_harness, tmp_path, explicit_gc_only):
    first = _first_step_span(tmp_path, episode_harness, HoldAfterCollecting(), None)
    assert telemetry_keys.ATTR_STEP_GC_WAIT_MS not in first.attrs


def test_the_harness_counts_collections_only_while_telemetry_records(episode_harness, tmp_path):
    h = episode_harness
    callbacks = list(gc.callbacks)
    h.observation.emit(1)
    h.caller(Rollout(Task('move', None), Hold(), None))
    next(h.loop)
    assert gc.callbacks == callbacks
    h.world.request_stop()
    list(h.loop)


_SLOW_APPEND_SEC = 0.005


class SlowAppendEpisode(MemoryEpisode):
    def append(self, signal_name, data, timestamps):
        time.sleep(_SLOW_APPEND_SEC)
        super().append(signal_name, data, timestamps)


class SlowAppendDataset(MemoryDataset):
    def new_episode(self):
        episode = SlowAppendEpisode()
        self.episodes.append(episode)
        return episode


def test_a_sample_between_steps_writes_no_record_span_and_its_time_goes_on_the_next_step(episode_harness, tmp_path):
    h = episode_harness
    dataset = SlowAppendDataset()
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-record-wait'):
        h.observation.emit(0)
        h.caller(Rollout(Task('sample', None), Positions(), dataset))
        next(h.loop)
        h.world.clock.advance_to_ns(1_000_000)
        h.observation.emit(1)
        next(h.loop)
        h.world.clock.advance_to_ns(100_000_000)
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    assert [data for name, data, _ in dataset.episodes[0].records if name == POSITION] == [0, 1]
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    first, second = sorted((s for s in spans if s.name == telemetry_keys.SPAN_HARNESS_STEP), key=lambda s: s.start_ns)[
        :2
    ]
    records = [s for s in spans if s.name == telemetry_keys.SPAN_RECORD_IO]
    assert not [s for s in records if first.end_ns <= s.start_ns < second.start_ns]
    assert second.attrs[telemetry_keys.ATTR_STEP_RECORD_WAIT_MS] >= _SLOW_APPEND_SEC * 1000


def test_a_step_keeps_the_record_spans_of_its_own_samples_and_carries_no_wait_without_a_sample_before_it(
    episode_harness, tmp_path
):
    h = episode_harness
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-record-in-step'):
        h.observation.emit(0)
        h.caller(Rollout(Task('sample', None), Positions(), h.dataset))
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    step = next(s for s in spans if s.name == telemetry_keys.SPAN_HARNESS_STEP)
    records = [s for s in spans if s.name == telemetry_keys.SPAN_RECORD_IO]
    assert [s for s in records if step.start_ns <= s.start_ns and s.end_ns <= step.end_ns]
    assert telemetry_keys.ATTR_STEP_RECORD_WAIT_MS not in step.attrs


def test_the_harness_stops_counting_collections_when_it_stops(episode_harness, tmp_path):
    h = episode_harness
    callbacks = list(gc.callbacks)
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-gc-callback'):
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), Hold(), None))
        next(h.loop)
        assert len(gc.callbacks) == len(callbacks) + 1
        h.world.request_stop()
        list(h.loop)
    assert gc.callbacks == callbacks


def test_the_timing_report_reads_the_account_of_the_schedule_from_the_episode_span(tmp_path):
    class Move(Policy):
        def run(self, runtime, capabilities: Capabilities):
            return Sequential(TrajectoryPlayer(), ChunkedSchedule(fps=10)).run(
                runtime, capabilities, lambda obs: [{MOTOR: 1}, {MOTOR: 2}]
            )

    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-schedule'):
        with pimm.World(virtual_time=True) as world:
            motion = Motion()
            embodiment = Embodiment(
                descriptor='schedule-test',
                observations={POSITION: Observation(motion.position, None)},
                commands={MOTOR: Command(motion.command, None)},
                prepare_handlers={},
                static_meta={},
                meta_source=None,
                simulated=True,
            )
            harness = Harness(embodiment)
            wire.wire_embodiment(world, harness, embodiment)
            caller = world.pair(harness.perform_task)
            loop = world.start([harness, motion])
            answer = caller(Rollout(Task('move', 0.21), Move(), LocalDatasetWriter(tmp_path / 'dataset')))
            try:
                for _ in range(1000):
                    next(loop)
                    if answer.done():
                        break
                answer.result()
            finally:
                world.request_stop()
                list(loop)
    static = LocalDataset(tmp_path / 'dataset')[0].static
    spans = telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS))
    episode = next(span for span in spans if span.name == telemetry_keys.SPAN_EPISODE)

    def recorded(name: str):
        return static[f'{policy_keys.POLICY_META}.{eval_keys.SCHEDULE}.{name}']

    emitted, dropped = recorded(eval_keys.EMITTED), recorded(eval_keys.DROPPED)
    assert emitted > 0
    timing_report(run_dir=str(tmp_path), gpu_policy_log=None)
    summary = json.loads((tmp_path / 'timing_summary.json').read_text())
    assert summary['waypoints'] == asdict(
        WaypointReport(
            episodes=1,
            scheduled=recorded(eval_keys.SCHEDULED),
            emitted=emitted,
            dropped=dropped,
            dropped_share=dropped / (emitted + dropped),
            mean_late_ms=recorded(eval_keys.LATE_SUM_MS) / emitted,
            max_late_ms=recorded(eval_keys.LATE_MAX_MS),
        )
    )
    for name in (eval_keys.HOLD_SUM_MS, eval_keys.HOLD_MAX_MS):
        assert episode.attrs[f'{policy_keys.POLICY_META}.{eval_keys.SCHEDULE}.{name}'] == recorded(name)
    assert not any(key.startswith(telemetry_keys.ATTR_WAYPOINTS_PREFIX) for key in episode.attrs)


def test_step_reports_signal_ages_at_each_decision_even_on_unchanged_reads(observed_harness: tuple, tmp_path: Path):
    world, _, emitters, _, _, step = observed_harness
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'signal-age'):
        emitters[keys.WRIST_IMAGE].emit(np.zeros(1))
        world.clock.advance_to_ns(10_000_000)
        emitters[POSITION].emit({'': 1, '.extra': 2})
        world.clock.advance_to_ns(30_000_000)
        step()
        world.clock.advance_to_ns(40_000_000)
        step()
    spans = telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS))
    first, second = sorted((s for s in spans if s.name == telemetry_keys.SPAN_HARNESS_STEP), key=lambda s: s.start_ns)
    age = telemetry_keys.ATTR_SIGNAL_AGE_MS_PREFIX
    assert first.attrs[age + keys.WRIST_IMAGE] == 30
    assert first.attrs[age + POSITION] == first.attrs[age + POSITION + '.extra'] == 20
    assert second.attrs[age + keys.WRIST_IMAGE] == 40
    assert second.attrs[age + POSITION] == 30
    assert age + keys.camera_delivery(keys.WRIST_IMAGE) not in first.attrs


@pytest.mark.parametrize(
    'name',
    [
        keys.camera_output(keys.WRIST_IMAGE, keys.DEPTH),
        f'{keys.camera_output(keys.EXTERIOR_IMAGE, keys.DEPTH)}.{keys.DEPTH}',
        keys.IMAGE_PREFIX,
    ],
    ids=['output-of-no-observed-camera', 'three-segments', 'no-camera-name'],
)
def test_a_harness_refuses_an_image_observation_that_is_no_camera_and_no_output_of_an_observed_camera(name: str):
    with pytest.raises(ValueError, match=re.escape(name)):
        with _episode_ports(observed=(keys.EXTERIOR_IMAGE, name)):
            pass


def test_two_observations_that_give_one_key_fail_the_first_step():
    class Move(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield
            while True:
                obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS] + 100_000_000))

    shared = f'{POSITION}.shared'
    with _episode_ports(observed=(shared,)) as h:
        h.observation.emit({'': 1, shared.removeprefix(POSITION): 2})
        h.device_observations[shared].emit(3)
        answer = h.caller(Rollout(Task('move', 2.0), Move(), None))
        with pytest.raises(ValueError, match=re.escape(f"['{shared}']")):
            _until_answered(h, answer)
        assert h.commands.values == []


def test_a_step_span_carries_the_age_of_each_camera_frame_in_two_parts(tmp_path):
    class EveryTenMs(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 10_000_000))

    driver_stamps = pimm.Time(**{CAPTURE_TIME: 5_000, HANDOFF_TIME: 21_005_000})
    with (
        _episode_ports(observed=(keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE)) as h,
        telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-frame-age'),
    ):
        h.device_observations[keys.EXTERIOR_IMAGE].emit(np.zeros(1), time=driver_stamps)
        h.world.clock.advance_to_ns(10_000_000)
        h.device_observations[keys.WRIST_IMAGE].emit(np.zeros(1))
        h.world.clock.advance_to_ns(30_000_000)
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), EveryTenMs(), None))
        next(h.loop)
        h.world.clock.advance_to_ns(40_000_000)
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    first, second = sorted((s for s in spans if s.name == telemetry_keys.SPAN_HARNESS_STEP), key=lambda s: s.start_ns)
    wait, driver = telemetry_keys.ATTR_STEP_FRAME_WAIT_MS_PREFIX, telemetry_keys.ATTR_STEP_FRAME_DRIVER_MS_PREFIX
    assert first.attrs[wait + keys.EXTERIOR_IMAGE] == pytest.approx(30.0)
    assert first.attrs[wait + keys.WRIST_IMAGE] == pytest.approx(20.0)
    # A frame that the step reads again keeps getting older.
    assert second.attrs[wait + keys.EXTERIOR_IMAGE] == pytest.approx(40.0)
    assert first.attrs[driver + keys.EXTERIOR_IMAGE] == second.attrs[driver + keys.EXTERIOR_IMAGE] == 21.0
    # A driver that stamps no capture time gives no driver part.
    assert driver + keys.WRIST_IMAGE not in first.attrs


# An output that no camera of positronic sends, so the tests show that the harness knows no output name.
OTHER_OUTPUT = 'test_output'


def _camera_frame(grab: int) -> CameraFrame:
    """A frame whose primary output, right view and ``OTHER_OUTPUT`` each have a shape of their own and show the number
    of its grab."""
    outputs = {keys.RIGHT_VIEW: np.full((1, 2, 3), grab, np.uint8), OTHER_OUTPUT: np.full((3,), grab, np.uint16)}
    return CameraFrame.lazy_init_outputs(np.full((2, 4, 3), grab, np.uint8), outputs, None)


def test_an_independent_camera_output_keeps_its_delivery_when_only_the_primary_updates():
    primary = keys.EXTERIOR_IMAGE
    right = keys.camera_output(primary, keys.RIGHT_VIEW)
    image = np.zeros((2, 4, 3), dtype=np.uint8)
    with _episode_ports(observed=(primary, right)) as h:
        h.observation.emit(1)
        h.device_observations[primary].emit(image)
        h.device_observations[right].emit(image)
        first = h.harness.read_obs(frozenset(), {})
        h.device_observations[primary].emit(image)
        second = h.harness.read_obs(frozenset(), {})
        h.device_observations[right].emit(image)
        third = h.harness.read_obs(frozenset(), {})
    main_id, right_id = keys.camera_delivery(primary), keys.camera_delivery(right)
    assert first[main_id] < second[main_id] == third[main_id]
    assert first[right_id] == second[right_id] < third[right_id]


def test_each_step_gets_each_output_of_one_grab_of_a_camera_and_the_record_stamps_them_with_one_time():
    class EveryTenMs(Policy):
        def __init__(self) -> None:
            self.observations: list[Obs] = []

        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield
            while True:
                self.observations.append(obs)
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 10_000_000))

    policy = EveryTenMs()
    with _episode_ports(cameras=(keys.EXTERIOR_IMAGE,)) as h:
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), policy, h.dataset))
        # The camera sends two grabs between the reads of the second step, and none before the third.
        for step, grabs in enumerate(([1], [2, 3], [], [4])):
            for grab in grabs:
                h.device_observations[keys.EXTERIOR_IMAGE].emit(_camera_frame(grab))
            h.world.clock.advance_to_ns(step * 10_000_000)
            next(h.loop)
        h.world.request_stop()
        list(h.loop)

    outputs = (keys.RIGHT_VIEW, OTHER_OUTPUT)
    names = (keys.EXTERIOR_IMAGE, *(keys.camera_output(keys.EXTERIOR_IMAGE, output) for output in outputs))
    for obs in policy.observations:
        assert len({obs[keys.camera_delivery(name)] for name in names}) == 1
    grabs = [[obs[name].value for name in names] for obs in policy.observations]
    layout = [((2, 4, 3), np.uint8), ((1, 2, 3), np.uint8), ((3,), np.uint16)]
    assert [[(array.shape, array.dtype) for array in grab] for grab in grabs] == [layout] * 4
    assert [[int(array.flat[0]) for array in grab] for grab in grabs] == [[1] * 3, [3] * 3, [3] * 3, [4] * 3]
    records = h.dataset.episodes[0].records
    primary_times, *output_times = ([ts for signal, _, ts in records if signal == name] for name in names)
    # Each grab that a step reads goes in the record once, with one time for each output.
    assert len(primary_times) == 3 and output_times == [primary_times] * len(outputs)


class KeepsItsArrays(Policy):
    """Keep the position and the camera image of each observation, and give each step its number in one output array
    that it reuses. With ``overwrite``, write zeros into the kept arrays as soon as it has them."""

    def __init__(self, overwrite: bool) -> None:
        self.overwrite = overwrite
        self.kept: list[tuple[np.ndarray, np.ndarray]] = []

    def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
        number = np.zeros(1, np.int64)
        obs = yield
        while True:
            kept = (obs[POSITION].value, obs[keys.EXTERIOR_IMAGE].value)
            self.kept.append(kept)
            if self.overwrite:
                for array in kept:
                    array[...] = 0
            obs = yield Step({}, At(obs[OBS.TIME_NS] + 10_000_000), outputs={'number': number})
            number += 1


def _record_three_steps(policy: KeepsItsArrays, tmp_path: Path) -> Episode:
    """Record an episode of ``policy`` in which step ``i`` reads the position ``i + 1`` and a camera image of the level
    ``60 * (i + 1)``."""
    with _episode_ports(cameras=(keys.EXTERIOR_IMAGE,)) as h:
        answer = h.caller(Rollout(Task('move', None), policy, LocalDatasetWriter(tmp_path)))
        frame = None
        for step in range(3):
            h.observation.emit(np.full(2, step + 1.0))
            frame = CameraFrame.lazy_init_outputs(np.full((16, 16, 3), 60 * (step + 1), np.uint8), {}, frame)
            h.device_observations[keys.EXTERIOR_IMAGE].emit(frame)
            h.world.clock.advance_to_ns(step * 10_000_000)
            next(h.loop)
        h.done.emit({eval_keys.SUCCESS: True})
        next(h.loop)
        assert answer.result()[eval_keys.TERMINATED]
    (episode,) = LocalDataset(tmp_path)
    return episode


def test_the_record_keeps_what_the_rig_sent_when_the_policy_writes_into_its_observation_and_its_output(tmp_path: Path):
    policy = KeepsItsArrays(overwrite=True)

    episode = _record_three_steps(policy, tmp_path)

    assert len(policy.kept) == 3
    np.testing.assert_array_equal(list(episode[POSITION].values()), [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    levels = [float(frame.mean()) for frame in episode[keys.EXTERIOR_IMAGE].values()]
    np.testing.assert_allclose(levels, [60, 120, 180], atol=3)
    assert [int(value[0]) for value in episode[f'{policy_keys.OUTPUT_PREFIX}number'].values()] == [0, 1, 2]


def test_the_recorder_writes_nothing_into_the_arrays_of_an_observation(tmp_path: Path):
    policy = KeepsItsArrays(overwrite=False)

    _record_three_steps(policy, tmp_path)

    assert [(position.tolist(), np.unique(image).tolist()) for position, image in policy.kept] == [
        ([1.0, 1.0], [60]),
        ([2.0, 2.0], [120]),
        ([3.0, 3.0], [180]),
    ]


# Each grab has as many bytes as the frame, so the shared memory pipe takes it and only the layout tells it apart.
@pytest.mark.parametrize(
    'primary, outputs',
    [
        (np.zeros((4, 2, 3), np.uint8), {keys.RIGHT_VIEW: np.zeros((1, 2, 3), np.uint8)}),
        (np.zeros((2, 4, 3), np.uint8), {keys.RIGHT_VIEW: np.zeros((2, 1, 3), np.uint8)}),
        (np.zeros((2, 4, 3), np.uint8), {keys.RIGHT_VIEW: np.zeros((1, 2, 3), np.int8)}),
        (np.zeros((2, 4, 3), np.uint8), {OTHER_OUTPUT: np.zeros((1, 2, 3), np.uint8)}),
    ],
    ids=['primary-shape', 'output-shape', 'output-dtype', 'output-name'],
)
def test_a_camera_frame_refuses_a_grab_whose_outputs_differ_from_its_own_in_a_name_a_shape_or_a_dtype(
    primary: np.ndarray, outputs: dict[str, np.ndarray]
):
    right = np.zeros((1, 2, 3), np.uint8)
    frame = CameraFrame.lazy_init_outputs(np.zeros((2, 4, 3), np.uint8), {keys.RIGHT_VIEW: right}, None)

    with pytest.raises(ValueError, match='layout'):
        CameraFrame.lazy_init_outputs(primary, outputs, frame)


def _frame_counts(episode) -> dict[str, Any]:
    return {k: v for k, v in episode.attrs.items() if k.startswith(('episode.frame_reads', 'episode.frames_driver'))}


@pytest.mark.parametrize('level', list(telemetry.Level))
def test_the_episode_span_counts_each_frame_read_and_the_driver_time_of_each_new_frame(tmp_path, level):
    class EveryTenMs(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 10_000_000))

    with (
        _episode_ports(observed=(keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE)) as h,
        # The counts need no step spans, so they record at the call level too.
        telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-episode-frame-counts', level=level),
    ):
        exterior, wrist = h.device_observations[keys.EXTERIOR_IMAGE], h.device_observations[keys.WRIST_IMAGE]
        exterior.emit(np.zeros(1), time=pimm.Time(**{CAPTURE_TIME: 5_000, HANDOFF_TIME: 21_005_000}))
        h.world.clock.advance_to_ns(10_000_000)
        wrist.emit(np.zeros(1))
        h.world.clock.advance_to_ns(30_000_000)
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), EveryTenMs(), None))
        next(h.loop)
        h.world.clock.advance_to_ns(35_000_000)
        exterior.emit(np.zeros(1), time=pimm.Time(**{CAPTURE_TIME: 0, HANDOFF_TIME: 50_000_000}))
        for now_ns in (40_000_000, 50_000_000):
            h.world.clock.advance_to_ns(now_ns)
            next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    episode = next(s for s in spans if s.name == telemetry_keys.SPAN_EPISODE)
    # The steps at 30, 40 and 50 ms read the exterior frame 30, 5 and 15 ms after its hand-off, and the wrist frame
    # 20, 30 and 40 ms after. The exterior driver hands off one frame in 21 ms and the next one in 50 ms; the wrist
    # driver stamps no capture time.
    assert _frame_counts(episode) == {
        telemetry_keys.ATTR_EPISODE_FRAME_READS: 6,
        telemetry_keys.ATTR_EPISODE_FRAME_READS_WAIT_GE_5MS: 6,
        telemetry_keys.ATTR_EPISODE_FRAME_READS_WAIT_GE_10MS: 5,
        telemetry_keys.ATTR_EPISODE_FRAME_READS_WAIT_GE_20MS: 4,
        telemetry_keys.ATTR_EPISODE_FRAME_READS_WAIT_GE_50MS: 0,
        telemetry_keys.ATTR_EPISODE_FRAME_READS_WAIT_GE_100MS: 0,
        telemetry_keys.ATTR_EPISODE_FRAME_READS_WAIT_SUM_MS: pytest.approx(140.0),
        telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_TIMED: 2,
        telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_GE_10MS: 2,
        telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_GE_20MS: 2,
        telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_GE_50MS: 1,
        telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_GE_100MS: 0,
        telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_GE_200MS: 0,
        telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_SUM_MS: pytest.approx(71.0),
    }


def test_a_frame_that_the_recording_reads_first_counts_its_driver_time_once(tmp_path):
    class EveryHundredMs(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 100_000_000))

    with (
        _episode_ports(observed=(keys.EXTERIOR_IMAGE,)) as h,
        telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-episode-frame-recorded-first'),
    ):
        exterior = h.device_observations[keys.EXTERIOR_IMAGE]
        exterior.emit(np.zeros(1), time=pimm.Time(**{CAPTURE_TIME: 0, HANDOFF_TIME: 30_000_000}))
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), EveryHundredMs(), h.dataset))
        next(h.loop)
        h.world.clock.advance_to_ns(10_000_000)
        exterior.emit(np.zeros(1), time=pimm.Time(**{CAPTURE_TIME: 5_000_000, HANDOFF_TIME: 65_000_000}))
        # The recording reads the new frame between the steps, and the next step reads it again.
        for now_ns in (20_000_000, 100_000_000):
            h.world.clock.advance_to_ns(now_ns)
            next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    episode = next(s for s in spans if s.name == telemetry_keys.SPAN_EPISODE)
    counts = _frame_counts(episode)
    assert counts[telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_TIMED] == 2
    assert counts[telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_SUM_MS] == pytest.approx(90.0)
    assert counts[telemetry_keys.ATTR_EPISODE_FRAME_READS] == 2


@pytest.mark.parametrize('level', list(telemetry.Level))
def test_a_frame_that_the_idle_health_check_reads_first_counts_its_driver_time(tmp_path, level):
    cameras = (keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE)
    with (
        _episode_ports(devices=cameras, observed=cameras) as h,
        telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-episode-frame-idle-read', level=level),
    ):
        # Two cameras can stamp the same capture time; each frame counts.
        for name, handoff_ns in zip(cameras, (40_000_000, 30_000_000), strict=True):
            h.device_observations[name].emit(np.zeros(1), time=pimm.Time(**{CAPTURE_TIME: 0, HANDOFF_TIME: handoff_ns}))
        # The idle loop reads the camera of a device with a ready handler before the episode starts.
        next(h.loop)
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), EndAfter(1), None))
        next(h.loop)
        for handler in h.ready.values():
            next(handler.incoming()).set_result(None)
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    episode = next(s for s in spans if s.name == telemetry_keys.SPAN_EPISODE)
    counts = _frame_counts(episode)
    assert counts[telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_TIMED] == 2
    assert counts[telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_SUM_MS] == pytest.approx(70.0)


def test_the_frame_wait_ends_at_the_read_and_leaves_out_the_conversion(tmp_path):
    with (
        _episode_ports(observed=(keys.EXTERIOR_IMAGE,)) as h,
        telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-frame-wait-conversion'),
    ):

        def slow_conversion(value):
            h.world.clock.advance_to_ns(h.world.clock.now_ns() + 7_000_000)
            return value

        observations = h.embodiment.observations
        observations[keys.EXTERIOR_IMAGE] = replace(observations[keys.EXTERIOR_IMAGE], serializer=slow_conversion)
        h.device_observations[keys.EXTERIOR_IMAGE].emit(np.zeros(1))
        h.world.clock.advance_to_ns(30_000_000)
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), EndAfter(1), None))
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    (step,) = [s for s in spans if s.name == telemetry_keys.SPAN_HARNESS_STEP]
    assert step.attrs[telemetry_keys.ATTR_STEP_FRAME_WAIT_MS_PREFIX + keys.EXTERIOR_IMAGE] == pytest.approx(30.0)


def test_the_step_that_the_policy_ends_records_the_policy_duration(episode_harness, tmp_path):
    h = episode_harness
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-policy-end-step'):
        h.observation.emit(1)
        h.caller(Rollout(Task('move', None), EndAfter(1), None))
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    (step,) = [s for s in spans if s.name == telemetry_keys.SPAN_HARNESS_STEP]
    assert step.attrs[telemetry_keys.ATTR_STEP_POLICY_MS] >= 0
    assert telemetry_keys.ATTR_STEP_EMIT_MS not in step.attrs


def test_a_step_without_an_observation_records_only_the_observe_values(episode_harness, tmp_path):
    h = episode_harness
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-missing-observation'):
        h.caller(Rollout(Task('move', None), Hold(), None))
        next(h.loop)
        h.world.request_stop()
        list(h.loop)
    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    steps = [s for s in spans if s.name == telemetry_keys.SPAN_HARNESS_STEP]
    assert steps
    for step in steps:
        assert telemetry_keys.ATTR_STEP_OBSERVE_MS in step.attrs
        assert telemetry_keys.ATTR_STEP_POLICY_MS not in step.attrs
        assert telemetry_keys.ATTR_STEP_EMIT_MS not in step.attrs


def test_shutdown_drains_work_before_closing_policy_resources(episode_harness):
    h = episode_harness
    started, release = threading.Event(), threading.Event()
    order = []

    class Pending(Policy):
        def run(self, runtime, capabilities: Capabilities):
            def infer():
                started.set()
                assert release.wait(timeout=2)
                order.append('inference finished')

            try:
                obs = yield
                runtime.submit(infer)
                while True:
                    obs = yield Step({}, At(obs[OBS.TIME_NS] + 1_000_000_000))
            finally:
                order.append('policy closed')

    # A real rig can end its episode while a worker is still answering.
    h.embodiment.simulated = False
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('move', None), Pending(), None))
    next(h.loop)
    assert started.wait(timeout=1)
    h.world.request_stop()
    releaser = threading.Timer(0.01, release.set)
    releaser.start()
    try:
        list(h.loop)
    finally:
        release.set()
        releaser.join()
    assert order == ['inference finished', 'policy closed']
    with pytest.raises(pimm.calls.HandlerStopped):
        answer.result()


@pytest.mark.parametrize('record_privileged', [False, True])
def test_rollout_records_commands_and_the_state_they_produce(tmp_path, record_privileged):
    observations = []

    class Move(Policy):
        def run(self, runtime, capabilities: Capabilities):
            def infer(obs):
                observations.append(obs)
                return [{MOTOR: 1}, {MOTOR: 2}]

            return Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)).run(
                runtime, capabilities, infer
            )

    with pimm.World(virtual_time=True) as world:
        motion = Motion()
        embodiment = Embodiment(
            descriptor='recording-test',
            observations={POSITION: Observation(motion.position, None)},
            commands={MOTOR: Command(motion.command, None)},
            prepare_handlers={},
            static_meta={},
            meta_source=None,
            simulated=True,
        )
        harness = Harness(embodiment)
        privileged = {GROUND_TRUTH: motion.position} if record_privileged else {}
        wire.wire_embodiment(world, harness, embodiment, privileged=privileged)
        caller = world.pair(harness.perform_task)
        loop = world.start([harness, motion])
        answer = caller(
            Rollout(Task('move', 0.21, inference_charge=InferenceCharge.ZERO), Move(), LocalDatasetWriter(tmp_path))
        )
        try:
            for _ in range(1000):
                next(loop)
                if answer.done():
                    break
            assert answer.result() == {eval_keys.TERMINATED: False}
        finally:
            world.request_stop()
            list(loop)
    episode = LocalDataset(tmp_path)[0]
    assert isinstance(episode, Episode)
    commands = episode[MOTOR]
    assert list(commands.values()) == [1, 2, 1]
    np.testing.assert_array_equal(np.diff(commands.timestamps(EMITTED_WORLD)), [100_000_000, 100_000_000])
    positions = episode[POSITION]
    np.testing.assert_array_equal(np.diff(positions.timestamps(EMITTED_WORLD)), 2_000_000)
    recorded = dict(zip(positions.timestamps(EMITTED_WORLD), positions.values(), strict=True))
    assert recorded
    assert all(recorded[ns] == value for ns, value in motion.positions if ns in recorded)
    assert 1 in np.diff(list(positions.values()))
    assert 2 in np.diff(list(positions.values()))
    assert observations
    assert all(GROUND_TRUTH not in obs for obs in observations)
    assert (GROUND_TRUTH in episode) == record_privileged
    if record_privileged:
        assert list(episode[GROUND_TRUTH].values()) == list(positions.values())
        assert list(episode[GROUND_TRUTH].timestamps(HARNESS_WORLD)) == list(positions.timestamps(HARNESS_WORLD))
    schedule = f'{policy_keys.POLICY_META}.{eval_keys.SCHEDULE}'
    assert episode.static[f'{schedule}.{eval_keys.SCHEDULED}'] == 4
    assert episode.static[f'{schedule}.{eval_keys.EMITTED}'] == 3
    assert episode.static[f'{schedule}.{eval_keys.DROPPED}'] == 0


SIDE_DEPTH = keys.camera_output(keys.EXTERIOR_IMAGE_2, keys.DEPTH)
SIDE_COLOR_PIXELS = np.full((16, 16, 3), 128, np.uint8)
SIDE_DEPTH_PIXELS = np.arange(256, dtype=np.uint16).reshape(16, 16) * 257


@pytest.mark.parametrize(
    'messages',
    [
        pytest.param(
            {
                keys.EXTERIOR_IMAGE_2: CameraFrame.lazy_init_outputs(
                    SIDE_COLOR_PIXELS, {keys.DEPTH: SIDE_DEPTH_PIXELS}, None
                )
            },
            id='one message',
        ),
        pytest.param(
            {
                keys.EXTERIOR_IMAGE_2: NumpySMAdapter.lazy_init(SIDE_COLOR_PIXELS, None),
                SIDE_DEPTH: NumpySMAdapter.lazy_init(SIDE_DEPTH_PIXELS, None),
            },
            id='two ports',
        ),
        pytest.param({keys.EXTERIOR_IMAGE_2: SIDE_COLOR_PIXELS, SIDE_DEPTH: SIDE_DEPTH_PIXELS}, id='plain arrays'),
    ],
)
def test_a_recording_only_camera_records_its_color_and_exact_depth_and_the_policy_sees_neither(
    tmp_path: Path, messages: dict[str, Any]
):
    policy = Positions()
    with pimm.World(virtual_time=True) as world:
        device = Passive()
        position = pimm.ControlSystemEmitter(device)
        privileged = {name: pimm.ControlSystemEmitter(device) for name in messages}
        embodiment = Embodiment(
            descriptor='recording-test',
            observations={POSITION: Observation(position, None)},
            commands={MOTOR: Command(pimm.FakeReceiver(device), None)},
            prepare_handlers={},
            static_meta={},
            meta_source=None,
            simulated=True,
        )
        harness = Harness(embodiment)
        wire.wire_embodiment(world, harness, embodiment, privileged=privileged)
        caller = world.pair(harness.perform_task)
        done = world.pair(harness.done)
        loop = world.start([harness, device])
        try:
            position.emit(0)
            for name, message in messages.items():
                privileged[name].emit(message)
            answer = caller(Rollout(Task('record', None), policy, LocalDatasetWriter(tmp_path)))
            next(loop)
            done.emit({eval_keys.SUCCESS: True})
            while not answer.done():
                next(loop)
            assert answer.result()[eval_keys.SUCCESS]
        finally:
            world.request_stop()
            list(loop)
    [episode] = LocalDataset(tmp_path)
    [recorded_depth] = episode[SIDE_DEPTH].values()
    assert recorded_depth.dtype == np.uint16
    np.testing.assert_array_equal(recorded_depth, SIDE_DEPTH_PIXELS)
    [recorded_color] = episode[keys.EXTERIOR_IMAGE_2].values()
    assert recorded_color.shape == SIDE_COLOR_PIXELS.shape
    assert policy.observations
    assert all(not name.startswith(keys.IMAGE_PREFIX) for obs in policy.observations for name in obs)


@pytest.mark.parametrize('factor', [None, 1.0])
def test_a_sim_episode_runs_no_faster_than_its_cap_on_the_clock_rate_and_records_the_cap(tmp_path, factor):
    class Hold(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 50_000_000))

    with pimm.World(virtual_time=True) as world:
        motion = Motion()
        embodiment = Embodiment(
            descriptor='pace-test',
            observations={POSITION: Observation(motion.position, None)},
            commands={MOTOR: Command(motion.command, None)},
            prepare_handlers={},
            static_meta={},
            meta_source=None,
            simulated=True,
        )
        harness = Harness(embodiment)
        wire.wire_embodiment(world, harness, embodiment)
        caller = world.pair(harness.perform_task)
        loop = world.start([harness, motion])
        started = time.monotonic()
        answer = caller(Rollout(Task('hold', 0.3), Hold(), LocalDatasetWriter(tmp_path), factor))
        try:
            while not answer.done():
                next(loop)
            elapsed = time.monotonic() - started
            assert answer.result() == {eval_keys.TERMINATED: False}
        finally:
            world.request_stop()
            list(loop)
    static = LocalDataset(tmp_path)[0].static
    if factor is None:
        assert eval_keys.MAX_REAL_TIME_FACTOR not in static
    else:
        assert static[eval_keys.MAX_REAL_TIME_FACTOR] == factor
        assert elapsed >= 0.3


class Ticker(pimm.ControlSystem):
    """Emit a count once per one-second tick."""

    def __init__(self):
        self.count = pimm.ControlSystemEmitter[int](self)

    def run(self, should_stop, clock):
        count = 0
        while not should_stop.value:
            self.count.emit(count)
            count += 1
            yield pimm.Sleep(1.0)


def test_a_capped_sim_paces_each_tick_before_the_policy_steps_at_it(tmp_path):
    steps: list[tuple[int, float]] = []

    class Record(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                steps.append((obs[OBS.TIME_NS], time.monotonic()))
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 1_000_000_000))

    with pimm.World(virtual_time=True) as world:
        ticker = Ticker()
        embodiment = Embodiment(
            descriptor='tick-test',
            observations={POSITION: Observation(ticker.count, None)},
            commands={},
            prepare_handlers={},
            static_meta={},
            meta_source=None,
            simulated=True,
        )
        harness = Harness(embodiment)
        wire.wire_embodiment(world, harness, embodiment)
        caller = world.pair(harness.perform_task)
        loop = world.start([harness, ticker])
        start = time.monotonic()
        answer = caller(Rollout(Task('tick', 3.5), Record(), None, 4.0))
        try:
            while not answer.done():
                next(loop)
            answer.result()
        finally:
            world.request_stop()
            list(loop)
    assert len(steps) >= 3
    # The cap holds each step to a schedule from the episode start. After a late step, the next gap is shorter.
    for clock_ns, wall in steps:
        assert wall - start >= clock_ns / 1e9 / 4.0


@pytest.mark.parametrize('name', [POSITION, MOTOR])
def test_wiring_rejects_privileged_names_shared_with_policy_signals(episode_harness, name):
    h = episode_harness
    privileged = {name: h.embodiment.observations[POSITION].source}
    with pytest.raises(ValueError, match='signal names must be distinct'):
        wire.wire_embodiment(h.world, h.harness, h.embodiment, privileged=privileged)


def test_a_command_without_a_device_records_simulation_timestamps(tmp_path):
    class Move(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS] + 100_000_000))

    timer = Passive()
    embodiment = Embodiment(
        descriptor='no-device',
        observations={},
        commands={MOTOR: Command(pimm.FakeReceiver(timer), None)},
        prepare_handlers={},
        static_meta={},
        meta_source=None,
        simulated=True,
    )
    harness = Harness(embodiment)
    with pimm.World(virtual_time=True) as world:
        wire.wire_embodiment(world, harness, embodiment)
        caller = world.pair(harness.perform_task)
        loop = world.start([harness, timer])
        answer = caller(
            Rollout(Task('move', 0.005, inference_charge=InferenceCharge.ZERO), Move(), LocalDatasetWriter(tmp_path))
        )
        try:
            while not answer.done():
                next(loop)
            answer.result()
        finally:
            world.request_stop()
            list(loop)
    episode = LocalDataset(tmp_path)[0]
    assert episode.static[eval_keys.INFERENCE_CHARGE] == 'none'
    command = episode[MOTOR]
    assert list(command.timestamps(EMITTED_WORLD)) == [0]
    assert set(command.timelines) == {EMITTED_WALL, EMITTED_WORLD, HARNESS_WALL, HARNESS_WORLD, HARNESS_STEP}


def test_policy_completion_resets_the_sampling_deadline(episode_harness):
    h = episode_harness
    h.harness._embodiment = replace(h.embodiment, simulated=False)
    release = threading.Event()
    answers = []
    observations = []

    class Await(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            answers.append(runtime.submit(release.wait))
            while True:
                observations.append(obs[POSITION].value)
                wake = At(obs[OBS.TIME_NS] + 100_000_000)
                if answers[0].done():
                    answers[0].result()
                else:
                    wake |= OnAnswer(answers[0])
                obs = yield Step({}, wake)

    h.observation.emit(0)
    h.caller(Rollout(Task('sample', None), Await(), h.dataset))
    try:
        assert next(h.loop) == pimm.Sleep(0.001)
        h.world.clock.advance_to_ns(800_000)
        h.observation.emit(1)
        release.set()
        cast(_WorkerAnswer, answers[0]).call.result(timeout=5)
        assert next(h.loop) == pimm.Sleep(0.001)
        assert observations == [0, 1]

        h.world.clock.advance_to_ns(1_000_000)
        h.observation.emit(2)
        assert next(h.loop) == pimm.Sleep(0.0008)
        assert h.serializer.call_count == 2

        h.world.clock.advance_to_ns(1_800_000)
        assert next(h.loop) == pimm.Sleep(0.001)
        assert h.serializer.call_count == 3
        assert observations == [0, 1]
        assert [data for name, data, _ in h.dataset.episodes[0].records if name == POSITION] == [0, 1, 2]
    finally:
        release.set()


def test_sampling_records_privileged_data_without_exposing_it_to_the_policy():
    with _episode_ports(privileged=(GROUND_TRUTH,)) as h:
        policy = Positions()
        h.observation.emit(0)
        h.privileged[GROUND_TRUTH].emit(np.array([10]))
        answer = h.caller(Rollout(Task('sample', None), policy, h.dataset))
        h.instruction.emit('sample')
        next(h.loop)
        episode = h.dataset.episodes[0]
        assert [name for name, _, _ in episode.records] == [POSITION, GROUND_TRUTH, eval_keys.INSTRUCTION]

        h.world.clock.advance_to_ns(1_000_000)
        frame = np.array([20])
        h.observation.emit(1)
        h.privileged[GROUND_TRUTH].emit(frame)
        next(h.loop)
        assert policy.seen == [0]
        frame[0] = 99
        h.world.clock.advance_to_ns(100_000_000)
        next(h.loop)
        assert policy.seen == [0, 1]
        assert h.serializer.call_count == 2

        h.world.clock.advance_to_ns(101_000_000)
        h.privileged[GROUND_TRUTH].emit(np.array([30]))
        h.done.emit({eval_keys.SUCCESS: True})
        next(h.loop)
        assert answer.done() and episode.closed
        assert all(GROUND_TRUTH not in obs for obs in policy.observations)
        assert [data for name, data, _ in episode.records if name == POSITION] == [0, 1]
        assert [data.tolist() for name, data, _ in episode.records if name == GROUND_TRUTH] == [[10], [20], [30]]
        for name, _, timestamps in episode.records:
            if name in (POSITION, GROUND_TRUTH):
                assert timestamps[HARNESS_WORLD] == timestamps[RECEIVED_WORLD]
                assert timestamps[HARNESS_WALL] == timestamps[RECEIVED_WALL]


def test_privileged_fault_counts_survive_the_recording_and_reset_each_episode(tmp_path: Path):
    """A camera driver holds one error until it is ready again, so one dropout counts once and lasts the held time."""
    with _episode_ports(privileged=(DEPTH, GROUND_TRUTH)) as h:
        h.observation.emit(0)
        h.privileged[GROUND_TRUTH].emit(np.array([0]))
        for drop_frames in (60, 0):
            path = tmp_path / str(drop_frames)
            answer = h.caller(Rollout(Task('replay', None), Positions(), LocalDatasetWriter(path)))
            h.instruction.emit('replay')
            start = h.world.clock.now_ns()
            for frame in range(120):
                h.world.clock.advance_to_ns(start + frame * FRAME_NS)
                if frame == 30 and drop_frames:
                    h.privileged[DEPTH].emit(DeviceFault('camera lost', FaultKind.CAMERA))
                elif not 30 < frame < 30 + drop_frames:
                    h.privileged[DEPTH].emit(np.full((8, 8), frame, dtype=np.uint16))
                next(h.loop)
            h.done.emit({eval_keys.SUCCESS: True})
            next(h.loop)
            assert answer.result()[eval_keys.SUCCESS]
            [episode] = LocalDataset(path)
            assert len(episode[DEPTH]) == 120 - drop_frames
            assert episode.static[f'{policy_keys.PRIVILEGED_FAULTS}.{DEPTH}'] == min(drop_frames, 1)
            assert episode.static[f'{policy_keys.PRIVILEGED_FAULT_NS}.{DEPTH}'] == drop_frames * FRAME_NS
            assert episode.static[f'{policy_keys.PRIVILEGED_FAULTS}.{GROUND_TRUTH}'] == 0
            assert episode.static[f'{policy_keys.PRIVILEGED_FAULT_NS}.{GROUND_TRUTH}'] == 0


def test_a_silent_recording_only_camera_and_a_healthy_one_give_different_statics():
    """The first camera never sends. The second sends in the first episode only, so the next holds its last image."""
    never, stops, healthy = keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2, keys.WRIST_IMAGE
    frames = 10
    with _episode_ports(privileged=(never, stops, healthy)) as h:
        h.observation.emit(0)
        for expected in ({never: 0, stops: frames, healthy: frames}, {never: 0, stops: 1, healthy: frames}):
            answer = h.caller(Rollout(Task('silent', None), Positions(), h.dataset))
            h.instruction.emit('silent')
            start = h.world.clock.now_ns()
            for frame in range(frames):
                h.world.clock.advance_to_ns(start + frame * FRAME_NS)
                h.privileged[healthy].emit(np.array([frame]))
                if expected[stops] == frames:
                    h.privileged[stops].emit(np.array([frame]))
                next(h.loop)
            h.done.emit({eval_keys.SUCCESS: True})
            next(h.loop)
            assert answer.result()[eval_keys.SUCCESS]
            episode = h.dataset.episodes[-1]
            recorded = [name for name, _, _ in episode.records]
            for camera, samples in expected.items():
                assert episode.static[f'{policy_keys.PRIVILEGED_SAMPLES}.{camera}'] == samples
                assert recorded.count(camera) == samples
                assert episode.static[f'{policy_keys.PRIVILEGED_FAULTS}.{camera}'] == 0
                assert episode.static[f'{policy_keys.PRIVILEGED_FAULT_NS}.{camera}'] == 0


def test_a_privileged_message_that_records_nothing_is_not_counted_as_a_sample():
    """A simulator sends an empty mapping at reset for a task without metrics."""
    with _episode_ports(privileged=(GROUND_TRUTH,)) as h:
        h.observation.emit(0)
        answer = h.caller(Rollout(Task('empty', None), Positions(), h.dataset))
        h.instruction.emit('empty')
        start = h.world.clock.now_ns()
        for frame, value in enumerate(({}, {'.reward': 1.0}, {'.reward': 2.0})):
            h.world.clock.advance_to_ns(start + frame * FRAME_NS)
            h.privileged[GROUND_TRUTH].emit(value)
            next(h.loop)
        h.done.emit({eval_keys.SUCCESS: True})
        next(h.loop)
        assert answer.result()[eval_keys.SUCCESS]
        episode = h.dataset.episodes[-1]
        rewards = [value for name, value, _ in episode.records if name == f'{GROUND_TRUTH}.reward']
        assert rewards == [1.0, 2.0]
        assert episode.static[f'{policy_keys.PRIVILEGED_SAMPLES}.{GROUND_TRUTH}'] == 2


def test_held_privileged_error_counts_once_and_to_the_end_of_each_episode():
    with _episode_ports(privileged=(DEPTH, GROUND_TRUTH)) as h:
        h.observation.emit(0)
        h.privileged[DEPTH].emit(DeviceFault('camera lost', FaultKind.CAMERA))
        h.privileged[GROUND_TRUTH].emit(np.array([7]))
        for index in range(2):
            answer = h.caller(Rollout(Task('held', None), Positions(), h.dataset))
            h.instruction.emit('held')
            start = h.world.clock.now_ns()
            for frame in range(10):
                h.world.clock.advance_to_ns(start + frame * FRAME_NS)
                next(h.loop)
            h.done.emit({eval_keys.SUCCESS: True})
            next(h.loop)
            assert answer.result()[eval_keys.SUCCESS]
            episode = h.dataset.episodes[index]
            assert DEPTH not in [name for name, _, _ in episode.records]
            assert [data.tolist() for name, data, _ in episode.records if name == GROUND_TRUTH] == [[7]]
            assert episode.static[f'{policy_keys.PRIVILEGED_FAULTS}.{DEPTH}'] == 1
            assert episode.static[f'{policy_keys.PRIVILEGED_FAULT_NS}.{DEPTH}'] == 9 * FRAME_NS


def test_the_recorder_skips_a_late_manual_request_and_a_request_without_a_command_time() -> None:
    signal = keys.arm_signal(REQUESTED_JOINTS, 'left')
    with _episode_ports(privileged=(signal, GROUND_TRUTH)) as h:
        h.commands.forward, commands = h.world.local_pipe()
        h.manual.emit({MOTOR: 3})
        next(h.loop)
        manual = pimm.read_updated(commands)
        assert manual is not None and manual.data == 3

        h.observation.emit(0)
        h.privileged[GROUND_TRUTH].emit(42)
        answer = h.caller(Rollout(Task('Wait', None), Hold(), h.dataset))
        next(h.loop)
        h.privileged[signal].emit(3, time=pimm.Time(**{COMMAND_EMITTED_WALL: manual.time[EMITTED_WALL]}))
        h.world.clock.advance_to_ns(1_000_000)
        next(h.loop)
        h.privileged[signal].emit(4)
        h.done.emit({eval_keys.SUCCESS: True})
        next(h.loop)

        assert answer.done() and answer.result()[eval_keys.SUCCESS]
        records = h.dataset.episodes[0].records
        assert all(name != signal for name, _, _ in records)
        assert [data for name, data, _ in records if name == GROUND_TRUTH] == [42]


def test_disabled_recording_does_not_read_privileged_data_or_add_sampling_wakeups():
    with _episode_ports(privileged=(GROUND_TRUTH,)) as h:
        h.harness._embodiment = replace(h.embodiment, simulated=False)
        h.harness.privileged[GROUND_TRUTH].read = Mock(side_effect=AssertionError('unexpected read'))
        h.observation.emit(0)
        h.caller(Rollout(Task('move', None), Hold(), None))
        assert next(h.loop) == pimm.Sleep(0.1)
        assert h.dataset.episodes == []


def test_every_command_is_recorded_when_completions_reenter_at_one_simulated_instant(episode_harness, tmp_path):
    h = episode_harness

    class Chain(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            for value in range(5):
                assert obs[OBS.TICK] == 0
                answer = runtime.submit(lambda: None)
                obs = yield Step({MOTOR: value}, OnAnswer(answer))
                answer.result()
            while True:
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 100_000_000))

    h.observation.emit(0)
    answer = h.caller(
        Rollout(Task('move', None, inference_charge=InferenceCharge.ZERO), Chain(), LocalDatasetWriter(tmp_path))
    )
    next(h.loop)
    assert h.world.clock.now_ns() == 0
    h.done.emit({eval_keys.SUCCESS: True})
    next(h.loop)
    assert answer.result() == {eval_keys.SUCCESS: True, eval_keys.TERMINATED: True}
    episode = LocalDataset(tmp_path)[0]
    commands = episode[MOTOR]
    assert list(commands.values()) == list(range(5))
    assert set(commands.timelines) == {EMITTED_WALL, EMITTED_WORLD, HARNESS_WALL, HARNESS_WORLD, HARNESS_STEP}
    assert list(commands.timestamps(EMITTED_WORLD)) == [0] * 5
    assert np.all(np.diff(commands.timestamps(EMITTED_WALL)) > 0)
    # Each step has its own number, also when the steps have one time.
    assert list(commands.timestamps(HARNESS_STEP)) == [0, 1, 2, 3, 4]
    assert len(episode[POSITION]) == 1


def test_the_processor_guide_labels_commands_in_a_dagger_record_with_an_empty_handback(
    episode_harness: SimpleNamespace, tmp_path: Path
):
    h = episode_harness

    class Manager(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            for commands in ({}, {MOTOR: 42}, {MOTOR: 43}, {}):
                obs = yield Step(commands, At(obs[OBS.TIME_NS] + 5_000_000))

            return PolicyEnd.GIVE_UP

    base = EndAfter(calls=3)
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('move', 2.0), Dagger(base, Manager()), LocalDatasetWriter(tmp_path)))
    assert _until_answered(h, answer)[eval_keys.POLICY_END] == PolicyEnd.COMPLETE
    episode = LocalDataset(tmp_path)[0]
    source = episode[f'policy.{control.CONTROL_SOURCE}']
    assert list(source.values()) == ['base', 'manager', 'manager', 'base']
    assert list(episode[MOTOR].values()) == [1, 42, 43]
    assert source.timestamps(EMITTED_WORLD)[-1] > episode[MOTOR].timestamps(EMITTED_WORLD)[-1]
    guide = Path(dagger_module.__file__).with_name('PROCESSORS.md')
    blocks = re.findall(r'```python\n(.*?)```', guide.read_text(), re.S)
    (example,) = [block for block in blocks if 'step_sources(episode)' in block]
    names = {'episode': episode, 'channel': MOTOR}
    exec(example, names)
    assert names['labels'] == ['base', 'manager', 'manager']
    assert names['base_shadow'] == [2]
    assert names['ends'] == {f'{policy_keys.POLICY_META}.{control.CONTROL_END}.base': PolicyEnd.COMPLETE}


def test_rollout_records_the_outputs_of_both_dagger_children_under_their_roles(episode_harness, tmp_path):
    class Manager(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            obs = yield Step({}, At(obs[OBS.TIME_NS]), outputs={'error': 0.3})
            obs = yield Step({MOTOR: 42}, At(obs[OBS.TIME_NS]), outputs={'error': 0.2})
            obs = yield Step({}, At(obs[OBS.TIME_NS]), outputs={'error': 0.1})
            return PolicyEnd.GIVE_UP

    h = episode_harness
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('move', 2.0), Dagger(EndAfter(calls=5), Manager()), LocalDatasetWriter(tmp_path)))
    assert _until_answered(h, answer)[eval_keys.POLICY_END] == PolicyEnd.GIVE_UP
    episode = LocalDataset(tmp_path)[0]
    assert list(episode['policy.manager.error'].values()) == [0.3, 0.2, 0.1]
    assert list(episode[f'policy.{control.CONTROL_SOURCE}'].values()) == ['base', 'manager', 'base']
    assert list(episode[f'policy.shadow.base.{MOTOR}'].values()) == [2]
    assert list(episode[MOTOR].values()) == [1, 42, 3]
    assert episode.static[f'{policy_keys.POLICY_META}.{control.CONTROL_END}.manager'] == PolicyEnd.GIVE_UP


def test_an_output_that_is_a_mapping_fails_the_step(episode_harness):
    class Nested(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS]), outputs={'plan': {'x': 1}, 'error': 0.1})
            return PolicyEnd.COMPLETE

    h = episode_harness
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('move', 2.0), Nested(), h.dataset))
    with pytest.raises(ValueError, match=r"\['plan'\]"):
        _until_answered(h, answer)
    assert h.commands.values == []


LOG_TIMELINES = {EMITTED_WALL, EMITTED_WORLD, HARNESS_WALL, HARNESS_WORLD, HARNESS_STEP}


def test_a_suspended_harness_does_not_capture_records_from_its_caller(episode_harness: Any):
    h = episode_harness
    h.observation.emit(1)
    outer = Mock(spec=telemetry.Recorder)
    with telemetry.records_to(outer):
        answer = h.caller(Rollout(Task('record', 1.0), EndAfter(calls=2), h.dataset))
        next(h.loop)
        telemetry.append('outside', 1)
        telemetry.set_static('outside', 2)
        _until_answered(h, answer)
    outer.append.assert_called_once_with('outside', 1)
    outer.set_static.assert_called_once_with('outside', 2)
    assert f'{policy_keys.POLICY_META}.outside' not in h.dataset.episodes[0].static
    assert all(name != f'{policy_keys.LOG_PREFIX}outside' for name, _, _ in h.dataset.episodes[0].records)


def test_a_run_and_its_submitted_function_record_series_with_the_timelines_of_an_output(episode_harness, tmp_path):
    class Record(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            telemetry.append('plan', {'id': 1, 'chunk': np.ones(3)})
            runtime.submit(telemetry.append, 'call.answer', b'\x01\x02')
            obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS] + 1_000_000))
            obs = yield Step({MOTOR: 2}, At(obs[OBS.TIME_NS] + 1_000_000))
            return PolicyEnd.COMPLETE

    h = episode_harness
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('record', 2.0), Record(), LocalDatasetWriter(tmp_path)))
    assert _until_answered(h, answer)[eval_keys.POLICY_END] == PolicyEnd.COMPLETE
    episode = LocalDataset(tmp_path)[0]
    assert list(episode[f'{policy_keys.LOG_PREFIX}plan.id'].values()) == [1]
    np.testing.assert_array_equal(episode[f'{policy_keys.LOG_PREFIX}plan.chunk'][0][0], np.ones(3))
    assert list(episode[f'{policy_keys.LOG_PREFIX}call.answer'].values()) == [b'\x01\x02']
    plan = episode[f'{policy_keys.LOG_PREFIX}plan.id']
    assert set(plan.timelines) == LOG_TIMELINES
    assert list(plan.timestamps(HARNESS_STEP)) == [0]
    assert list(plan.timestamps(HARNESS_WORLD)) == list(plan.timestamps(EMITTED_WORLD))
    assert episode.static[f'{policy_keys.LOG_META}.{policy_keys.LOG_VERSION}'] == 1
    assert episode.static[f'{policy_keys.LOG_META}.{policy_keys.LOG_DROPPED}'] == {}
    assert episode.static[f'{policy_keys.LOG_META}.{policy_keys.LOG_REJECTED}'] == {}


def test_a_logged_array_in_another_byte_order_is_recorded_with_its_values(episode_harness, tmp_path):
    class Record(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            telemetry.append('vector', np.array([1.5, -2.0], dtype='>f8'))
            obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS] + 1_000_000))
            return PolicyEnd.COMPLETE

    h = episode_harness
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('record', 2.0), Record(), LocalDatasetWriter(tmp_path)))
    assert _until_answered(h, answer)[eval_keys.POLICY_END] == PolicyEnd.COMPLETE
    episode = LocalDataset(tmp_path)[0]
    np.testing.assert_array_equal(episode[f'{policy_keys.LOG_PREFIX}vector'][0][0], [1.5, -2.0])
    assert episode.static[f'{policy_keys.LOG_META}.{policy_keys.LOG_REJECTED}'] == {}


def test_a_logged_value_that_the_recording_refuses_is_counted_and_the_episode_goes_on(episode_harness, tmp_path):
    class Record(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            telemetry.append('chunk', np.zeros(3))
            telemetry.append('chunk', np.zeros(4))
            telemetry.append('frame', np.zeros((4, 4, 3), dtype=np.uint8))
            telemetry.append('latency', 1.0)
            telemetry.append('latency', np.zeros(3))
            telemetry.append('inference/latency', 1.0)
            obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS] + 1_000_000))
            return PolicyEnd.COMPLETE

    h = episode_harness
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('record', 2.0), Record(), LocalDatasetWriter(tmp_path)))
    assert _until_answered(h, answer)[eval_keys.POLICY_END] == PolicyEnd.COMPLETE
    episode = LocalDataset(tmp_path)[0]
    assert len(episode[f'{policy_keys.LOG_PREFIX}chunk']) == 1
    assert list(episode[f'{policy_keys.LOG_PREFIX}latency'].values()) == [1.0]
    assert episode.static[f'{policy_keys.LOG_META}.{policy_keys.LOG_REJECTED}'] == {
        'chunk': 1,
        'frame': 1,
        'latency': 1,
        'inference/latency': 1,
    }
    assert list(episode[MOTOR].values()) == [1]


def test_an_invalid_lossless_value_from_a_worker_fails_the_recording(episode_harness: Any):
    def record():
        telemetry.append('labels', {'bad': object()}, lossless=True)

    class Record(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield
            runtime.submit(record)
            obs = yield Step({}, At(obs[OBS.TIME_NS] + 1_000_000))
            return PolicyEnd.COMPLETE

    h = episode_harness
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('record', 2.0), Record(), h.dataset))
    with pytest.raises(ValueError, match=r'labels.bad'):
        _until_answered(h, answer)
    assert h.dataset.episodes[0].aborted


def test_a_writer_refusal_aborts_the_episode_for_a_lossless_series(episode_harness: Any, tmp_path: Path):
    class Record(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield
            telemetry.append('chunk', np.zeros(3), lossless=True)
            telemetry.append('chunk', np.zeros(4), lossless=True)
            obs = yield Step({}, At(obs[OBS.TIME_NS] + 1_000_000))
            return PolicyEnd.COMPLETE

    h = episode_harness
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('record', 2.0), Record(), LocalDatasetWriter(tmp_path)))
    with pytest.raises(ValueError, match='expected shape'):
        _until_answered(h, answer)
    assert len(LocalDataset(tmp_path)) == 0


def test_each_loop_pass_moves_logged_values_within_its_budget_and_the_episode_end_moves_the_rest(
    episode_harness, monkeypatch
):
    class Record(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            count = 0
            while True:
                count += 1
                telemetry.append('count', count)
                with telemetry.scope('source'):
                    telemetry.append('label', count, lossless=True)
                obs = yield Step({MOTOR: count}, At(obs[OBS.TIME_NS] + 5_000_000))

    h = episode_harness
    h.observation.emit(10)
    answer = h.caller(Rollout(Task('record', 0.012), Record(), h.dataset))

    def logged():
        return [data for name, data, _ in h.dataset.episodes[0].records if name == f'{policy_keys.LOG_PREFIX}count']

    next(h.loop)
    assert logged() == [1]
    monkeypatch.setattr(harness_module, 'LOG_DRAIN_BUDGET_NS', 0)
    h.world.clock.advance_to_ns(5_000_000)
    next(h.loop)
    assert [value for _, value in h.commands.values] == [1, 2]
    assert logged() == [1]
    labels = [
        (value, stamp[HARNESS_STEP])
        for name, value, stamp in h.dataset.episodes[0].records
        if name == f'{policy_keys.LOG_PREFIX}source.label'
    ]
    assert labels == [(1, 0), (2, 1)]
    _until_answered(h, answer)
    assert logged() == list(range(1, len(h.commands.values) + 1))
    assert h.dataset.episodes[0].static[f'{policy_keys.LOG_META}.{policy_keys.LOG_DROPPED}'] == {}


@pytest.mark.parametrize('name', [policy_keys.LOG, f'{policy_keys.LOG}.plan'])
def test_an_output_named_for_the_policy_log_fails_the_step(episode_harness, name):
    class Shadow(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS]), outputs={name: 1})
            return PolicyEnd.COMPLETE

    h = episode_harness
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('move', 2.0), Shadow(), h.dataset))
    with pytest.raises(ValueError, match=re.escape(f"['{name}']")):
        _until_answered(h, answer)
    assert h.commands.values == []


def test_a_dagger_source_records_its_log_series_under_its_name(episode_harness, tmp_path):
    class Manager(Policy):
        def run(self, runtime, capabilities: Capabilities):
            telemetry.append('started', True)
            yield
            telemetry.append('plan.id', 7)
            telemetry.set_static(policy_keys.SKIPPED_SAMPLES, 3)
            answer = runtime.submit(telemetry.append, 'worker', 8)
            while not answer.done():
                yield Step({}, OnAnswer(answer))
            answer.result()
            return PolicyEnd.GIVE_UP

    h = episode_harness
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('move', 2.0), Dagger(EndAfter(calls=5), Manager()), LocalDatasetWriter(tmp_path)))
    assert _until_answered(h, answer)[eval_keys.POLICY_END] == PolicyEnd.GIVE_UP
    episode = LocalDataset(tmp_path)[0]
    assert episode.static[f'{policy_keys.POLICY_META}.{MANAGER}.{policy_keys.SKIPPED_SAMPLES}'] == 3
    prefix = f'{policy_keys.LOG_PREFIX}{MANAGER}.'
    assert list(episode[f'{prefix}started'].values()) == [True]
    assert list(episode[f'{prefix}plan.id'].values()) == [7]
    assert list(episode[f'{prefix}worker'].values()) == [8]


def test_output_and_command_can_share_a_local_name(episode_harness, tmp_path):
    class Move(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            obs = yield Step({MOTOR: 1}, At(obs[OBS.TIME_NS]), outputs={MOTOR: 7})
            return PolicyEnd.COMPLETE

    h = episode_harness
    h.observation.emit(1)
    answer = h.caller(Rollout(Task('move', 2.0), Move(), LocalDatasetWriter(tmp_path)))
    assert _until_answered(h, answer)[eval_keys.POLICY_END] == PolicyEnd.COMPLETE
    episode = LocalDataset(tmp_path)[0]
    assert list(episode[MOTOR].values()) == [1]
    assert list(episode[f'policy.{MOTOR}'].values()) == [7]


def test_recorded_observations_cannot_use_the_policy_prefix():
    with _episode_ports(observed=('policy.error',)) as h:
        h.observation.emit(1)
        h.device_observations['policy.error'].emit(1)
        answer = h.caller(Rollout(Task('move', 2.0), EndAfter(1), h.dataset))
        with pytest.raises(ValueError, match=r'policy\.error'):
            _until_answered(h, answer)


def test_inputs_are_written_before_the_policy_and_commands_after_emission(episode_harness):
    h = episode_harness
    commands = np.array([0])
    calls = []

    class Move(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                inputs = [record for record in h.dataset.episodes[0].records if record[0] != eval_keys.INSTRUCTION]
                assert inputs[-1][0] == POSITION
                assert inputs[-1][1][0] == obs[POSITION].value[0]
                commands[0] += 1
                calls.append(obs)
                obs = yield Step({MOTOR: commands}, At(obs[OBS.TIME_NS] + 5_000_000))

    frame = np.array([10])
    h.observation.emit(frame)
    answer = h.caller(Rollout(Task('move', None), Move(), h.dataset))
    h.instruction.emit('move')
    next(h.loop)
    episode = h.dataset.episodes[0]
    append = episode.append

    def check_delivery(name, value, timestamps):
        if name == MOTOR:
            np.testing.assert_array_equal(h.commands.values[-1][1], value)
        append(name, value, timestamps)

    episode.append = check_delivery
    frame[0] = 20
    h.world.clock.advance_to_ns(5_000_000)
    h.observation.emit(frame)
    next(h.loop)
    assert not answer.done()
    assert [data for name, data, _ in episode.records if name == eval_keys.INSTRUCTION] == ['move']
    inputs_and_commands = [data.tolist() for name, data, _ in episode.records if name != eval_keys.INSTRUCTION]
    assert inputs_and_commands == [[10], [1], [20], [2]]
    steps = [(data.tolist(), ts[HARNESS_STEP]) for name, data, ts in episode.records if name in (POSITION, MOTOR)]
    assert steps == [([10], 0), ([1], 0), ([20], 1), ([2], 1)]
    for name, _, ts in episode.records:
        expected = {EMITTED_WALL, EMITTED_WORLD, HARNESS_WALL, HARNESS_WORLD, HARNESS_STEP}
        if name == POSITION:
            expected |= {RECEIVED_WALL, RECEIVED_WORLD}
            assert ts[HARNESS_WORLD] == ts[RECEIVED_WORLD]
            assert ts[HARNESS_WALL] == ts[RECEIVED_WALL]
        else:
            assert ts[HARNESS_WORLD] == ts[EMITTED_WORLD]
            assert ts[HARNESS_WALL] == ts[EMITTED_WALL]
        assert set(ts) == expected


def test_an_input_that_the_harness_reads_between_two_steps_goes_with_the_next_step(episode_harness):
    h = episode_harness
    calls = []

    class Move(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                calls.append(obs[POSITION])
                obs = yield Step({MOTOR: len(calls)}, At(obs[OBS.TIME_NS] + 5_000_000))

    h.observation.emit(10)
    answer = h.caller(Rollout(Task('move', None), Move(), h.dataset))
    next(h.loop)
    h.world.clock.advance_to_ns(1_000_000)
    h.observation.emit(20)
    h.world.clock.advance_to_ns(2_000_000)
    next(h.loop)
    h.world.clock.advance_to_ns(5_000_000)
    next(h.loop)
    assert not answer.done()
    assert calls == [Sample(10, 0, 0), Sample(20, 1_000_000, 2_000_000)]
    records = h.dataset.episodes[0].records
    positions = [(data, ts[HARNESS_WORLD], ts[HARNESS_STEP]) for name, data, ts in records if name == POSITION]
    assert positions == [(10, 0, 0), (20, 2_000_000, 1)]
    commands = [(ts[HARNESS_WORLD], ts[HARNESS_STEP]) for name, _, ts in records if name == MOTOR]
    assert commands == [(0, 0), (5_000_000, 1)]


def test_a_step_records_each_output_once_before_its_commands_with_the_number_of_the_step(episode_harness):
    h = episode_harness

    class Report(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            count = 0
            while True:
                count += 1
                obs = yield Step({MOTOR: count}, At(obs[OBS.TIME_NS] + 5_000_000), outputs={'probe.count': count})

    h.observation.emit(10)
    answer = h.caller(Rollout(Task('report', None), Report(), h.dataset))
    next(h.loop)
    h.world.clock.advance_to_ns(5_000_000)
    next(h.loop)
    assert not answer.done()
    records = [record for record in h.dataset.episodes[0].records if record[0] != eval_keys.INSTRUCTION]
    names = [name for name, _, _ in records]
    count = 'policy.probe.count'
    assert names == [POSITION, count, MOTOR, count, MOTOR]
    counts = [(data, ts[HARNESS_STEP], ts[HARNESS_WORLD]) for name, data, ts in records if name == count]
    assert counts == [(1, 0, 0), (2, 1, 5_000_000)]
    command_walls = [ts[EMITTED_WALL] for name, _, ts in records if name == MOTOR]
    count_walls = [ts[EMITTED_WALL] for name, _, ts in records if name == count]
    assert all(output <= command for output, command in zip(count_walls, command_walls, strict=True))
    for name, _, ts in records:
        if name.startswith('policy.'):
            assert set(ts) == {EMITTED_WALL, EMITTED_WORLD, HARNESS_WALL, HARNESS_WORLD, HARNESS_STEP}
            assert ts[HARNESS_WORLD] == ts[EMITTED_WORLD]


@pytest.mark.parametrize('name', ['probe.fault', eval_keys.NAMESPACE], ids=['other_namespace', 'the_namespace'])
def test_a_done_payload_that_names_an_item_outside_the_trial_namespace_fails_the_episode(episode_harness, name):
    h = episode_harness

    class Wait(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 100_000_000))

    h.observation.emit(1)
    answer = h.caller(Rollout(Task('test', None), Wait(), h.dataset))
    next(h.loop)
    h.done.emit({eval_keys.SUCCESS: True, name: 'stuck'})
    h.world.clock.advance_to_ns(1_000_000)
    next(h.loop)
    with pytest.raises(ValueError, match=re.escape(f"['{name}']")):
        answer.result()


def test_recorded_arrays_do_not_change_when_the_policy_mutates_inputs(episode_harness, tmp_path):
    h = episode_harness
    observations = []

    class Normalize(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                observations.append(obs[POSITION].value)
                obs[POSITION].value[:] = 99
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 5_000_000))

    frame = np.array([10])
    h.observation.emit(frame)
    answer = h.caller(Rollout(Task('move', None), Normalize(), LocalDatasetWriter(tmp_path)))
    next(h.loop)
    frame[:] = 20
    h.world.clock.advance_to_ns(5_000_000)
    h.observation.emit(frame)
    next(h.loop)
    h.done.emit({eval_keys.SUCCESS: True})
    next(h.loop)
    assert answer.result()[eval_keys.TERMINATED]
    np.testing.assert_array_equal(observations, [[99], [99]])
    np.testing.assert_array_equal(LocalDataset(tmp_path)[0][POSITION].values(), [[10], [20]])


@pytest.mark.parametrize('name', [POSITION, GROUND_TRUTH])
def test_a_held_input_records_once_at_the_read_and_keeps_its_receipt_times(name):
    with _episode_ports(privileged=(GROUND_TRUTH,)) as h:
        emitter, receiver = (
            (h.privileged[name], h.harness.privileged[name])
            if name == GROUND_TRUTH
            else (h.observation, h.harness.observations[name])
        )
        emitter.emit(1)
        h.world.clock.advance_to_ns(1_000_000)
        message = receiver.read()
        assert message is not None
        original_time = message.time
        h.world.clock.advance_to_ns(2_000_000)
        h.caller(Rollout(Task('move', None), Hold(), h.dataset))
        wall_before_ns = time.monotonic_ns()
        next(h.loop)
        wall_after_ns = time.monotonic_ns()
        h.world.clock.advance_to_ns(3_000_000)
        next(h.loop)
        records = [record for record in h.dataset.episodes[0].records if record[0] == name]
        assert len(records) == 1
        _, _, timestamps = records[0]
        assert timestamps[HARNESS_WORLD] == 2_000_000
        assert wall_before_ns <= timestamps[HARNESS_WALL] <= wall_after_ns
        assert timestamps[RECEIVED_WORLD] == original_time[RECEIVED_WORLD] == 1_000_000
        assert timestamps[RECEIVED_WALL] == original_time[RECEIVED_WALL]
        assert message.time is original_time
        assert not {HARNESS_WORLD, HARNESS_WALL, HARNESS_STEP} & set(message.time)


@pytest.mark.parametrize('timeline', [HARNESS_WORLD, HARNESS_WALL, HARNESS_STEP])
def test_producer_cannot_overwrite_harness_recording_timestamps(episode_harness, timeline):
    h = episode_harness
    h.observation.emit(1, time=pimm.Time(**{timeline: 123}))
    answer = h.caller(Rollout(Task('move', None), Hold(), h.dataset))
    next(h.loop)
    with pytest.raises(TypeError, match=timeline):
        answer.result()
    assert h.dataset.episodes[0].aborted


@pytest.mark.parametrize('failure', ['append', 'metadata', 'close'])
def test_writer_failure_reaches_the_episode_caller(episode_harness, failure, monkeypatch):
    h = episode_harness
    if failure == 'close':
        monkeypatch.setattr(MemoryEpisode, '__exit__', Mock(side_effect=OSError('disk failed')))
    h.observation.emit(0)
    answer = h.caller(Rollout(Task('fail', None), Hold(), h.dataset))
    next(h.loop)
    episode = h.dataset.episodes[0]
    if failure == 'append':
        episode.append = Mock(side_effect=OSError('disk failed'))
        h.world.clock.advance_to_ns(1_000_000)
        h.observation.emit(1)
    else:
        if failure == 'metadata':
            episode.set_static = Mock(side_effect=OSError('disk failed'))
        h.done.emit({eval_keys.SUCCESS: True})
    next(h.loop)
    with pytest.raises(OSError, match='disk failed'):
        answer.result()
    if failure != 'close':
        assert episode.closed and episode.aborted
    assert h.deadlines.values[-1][1] is None


def test_cartesian_delta_wire_roundtrip():
    delta = Transform3D(np.array([0.01, -0.02, 0.03]), Rotation.from_rotvec(np.array([0.0, 0.1, 0.0])))
    frame = Transform3D(np.array([0.0, 0.0, 0.1]), Rotation.from_rotvec(np.array([0.0, 0.0, 0.5])))
    wire = to_wire(CartesianDelta(delta=delta, frame=frame))
    assert wire['type'] == 'cartesian_delta'
    out = from_wire(wire)
    assert isinstance(out, CartesianDelta)
    np.testing.assert_allclose(out.delta.translation, delta.translation)
    np.testing.assert_allclose(out.delta.rotation.as_quat, delta.rotation.as_quat, atol=1e-9)
    np.testing.assert_allclose(out.frame.translation, frame.translation)
    np.testing.assert_allclose(out.frame.rotation.as_quat, frame.rotation.as_quat, atol=1e-9)


def test_cartesian_delta_without_a_frame_is_rejected():
    """A delta means nothing without the frame it is expressed in, so the payload has to carry one."""
    delta = Transform3D(np.array([0.01, -0.02, 0.03]), Rotation.from_rotvec(np.array([0.0, 0.1, 0.0])))
    wire = to_wire(CartesianDelta(delta=delta))
    del wire['frame']
    with pytest.raises(KeyError):
        from_wire(wire)


def test_cartesian_delta_applies_in_world_frame():
    current = Transform3D(np.array([0.5, 0.1, 0.3]), Rotation.from_rotvec(np.array([0.2, 0.1, 0.4])))
    delta = Transform3D(np.array([0.02, -0.01, 0.05]), Rotation.from_rotvec(np.array([0.1, 0.0, 0.0])))
    target = CartesianDelta(delta).apply(current)
    # World frame: translation adds directly (not rotated by current, as Transform3D.__mul__ would) and the
    # rotation left-multiplies.
    np.testing.assert_allclose(target.translation, current.translation + delta.translation)
    np.testing.assert_allclose(target.rotation.as_quat, (delta.rotation * current.rotation).as_quat, atol=1e-12)
    assert not np.allclose(target.translation, (current * delta).translation)  # guards against body-frame compose


@pytest.mark.parametrize('status', list(RobotStatus))
def test_robot_state_serializer_emits_the_status_beside_the_pose(status):
    state = make_robot_state([0.1, 0.2, 0.3], [0.4, 0.5, 0.6], status=status)
    serialized = Serializers.robot_state(state)
    assert {suffix for suffix, value in serialized.items() if value is not None} == {
        keys.STATUS_SUFFIX,
        keys.JOINTS_SUFFIX,
        keys.JOINT_VEL_SUFFIX,
        keys.EE_POSE_SUFFIX,
    }
    assert serialized[keys.STATUS_SUFFIX] is status


def run_robot_rollout(policy, static_meta=None, robot_meta=None, *, arm_meta=None, ticks=1, commands=None, writer=None):
    """Run one episode of ``policy`` for ``ticks`` world ticks on a robot embodiment that reports the poses
    ``static_meta`` states, and whose arm publishes ``robot_meta`` and ``arm_meta`` and stands at ``[0.1, 0.2, 0.3]``.
    Append each robot command the rig gets to ``commands``. ``writer`` records the episode."""
    with pimm.World(virtual_time=True) as world:
        device = Passive()
        state_out = pimm.ControlSystemEmitter(device)
        arm_meta_out = pimm.ControlSystemEmitter(device)
        embodiment = Embodiment(
            descriptor='robot',
            observations={keys.ROBOT_STATE: Observation(state_out, Serializers.robot_state, Serializers.ARM_STATE)},
            commands={
                keys.ROBOT_COMMAND: Command(pimm.FakeReceiver(device), Serializers.robot_command),
                keys.TARGET_GRIP: Command(pimm.FakeReceiver(device), None),
            },
            prepare_handlers={},
            static_meta=dict(ROBOT_STATIC_META if static_meta is None else static_meta),
            meta_source=None,
            arm_meta_sources={keys.JOINTS: arm_meta_out},
            simulated=True,
        )
        harness = Harness(embodiment)
        wire.wire_embodiment(world, harness, embodiment)
        if robot_meta is not None:
            meta_out, meta_in = world.local_pipe()
            harness.robot_meta_in._bind(meta_in)
            meta_out.emit(robot_meta)
        received = Trace(world.clock)
        harness.commands[keys.ROBOT_COMMAND]._bind(received, clock=world.clock)
        caller = world.pair(harness.perform_task)
        done = world.pair(harness.done)
        loop = world.start([harness, device])
        try:
            state_out.emit(make_robot_state([0.1, 0.2, 0.3], [0.4, 0.5, 0.6]))
            if arm_meta is not None:
                arm_meta_out.emit(arm_meta)
            answer = caller(Rollout(Task('move', None, inference_charge=InferenceCharge.ZERO), policy, writer))
            for _ in range(ticks):
                next(loop)
            done.emit({eval_keys.SUCCESS: True})
            while not answer.done():
                next(loop)
            if commands is not None:
                commands.extend(command for _, command in received.values)
            return answer
        finally:
            world.request_stop()
            list(loop)


BOX = {
    roboarm_keys.BOUNDS_HASH: 'deadbeefdeadbeef',
    roboarm_keys.BOUNDS_BASE_POSE: np.eye(4).tolist(),
    roboarm_keys.BOUNDS_SIDES: [
        {
            roboarm_keys.SIDE_NAME: 'desk',
            roboarm_keys.SIDE_KIND: 'surface',
            roboarm_keys.SIDE_NORMAL: [0.0, 0.0, 1.0],
            roboarm_keys.SIDE_OFFSET: -0.015,
            roboarm_keys.SIDE_PAD_ALLOWANCE: 0.004,
            roboarm_keys.SIDE_RIGID_ALLOWANCE: -0.01,
        }
    ],
}


def test_the_box_of_the_arm_meta_is_in_the_static_meta_of_the_recorded_episode_under_its_joint_signal(tmp_path):
    policy = StubPolicy(command=JointPosition(positions=np.zeros(7)))
    arm_meta = {roboarm_keys.WORKSPACE_BOUNDS: BOX}
    answer = run_robot_rollout(
        policy, robot_meta=bundled_franka_model(), arm_meta=arm_meta, writer=LocalDatasetWriter(tmp_path)
    )

    assert answer.result()[eval_keys.TERMINATED] is True
    [episode] = LocalDataset(tmp_path)
    assert episode.static[roboarm_keys.WORKSPACE_BOUNDS] == {keys.JOINTS: BOX}


def test_an_empty_arm_meta_records_no_box(tmp_path):
    policy = StubPolicy(command=JointPosition(positions=np.zeros(7)))
    answer = run_robot_rollout(
        policy, robot_meta=bundled_franka_model(), arm_meta={}, writer=LocalDatasetWriter(tmp_path)
    )

    assert answer.result()[eval_keys.TERMINATED] is True
    [episode] = LocalDataset(tmp_path)
    assert roboarm_keys.WORKSPACE_BOUNDS not in episode.static


def test_a_codec_stack_that_names_the_workspace_box_gets_the_box_of_each_arm_under_its_joint_signal():
    inner = StubPolicy(command=JointPosition(positions=np.zeros(7)))
    policy = Sequential(
        SelectObservationFields({'box': roboarm_keys.WORKSPACE_BOUNDS, OBS.TIME_NS: OBS.TIME_NS}), inner
    )
    arm_meta = {roboarm_keys.WORKSPACE_BOUNDS: BOX}
    assert run_robot_rollout(policy, arm_meta=arm_meta).result()[eval_keys.TERMINATED] is True
    assert inner.observations[0] == {'box': {keys.JOINTS: BOX}, OBS.TIME_NS: 0}


@pytest.mark.parametrize('arm_meta', [None, {}], ids=['no_arm_meta', 'empty_arm_meta'])
def test_a_rig_with_no_box_gives_the_policy_no_workspace_box(arm_meta):
    policy = StubPolicy(command=JointPosition(positions=np.zeros(7)))
    assert run_robot_rollout(policy, arm_meta=arm_meta).result()[eval_keys.TERMINATED] is True
    assert roboarm_keys.WORKSPACE_BOUNDS not in policy.observations[0]


def test_general_robot_metadata_cannot_supply_an_arm_workspace_box():
    policy = StubPolicy(command=JointPosition(positions=np.zeros(7)))
    robot_meta = {roboarm_keys.WORKSPACE_BOUNDS: {keys.JOINTS: BOX}}
    assert run_robot_rollout(policy, robot_meta=robot_meta).result()[eval_keys.TERMINATED] is True
    assert roboarm_keys.WORKSPACE_BOUNDS not in policy.observations[0]


def test_the_workspace_box_the_policy_gets_is_not_a_recorded_signal(tmp_path):
    policy = StubPolicy(command=JointPosition(positions=np.zeros(7)))
    arm_meta = {roboarm_keys.WORKSPACE_BOUNDS: BOX}
    answer = run_robot_rollout(policy, arm_meta=arm_meta, writer=LocalDatasetWriter(tmp_path))

    assert answer.result()[eval_keys.TERMINATED] is True
    assert policy.observations[0][roboarm_keys.WORKSPACE_BOUNDS] == {keys.JOINTS: BOX}
    [episode] = LocalDataset(tmp_path)
    assert not any(name.startswith(roboarm_keys.WORKSPACE_BOUNDS) for name in episode.signals)


def test_reporting_frames_to_telemetry_does_not_grant_pose_access():
    class ReportsFrames(StubPolicy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            telemetry.set_static(roboarm_keys.EE_FRAMES, ee_frames_entry(RIG_FRAMES)[roboarm_keys.EE_FRAMES])
            return (yield from super().run(runtime, capabilities))

    policy = ReportsFrames()
    with pytest.raises(PolicyCommandError, match=keys.ROBOT_COMMAND):
        run_robot_rollout(policy, writer=MemoryDataset()).result()
    assert keys.EE_POSE not in policy.observations[0]


def test_a_policy_that_states_no_frames_observes_no_pose():
    policy = StubPolicy(command=JointPosition(positions=np.zeros(7)))
    assert run_robot_rollout(policy, robot_meta=bundled_franka_model()).result()[eval_keys.TERMINATED] is True
    assert keys.EE_POSE not in policy.observations[0]
    assert keys.JOINTS in policy.observations[0]


POSE_COMMANDS = [
    CartesianPosition(pose=Transform3D(translation=np.array([0.4, 0.5, 0.6]))),
    CartesianDelta(delta=Transform3D(translation=np.array([0.0, 0.0, 0.01]))),
]


@pytest.mark.parametrize('command', POSE_COMMANDS, ids=['position', 'delta'])
def test_a_policy_that_states_no_frames_fails_at_its_first_pose_command(command):
    policy = StubPolicy(command=command)
    commands = []
    with pytest.raises(PolicyCommandError, match=roboarm_keys.EE_FRAMES):
        run_robot_rollout(policy, commands=commands).result()
    assert len(policy.observations) == 1
    assert commands == []


@pytest.mark.parametrize('command', POSE_COMMANDS, ids=['position', 'delta'])
def test_a_policy_that_states_the_frame_of_the_commanded_pose_sends_a_pose_command(command):
    policy = FramedPolicy(RIG_FRAMES, command=command)
    commands = []
    assert run_robot_rollout(policy, commands=commands).result()[eval_keys.TERMINATED] is True
    assert commands == [command]


@pytest.mark.parametrize('command', POSE_COMMANDS, ids=['position', 'delta'])
def test_a_policy_that_states_only_the_frame_of_the_pose_it_reads_fails_at_its_first_pose_command(command):
    policy = FramedPolicy({keys.EE_POSE: EEFrame(site=GRIPPER_SITE)}, command=command)
    commands = []
    with pytest.raises(PolicyCommandError, match=keys.ROBOT_COMMAND):
        run_robot_rollout(policy, commands=commands).result()
    assert len(policy.observations) == 1
    assert commands == []


@pytest.mark.parametrize('in_sequence', [False, True])
def test_a_first_observation_that_lacks_a_need_fails_the_episode_before_the_policy_gets_it(in_sequence: bool):
    policy = StubPolicy(signature=Signature(required=(keys.WRIST_IMAGE, keys.EE_POSE, keys.JOINTS)))
    commands = []
    with pytest.raises(UnmetNeeds) as error:
        run_robot_rollout(Sequential(policy) if in_sequence else policy, commands=commands).result()
    assert str(error.value) == (
        'This run does not give what the policy needs.\n'
        '  observation image.wrist: the run gives no image.wrist\n'
        '  observation robot_state.ee_pose: the run gives no robot_state.ee_pose\n'
        f'The run gives the observations: descriptor, {OBS.TICK}, {OBS.TIME_NS}, '
        'robot_state.dq, robot_state.q, robot_state.status'
    )
    assert policy.observations == []
    assert commands == []


def test_a_policy_whose_needs_the_run_gives_gets_each_observation():
    policy = StubPolicy(
        JointPosition(positions=np.zeros(7)), signature=Signature(required=(keys.JOINTS, keys.DESCRIPTOR, OBS.TIME_NS))
    )
    assert run_robot_rollout(policy).result()[eval_keys.TERMINATED] is True
    assert len(policy.observations) == 1


def test_dagger_checks_the_observations_its_base_needs_before_the_first_command():
    class Idle(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield
            while True:
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 100_000_000))

    met = StubPolicy(JointPosition(positions=np.zeros(7)), signature=Signature(required=(keys.JOINTS, OBS.TIME_NS)))
    assert run_robot_rollout(Dagger(met, Idle())).result()[eval_keys.TERMINATED] is True
    assert len(met.observations) == 1

    lacking = StubPolicy(signature=Signature(required=(keys.WRIST_IMAGE,)))
    commands = []
    with pytest.raises(UnmetNeeds, match=keys.WRIST_IMAGE):
        run_robot_rollout(Dagger(lacking, Idle()), commands=commands).result()
    assert lacking.observations == []
    assert commands == []


@pytest.mark.parametrize('field', [keys.WRIST_IMAGE, keys.EE_POSE])
def test_the_harness_checks_the_inputs_of_a_codec_and_of_the_run_it_wraps(field: str):
    inner = StubPolicy(signature=Signature(required=(field,)))
    fields = SelectObservationFields({keys.TASK: keys.TASK, field: field}, optional=(field,))
    with pytest.raises(UnmetNeeds) as error:
        run_robot_rollout(Sequential(fields, inner)).result()
    assert f'observation {field}: the run gives no {field}' in str(error.value)
    if field == keys.EE_POSE:
        # The rig offers the pose and task, but withholds the unframed pose and has no task text.
        assert f'observation {keys.TASK}: the run gives no {keys.TASK}' in str(error.value)
    assert inner.observations == []


class ArmPolicy(FramedPolicy):
    """A ``FramedPolicy`` whose step sends its command on ``channel`` only."""

    def __init__(self, frames, channel):
        super().__init__(frames)
        self.channel = channel

    def run(self, runtime, capabilities: Capabilities) -> PolicyGenerator:
        obs = yield self.inputs(capabilities)
        while True:
            self.observations.append(obs)
            obs = yield Step({self.channel: self.command}, At(obs[OBS.TIME_NS] + 100_000_000))


def arm_frames(side):
    """The frame of each pose signal of the arm ``side``, at the rig site."""
    poses = (f'{keys.ROBOT_STATE}.{side}{keys.EE_POSE_SUFFIX}', f'{keys.ROBOT_COMMAND}.{side}{keys.POSE_SUFFIX}')
    return dict.fromkeys(poses, EEFrame(site=GRIPPER_SITE))


def run_bimanual_rollout(policy, commands):
    """Run one episode of ``policy`` on a rig with a left and a right arm. Append each command an arm gets to
    ``commands[<its command channel>]``."""
    sides = keys.BIMANUAL_ARMS
    frames = arm_frames(sides[0]) | arm_frames(sides[1])
    with pimm.World(virtual_time=True) as world:
        device = Passive()
        states = {f'{keys.ROBOT_STATE}.{side}': pimm.ControlSystemEmitter(device) for side in sides}
        embodiment = Embodiment(
            descriptor='robot',
            observations={name: Observation(out, Serializers.robot_state) for name, out in states.items()},
            commands={
                f'{keys.ROBOT_COMMAND}.{side}': Command(pimm.FakeReceiver(device), Serializers.robot_command)
                for side in sides
            },
            prepare_handlers={},
            static_meta={
                eval_keys.JOINT_SIGNALS: [f'{name}{keys.JOINTS_SUFFIX}' for name in states],
                eval_keys.POSE_SIGNALS: list(frames),
                **ee_frames_entry(frames),
            },
            meta_source=None,
            simulated=True,
        )
        harness = Harness(embodiment)
        wire.wire_embodiment(world, harness, embodiment)
        received = {channel: Trace(world.clock) for channel in embodiment.commands}
        for channel, trace in received.items():
            harness.commands[channel]._bind(trace, clock=world.clock)
        caller = world.pair(harness.perform_task)
        done = world.pair(harness.done)
        loop = world.start([harness, device])
        try:
            for out in states.values():
                out.emit(make_robot_state([0.1, 0.2, 0.3], [0.4, 0.5, 0.6]))
            answer = caller(Rollout(Task('move', None, inference_charge=InferenceCharge.ZERO), policy, None))
            next(loop)
            done.emit({eval_keys.SUCCESS: True})
            while not answer.done():
                next(loop)
            for channel, trace in received.items():
                commands[channel] = [command for _, command in trace.values]
            return answer
        finally:
            world.request_stop()
            list(loop)


def test_a_pose_command_on_an_arm_whose_pose_the_policy_does_not_state_fails_the_episode():
    left, right = keys.BIMANUAL_ARMS
    policy = ArmPolicy(arm_frames(left), f'{keys.ROBOT_COMMAND}.{right}')
    commands = {}
    with pytest.raises(PolicyCommandError, match=f'{keys.ROBOT_COMMAND}.{right}'):
        run_bimanual_rollout(policy, commands).result()
    assert commands == {f'{keys.ROBOT_COMMAND}.{left}': [], f'{keys.ROBOT_COMMAND}.{right}': []}


def test_a_pose_command_on_the_arm_whose_pose_the_policy_states_reaches_that_arm():
    left, right = keys.BIMANUAL_ARMS
    policy = ArmPolicy(arm_frames(left), f'{keys.ROBOT_COMMAND}.{left}')
    commands = {}
    assert run_bimanual_rollout(policy, commands).result()[eval_keys.TERMINATED] is True
    assert commands == {f'{keys.ROBOT_COMMAND}.{left}': [policy.command], f'{keys.ROBOT_COMMAND}.{right}': []}


def test_a_policy_that_states_frames_sees_no_other_signal_the_rig_states_as_a_pose_whatever_its_name():
    framed = {signal: EEFrame(site=GRIPPER_SITE) for signal in (keys.EE_POSE, keys.TARGET_EE_POSE, keys.JOINTS)}
    static_meta = {**ROBOT_STATIC_META, **ee_frames_entry(framed)}
    policy = FramedPolicy(RIG_FRAMES)
    assert run_robot_rollout(policy, static_meta).result()[eval_keys.TERMINATED] is True
    assert keys.JOINTS not in policy.observations[0]
    assert keys.EE_POSE in policy.observations[0]


class ExtraChannelPolicy(StubPolicy):
    """A joint ``StubPolicy`` whose step also names ``channel``."""

    def __init__(self, channel):
        super().__init__(command=JointPosition(positions=np.zeros(7)))
        self.channel = channel

    def run(self, runtime, capabilities: Capabilities) -> PolicyGenerator:
        obs = yield
        while True:
            obs = yield Step({keys.ROBOT_COMMAND: self.command, self.channel: 0.0}, At(obs[OBS.TIME_NS] + 100_000_000))


def test_a_step_that_names_a_channel_the_embodiment_lacks_fails_the_episode_as_a_policy_command_error():
    with pytest.raises(PolicyCommandError, match="'timestamp'"):
        run_robot_rollout(ExtraChannelPolicy('timestamp')).result()


def test_a_step_that_names_only_channels_the_embodiment_takes_reaches_the_rig():
    commands = []
    policy = ExtraChannelPolicy(keys.TARGET_GRIP)
    assert run_robot_rollout(policy, commands=commands).result()[eval_keys.TERMINATED]
    assert isinstance(commands[0], JointPosition)


def test_a_policy_that_states_the_rig_site_sees_the_pose():
    policy = FramedPolicy(RIG_FRAMES)
    commands = []
    assert run_robot_rollout(policy, commands=commands).result()[eval_keys.TERMINATED] is True
    np.testing.assert_allclose(policy.observations[0][keys.EE_POSE][:3], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(commands[0].pose.translation, policy.command.pose.translation)


def test_a_rig_whose_frames_do_not_parse_raises_the_parse_error_and_not_a_policy_command_error():
    unparsable = {signal: {'site': GRIPPER_SITE, 'offset': [0.0, 0.0, 0.0]} for signal in RIG_FRAMES}
    policy = FramedPolicy(RIG_FRAMES)
    with pytest.raises(ValidationError, match='Quaternion must be non-zero') as raised:
        run_robot_rollout(policy, {**ROBOT_STATIC_META, roboarm_keys.EE_FRAMES: unparsable}).result()
    assert not isinstance(raised.value, PolicyCommandError)
    assert policy.observations == []


def test_a_frame_codec_around_a_run_that_declares_the_frame_of_the_same_pose_is_refused():
    inner = FramedPolicy({keys.EE_POSE: EEFrame(site=GRIPPER_SITE)})
    policy = Sequential(UnpackSamples(), ChangeEEFrame(EEFrame(site=GRIPPER_SITE), keys=(keys.EE_POSE,)), inner)
    with pytest.raises(ValueError, match='Only one component'):
        run_robot_rollout(policy).result()
    assert inner.observations == []


def test_a_frame_codec_around_a_run_that_declares_the_frame_of_another_pose_states_both():
    inner = FramedPolicy({keys.TARGET_EE_POSE: EEFrame(site=GRIPPER_SITE)})
    policy = Sequential(UnpackSamples(), ChangeEEFrame(EEFrame(site=GRIPPER_SITE), keys=(keys.EE_POSE,)), inner)
    assert run_robot_rollout(policy).result()[eval_keys.TERMINATED] is True
    assert keys.EE_POSE in inner.observations[0]


def test_a_policy_that_states_another_site_is_refused():
    policy = FramedPolicy({keys.EE_POSE: EEFrame(site=EE_LINK)})
    with pytest.raises(ValueError, match=EE_LINK):
        run_robot_rollout(policy).result()
    assert policy.observations == []


def test_an_arm_with_no_model_runs_a_joint_policy_without_the_pose():
    policy = StubPolicy(command=JointPosition(positions=np.zeros(7)))
    assert run_robot_rollout(policy, robot_meta=NO_MODEL_ROBOT_META).result()[eval_keys.TERMINATED] is True
    assert keys.EE_POSE not in policy.observations[0]
    assert keys.JOINTS in policy.observations[0]


def test_an_arm_with_no_model_refuses_a_policy_that_reads_poses():
    policy = FramedPolicy({keys.EE_POSE: EEFrame(site=GRIPPER_SITE)})
    with pytest.raises(ValueError, match=roboarm_keys.EE_FRAMES):
        run_robot_rollout(policy, robot_meta=NO_MODEL_ROBOT_META).result()
    assert policy.observations == []


def test_a_rig_that_states_no_frame_for_a_pose_signal_is_refused():
    static_meta = {**ROBOT_STATIC_META, roboarm_keys.EE_FRAMES: {}}
    with pytest.raises(ValueError, match=roboarm_keys.EE_FRAMES):
        run_robot_rollout(StubPolicy(), static_meta).result()


@pytest.mark.parametrize('requested_ns, expected_ns', [(-1, 5_000_000), (100_000_000, 100_000_000), (10**12, 10**9)])
def test_wake_interval_is_clamped_from_call_start(episode_harness, requested_ns, expected_ns):
    h = episode_harness
    h.observation.emit(1)
    now = [0]

    class Slow(Policy):
        def run(self, runtime, capabilities: Capabilities):
            yield
            now[0] = 500_000_000
            yield Step({}, At(requested_ns))
            return PolicyEnd.COMPLETE

    runtime = Executor(lambda: now[0], simulated=False, charge=InferenceCharge.ZERO)
    with prepare(Slow().run(runtime, Capabilities())) as run, closing(runtime):
        h.embodiment.simulated = False
        assert _first_wake(h.world, h.harness, runtime, run) == pimm.Sleep(expected_ns / 1e9)


def test_robot_observation_serialization_and_typed_command_emission():
    with pimm.World(virtual_time=True) as world:
        device = Passive()
        embodiment = Embodiment(
            descriptor='robot',
            observations={
                keys.ROBOT_STATE: Observation(
                    pimm.ControlSystemEmitter(device), Serializers.robot_state, Serializers.ARM_STATE
                )
            },
            commands={
                keys.ROBOT_COMMAND: Command(pimm.ControlSystemReceiver(device), Serializers.robot_command),
                keys.TARGET_GRIP: Command(pimm.ControlSystemReceiver(device), None),
            },
            prepare_handlers={},
            static_meta={},
            meta_source=None,
            simulated=True,
        )
        harness = Harness(embodiment)
        emitter, receiver = world.local_pipe()
        harness.observations[keys.ROBOT_STATE]._bind(receiver)
        emitted = Trace(world.clock)
        harness.commands[keys.ROBOT_COMMAND]._bind(emitted, clock=world.clock)
        harness.commands[keys.TARGET_GRIP]._bind(Trace(world.clock), clock=world.clock)
        state = make_robot_state([0.1, 0.2, 0.3], [0.4, 0.5, 0.6])
        emitter.emit(state)
        policy = FramedPolicy(RIG_FRAMES)
        runtime = Executor(world.clock.now_ns, simulated=True, charge=InferenceCharge.ZERO)
        with prepare(policy.run(runtime, harness._capabilities())) as run, closing(runtime):
            _first_wake(world, harness, runtime, run, frozenset(RIG_FRAMES))
        obs = policy.observations[0]
        np.testing.assert_allclose(obs[keys.EE_POSE][:3], state.ee_pose.translation)
        np.testing.assert_allclose(obs[keys.JOINTS], state.q)
        np.testing.assert_allclose(obs[keys.JOINT_VEL], state.dq)
        assert obs[keys.ROBOT_STATUS] == state.status
        assert keys.TASK not in obs
        assert obs[keys.DESCRIPTOR] == 'robot'
        assert 'obs_time_ns' not in obs and 'wall_time_ns' not in obs
        assert emitted.values == [(0, policy.command)]


@pytest.mark.parametrize(
    'command, expected_pose_signals',
    [
        (
            CartesianPosition(pose=Transform3D(translation=np.array([0.4, 0.5, 0.6]), rotation=Rotation.identity)),
            [keys.EE_POSE, keys.TARGET_EE_POSE],
        ),
        (JointPosition(positions=np.zeros(7)), [keys.EE_POSE]),
    ],
)
def test_episode_statics_keep_only_written_viewer_signals(command, expected_pose_signals):
    with pimm.World(virtual_time=True) as world:
        device = Passive()
        state_out = pimm.ControlSystemEmitter(device)
        embodiment = Embodiment(
            descriptor='robot',
            observations={keys.ROBOT_STATE: Observation(state_out, Serializers.robot_state)},
            commands={
                keys.ROBOT_COMMAND: Command(pimm.FakeReceiver(device), Serializers.robot_command),
                keys.TARGET_GRIP: Command(pimm.FakeReceiver(device), None),
            },
            prepare_handlers={},
            static_meta=dict(ROBOT_STATIC_META),
            meta_source=None,
            simulated=True,
        )
        dataset = MemoryDataset()
        harness = Harness(embodiment)
        wire.wire_embodiment(world, harness, embodiment)
        caller = world.pair(harness.perform_task)
        done = world.pair(harness.done)
        loop = world.start([harness, device])
        try:
            state_out.emit(make_robot_state([0.1, 0.2, 0.3], [0.4, 0.5, 0.6]))
            policy = FramedPolicy(RIG_FRAMES, command=command)
            answer = caller(Rollout(Task('move', None, inference_charge=InferenceCharge.ZERO), policy, dataset))
            next(loop)
            done.emit({eval_keys.SUCCESS: True})
            while not answer.done():
                next(loop)
            assert answer.result()[eval_keys.TERMINATED] is True
        finally:
            world.request_stop()
            list(loop)
    static = dataset.episodes[-1].static
    assert static[eval_keys.JOINT_SIGNALS] == [keys.JOINTS]
    assert static[eval_keys.POSE_SIGNALS] == expected_pose_signals
    assert static[f'{policy_keys.POLICY_META}.{roboarm_keys.EE_FRAMES}.{keys.EE_POSE}.site'] == GRIPPER_SITE


def test_episode_statics_carry_the_meta_of_each_arm_keyed_by_its_joint_signal():
    left, right, silent = (f'{keys.ROBOT_STATE}.{side}{keys.JOINTS_SUFFIX}' for side in ('left', 'right', 'third'))
    with pimm.World(virtual_time=True) as world:
        device = Passive()
        state_out = pimm.ControlSystemEmitter(device)
        arm_meta = {signal: pimm.ControlSystemEmitter(device) for signal in (left, right, silent)}
        embodiment = Embodiment(
            descriptor='robot',
            observations={keys.ROBOT_STATE: Observation(state_out, Serializers.robot_state)},
            commands={
                keys.ROBOT_COMMAND: Command(pimm.FakeReceiver(device), Serializers.robot_command),
                keys.TARGET_GRIP: Command(pimm.FakeReceiver(device), None),
            },
            prepare_handlers={},
            static_meta=dict(ROBOT_STATIC_META),
            meta_source=None,
            arm_meta_sources=arm_meta,
            simulated=True,
        )
        dataset = MemoryDataset()
        harness = Harness(embodiment)
        wire.wire_embodiment(world, harness, embodiment)
        caller = world.pair(harness.perform_task)
        done = world.pair(harness.done)
        loop = world.start([harness, device])
        try:
            state_out.emit(make_robot_state([0.1, 0.2, 0.3], [0.4, 0.5, 0.6]))
            arm_meta[left].emit({roboarm_keys.GRAVITY_COMP_FACTOR: [1.0, 1.1, 1.4]})
            arm_meta[right].emit({roboarm_keys.GRAVITY_COMP_FACTOR: [1.0, 1.2, 1.3]})
            policy = FramedPolicy(RIG_FRAMES)
            answer = caller(Rollout(Task('move', None), policy, dataset))
            next(loop)
            done.emit({eval_keys.SUCCESS: True})
            while not answer.done():
                next(loop)
            assert answer.result()[eval_keys.TERMINATED] is True
        finally:
            world.request_stop()
            list(loop)
    static = dataset.episodes[-1].static
    assert static[roboarm_keys.GRAVITY_COMP_FACTOR] == {left: [1.0, 1.1, 1.4], right: [1.0, 1.2, 1.3]}


FIRST_MATRIX, LAST_MATRIX = ([[focal, 0.0, 656.0], [0.0, focal, 359.5], [0.0, 0.0, 1.0]] for focal in (531.5, 532.1))


def _run_with_a_camera_opened_twice(
    policy: StubPolicy, dataset: MemoryDataset, observed: tuple[str, ...] = (keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE)
) -> Embodiment:
    """Run one episode of ``policy`` on a rig whose exterior camera sends a camera matrix at each of two opens, and
    whose wrist camera sends none. The policy observes the cameras ``observed``. Return the embodiment."""
    cameras = {keys.EXTERIOR_IMAGE: {'driver': 'sdk'}, keys.WRIST_IMAGE: {'driver': 'sdk'}}
    with pimm.World(virtual_time=True) as world:
        device = Passive()
        state_out = pimm.ControlSystemEmitter(device)
        open_meta = {name: pimm.ControlSystemEmitter(device) for name in cameras}
        frames = {name: pimm.ControlSystemEmitter(device) for name in observed}
        embodiment = Embodiment(
            descriptor='robot',
            observations={
                keys.ROBOT_STATE: Observation(state_out, Serializers.robot_state),
                **{name: Observation(emitter, None) for name, emitter in frames.items()},
            },
            commands={
                keys.ROBOT_COMMAND: Command(pimm.FakeReceiver(device), Serializers.robot_command),
                keys.TARGET_GRIP: Command(pimm.FakeReceiver(device), None),
            },
            prepare_handlers={},
            static_meta={**ROBOT_STATIC_META, CAMERAS: cameras},
            meta_source=None,
            camera_meta_sources=open_meta,
            simulated=True,
        )
        harness = Harness(embodiment)
        wire.wire_embodiment(world, harness, embodiment)
        caller = world.pair(harness.perform_task)
        done = world.pair(harness.done)
        loop = world.start([harness, device])
        try:
            state_out.emit(make_robot_state([0.1, 0.2, 0.3], [0.4, 0.5, 0.6]))
            for emitter in frames.values():
                emitter.emit(np.zeros((16, 16, 3), np.uint8))
            open_meta[keys.EXTERIOR_IMAGE].emit({CAMERA_MATRIX: FIRST_MATRIX})
            open_meta[keys.EXTERIOR_IMAGE].emit({CAMERA_MATRIX: LAST_MATRIX})
            answer = caller(Rollout(Task('move', None), policy, dataset))
            next(loop)
            done.emit({eval_keys.SUCCESS: True})
            while not answer.done():
                next(loop)
            assert answer.result()[eval_keys.TERMINATED] is True
        finally:
            world.request_stop()
            list(loop)
    return embodiment


def test_episode_statics_carry_the_meta_that_each_camera_gave_at_its_last_open_beside_its_meta():
    dataset = MemoryDataset()
    embodiment = _run_with_a_camera_opened_twice(FramedPolicy(RIG_FRAMES), dataset)
    assert dataset.episodes[-1].static[CAMERAS] == {
        keys.EXTERIOR_IMAGE: {'driver': 'sdk', CAMERA_MATRIX: LAST_MATRIX},
        keys.WRIST_IMAGE: {'driver': 'sdk'},
    }
    assert embodiment.static_meta[CAMERAS] == {
        keys.EXTERIOR_IMAGE: {'driver': 'sdk'},
        keys.WRIST_IMAGE: {'driver': 'sdk'},
    }


def test_the_policy_gets_the_meta_of_each_camera_under_its_camera_meta_key_and_the_episode_records_no_such_signal():
    dataset, policy = MemoryDataset(), FramedPolicy(RIG_FRAMES)
    _run_with_a_camera_opened_twice(policy, dataset)
    observed = {
        name: value for name, value in policy.observations[0].items() if name.startswith(keys.CAMERA_META_PREFIX)
    }
    assert observed == {
        keys.camera_meta_of(keys.EXTERIOR_IMAGE): {'driver': 'sdk', CAMERA_MATRIX: LAST_MATRIX},
        keys.camera_meta_of(keys.WRIST_IMAGE): {'driver': 'sdk'},
    }
    assert not any(name.startswith(keys.CAMERA_META_PREFIX) for name, _, _ in dataset.episodes[-1].records)


def test_the_episode_statics_hold_the_meta_of_a_camera_that_the_policy_does_not_observe_and_the_policy_gets_none():
    dataset, policy = MemoryDataset(), FramedPolicy(RIG_FRAMES)
    _run_with_a_camera_opened_twice(policy, dataset, observed=(keys.WRIST_IMAGE,))
    assert dataset.episodes[-1].static[CAMERAS][keys.EXTERIOR_IMAGE] == {'driver': 'sdk', CAMERA_MATRIX: LAST_MATRIX}
    assert [name for name in policy.observations[0] if name.startswith(keys.CAMERA_META_PREFIX)] == [
        keys.camera_meta_of(keys.WRIST_IMAGE)
    ]


def test_real_sleep_stops_at_episode_deadline(episode_harness):
    h = episode_harness
    h.harness._embodiment = replace(h.embodiment, simulated=False)
    h.observation.emit(1)

    class SlowPoll(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 10**9))

    answer = h.caller(Rollout(Task('test', 0.02), SlowPoll(), None))
    wake = next(h.loop)
    assert isinstance(wake, pimm.Sleep)
    assert wake.seconds == pytest.approx(0.02)
    h.world.clock.advance_to_ns(20_000_000)
    next(h.loop)
    assert h.deadlines.values[-1] == (20_000_000, None)
    next(h.loop)
    assert answer.result() == {eval_keys.TERMINATED: False}


def test_a_missing_observation_is_read_again_after_one_poll_period(episode_harness):
    h = episode_harness
    h.harness._embodiment = replace(h.embodiment, simulated=False)
    observed_at = []

    class Record(Policy):
        def run(self, runtime, capabilities: Capabilities):
            obs = yield
            while True:
                observed_at.append(obs[OBS.TIME_NS])
                obs = yield Step({}, At(obs[OBS.TIME_NS] + 10**9))

    h.caller(Rollout(Task('test', 1.0), Record(), None))
    wake = next(h.loop)
    assert wake.seconds == pytest.approx(POLL_PERIOD_SEC)
    h.observation.emit(1)
    h.world.clock.advance_to_ns(100_000_000)
    next(h.loop)
    assert observed_at == [100_000_000]


def test_a_missing_observation_still_ends_the_episode_at_its_deadline(episode_harness):
    h = episode_harness
    h.harness._embodiment = replace(h.embodiment, simulated=False)

    answer = h.caller(Rollout(Task('test', 0.05), Hold(), None))
    wake = next(h.loop)
    assert wake.seconds == pytest.approx(0.05)
    h.world.clock.advance_to_ns(50_000_000)
    next(h.loop)
    assert h.deadlines.values[-1] == (50_000_000, None)
    next(h.loop)
    assert answer.result() == {eval_keys.TERMINATED: False}


@pytest.mark.parametrize('wrapped', [False, True])
def test_a_suspended_base_with_a_missing_input_prevents_the_manager_from_acting(wrapped: bool):
    calls = []

    class Base(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            yield Signature(required=(keys.WRIST_IMAGE,))
            calls.append('base')
            return PolicyEnd.COMPLETE

    class Manager(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            yield
            calls.append('manager')
            yield Step({keys.TARGET_GRIP: 0.3}, At(100_000_000))
            return PolicyEnd.COMPLETE

    base = Sequential(UnpackSamples(), Base()) if wrapped else Base()
    with pytest.raises(UnmetNeeds, match=keys.WRIST_IMAGE):
        run_robot_rollout(Dagger(base, Manager(), shadow_base=False)).result()
    assert calls == []


@pytest.mark.parametrize(
    'signature,expected',
    [
        (Signature(), set()),
        (
            Signature(required=(keys.JOINTS,), optional=(keys.DESCRIPTOR, keys.WRIST_IMAGE)),
            {keys.JOINTS, keys.DESCRIPTOR},
        ),
    ],
)
def test_declared_inputs_determine_what_a_policy_receives(signature: Signature, expected: set[str]):
    seen = []

    class Inspect(Policy):
        def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
            obs = yield signature
            seen.append(set(obs))
            return PolicyEnd.COMPLETE

    run_robot_rollout(Inspect()).result()
    assert seen == [expected]


def test_a_field_selector_cannot_drop_a_required_input_of_a_suspended_base():
    base = StubPolicy(signature=Signature(required=(keys.WRIST_IMAGE,)))
    manager = StubPolicy(JointPosition(positions=np.zeros(7)))
    child = Sequential(SelectObservationFields({keys.JOINTS: keys.JOINTS}), base)
    with pytest.raises(UnmetNeeds, match=keys.WRIST_IMAGE):
        run_robot_rollout(Dagger(child, manager, shadow_base=False)).result()
    assert not manager.observations and not base.observations
