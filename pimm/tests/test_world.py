import copy
import ctypes
import gc
import logging
import multiprocessing as mp
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import partial
from multiprocessing.context import SpawnProcess
from multiprocessing.synchronize import Event
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest import mock
from unittest.mock import Mock

import psutil
import pytest

from pimm.core import (
    Clock,
    Command,
    ControlSystem,
    ControlSystemEmitter,
    ControlSystemReceiver,
    EmitterDict,
    FakeEmitter,
    FakeReceiver,
    Message,
    ReceiverDict,
    ShutdownPolicy,
    SignalEmitter,
    SignalError,
    SignalReceiver,
    Sleep,
    Yield,
)
from pimm.logging import LOG_LEVEL_ENV
from pimm.shared_memory import SMCompliant
from pimm.tests.sigterm_probe import (
    CHILD_PID_FILE,
    KILLED_IN_A_READ,
    KILLED_IN_A_TIME_WRITE,
    KILLED_IN_AN_EMIT,
    POLL_WITHOUT_SLEEP,
    SHUT_DOWN_FILE,
)
from pimm.tests.testing import MockClock
from pimm.time import EMITTED_WALL, EMITTED_WORLD, RECEIVED_WALL, RECEIVED_WORLD, Time
from pimm.utils import map as pimm_map
from pimm.world import (
    BackgroundProcessError,
    LocalQueueEmitter,
    MultiprocessEmitter,
    MultiprocessReceiver,
    StopFlagReceiver,
    SystemClock,
    TransportMode,
    VirtualClock,
    World,
    _bg_wrapper,
    _PipeLock,
    _stop_when_orphaned,
    _StopFlag,
)


def _new_stop_flag() -> _StopFlag:
    return _StopFlag(mp.get_context('spawn'))


@pytest.mark.parametrize('transport', ['local', 'queue', 'shared_memory'])
def test_message_times_are_snapshots_of_emission_and_first_delivery(transport):
    with World(virtual_time=True) as world:
        if transport == 'local':
            emitter, receiver = world.local_pipe()
        else:
            from_mode = TransportMode.QUEUE if transport == 'queue' else TransportMode.SHARED_MEMORY
            emitter, receiver = world.mp_pipes(transport=from_mode)
        assert isinstance(receiver, SignalReceiver)
        clock = world.clock
        assert isinstance(clock, VirtualClock)
        clock.advance_to_ns(10)
        data = DummySMValue(42) if transport == 'shared_memory' else 42
        emitted = emitter.emit(data, time=Time(capture=7))
        assert emitted.data is data
        assert emitted.updated
        assert set(emitted.time) == {EMITTED_WALL, EMITTED_WORLD, 'capture'}
        assert emitted.time[EMITTED_WORLD] == 10
        assert emitted.time['capture'] == 7
        clock.advance_to_ns(20)
        first = receiver.read()
        assert first is not None
        assert first.time[EMITTED_WORLD] == 10
        assert first.time[RECEIVED_WORLD] == 20
        assert first.time['capture'] == 7
        assert first.time[EMITTED_WALL] <= first.time[RECEIVED_WALL]
        assert first.time[emitted.time.timelines] == emitted.time
        assert set(emitted.time) == {EMITTED_WALL, EMITTED_WORLD, 'capture'}

        clock.advance_to_ns(30)
        cached = receiver.read()
        assert cached is not None
        assert cached.time == first.time
        assert not cached.updated
        assert first.updated
        untyped_message: Any = first
        with pytest.raises(AttributeError):
            untyped_message.time = Time(other=0)
        untyped_time: Any = first.time
        with pytest.raises(TypeError):
            untyped_time['capture'] = 0


@pytest.mark.parametrize('name', [EMITTED_WALL, EMITTED_WORLD, RECEIVED_WALL, RECEIVED_WORLD, 'emitted.device'])
def test_producers_cannot_override_framework_time(name):
    with World() as world:
        emitter, receiver = world.local_pipe()
        with pytest.raises(ValueError, match='belong to pimm'):
            emitter.emit(42, time=Time(**{name: 1}))
        assert receiver.read() is None


@pytest.mark.parametrize('transport', ['local', 'queue', 'shared_memory'])
def test_real_world_time_equals_wall_time(transport):
    with World() as world:
        if transport == 'local':
            emitter, receiver = world.local_pipe()
        else:
            mode = TransportMode.QUEUE if transport == 'queue' else TransportMode.SHARED_MEMORY
            emitter, receiver = world.mp_pipes(transport=mode)
        assert isinstance(receiver, SignalReceiver)
        emitter.emit(DummySMValue(42) if transport == 'shared_memory' else 42)
        message = receiver.read()
        assert message is not None
        assert message.time[EMITTED_WORLD] == message.time[EMITTED_WALL]
        assert message.time[RECEIVED_WORLD] == message.time[RECEIVED_WALL]
        assert message.time[EMITTED_WORLD] <= message.time[RECEIVED_WORLD]
        cached = receiver.read()
        assert cached is not None and cached.time == message.time and not cached.updated


def test_fanout_preserves_emission_but_stamps_each_receiver(monkeypatch):
    system = DummyControlSystem('source')

    def increment(value: int) -> int:
        return value + 1

    wall = iter(range(100, 200))
    monkeypatch.setattr('pimm.time.time', SimpleNamespace(monotonic=time.monotonic, monotonic_ns=lambda: next(wall)))
    with World(virtual_time=True) as world:
        first_receiver = world.pair(system.emitter, emitter_wrapper=pimm_map(increment))
        second_receiver = world.pair(system.emitter)
        world.start(system)
        emitted = system.emitter.emit(42)
        first = first_receiver.read()
        second = second_receiver.read()
        assert first is not None and second is not None
        assert first.data == 43 and second.data == 42
        assert emitted.data == 42
        assert first.time[emitted.time.timelines] == second.time[emitted.time.timelines] == emitted.time
        assert set(emitted.time) == {EMITTED_WALL, EMITTED_WORLD}
        assert first.time[RECEIVED_WALL] < second.time[RECEIVED_WALL]
        cached = first_receiver.read()
        assert cached is not None and cached.time == first.time


@pytest.mark.parametrize('virtual_time', [False, True])
def test_background_endpoints_have_world_time_only_on_hardware(monkeypatch, virtual_time):
    main = DummyControlSystem('main')
    background = DummyControlSystem('background')
    monkeypatch.setattr(World, 'start_in_subprocess', lambda *args, **kwargs: None)
    with World(virtual_time=virtual_time) as world:
        world.connect(background.emitter, main.receiver)
        world.connect(main.emitter, background.receiver)
        world.start(main, background)
        background.emitter.emit(42)
        main.emitter.emit(7)
        received_in_main = main.receiver.read()
        received_in_background = background.receiver.read()
        assert received_in_main is not None and received_in_background is not None
        if virtual_time:
            assert set(received_in_main.time) == {EMITTED_WALL, RECEIVED_WALL, RECEIVED_WORLD}
            assert set(received_in_background.time) == {EMITTED_WALL, EMITTED_WORLD, RECEIVED_WALL}
        else:
            for message in (received_in_main, received_in_background):
                assert message.time[EMITTED_WORLD] == message.time[EMITTED_WALL]
                assert message.time[RECEIVED_WORLD] == message.time[RECEIVED_WALL]


def test_emitter_wrapper_follows_the_clock_bound_after_its_creation():
    system = DummyControlSystem('source')

    def identity(value: int) -> int:
        return value

    wrapped = pimm_map(identity)(system.emitter)
    with World(virtual_time=True) as world:
        receiver = world.pair(system.emitter)
        world.start(system)
        wrapped.emit(42)
        message = receiver.read()
        assert message is not None
        assert message.time[EMITTED_WORLD] == 0


def dummy_process(stop_reader, clock):
    """A simple background process that runs until stopped."""
    while not stop_reader.read().data:
        yield Sleep(0.01)


class DummyControlSystem(ControlSystem):
    """Minimal control system used for integration-style tests."""

    def __init__(self, name: str, steps: int = 1):
        self.name = name
        self.steps = steps
        self.emitter = ControlSystemEmitter(self)
        self.receiver = ControlSystemReceiver(self)
        self.invocations = []

    def run(self, should_stop, clock):  # pragma: no cover - exercised via tests
        self.invocations.append((should_stop, clock))
        for _ in range(self.steps):
            yield Yield()

    def __repr__(self):
        return f'DummyControlSystem(name={self.name!r})'


class Finisher(ControlSystem):
    """Runs `rounds` rounds and returns — whichever group it is scheduled in."""

    def __init__(self, rounds: int):
        self._rounds = rounds

    def run(self, should_stop, clock):
        for _ in range(self._rounds):
            yield Sleep(0.01)


class StopWatcher(ControlSystem):
    """Records whether it ever saw `should_stop`, in shared memory so a parent can read it."""

    def __init__(self, seen, rounds: int = 500):
        self._seen = seen
        self._rounds = rounds

    def run(self, should_stop, clock):
        for _ in range(self._rounds):
            if should_stop.value:
                self._seen.value = 1
                return
            yield Sleep(0.01)


class HeapCounter(ControlSystem):
    """Records how many objects a full collection would scan, at the start and at the end of its loop."""

    def __init__(self, counts: list[int], loop_s: float = 0.01):
        self._counts = counts
        self._loop_s = loop_s

    def run(self, should_stop, clock):
        self._counts.append(len(gc.get_objects()))
        yield Sleep(self._loop_s)
        self._counts.append(len(gc.get_objects()))


def _in_a_fresh_process(check: Callable[[], None]) -> None:
    """Run ``check`` in a new process: the collector state belongs to the process, and other tests leave theirs."""
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context('spawn')) as pool:
        pool.submit(check).result(timeout=60)


def _check_a_world_keeps_its_heap_out_of_collections_while_it_runs() -> None:
    import_heap = [[i] for i in range(50_000)]
    counts: list[int] = []

    with World() as world:
        world.run([HeapCounter(counts)])

    assert max(counts) < len(import_heap) / 10
    assert len(gc.get_objects()) > len(import_heap), 'a full collection scans the heap again after the run'


def test_a_full_collection_in_a_running_world_skips_the_heap_made_before_it():
    """Every loop of the process stops while a full collection scans, so the scan must stay short."""
    _in_a_fresh_process(_check_a_world_keeps_its_heap_out_of_collections_while_it_runs)


def _check_a_world_returns_the_heap_to_collections_when_objects_were_frozen_before_it() -> None:
    gc.freeze()
    import_heap = [[i] for i in range(50_000)]

    with World() as world:
        world.run([HeapCounter([])])

    assert len(gc.get_objects()) > len(import_heap), 'the heap stays out of collections after the run'


def test_a_world_returns_the_heap_to_collections_when_objects_were_frozen_before_it():
    """CPython 3.12 freezes objects at interpreter startup, before any World starts."""
    _in_a_fresh_process(_check_a_world_returns_the_heap_to_collections_when_objects_were_frozen_before_it)


def _check_a_world_that_starts_while_another_world_ends_keeps_the_heap_out_of_collections() -> None:
    import_heap = [[i] for i in range(50_000)]
    unfreeze = gc.unfreeze
    first_world_unfreezes = threading.Event()

    def slow_unfreeze():
        first_world_unfreezes.set()
        time.sleep(0.2)
        unfreeze()

    gc.unfreeze = slow_unfreeze

    def first_world():
        with World() as world:
            world.run([HeapCounter([])])

    first = threading.Thread(target=first_world)
    first.start()
    assert first_world_unfreezes.wait(5.0)
    counts: list[int] = []
    with World() as world:
        world.run([HeapCounter(counts, loop_s=0.4)])
    first.join(5.0)

    assert counts[-1] < len(import_heap) / 10


def test_a_world_that_starts_while_another_world_ends_keeps_the_heap_out_of_collections():
    """Worlds in two threads share the process's collector, so the end of one must not undo the start of the other."""
    _in_a_fresh_process(_check_a_world_that_starts_while_another_world_ends_keeps_the_heap_out_of_collections)


class HeapReporter(ControlSystem):
    """Holds 50,000 objects, and writes how many objects a full collection in its process would scan."""

    def __init__(self, scanned):
        self._scanned = scanned
        self._heap = [[i] for i in range(50_000)]

    def run(self, should_stop, clock):
        self._scanned.value = len(gc.get_objects())
        yield Sleep(0.01)


def test_a_full_collection_in_a_background_process_skips_the_heap_made_before_its_loop():
    """A full collection stops the loop of a background process too, so the scan there must stay short."""
    scanned = mp.get_context('spawn').Value('q', -1)

    with World() as world:
        world.run(StopWatcher(mp.Value('i', 0)), HeapReporter(scanned))

    assert 0 <= scanned.value < 5_000


def test_a_world_starts_its_loops_without_a_full_collection(monkeypatch):
    """A full collection stops the process while it scans, so the first loop step must not wait for one."""
    collections = Mock()
    monkeypatch.setattr(gc, 'collect', collections)

    with World() as world:
        world.run([HeapCounter([])])

    collections.assert_not_called()


class DummySMValue(SMCompliant):
    """Simple SMCompliant payload used to test adaptive transports."""

    def __init__(self, value: float = 0.0):
        self.value = value

    def buf_size(self) -> int:
        return 8

    def instantiation_params(self) -> tuple[float]:
        return (0.0,)

    def set_to_buffer(self, buffer: memoryview | bytes | bytearray) -> None:
        buffer[:8] = struct.pack('d', self.value)

    def read_from_buffer(self, buffer: memoryview | bytes) -> None:
        self.value = struct.unpack('d', buffer[:8])[0]


class TestStopFlagReceiver:
    def test_reads_an_unset_flag(self):
        reader = StopFlagReceiver(_new_stop_flag(), SystemClock())

        result = reader.read()
        assert isinstance(result, Message)
        assert result.data is False
        assert isinstance(result.time[RECEIVED_WALL], int)

    def test_reads_a_set_flag(self):
        flag = _new_stop_flag()
        flag.set()
        reader = StopFlagReceiver(flag, SystemClock())

        result = reader.read()
        assert isinstance(result, Message)
        assert result.data is True
        assert isinstance(result.time[RECEIVED_WALL], int)

    def test_stamps_a_read_with_its_clock(self):
        clk = MockClock()
        clk.set(0.987654321)
        reader = StopFlagReceiver(_new_stop_flag(), clk)

        result = reader.read()
        assert result is not None
        assert result.time[RECEIVED_WORLD] == 987654321

    def test_marks_a_read_updated_only_when_the_flag_changes(self):
        flag = _new_stop_flag()
        reader = StopFlagReceiver(flag, SystemClock())

        first = reader.read()
        assert first.updated is True

        second = reader.read()
        assert second.updated is False

        flag.set()
        third = reader.read()
        assert third.updated is True


class TestVirtualClock:
    """Under virtual_time the World owns a VirtualClock and advances it itself."""

    def test_advance_to_moves_forward_monotonically(self):
        clock = VirtualClock()
        assert clock.now() == 0.0
        assert clock.now_ns() == 0
        clock.advance_to_ns(500_000_000)
        assert clock.now() == pytest.approx(0.5)
        clock.advance_to_ns(250_000_000)  # an earlier target never moves the clock backward
        assert clock.now() == pytest.approx(0.5)
        clock.advance_to_ns(750_000_000)
        assert clock.now_ns() == 750_000_000

    def test_world_virtual_time_creates_virtual_clock(self):
        with World(virtual_time=True) as world:
            assert isinstance(world.clock, VirtualClock)

    def test_world_defaults_to_system_clock(self):
        with World() as world:
            assert isinstance(world.clock, SystemClock)


# Module scope: `start_in_subprocess` pickles the loop to reach a spawned child, and a definition inside
# the test would not pickle.
def heartbeat_loop(emitter, stop_reader, clock):
    """Control loop announcing every iteration of its body."""
    while not stop_reader.read().data:
        emitter.emit('beat')
        yield Sleep(0.01)


# Module scope, for the same reason: `World` pickles the process scope into every child it spawns.
SCOPE_DIR_ENV = 'PIMM_TEST_SCOPE_DIR'


@contextmanager
def mark_scope(name: str) -> Iterator[None]:
    """Write a file named after the process while the scope is open, and one more when it closes."""
    directory = Path(os.environ[SCOPE_DIR_ENV])
    (directory / f'{name}.entered').write_text(str(os.getpid()))
    try:
        yield
    finally:
        (directory / f'{name}.exited').write_text(str(os.getpid()))


def idle_loop(stop_reader, clock):
    while not stop_reader.read().data:
        yield Sleep(0.01)


def _wait_for(paths: list[Path]) -> None:
    deadline = time.monotonic() + 30
    while not all(path.exists() for path in paths):
        assert time.monotonic() < deadline, f'never written: {[p.name for p in paths if not p.exists()]}'
        time.sleep(0.01)


class TestProcessScope:
    def test_each_background_process_runs_inside_the_scope_under_its_own_name(self, tmp_path, monkeypatch):
        monkeypatch.setenv(SCOPE_DIR_ENV, str(tmp_path))
        with World(process_scope=mark_scope) as world:
            world.start_in_subprocess(idle_loop)
            _wait_for([tmp_path / 'idle_loop.entered'])
            pid = int((tmp_path / 'idle_loop.entered').read_text())
        assert pid not in (os.getpid(), 0)
        _wait_for([tmp_path / 'idle_loop.exited'])

    def test_two_background_processes_of_one_name_get_two_names(self, tmp_path, monkeypatch):
        monkeypatch.setenv(SCOPE_DIR_ENV, str(tmp_path))
        with World(process_scope=mark_scope) as world:
            world.start_in_subprocess(idle_loop, idle_loop)
            names = [process.name for process in world.background_processes]
            _wait_for([tmp_path / f'{name}.entered' for name in names])
        assert names == ['idle_loop', 'idle_loop.2']
        pids = {(tmp_path / f'{name}.entered').read_text() for name in names}
        assert len(pids) == 2


class TestWorld:
    """Test the World class."""

    @pytest.mark.parametrize('pipe_fn_name', ['mp_pipes', 'local_pipe'])
    def test_world_pipe_creation(self, pipe_fn_name):
        """Test that World.pipe creates emitter and reader pair."""
        with World() as world:
            emitter, reader = getattr(world, pipe_fn_name)()

            assert isinstance(emitter, SignalEmitter)
            assert isinstance(reader, SignalReceiver)

    def test_background_process(self):
        """Test that background processes will run simple control loop."""
        world = World()
        with world:
            emitter, receiver = world.mp_pipes()
            assert isinstance(receiver, SignalReceiver)
            world.start_in_subprocess(partial(heartbeat_loop, emitter))

            assert len(world.background_processes) == 1

            # Stopping before the child reaches its loop body would leave the loop untested: the generator
            # sees a set flag on its first condition and returns without ever running the body.
            deadline = time.monotonic() + 30
            while receiver.read() is None:
                assert time.monotonic() < deadline, 'background process never entered its control loop'
                time.sleep(0.01)

            # Set the private flag by hand: outside the context manager the process exit code is unreachable.
            world._stop_flag.set()
            world.background_processes[0].join(timeout=30)
            assert not world.background_processes[0].is_alive()
            assert world.background_processes[0].exitcode == 0

    @pytest.mark.parametrize('pipe_fn_name', ['mp_pipes', 'local_pipe'])
    def test_world_pipe_communication(self, pipe_fn_name):
        """Test that pipe emitter and reader can communicate."""
        with World() as world:
            emitter, reader = getattr(world, pipe_fn_name)()

            # Initially reader should return None
            assert reader.read() is None

            for message in ['test_message_1', 'test_message_2', 'test_message_3']:
                # Emit a message
                emitter.emit(message)

                # Reader should now have the message
                result = reader.read()
                assert isinstance(result, Message)
                assert result.data == message
                assert result.updated is True

                stale_result = reader.read()
                assert isinstance(stale_result, Message)
                assert stale_result.data == message
                assert stale_result.updated is False

    @pytest.mark.parametrize('pipe_fn_name', ['mp_pipes', 'local_pipe'])
    def test_world_pipe_maxsize_zero_keeps_every_message(self, pipe_fn_name):
        with World() as world:
            emitter, reader = getattr(world, pipe_fn_name)(maxsize=0)
            for i in range(50):
                emitter.emit(i)
            assert [reader.read().data for _ in range(50)] == list(range(50))

    def test_world_context_manager_enter(self):
        """Test that World.__enter__ returns self."""
        world = World()
        with world as w:
            assert w is world

    def test_world_context_manager_should_stop(self):
        """Test that should_stop becomes True after exiting context."""
        world = World()

        # Initially should_stop is False
        assert world.should_stop is False

        # Use as context manager
        with world:
            assert world.should_stop is False

        # After exiting context, should_stop should be True
        assert world.should_stop is True

    def test_world_context_manager_stops_background_processes(self):
        """Test that background processes are stopped when exiting context."""
        world = World()

        with world:
            # Start a background process
            world.start_in_subprocess(dummy_process)

            # Verify process is running
            assert len(world.background_processes) == 1
            assert world.background_processes[0].is_alive()

            # should_stop should still be False while in context
            assert world.should_stop is False

        # After exiting context, should_stop should be True
        assert world.should_stop is True

        # Background processes should be terminated and cleaned up
        # We can't check is_alive() after exit because processes are closed
        assert len(world.background_processes) == 1

    def test_world_context_manager_with_exception(self):
        """Test that background processes are stopped even when exception occurs."""
        world = World()

        try:
            with world:
                # Start a background process
                world.start_in_subprocess(dummy_process)

                # Verify process is running
                assert len(world.background_processes) == 1
                assert world.background_processes[0].is_alive()

                # Raise an exception to test cleanup
                raise ValueError('Test exception')
        except ValueError:
            pass  # Expected exception

        # After exiting context (even with exception), should_stop should be True
        assert world.should_stop is True

        # Background processes should be terminated and cleaned up
        # We can't check is_alive() after exit because processes are closed
        assert len(world.background_processes) == 1

    def test_mp_pipes_uses_queue_for_non_shared_memory_payloads(self):
        with World() as world:
            emitter, reader = world.mp_pipes()

            emitter.emit('hello', time=Time(source=123))

            message = reader.read()
            assert message is not None
            assert message.data == 'hello'
            assert message is not None
            assert message.time['source'] == 123
            assert message.updated is True
            assert hasattr(emitter, 'uses_shared_memory') and not emitter.uses_shared_memory
            assert hasattr(reader, 'uses_shared_memory') and not reader.uses_shared_memory

            message2 = reader.read()
            assert message2 is not None
            assert message2.updated is False

    def test_mp_pipes_switches_to_shared_memory_when_supported(self):
        with World() as world:
            emitter, reader = world.mp_pipes()

            payload = DummySMValue(3.14)
            emitter.emit(payload, time=Time(source=456))

            message = reader.read()
            assert message is not None
            assert isinstance(message.data, DummySMValue)
            assert message.data.value == pytest.approx(3.14)
            assert message is not None
            assert message.time['source'] == 456
            assert message.updated is True
            assert emitter.uses_shared_memory
            assert reader.uses_shared_memory

            # Subsequent read without new data should mark message as stale
            message2 = reader.read()
            assert message2 is not None
            assert message2.updated is False
            assert message2.data == message.data

    def test_mp_pipes_rejects_incompatible_payload_after_shared_memory_selected(self):
        with World() as world:
            emitter, _ = world.mp_pipes()

            emitter.emit(DummySMValue(1.0))

            with pytest.raises(TypeError, match='Shared memory transport selected'):  # type: ignore[arg-type]
                emitter.emit('not-compatible')

    @staticmethod
    def _one_mp_pipe(
        world: World, transport: TransportMode = TransportMode.UNDECIDED
    ) -> tuple[MultiprocessEmitter, MultiprocessReceiver]:
        emitter, reader = world.mp_pipes(transport=transport)
        assert isinstance(emitter, MultiprocessEmitter) and isinstance(reader, MultiprocessReceiver)
        return emitter, reader

    @staticmethod
    def _read(reader: SignalReceiver) -> Message:
        message = reader.read()
        assert message is not None
        return message

    def test_mp_pipes_carry_a_signal_error_beside_shared_memory(self):
        with World() as world:
            emitter, reader = self._one_mp_pipe(world)
            emitter.emit(DummySMValue(1.0), time=Time(capture=1))
            assert self._read(reader).data.value == pytest.approx(1.0)

            error = SignalError('camera lost')
            emitter.emit(error, time=Time(capture=2))

            message = self._read(reader)
            assert (message.data.args, message.time['capture'], message.updated) == (error.args, 2, True)
            with pytest.raises(SignalError, match='camera lost'):
                _ = reader.value
            assert self._read(reader).updated is False

            emitter.emit(DummySMValue(3.0), time=Time(capture=3))
            message = self._read(reader)
            assert (message.data.value, message.time['capture'], message.updated) == (pytest.approx(3.0), 3, True)
            assert emitter.uses_shared_memory and reader.uses_shared_memory

    def test_mp_pipes_give_the_newest_of_errors_and_shared_memory_payloads(self):
        with World() as world:
            emitter, reader = self._one_mp_pipe(world)
            emitter.emit(DummySMValue(1.0), time=Time(capture=1))
            emitter.emit(SignalError('lost'), time=Time(capture=2))
            emitter.emit(DummySMValue(3.0), time=Time(capture=3))

            message = self._read(reader)
            assert (message.data.value, message.time['capture']) == (pytest.approx(3.0), 3)

            emitter.emit(SignalError('lost again'), time=Time(capture=4))
            message = self._read(reader)
            assert (message.data.args, message.time['capture']) == (('lost again',), 4)

    def test_a_signal_error_does_not_choose_the_transport(self):
        with World() as world:
            emitter, reader = self._one_mp_pipe(world)
            emitter.emit(SignalError('camera absent'), time=Time(capture=1))

            assert self._read(reader).data.args == ('camera absent',)
            assert not emitter.uses_shared_memory and not reader.uses_shared_memory

            emitter.emit(DummySMValue(2.0), time=Time(capture=2))
            message = self._read(reader)
            assert (message.data.value, message.time['capture']) == (pytest.approx(2.0), 2)
            assert emitter.uses_shared_memory and reader.uses_shared_memory

    def test_a_shared_memory_receiver_reads_a_signal_error_before_the_first_payload(self):
        with World() as world:
            emitter, reader = self._one_mp_pipe(world, TransportMode.SHARED_MEMORY)
            emitter.emit(SignalError('camera absent'), time=Time(capture=1))
            assert self._read(reader).data.args == ('camera absent',)

            emitter.emit(DummySMValue(2.0), time=Time(capture=2))
            message = self._read(reader)
            assert (message.data.value, message.time['capture']) == (pytest.approx(2.0), 2)

    def test_mp_pipes_carry_a_signal_error_on_a_queue_transport(self):
        with World() as world:
            emitter, reader = self._one_mp_pipe(world)
            emitter.emit('hello', time=Time(capture=1))
            assert self._read(reader).data == 'hello'

            emitter.emit(SignalError('lost'), time=Time(capture=2))
            assert self._read(reader).data.args == ('lost',)

            emitter.emit('again', time=Time(capture=3))
            assert self._read(reader).data == 'again'

    @pytest.mark.parametrize('transport', [TransportMode.QUEUE, TransportMode.SHARED_MEMORY])
    def test_a_pipe_carries_a_payload_of_a_module_that_the_manager_process_cannot_import(self, monkeypatch, transport):
        module = ModuleType('pimm_tests_module_of_this_process_only')
        payload_type = type('Payload', (DummySMValue,), {'__module__': module.__name__})
        vars(module)[payload_type.__name__] = payload_type
        monkeypatch.setitem(sys.modules, module.__name__, module)
        with World() as world:
            emitter, reader = self._one_mp_pipe(world, transport)
            emitter.emit(payload_type(2.0))
            message = self._read(reader)
            assert (type(message.data), message.data.value) == (payload_type, pytest.approx(2.0))

    def test_a_read_during_an_emit_onto_a_full_queue_gets_the_new_message(self, monkeypatch):
        class ReadAfterEachCall:
            """Stands for an emitter's message store, and makes ``reader`` read once after each call to the store."""

            def __init__(self, store: Any, reader: SignalReceiver):
                self._store = store
                self._reader = reader
                self.reads: list[Message | None] = []

            def __getattr__(self, name: str) -> Any:
                method = getattr(self._store, name)

                def call(*args: Any, **kwargs: Any) -> Any:
                    try:
                        return method(*args, **kwargs)
                    finally:
                        self.reads.append(self._reader.read())

                return call

        with World() as world:
            emitter, reader = self._one_mp_pipe(world, TransportMode.QUEUE)
            emitter.emit('old')
            store = ReadAfterEachCall(emitter._queues[0], reader)
            monkeypatch.setattr(emitter, '_queues', [store])

            emitter.emit('new')

            assert all(message is not None and message.updated for message in store.reads)
            assert self._read(reader).data == 'new'


class TestWorldControlSystems:
    """Tests exercising ControlSystem wiring and scheduling."""

    def test_connect_enforces_unique_receiver(self):
        producer = DummyControlSystem('producer')
        consumer = DummyControlSystem('consumer')

        with World() as world:
            world.connect(producer.emitter, consumer.receiver)
            with pytest.raises(AssertionError):
                world.connect(producer.emitter, consumer.receiver)

    @pytest.mark.parametrize('wrapped_first', [False, True])
    def test_mirror_from_emitter_creates_receiver_and_applies_wrapper(self, wrapped_first):
        system = DummyControlSystem('loop')
        captured: dict[str, SignalEmitter] = {}

        class RecordingEmitter(SignalEmitter[str]):
            def __init__(self, downstream: SignalEmitter[str]):
                self.downstream = downstream
                self.payloads: list[tuple[str, int]] = []

            def _emit(self, data: str, time: Time):
                self.payloads.append((data, time['source']))
                self.downstream._emit(f'wrapped-{data}', time)

        def wrapper(emitter: SignalEmitter[str]) -> SignalEmitter[str]:
            captured['transport'] = emitter
            recording = RecordingEmitter(emitter)
            captured['wrapper'] = recording
            return recording

        with World(virtual_time=True) as world:
            if wrapped_first:
                mirrored = world.pair(system.emitter, emitter_wrapper=wrapper)
                unwrapped = world.pair(system.emitter)
            else:
                unwrapped = world.pair(system.emitter)
                mirrored = world.pair(system.emitter, emitter_wrapper=wrapper)

            assert isinstance(mirrored, ControlSystemReceiver)

            world.start(system)
            assert isinstance(world.clock, VirtualClock)
            world.clock.advance_to_ns(100)
            sent_ts = 987_654_321
            system.emitter.emit('payload', time=Time(source=sent_ts))
            message = mirrored.read()
            assert message is not None
            assert message.data == 'wrapped-payload'
            assert message is not None
            assert message.time['source'] == sent_ts
            assert message.time[EMITTED_WORLD] == 100
            plain_message = unwrapped.read()
            assert plain_message is not None
            assert plain_message.data == 'payload'
            assert plain_message.time[(EMITTED_WALL, EMITTED_WORLD)] == message.time[(EMITTED_WALL, EMITTED_WORLD)]

            assert isinstance(captured['transport'], LocalQueueEmitter)
            assert captured['transport'] is not system.emitter
            assert isinstance(captured['wrapper'], RecordingEmitter)
            assert captured['wrapper'].payloads == [('payload', sent_ts)]

    def test_mirror_from_receiver_creates_emitter_and_applies_wrapper(self):
        system = DummyControlSystem('loop')
        wrapper = Mock(side_effect=lambda receiver: receiver)

        with World(virtual_time=True) as world:
            mirrored = world.pair(system.receiver, receiver_wrapper=wrapper)

            assert isinstance(mirrored, ControlSystemEmitter)
            wrapper.assert_not_called()

            world.start(system)
            assert wrapper.call_count == 1
            (wrapped_receiver,), _ = wrapper.call_args
            assert isinstance(wrapped_receiver, SignalReceiver)

            sent_ts = 123_456_789
            mirrored.emit('payload', time=Time(source=sent_ts))
            message = system.receiver.read()
            assert message is not None
            assert message.data == 'payload'
            assert message is not None
            assert message.time['source'] == sent_ts

    def test_mirror_rejects_unknown_connector(self):
        with World() as world:
            with pytest.raises(ValueError, match='Unsupported connector type'):
                world.pair(object())  # pyright: ignore[reportCallIssue] — the runtime guard is the subject

    def test_start_sets_up_local_connections(self):
        producer = DummyControlSystem('producer')
        consumer = DummyControlSystem('consumer')
        with World(virtual_time=True) as world:
            world.connect(producer.emitter, consumer.receiver)

            scheduler = world.start([producer, consumer])

            producer.emitter.emit('payload')
            result = consumer.receiver.read()
            assert result is not None
            assert result.data == 'payload'
            assert result is not None
            assert result.time[EMITTED_WORLD] == 0

            sleeps = list(scheduler)
            assert sleeps == [Yield()]
            assert world.should_stop

            assert len(producer.invocations) == 1
            assert len(consumer.invocations) == 1
            producer_stop_reader, producer_clock = producer.invocations[0]
            consumer_stop_reader, consumer_clock = consumer.invocations[0]
            assert isinstance(producer_stop_reader, StopFlagReceiver)
            assert isinstance(consumer_stop_reader, StopFlagReceiver)
            assert producer_clock is world.clock
            assert consumer_clock is world.clock

    def test_start_uses_mp_pipes_for_cross_process_connections(self, monkeypatch):
        main_cs = DummyControlSystem('main')
        background_cs = DummyControlSystem('background')

        captured_clocks = []

        def fake_mp_pipes(self, maxsize=1, clock=None, **kwargs):
            captured_clocks.append(clock)
            return self.local_pipe(maxsize)

        monkeypatch.setattr(World, 'mp_pipes', fake_mp_pipes)

        started_background = []

        def fake_start_in_subprocess(self, *loops, shutdown_policy):
            started_background.append(loops)

        monkeypatch.setattr(World, 'start_in_subprocess', fake_start_in_subprocess)

        with World(virtual_time=True) as world:
            world.connect(background_cs.emitter, main_cs.receiver)

            scheduler = world.start(main_process=main_cs, background=background_cs)

            background_cs.emitter.emit('payload')
            result = main_cs.receiver.read()
            assert result is not None
            assert result.data == 'payload'

            assert captured_clocks and isinstance(captured_clocks[0], SystemClock)
            assert [loop.cs for (loop,) in started_background] == [background_cs]
            assert background_cs.invocations == []

            sleeps = list(scheduler)
            assert sleeps == [Yield()]
            assert len(main_cs.invocations) == 1
            stop_reader, used_clock = main_cs.invocations[0]
            assert isinstance(stop_reader, StopFlagReceiver)
            assert used_clock is world.clock

    def test_start_cross_process_local_emitter_uses_world_clock(self, monkeypatch):
        main_cs = DummyControlSystem('main')
        background_cs = DummyControlSystem('background')

        captured_clocks = []

        def fake_mp_pipes(self, maxsize=1, clock=None, **kvargs):
            captured_clocks.append(clock)
            return self.local_pipe(maxsize)

        monkeypatch.setattr(World, 'mp_pipes', fake_mp_pipes)

        started_background = []

        def fake_start_in_subprocess(self, *loops, shutdown_policy):
            started_background.append(loops)

        monkeypatch.setattr(World, 'start_in_subprocess', fake_start_in_subprocess)

        with World(virtual_time=True) as world:
            world.connect(main_cs.emitter, background_cs.receiver)

            scheduler = world.start(main_process=main_cs, background=background_cs)

            main_cs.emitter.emit('payload', time=Time(source=11_000))
            result = background_cs.receiver.read()
            assert result is not None
            assert result.data == 'payload'
            assert result is not None
            assert result.time['source'] == 11_000

            assert captured_clocks == [world.clock]
            assert [loop.cs for (loop,) in started_background] == [background_cs]

            sleeps = list(scheduler)
            assert sleeps == [Yield()]
            assert len(main_cs.invocations) == 1
            stop_reader, used_clock = main_cs.invocations[0]
            assert isinstance(stop_reader, StopFlagReceiver)
            assert used_clock is world.clock

    def test_start_handles_empty_main_process(self, monkeypatch):
        background_cs = DummyControlSystem('background')

        started_background = []

        def fake_start_in_subprocess(self, *loops, shutdown_policy):
            started_background.append(loops)

        monkeypatch.setattr(World, 'start_in_subprocess', fake_start_in_subprocess)

        with World(virtual_time=True) as world:
            scheduler = world.start([], background=background_cs)

            assert [loop.cs for (loop,) in started_background] == [background_cs]
            assert list(scheduler) == []

    def test_start_requires_known_emitter_owner(self):
        known = DummyControlSystem('known')
        unknown = DummyControlSystem('unknown')

        with World() as world:
            world.connect(unknown.emitter, known.receiver)

            with pytest.raises(ValueError, match='Emitter .* is not in any control system'):
                world.start(main_process=known)

    def test_start_requires_known_receiver_owner(self):
        producer = DummyControlSystem('producer')
        missing_consumer = DummyControlSystem('missing_consumer')

        with World() as world:
            world.connect(producer.emitter, missing_consumer.receiver)

            with pytest.raises(ValueError, match='Receiver .* is not in any control system'):
                world.start(main_process=producer)

    def test_start_rejects_duplicate_control_systems(self):
        main_cs = DummyControlSystem('main')
        background_cs = DummyControlSystem('background')

        with World() as world:
            with pytest.raises(ValueError, match='listed more than once'):
                world.start(main_process=main_cs, background=[background_cs, background_cs])

            with pytest.raises(ValueError, match='listed more than once'):
                world.start(main_process=main_cs, background=[background_cs, main_cs])


def _kill_own_process(signum: int) -> None:
    os.kill(os.getpid(), signum)


def _raise_in_own_process() -> None:
    raise RuntimeError('the device is gone')


class EndsItsProcess(ControlSystem):
    """Waits in a background process until `after` is set, then calls `end` in that process."""

    def __init__(self, end: Callable[[], object], after):
        self._end = end
        self._after = after

    def run(self, should_stop, clock):
        while not self._after.is_set():
            yield Sleep(0.01)
        self._end()
        while not should_stop.value:
            yield Sleep(0.01)


# Integration tests
class TestAnyControlSystemEndsTheWorld:
    """Either foreground or background completion stops the world."""

    def test_a_main_process_loop_returning_stops_the_world(self):
        seen = mp.Value('i', 0)
        with World() as world:
            world.run([Finisher(3), StopWatcher(seen)])
        assert seen.value == 1

    def test_a_background_loop_returning_stops_the_world(self):
        seen = mp.Value('i', 0)
        with World() as world:
            world.run(StopWatcher(seen), Finisher(3))
        assert seen.value == 1

    @pytest.mark.parametrize(
        ('end', 'exitcode'),
        [
            (partial(_kill_own_process, signal.SIGKILL), -signal.SIGKILL),
            (partial(os._exit, 3), 3),
            (_raise_in_own_process, 1),
        ],
        ids=['signal', 'non-zero-exit', 'raise'],
    )
    def test_a_failed_background_process_stops_the_world_and_raises_after_the_teardown(self, end, exitcode):
        ctx = mp.get_context('spawn')
        ready, holding, release, closed = (ctx.Event() for _ in range(4))
        release.set()
        survivor = ShutdownWaiter(ready, holding, release, closed)
        seen = mp.Value('i', 0)
        with pytest.raises(BackgroundProcessError) as raised:
            with World() as world:
                world.run(StopWatcher(seen, rounds=3000), [EndsItsProcess(end, after=ready), survivor])
        assert seen.value == 1
        assert closed.is_set()
        assert raised.value.exitcode == exitcode
        assert 'EndsItsProcess.run' in str(raised.value)

    def test_a_background_process_ended_by_a_stop_signal_stops_the_world_with_no_error(self):
        started = mp.get_context('spawn').Event()
        started.set()
        seen = mp.Value('i', 0)
        with World() as world:
            world.run(
                StopWatcher(seen, rounds=3000), EndsItsProcess(partial(_kill_own_process, signal.SIGTERM), started)
            )
        assert seen.value == 1


class TestIntegration:
    """Integration tests for world components."""

    def test_full_pipeline(self):
        """Test a complete pipeline with World, emitters, and readers."""
        with World() as world:
            # Create communication channels
            emitter1, reader1 = world.mp_pipes()
            emitter2, reader2 = world.mp_pipes()

            # Test data flow
            emitter1.emit('message1')
            emitter2.emit('message2')

            result1 = reader1.read()
            result2 = reader2.read()

            assert result1.data == 'message1'
            assert result2.data == 'message2'


class TestWorldInterleave:
    """Test the World.interleave method with comprehensive scenarios."""

    def test_sleep_starts_when_the_loop_yields(self, monkeypatch):
        now_ns = 0
        calls = []
        with World() as world:
            monkeypatch.setattr(world.clock, 'now_ns', lambda: now_ns)

            def loop(stop_reader, clock):
                nonlocal now_ns
                for _ in range(2):
                    calls.append(clock.now_ns())
                    now_ns += 3_000_000
                    yield Sleep(0.002)

            scheduler = world.interleave(loop)
            pause = next(scheduler)
            assert isinstance(pause, Sleep)
            assert pause.seconds == pytest.approx(0.002)
            now_ns += round(pause.seconds * 1e9)
            next(scheduler)
            assert calls == [0, 5_000_000]
            list(scheduler)

    def test_single_loop(self):
        """Test interleaving with multiple scenarios: single loop, multiple loops, timing, and scheduling."""

        with World(virtual_time=True) as world:
            execution_order = []

            # Test single loop
            def single_loop(stop_reader, clock):
                """Simple loop that runs 2 times."""
                for i in range(2):
                    execution_order.append(f'single_{i}')
                    yield Sleep(0.1)

            sleep_times = list(world.interleave(single_loop))

            # Should have 2 sleep times - one after each execution
            assert len(sleep_times) == 2
            assert execution_order == ['single_0', 'single_1']

            # Stop event should be set after loop completes
            assert world.should_stop

    def test_two_loops(self):
        execution_order = []

        with World(virtual_time=True) as world:

            def loop_a(stop_reader, clock):
                for i in range(2):
                    execution_order.append(f'a_{i}')
                    yield Sleep(0.1)

            def loop_b(stop_reader, clock):
                for i in range(2):
                    execution_order.append(f'b_{i}')
                    yield Sleep(0.1)

            sleep_times = list(world.interleave(loop_a, loop_b))

            # Each instant runs both loops once, so two rounds of Sleep(0.1) yield two commands.
            assert len(sleep_times) == 2

            # Both loops should have executed all their steps
            assert len([item for item in execution_order if item.startswith('a_')]) == 2
            assert len([item for item in execution_order if item.startswith('b_')]) == 2

            # Stop event should be set after first loop completes
            assert world.should_stop

    def test_no_loops(self):
        with World(virtual_time=True) as world:
            sleep_times = list(world.interleave())
            assert len(sleep_times) == 0
            assert not world.should_stop

        # Test exception handling

    def test_failing_loop(self):
        with World(virtual_time=True) as world:
            execution_order = []

            def failing_loop(stop_reader, clock):
                """Loop that raises an exception."""
                execution_order.append('before_exception')
                raise ValueError('Test exception')
                yield Sleep(0.1)  # This should never be reached

            # The exception should be raised and stop the interleave
            with pytest.raises(ValueError, match='Test exception'):
                list(world.interleave(failing_loop))

            assert 'before_exception' in execution_order

    def test_interleave_stop_behavior(self):
        """Test stop flag behavior: early stopping and completion detection."""

        with World(virtual_time=True) as world:
            execution_order = []

            def stop_checking_loop(stop_reader, clock):
                """Loop that checks stop signal and exits early."""
                for i in range(10):  # Would run 10 times if not stopped
                    if stop_reader.value:
                        execution_order.append(f'stopped_at_{i}')
                        return
                    execution_order.append(f'step_{i}')
                    yield Sleep(0.1)

            def short_loop(stop_reader, clock):
                """Short loop that completes quickly."""
                for i in range(2):
                    execution_order.append(f'short_{i}')
                    yield Sleep(0.1)

            # The short loop should complete first and set the stop flag
            sleep_times = list(world.interleave(stop_checking_loop, short_loop))

            # Both loops should run some steps
            assert len(sleep_times) >= 3
            assert world.should_stop

            # Should have some execution from both loops
            assert any(item.startswith('step_') for item in execution_order)
            assert any(item.startswith('short_') for item in execution_order)

            # The stop_checking_loop should detect the stop flag and exit early
            assert any(item.startswith('stopped_at_') for item in execution_order)

    def test_interleave_scheduling_order(self):
        """Test that loops are scheduled in the correct order based on their sleep times."""

        with World(virtual_time=True) as world:
            execution_order = []

            def loop_a(stop_reader, clock):
                """Loop A with specific timing."""
                execution_order.append('a_0')
                yield Sleep(0.3)  # Will run next at time 0.3
                execution_order.append('a_1')
                yield Sleep(0.1)  # Will run next at time 0.4

            def loop_b(stop_reader, clock):
                """Loop B with different timing."""
                execution_order.append('b_0')
                yield Sleep(0.1)  # Will run next at time 0.1
                execution_order.append('b_1')
                yield Sleep(0.1)  # Will run next at time 0.2

            sleep_times = list(world.interleave(loop_a, loop_b))

            # Expected execution order based on scheduling:
            # t=0.0: a_0, b_0 (both start simultaneously)
            # t=0.1: b_1 (loop_b scheduled first)
            # t=0.2: (no loops ready)
            # t=0.3: a_1 (loop_a scheduled next)
            # Should have 4 steps total
            assert len(sleep_times) == 4
            assert execution_order == ['a_0', 'b_0', 'b_1', 'a_1']

    def test_interleave_introducing_new_loop_not_affect_order_of_existing_loops(self):
        execution_order = []

        def loop_a(stop_reader, clock):
            for i in range(5):
                execution_order.append(f'a_{i}')
                yield Sleep(0.1)

        def loop_b(stop_reader, clock):
            for i in range(6):
                execution_order.append(f'b_{i}')
            yield Sleep(0.2)

        def loop_c(stop_reader, clock):
            for i in range(7):
                execution_order.append(f'c_{i}')
                yield Sleep(0.3)

        with World(virtual_time=True) as world:
            for _ in world.interleave(loop_a, loop_b):
                pass
            original_order = execution_order.copy()
            execution_order.clear()
            for _ in world.interleave(loop_c, loop_a, loop_c, loop_b, loop_c):
                pass

        execution_order = [item for item in execution_order if not item.startswith('c_')]
        assert execution_order == original_order

    def test_sleep_zero_schedules_its_own_wake_while_yield_waits_for_a_peer(self):
        wakes = []

        def quick(stop_reader: SignalReceiver, clock: Clock) -> Iterator[Command]:
            yield Sleep(0)
            wakes.append(clock.now_ns())
            yield Yield()
            wakes.append(clock.now_ns())

        def slow(stop_reader: SignalReceiver, clock: Clock) -> Iterator[Command]:
            yield Sleep(0.1)

        with World(virtual_time=True) as world:
            for _ in world.interleave(quick, slow):
                pass
        assert wakes == [1, 100_000_000]

    def test_sleep_rejects_negative_durations(self):
        with pytest.raises(ValueError):
            Sleep(-1)

    def test_interleave_yielding_loops_take_turns(self):
        execution_order = []

        def loop_a(stop_reader, clock):
            for i in range(4):
                execution_order.append(f'a_{i}')
                yield Yield()

        def loop_b(stop_reader, clock):
            for i in range(4):
                execution_order.append(f'b_{i}')
                yield Yield()

        with World(virtual_time=True) as world:
            for _ in world.interleave(loop_a, loop_b):
                pass
            original_order = execution_order.copy()

            assert original_order == ['a_0', 'b_0', 'a_1', 'b_1', 'a_2', 'b_2', 'a_3', 'b_3']

    def test_interleave_warns_when_every_loop_yields_with_no_sleeper(self, monkeypatch, caplog):
        """A round where every due loop yields and none sleeps or finishes cannot advance the clock. After
        ``_STALL_WARNING_ROUNDS`` such rounds with no time-master pacing, ``interleave`` warns."""
        monkeypatch.setattr('pimm.world._STALL_WARNING_ROUNDS', 3)

        def yield_forever(stop_reader, clock):
            while True:
                yield Yield()

        with World(virtual_time=True) as world:
            rounds = world.interleave(yield_forever)
            with caplog.at_level(logging.WARNING):
                for _ in range(5):
                    next(rounds)

        assert any('stalled' in r.getMessage().lower() for r in caplog.records)


class TestFakeConnectors:
    """Test communication blocking behavior with FakeEmitter and FakeReceiver."""

    def test_fake_emitter_blocks_communication(self):
        """Test that FakeEmitter prevents signals from reaching a real receiver."""
        producer = DummyControlSystem('producer', steps=1)
        consumer = DummyControlSystem('consumer', steps=1)

        fake_emitter = FakeEmitter(producer)

        with World() as world:
            # Connect fake emitter to real receiver
            world.connect(fake_emitter, consumer.receiver)

            # Start the control systems
            scheduler = world.start([producer, consumer])
            list(scheduler)

            # Real receiver should not receive anything (returns None initially)
            result = consumer.receiver.read()
            assert result is None

    def test_fake_receiver_blocks_communication(self):
        """Test that FakeReceiver prevents signals from a real emitter."""
        producer = DummyControlSystem('producer', steps=1)
        consumer = DummyControlSystem('consumer', steps=1)

        fake_receiver = FakeReceiver(consumer)

        with World() as world:
            # Connect real emitter to fake receiver
            world.connect(producer.emitter, fake_receiver)

            # Start the control systems
            scheduler = world.start([producer, consumer])

            producer.emitter.emit('test_data')
            # FakeReceiver._bind raises, so the run ends without error only if World never bound it
            list(scheduler)

            assert consumer.receiver.read() is None

    def test_both_fake_connectors_no_error(self):
        """Test that connecting FakeEmitter to FakeReceiver causes no errors."""
        producer = DummyControlSystem('producer', steps=1)
        consumer = DummyControlSystem('consumer', steps=1)

        fake_emitter = FakeEmitter(producer)
        fake_receiver = FakeReceiver(consumer)

        with World() as world:
            world.connect(fake_emitter, fake_receiver)

            # Should not raise any errors
            scheduler = world.start([producer, consumer])
            list(scheduler)

            # Connection should be ignored
            assert len(world._connections) == 0

    def test_real_connections_work_alongside_fake_connections(self):
        """Test that real connections work properly when fake connections are present."""
        producer1 = DummyControlSystem('producer1', steps=1)
        producer2 = DummyControlSystem('producer2', steps=1)
        consumer1 = DummyControlSystem('consumer1', steps=1)
        consumer2 = DummyControlSystem('consumer2', steps=1)

        fake_emitter = FakeEmitter(producer1)
        fake_receiver = FakeReceiver(consumer1)

        with World() as world:
            # Add fake connections
            world.connect(fake_emitter, consumer1.receiver)
            world.connect(producer2.emitter, fake_receiver)

            # Add real connection
            world.connect(producer2.emitter, consumer2.receiver)

            scheduler = world.start([producer1, producer2, consumer1, consumer2])

            # Send data through real connection
            producer2.emitter.emit('real_data', time=Time(source=456))

            list(scheduler)

            # Real connection should work
            result = consumer2.receiver.read()
            assert result is not None
            assert result.data == 'real_data'
            assert result is not None
            assert result.time['source'] == 456

            # Fake connections should not deliver data
            assert consumer1.receiver.read() is None


class TestReceiverDict:
    """Test ReceiverDict lazy allocation with fake receiver support."""

    def test_creates_real_receivers_by_default(self):
        """Test that ReceiverDict creates real receivers by default."""
        system = DummyControlSystem('test')
        receivers = ReceiverDict(system)

        receiver = receivers['test_key']
        assert isinstance(receiver, ControlSystemReceiver)
        assert not isinstance(receiver, FakeReceiver)
        assert receiver.owner is system

    def test_creates_fake_receivers_when_all_fake(self):
        """Test that ReceiverDict creates fake receivers when fake=True."""
        system = DummyControlSystem('test')
        receivers = ReceiverDict(system, fake=True)

        receiver1 = receivers['key1']
        receiver2 = receivers['key2']

        assert isinstance(receiver1, FakeReceiver)
        assert isinstance(receiver2, FakeReceiver)
        assert receiver1.owner is system
        assert receiver2.owner is system

    def test_creates_specific_fake_receivers(self):
        """Test that ReceiverDict creates fake receivers for specific keys."""
        system = DummyControlSystem('test')
        receivers = ReceiverDict(system, fake={'fake_key1', 'fake_key2'})

        real_receiver = receivers['real_key']
        fake_receiver1 = receivers['fake_key1']
        fake_receiver2 = receivers['fake_key2']

        assert isinstance(real_receiver, ControlSystemReceiver)
        assert not isinstance(real_receiver, FakeReceiver)

        assert isinstance(fake_receiver1, FakeReceiver)
        assert isinstance(fake_receiver2, FakeReceiver)

    def test_lazy_allocation(self):
        """Test that receivers are only created when accessed."""
        system = DummyControlSystem('test')
        receivers = ReceiverDict(system)

        assert len(receivers) == 0

        _ = receivers['key1']
        assert len(receivers) == 1

        _ = receivers['key2']
        assert len(receivers) == 2

    def test_same_key_returns_same_receiver(self):
        """Test that accessing the same key returns the same receiver instance."""
        system = DummyControlSystem('test')
        receivers = ReceiverDict(system)

        receiver1 = receivers['test_key']
        receiver2 = receivers['test_key']

        assert receiver1 is receiver2

    def test_fake_receivers_block_communication_in_world(self):
        """Test that fake receivers from ReceiverDict block communication."""
        producer = DummyControlSystem('producer', steps=1)
        consumer = DummyControlSystem('consumer', steps=1)
        consumer.inputs = ReceiverDict(consumer, fake={'optional_input'})

        with World() as world:
            # Connect to fake receiver
            world.connect(producer.emitter, consumer.inputs['optional_input'])

            scheduler = world.start([producer, consumer])
            producer.emitter.emit('test_data')
            list(scheduler)

            # Connection should be ignored
            assert len(world._connections) == 0

    def test_names_fix_the_ports_the_dict_has(self):
        """A control system that knows its channels up front has no use for a key it was never built with."""
        receivers = ReceiverDict(DummyControlSystem('test'), names=['a', 'b'])

        assert sorted(receivers) == ['a', 'b']
        assert all(isinstance(receiver, ControlSystemReceiver) for receiver in receivers.values())
        with pytest.raises(KeyError):
            receivers['c']

    def test_named_ports_are_fake_where_asked_for(self):
        receivers = ReceiverDict(DummyControlSystem('test'), names=['a', 'b'], fake={'b'})

        assert not isinstance(receivers['a'], FakeReceiver)
        assert isinstance(receivers['b'], FakeReceiver)

    def test_a_fake_port_the_dict_does_not_have_is_refused(self):
        """The fixed set puts the port out of reach, so the fake spec would sit there doing nothing."""
        with pytest.raises(AssertionError, match='not among the ports'):
            ReceiverDict(DummyControlSystem('test'), names=['a', 'b'], fake={'c'})


class TestEmitterDict:
    """Test EmitterDict lazy allocation with fake emitter support."""

    def test_creates_real_emitters_by_default(self):
        """Test that EmitterDict creates real emitters by default."""
        system = DummyControlSystem('test')
        emitters = EmitterDict(system)

        emitter = emitters['test_key']
        assert isinstance(emitter, ControlSystemEmitter)
        assert not isinstance(emitter, FakeEmitter)
        assert emitter.owner is system

    def test_creates_fake_emitters_when_all_fake(self):
        """Test that EmitterDict creates fake emitters when fake=True."""
        system = DummyControlSystem('test')
        emitters = EmitterDict(system, fake=True)

        emitter1 = emitters['key1']
        emitter2 = emitters['key2']

        assert isinstance(emitter1, FakeEmitter)
        assert isinstance(emitter2, FakeEmitter)
        assert emitter1.owner is system
        assert emitter2.owner is system

    def test_creates_specific_fake_emitters(self):
        """Test that EmitterDict creates fake emitters for specific keys."""
        system = DummyControlSystem('test')
        emitters = EmitterDict(system, fake={'fake_key1', 'fake_key2'})

        real_emitter = emitters['real_key']
        fake_emitter1 = emitters['fake_key1']
        fake_emitter2 = emitters['fake_key2']

        assert isinstance(real_emitter, ControlSystemEmitter)
        assert not isinstance(real_emitter, FakeEmitter)

        assert isinstance(fake_emitter1, FakeEmitter)
        assert isinstance(fake_emitter2, FakeEmitter)

    def test_lazy_allocation(self):
        """Test that emitters are only created when accessed."""
        system = DummyControlSystem('test')
        emitters = EmitterDict(system)

        assert len(emitters) == 0

        _ = emitters['key1']
        assert len(emitters) == 1

        _ = emitters['key2']
        assert len(emitters) == 2

    def test_same_key_returns_same_emitter(self):
        """Test that accessing the same key returns the same emitter instance."""
        system = DummyControlSystem('test')
        emitters = EmitterDict(system)

        emitter1 = emitters['test_key']
        emitter2 = emitters['test_key']

        assert emitter1 is emitter2

    def test_fake_emitters_block_communication_in_world(self):
        """Test that fake emitters from EmitterDict block communication."""
        producer = DummyControlSystem('producer', steps=1)
        consumer = DummyControlSystem('consumer', steps=1)
        producer.outputs = EmitterDict(producer, fake={'optional_output'})

        with World() as world:
            # Connect from fake emitter
            world.connect(producer.outputs['optional_output'], consumer.receiver)

            scheduler = world.start([producer, consumer])
            list(scheduler)

            # Connection should be ignored
            assert len(world._connections) == 0

    def test_mixed_real_and_fake_emitters(self):
        """Test EmitterDict with mixed real and fake emitters in wiring."""
        producer = DummyControlSystem('producer', steps=1)
        consumer1 = DummyControlSystem('consumer1', steps=1)
        consumer2 = DummyControlSystem('consumer2', steps=1)
        producer.outputs = EmitterDict(producer, fake={'fake_output'})

        with World() as world:
            # Connect fake emitter
            world.connect(producer.outputs['fake_output'], consumer1.receiver)
            # Connect real emitter
            world.connect(producer.outputs['real_output'], consumer2.receiver)

            scheduler = world.start([producer, consumer1, consumer2])

            # Send data through real output
            producer.outputs['real_output'].emit('real_data')

            list(scheduler)

            # Only real connection should exist
            assert len(world._connections) == 1

            # Real connection should work
            result = consumer2.receiver.read()
            assert result is not None
            assert result.data == 'real_data'

            # Fake connection should not deliver data
            assert consumer1.receiver.read() is None

    def test_names_fix_the_ports_the_dict_has(self):
        """A control system that knows its channels up front has no use for a key it was never built with."""
        emitters = EmitterDict(DummyControlSystem('test'), names=['a', 'b'])

        assert sorted(emitters) == ['a', 'b']
        assert all(isinstance(emitter, ControlSystemEmitter) for emitter in emitters.values())
        with pytest.raises(KeyError):
            emitters['c']

    def test_named_ports_are_fake_where_asked_for(self):
        emitters = EmitterDict(DummyControlSystem('test'), names=['a', 'b'], fake={'b'})

        assert not isinstance(emitters['a'], FakeEmitter)
        assert isinstance(emitters['b'], FakeEmitter)

    def test_a_fake_port_the_dict_does_not_have_is_refused(self):
        """The fixed set puts the port out of reach, so the fake spec would sit there doing nothing."""
        with pytest.raises(AssertionError, match='not among the ports'):
            EmitterDict(DummyControlSystem('test'), names=['a', 'b'], fake={'c'})


# Enough iterations that a per-cycle line would be unmistakable against the handful of event lines.
LOGGING_LOOP_ITERATIONS = 200
# What `logging_loop` emits and the assertions look for, on the child's root logger and on a library's.
CHILD_LINE = 'child-own-info-line'
LIBRARY_LINE = 'library-info-line'


# Module scope for the same reason as `heartbeat_loop`: `start_in_subprocess` pickles the loop.
def logging_loop(stop_reader, clock):
    """Control loop logging two lines up front and none per cycle, then spinning."""
    logging.info(CHILD_LINE)
    logging.getLogger('websockets.client').info(LIBRARY_LINE)
    for _ in range(LOGGING_LOOP_ITERATIONS):
        yield Sleep(0.001)


# What `pimm.world` logs for this loop when it ends the World, spelled once for the assertions.
STOP_LINE = f'Stopping background process by {logging_loop.__name__}'


class TestChildLogging:
    """Nothing calls `init_logging` in a spawned child, so `_bg_wrapper` is the only thing that
    configures it."""

    @staticmethod
    def _stderr_of_a_logging_child_at(capfd, monkeypatch, level: str) -> str:
        """The child's stderr with `LOG_LEVEL` set to `level` for the spawn."""
        monkeypatch.setenv(LOG_LEVEL_ENV, level)
        return TestChildLogging._stderr_of_a_logging_child(capfd)

    @staticmethod
    def _stderr_of_a_logging_child(capfd) -> str:
        with World() as world:
            world.start_in_subprocess(logging_loop)
            process = world.background_processes[0]
            process.join(timeout=30)
            assert not process.is_alive(), 'the logging child never exited'
        # The parent's own records go to pytest's logging handler, so what reaches fd 2 is the child's.
        return capfd.readouterr().err

    def test_child_info_reaches_stderr_in_the_shared_format(self, capfd):
        err = self._stderr_of_a_logging_child(capfd)

        assert CHILD_LINE in err
        # The line naming which control system ended the World. A child at the stdlib default drops it.
        assert STOP_LINE in err
        # `[INFO] (world.py:NNN)` is `LOG_FORMAT`; the stdlib fallback would render `INFO:root:`.
        assert re.search(rf'\[INFO] \(world\.py:\d+\) {re.escape(STOP_LINE)}', err), err

    def test_child_log_volume_counts_events_not_cycles(self, capfd):
        err = self._stderr_of_a_logging_child(capfd)

        # The child logged twice and stopped once, over `LOGGING_LOOP_ITERATIONS` iterations. A line
        # whose rate followed the control loop rather than the events would land two orders of
        # magnitude above this bound.
        lines = [line for line in err.splitlines() if line.strip()]
        assert len(lines) <= 4, f'{len(lines)} lines over {LOGGING_LOOP_ITERATIONS} iterations:\n{err}'

    def test_noisy_library_stays_at_warning_in_the_child(self, capfd):
        err = self._stderr_of_a_logging_child(capfd)

        # Pins the noisy-library boundary: a blanket `basicConfig(level=INFO)` would let this through.
        assert CHILD_LINE in err, 'the child never logged at all, so this proves nothing'
        assert LIBRARY_LINE not in err

    def test_a_requested_suppression_reaches_the_child(self, capfd, monkeypatch):
        """`LOG_LEVEL` reaches a control system: a child that fixed its own level would go on
        emitting INFO through a requested suppression."""
        err = self._stderr_of_a_logging_child_at(capfd, monkeypatch, 'ERROR')

        assert CHILD_LINE not in err, err
        assert STOP_LINE not in err, err

    def test_a_lower_threshold_does_not_pull_the_noisy_libraries_down_with_it(self, capfd, monkeypatch):
        """The library pin is a floor, so lowering the root threshold must not un-pin the noisy
        libraries."""
        err = self._stderr_of_a_logging_child_at(capfd, monkeypatch, 'DEBUG')

        assert CHILD_LINE in err, err
        assert LIBRARY_LINE not in err, err


class ShutdownWaiter(ControlSystem):
    shutdown_policy = ShutdownPolicy.WAIT_FOR_COMPLETION

    def __init__(self, ready, holding, release, closed):
        self.ready, self.holding, self.release, self.closed = ready, holding, release, closed

    def run(self, should_stop, clock):
        self.ready.set()
        while not should_stop.value:
            yield Sleep(0.01)
        self.holding.set()
        while not self.release.is_set():
            yield Sleep(0.01)
        self.closed.set()


def test_world_waits_for_device_shutdown_and_ctrl_c_does_not_interrupt_it(monkeypatch):
    ctx = mp.get_context('spawn')
    ready, holding, release, closed = (ctx.Event() for _ in range(4))
    waiter = ShutdownWaiter(ready, holding, release, closed)
    with World() as world:
        world.start([], waiter)
        process = world.background_processes[0]
        join = process.join

        def wait_for_device(timeout):
            try:
                assert timeout is None
                assert holding.wait(5)
                assert process.is_alive()
                assert not closed.is_set()
            finally:
                release.set()
                join(timeout=5)

        monkeypatch.setattr(process, 'join', wait_for_device)
        assert ready.wait(5)
        os.kill(process.pid, signal.SIGINT)
        time.sleep(0.05)
        assert process.is_alive()
        assert not world.should_stop
    assert closed.is_set()


def test_a_signal_while_a_protected_child_spawns_still_registers_and_joins_it(monkeypatch):
    ctx = mp.get_context('spawn')
    ready, holding, release, closed = (ctx.Event() for _ in range(4))
    release.set()
    start = SpawnProcess.start

    def interrupted_start(process):
        start(process)
        signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(SpawnProcess, 'start', interrupted_start)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    world = World()
    try:
        with pytest.raises(KeyboardInterrupt):
            with world:
                world.start([], ShutdownWaiter(ready, holding, release, closed))
        assert len(world.background_processes) == 1
        assert not ready.is_set()  # born stopped, so its loop never ran
    finally:
        signal.signal(signal.SIGINT, previous)


def test_world_keeps_the_timeout_for_ordinary_control_systems(monkeypatch):
    with World() as world:
        world.start([], Finisher(1))
        process = world.background_processes[0]
        join = Mock(wraps=process.join)
        monkeypatch.setattr(process, 'join', join)
    join.assert_called_once_with(timeout=90.0)


def test_world_finishes_protected_foreground_shutdown_on_context_exit():
    ready, holding, release, closed = (threading.Event() for _ in range(4))
    release.set()
    with World(virtual_time=True) as world:
        loop = world.start(ShutdownWaiter(ready, holding, release, closed))
        next(loop)
        assert ready.is_set()
        assert not closed.is_set()
    assert holding.is_set()
    assert closed.is_set()


@pytest.mark.parametrize('failure', [RuntimeError('sibling failed'), KeyboardInterrupt()])
def test_sibling_failure_closes_ordinary_foreground_loops_on_the_owner_thread(failure):
    closed = []
    owner = threading.get_ident()

    class Holding(ControlSystem):
        def run(self, should_stop, clock):
            try:
                while not should_stop.value:
                    yield Sleep(0.01)
            finally:
                closed.append(threading.get_ident())

    class Failing(ControlSystem):
        def run(self, should_stop, clock):
            yield Sleep(0.01)
            raise failure

    with pytest.raises(type(failure)) as raised:
        with World(virtual_time=True) as world:
            world.run([Holding(), Failing()])
    assert raised.value is failure
    assert closed == [owner]


def test_an_interrupted_sleep_closes_foreground_loops_on_the_owner_thread(monkeypatch):
    closed = []
    owner = threading.get_ident()

    class Holding(ControlSystem):
        def run(self, should_stop, clock):
            try:
                while not should_stop.value:
                    yield Sleep(0.01)
            finally:
                closed.append(threading.get_ident())

    failure = KeyboardInterrupt()

    def interrupted(seconds):
        raise failure

    monkeypatch.setattr('pimm.world.time', SimpleNamespace(sleep=interrupted))
    with pytest.raises(KeyboardInterrupt) as raised:
        with World() as world:
            world.run(Holding())
    assert raised.value is failure
    assert closed == [owner]


@pytest.mark.parametrize('start_control_system', [True, False])
@pytest.mark.parametrize('failure', [None, RuntimeError('body failed'), KeyboardInterrupt()])
def test_context_exit_closes_a_retained_foreground_scheduler(start_control_system, failure):
    closed = []
    owner = threading.get_ident()

    class Holding(ControlSystem):
        def __init__(self, seconds):
            self.seconds = seconds

        def run(self, should_stop, clock):
            try:
                while not should_stop.value:
                    yield Sleep(self.seconds)
            finally:
                closed.append(threading.get_ident())

    expected = nullcontext() if failure is None else pytest.raises(type(failure))
    with expected:
        with World(virtual_time=True) as world:
            fast, slow = Holding(0.01), Holding(3600)
            scheduler = world.start([fast, slow]) if start_control_system else world.interleave(fast.run, slow.run)
            next(scheduler)
            assert not closed
            stopped_at = world.clock.now()
            if failure is not None:
                raise failure
    assert closed == [owner, owner]
    assert list(scheduler) == []
    assert world.clock.now() == stopped_at


@pytest.mark.parametrize('start_control_system', [True, False])
@pytest.mark.parametrize('failure', [None, RuntimeError('body failed'), KeyboardInterrupt()])
def test_context_exit_closes_an_unstarted_foreground_scheduler(start_control_system, failure):
    initialized = []

    def loop(should_stop, clock):
        initialized.append('run')
        yield Sleep(10)

    class Holding(ControlSystem):
        def run(self, should_stop, clock):
            initialized.append('create')
            return loop(should_stop, clock)

    expected = nullcontext() if failure is None else pytest.raises(type(failure))
    with expected:
        with World(virtual_time=True) as world:
            holding = Holding()
            scheduler = world.start(holding) if start_control_system else world.interleave(holding.run)
            assert initialized == []
            stopped_at = world.clock.now()
            if failure is not None:
                raise failure
    assert list(scheduler) == []
    assert initialized == []
    assert world.clock.now() == stopped_at


@pytest.mark.parametrize('start_control_system', [True, False])
def test_closing_a_foreground_scheduler_raises_only_its_cleanup_error(start_control_system):
    closed = []
    owner = threading.get_ident()
    close_error = OSError('close failed')

    class Holding(ControlSystem):
        def __init__(self, error=None):
            self.error = error

        def run(self, should_stop, clock):
            try:
                while not should_stop.value:
                    yield Sleep(0.01)
            finally:
                closed.append((self, threading.get_ident()))
                if self.error is not None:
                    raise self.error

    ordinary = Holding()
    failing_close = Holding(close_error)
    with World(virtual_time=True) as world:
        scheduler = (
            world.start([ordinary, failing_close])
            if start_control_system
            else world.interleave(ordinary.run, failing_close.run)
        )
        assert isinstance(scheduler, Generator)
        next(scheduler)
        with pytest.raises(OSError) as raised:
            scheduler.close()
        assert raised.value is close_error
        assert closed == [(failing_close, owner), (ordinary, owner)]
    assert list(scheduler) == []


@pytest.mark.parametrize('start_control_system', [True, False], ids=['start', 'interleave'])
@pytest.mark.parametrize('error_count', [1, 2, 3])
@pytest.mark.parametrize(
    ('close_scheduler', 'body_error'),
    [(True, None), (False, None), (False, RuntimeError('body failed')), (False, KeyboardInterrupt('body interrupted'))],
    ids=['explicit-close', 'world-exit', 'runtime-error', 'interrupt'],
)
def test_foreground_cleanup_errors_remain_visible_through_world_exit(
    start_control_system, error_count, close_scheduler, body_error
):
    errors = [OSError('cleanup-first'), ValueError('cleanup-second'), KeyboardInterrupt('cleanup-third')][:error_count]
    closed = []
    owner = threading.get_ident()

    class Closing(ControlSystem):
        def __init__(self, index):
            self.index = index

        def run(self, should_stop, clock):
            try:
                while not should_stop.value:
                    yield Sleep(1)
            finally:
                closed.append((self.index, threading.get_ident()))
                raise errors[self.index]

    world = World(virtual_time=True)
    systems = [Closing(index) for index in range(error_count)]
    scheduler = world.start([*systems]) if start_control_system else world.interleave(*(cs.run for cs in systems))
    assert isinstance(scheduler, Generator)
    stopped_at = world.clock.now()
    with pytest.raises((OSError, BaseExceptionGroup)) as raised:
        with world:
            next(scheduler)
            stopped_at = world.clock.now()
            if close_scheduler:
                scheduler.close()
            if body_error is not None:
                raise body_error
    assert closed == [(index, owner) for index in reversed(range(error_count))]
    assert list(scheduler) == []
    assert world.clock.now() == stopped_at
    assert world.should_stop

    pending: list[BaseException] = [raised.value]
    seen = set()
    while pending:
        error = pending.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        if isinstance(error, BaseExceptionGroup):
            pending.extend(error.exceptions)
        if error.__context__ is not None:
            pending.append(error.__context__)
        if error.__cause__ is not None:
            pending.append(error.__cause__)
    rendered = ''.join(traceback.format_exception(raised.value))
    assert all(id(error) in seen and str(error) in rendered for error in errors)
    if body_error is not None:
        assert isinstance(raised.value, BaseExceptionGroup)
        assert raised.value.exceptions[0] is body_error
    elif error_count == 1:
        assert raised.value is errors[0]


@pytest.mark.parametrize('start_control_system', [True, False], ids=['start', 'interleave'])
@pytest.mark.parametrize('scheduler_count', [2, 3])
@pytest.mark.parametrize('body_error', [None, RuntimeError('body failed'), KeyboardInterrupt('body interrupted')])
def test_separate_foreground_schedulers_keep_all_cleanup_errors_at_world_exit(
    start_control_system, scheduler_count, body_error
):
    errors = [OSError('cleanup-first'), ValueError('cleanup-second'), KeyboardInterrupt('cleanup-third')][
        :scheduler_count
    ]
    closed = []
    owner = threading.get_ident()

    class Closing(ControlSystem):
        def __init__(self, index):
            self.index = index

        def run(self, should_stop, clock):
            try:
                while not should_stop.value:
                    yield Sleep(1)
            finally:
                closed.append((self.index, threading.get_ident()))
                raise errors[self.index]

    world = World(virtual_time=True)
    systems = [Closing(index) for index in range(scheduler_count)]
    schedulers = [world.start(system) if start_control_system else world.interleave(system.run) for system in systems]
    stopped_at = world.clock.now()
    with pytest.raises((OSError, BaseExceptionGroup)) as raised:
        with world:
            for scheduler in schedulers:
                next(scheduler)
            stopped_at = world.clock.now()
            if body_error is not None:
                raise body_error
    assert closed == [(index, owner) for index in reversed(range(scheduler_count))]
    assert all(list(scheduler) == [] for scheduler in schedulers)
    assert world.clock.now() == stopped_at
    assert world.should_stop

    pending: list[BaseException] = [raised.value]
    seen = set()
    while pending:
        error = pending.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        if isinstance(error, BaseExceptionGroup):
            pending.extend(error.exceptions)
        if error.__context__ is not None:
            pending.append(error.__context__)
        if error.__cause__ is not None:
            pending.append(error.__cause__)
    rendered = ''.join(traceback.format_exception(raised.value))
    assert all(id(error) in seen and str(error) in rendered for error in errors)
    if body_error is not None:
        assert isinstance(raised.value, BaseExceptionGroup)
        assert raised.value.exceptions[0] is body_error


@pytest.mark.parametrize('body_error', [RuntimeError('sibling failed'), KeyboardInterrupt()])
def test_foreground_close_failure_keeps_the_primary_error_first_and_closes_other_loops(body_error):
    closed = []
    owner = threading.get_ident()
    close_error = OSError('close failed')

    class Holding(ControlSystem):
        def __init__(self, error=None):
            self.error = error

        def run(self, should_stop, clock):
            try:
                while not should_stop.value:
                    yield Sleep(0.01)
            finally:
                closed.append((self, threading.get_ident()))
                if self.error is not None:
                    raise self.error

    class Failing(ControlSystem):
        def run(self, should_stop, clock):
            yield Sleep(0.01)
            raise body_error

    ordinary = Holding()
    failing_close = Holding(close_error)
    with pytest.raises(BaseExceptionGroup) as raised:
        with World(virtual_time=True) as world:
            world.run([ordinary, failing_close, Failing()])
    assert raised.value.exceptions == (body_error, close_error)
    assert closed == [(failing_close, owner), (ordinary, owner)]


@pytest.mark.parametrize('failure', [RuntimeError('sibling failed'), KeyboardInterrupt()])
def test_sibling_failure_does_not_discard_protected_foreground_shutdown(failure):
    class Failing(ControlSystem):
        def run(self, should_stop, clock):
            yield Sleep(0.01)
            raise failure

    ready, holding, release, closed = (threading.Event() for _ in range(4))
    release.set()
    with pytest.raises(type(failure)):
        with World(virtual_time=True) as world:
            world.run([ShutdownWaiter(ready, holding, release, closed), Failing()])
    assert ready.is_set()
    assert holding.is_set()
    assert closed.is_set()


@pytest.mark.parametrize('error_type', [RuntimeError, KeyboardInterrupt, SystemExit])
def test_foreground_shutdown_failure_still_finishes_other_devices_and_cleans_up(monkeypatch, error_type):
    class FailingShutdown(ControlSystem):
        shutdown_policy = ShutdownPolicy.WAIT_FOR_COMPLETION

        def run(self, should_stop, clock):
            while not should_stop.value:
                yield Sleep(0.01)
            raise error_type('shutdown failed')

    ready, holding, release, closed = (threading.Event() for _ in range(4))
    release.set()
    waiter = ShutdownWaiter(ready, holding, release, closed)
    join, close, emitter_close, receiver_close = (Mock() for _ in range(4))
    with pytest.raises(error_type, match='shutdown failed'):
        with World(virtual_time=True) as world:
            loop = world.start([FailingShutdown(), waiter], Finisher(1))
            next(loop)
            process = world.background_processes[0]
            join.side_effect = process.join
            close.side_effect = process.close
            monkeypatch.setattr(process, 'join', join)
            monkeypatch.setattr(process, 'close', close)
            emitter, receivers = world.mp_pipes()
            assert isinstance(emitter, MultiprocessEmitter)
            assert isinstance(receivers, MultiprocessReceiver)
            emitter_close.side_effect = emitter.close
            receiver_close.side_effect = receivers.close
            monkeypatch.setattr(emitter, 'close', emitter_close)
            monkeypatch.setattr(receivers, 'close', receiver_close)
    assert holding.is_set() and closed.is_set()
    join.assert_called_once_with(timeout=90.0)
    close.assert_called_once()
    emitter_close.assert_called_once()
    receiver_close.assert_called_once()


def test_foreground_shutdown_reports_multiple_base_exceptions_after_draining():
    class FailingShutdown(ControlSystem):
        shutdown_policy = ShutdownPolicy.WAIT_FOR_COMPLETION

        def __init__(self, error):
            self.error = error

        def run(self, should_stop, clock):
            while not should_stop.value:
                yield Sleep(0.01)
            raise self.error

    errors = [KeyboardInterrupt(), SystemExit(1)]
    ready, holding, release, closed = (threading.Event() for _ in range(4))
    release.set()
    with pytest.raises(BaseExceptionGroup) as raised:
        with World(virtual_time=True) as world:
            loop = world.start([
                *(FailingShutdown(error) for error in errors),
                ShutdownWaiter(ready, holding, release, closed),
            ])
            next(loop)
    assert list(raised.value.exceptions) == errors
    assert holding.is_set() and closed.is_set()


def test_unstarted_protected_foreground_loop_is_not_run_on_exit():
    ready, holding, release, closed = (threading.Event() for _ in range(4))
    release.set()
    with World(virtual_time=True) as world:
        world.start(ShutdownWaiter(ready, holding, release, closed))
    assert not ready.is_set()
    assert not holding.is_set()
    assert not closed.is_set()


@pytest.mark.parametrize('body_error', [None, ValueError('body failed')])
def test_world_reports_errors_from_every_cleanup_phase(monkeypatch, body_error):
    errors = [RuntimeError('foreground failed'), KeyboardInterrupt(), OSError('receiver close failed')]
    emitter_close = Mock()
    receiver_close = Mock(side_effect=errors[2])
    with pytest.raises(BaseExceptionGroup) as raised:
        with World() as world:
            monkeypatch.setattr(world, '_finish_foreground_shutdown', Mock(side_effect=errors[0]))
            monkeypatch.setattr(world, '_join_background_processes', Mock(side_effect=errors[1]))
            emitter, receiver = world.mp_pipes()
            monkeypatch.setattr(receiver, 'close', receiver_close)
            monkeypatch.setattr(emitter, 'close', emitter_close)
            if body_error is not None:
                raise body_error
    expected = errors if body_error is None else [body_error, *errors]
    assert list(raised.value.exceptions) == expected
    receiver_close.assert_called_once()
    emitter_close.assert_called_once()


@pytest.mark.parametrize('signal_count', [1, 2])
def test_signals_during_a_protected_park_do_not_interrupt_it(signal_count):
    closed = []

    class InterruptedShutdown(ControlSystem):
        shutdown_policy = ShutdownPolicy.WAIT_FOR_COMPLETION

        def run(self, should_stop, clock):
            while not should_stop.value:
                yield Sleep(0.01)
            for _ in range(signal_count):
                signal.raise_signal(signal.SIGINT)
                yield Sleep(0.01)
            closed.append(self)

    device = InterruptedShutdown()
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            with World(virtual_time=True) as world:
                next(world.start(device))
        assert closed == [device]
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, previous)


@pytest.mark.parametrize('signum', [signal.SIGINT, signal.SIGTERM])
def test_an_earlier_handler_runs_after_protected_shutdown_and_is_restored(signum):
    closed = []
    handled = []

    class InterruptedShutdown(ControlSystem):
        shutdown_policy = ShutdownPolicy.WAIT_FOR_COMPLETION

        def run(self, should_stop, clock):
            while not should_stop.value:
                yield Sleep(0.01)
            signal.raise_signal(signum)
            assert not handled
            closed.append(self)

    def handler(signum, frame):
        assert closed
        handled.append(signum)

    previous = signal.signal(signum, handler)
    try:
        with World(virtual_time=True) as world:
            next(world.start(InterruptedShutdown()))
        assert handled == [signum]
        assert signal.getsignal(signum) is handler
    finally:
        signal.signal(signum, previous)


def test_an_earlier_sigterm_handler_runs_in_an_unprotected_world_in_place_of_the_exit():
    handled = []

    class Ordinary(ControlSystem):
        def run(self, should_stop, clock):
            yield Sleep(0.01)
            signal.raise_signal(signal.SIGTERM)
            yield Sleep(0.01)

    previous = signal.signal(signal.SIGTERM, lambda signum, frame: handled.append(signum))
    try:
        with World(virtual_time=True) as world:
            world.run(Ordinary())
        assert handled == [signal.SIGTERM]
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_a_device_failure_is_raised_in_place_of_the_signal_that_came_with_it():
    class FailingDevice(ControlSystem):
        shutdown_policy = ShutdownPolicy.WAIT_FOR_COMPLETION

        def run(self, should_stop, clock):
            yield Sleep(0.01)
            signal.raise_signal(signal.SIGINT)
            raise ValueError('device failed')

    ready, holding, release, closed = (threading.Event() for _ in range(4))
    release.set()
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(ValueError, match='device failed'):
            with World(virtual_time=True) as world:
                world.run([FailingDevice(), ShutdownWaiter(ready, holding, release, closed)])
        assert closed.is_set()
    finally:
        signal.signal(signal.SIGINT, previous)


@pytest.mark.parametrize(('signum', 'effect'), [(signal.SIGINT, KeyboardInterrupt), (signal.SIGTERM, SystemExit)])
def test_a_signal_stops_a_protected_world_and_takes_effect_after_the_park(monkeypatch, signum, effect):
    stopped_by = []
    request_stop = World.request_stop

    def record_stop(world):
        stopped_by.append(threading.current_thread())
        request_stop(world)

    monkeypatch.setattr(World, 'request_stop', record_stop)
    saw_stop, parked = [], []

    class Device(ControlSystem):
        shutdown_policy = ShutdownPolicy.WAIT_FOR_COMPLETION

        def run(self, should_stop, clock):
            signal.raise_signal(signum)
            for _ in range(500):
                if should_stop.value:
                    break
                yield Sleep(0.01)
            saw_stop.append(should_stop.value)
            for _ in range(3):
                yield Sleep(0.01)
            parked.append(self)

    device = Device()
    previous = signal.signal(signum, signal.default_int_handler if signum == signal.SIGINT else signal.SIG_DFL)
    try:
        with pytest.raises(effect):
            with World() as world:
                world.run(device)
        assert saw_stop == [True]
        assert parked == [device]
        assert stopped_by[0] is not threading.main_thread()
    finally:
        signal.signal(signum, previous)


@pytest.mark.parametrize(('signum', 'effect'), [(signal.SIGINT, KeyboardInterrupt), (signal.SIGTERM, SystemExit)])
def test_a_signal_interrupts_an_unprotected_world_at_once(signum, effect):
    reached = []

    class Ordinary(ControlSystem):
        def run(self, should_stop, clock):
            yield Sleep(0.01)
            signal.raise_signal(signum)
            reached.append(self)
            yield Sleep(0.01)

    previous = signal.signal(signum, signal.default_int_handler if signum == signal.SIGINT else signal.SIG_DFL)
    try:
        with pytest.raises(effect):
            with World(virtual_time=True) as world:
                world.run(Ordinary())
        assert reached == []
    finally:
        signal.signal(signum, previous)


def _gone(pid: int) -> bool:
    try:
        with open(f'/proc/{pid}/stat') as stat:
            return stat.read().split(')')[-1].split()[0] == 'Z'
    # A process that exits between the open and the read makes the read fail with ESRCH.
    except (FileNotFoundError, ProcessLookupError):
        return True


def _wait_for_probe_child(parent: subprocess.Popen, directory) -> int:
    child_pid_file = directory / CHILD_PID_FILE
    deadline = time.monotonic() + 60
    while not child_pid_file.exists():
        assert time.monotonic() < deadline and parent.poll() is None, 'the child never started'
        time.sleep(0.05)
    return int(child_pid_file.read_text())


def _wait_until_gone(pid: int) -> None:
    deadline = time.monotonic() + 30
    while not _gone(pid):
        assert time.monotonic() < deadline, 'the child outlived its parent'
        time.sleep(0.05)


@pytest.mark.skipif(not os.path.isdir('/proc'), reason='reads child state from /proc')
@pytest.mark.parametrize('parent_signal', [signal.SIGTERM, signal.SIGKILL])
def test_a_signalled_parent_leaves_no_child_running(tmp_path, parent_signal):
    parent = subprocess.Popen([sys.executable, '-m', 'pimm.tests.sigterm_probe', str(tmp_path)])
    child = _wait_for_probe_child(parent, tmp_path)
    parent.send_signal(parent_signal)
    parent.wait(timeout=30)
    _wait_until_gone(child)
    assert (tmp_path / SHUT_DOWN_FILE).exists()


def _mapped_buffers(pid: int) -> set[Path]:
    """The shared-memory buffers that a process maps, apart from its semaphores."""
    mapped = re.findall(r'(/dev/shm/\S+)$', Path(f'/proc/{pid}/maps').read_text(), re.MULTILINE)
    return {path for path in map(Path, mapped) if not path.name.startswith('sem.')}


@pytest.mark.skipif(not os.path.isdir('/proc'), reason='reads the buffers of a process from /proc')
def test_a_killed_parent_leaves_no_buffer_and_no_process(tmp_path: Path):
    parent = subprocess.Popen([sys.executable, '-m', 'pimm.tests.sigterm_probe', str(tmp_path)])
    child = _wait_for_probe_child(parent, tmp_path)
    deadline = time.monotonic() + 30
    while not (buffers := _mapped_buffers(parent.pid)):
        assert time.monotonic() < deadline, 'the parent never read a frame'
        time.sleep(0.01)
    processes = psutil.Process(parent.pid).children(recursive=True)
    parent.kill()
    parent.wait(timeout=30)
    assert child in {process.pid for process in processes}
    for process in processes:
        _wait_until_gone(process.pid)
    assert (tmp_path / SHUT_DOWN_FILE).exists()
    assert not {buffer for buffer in buffers if buffer.exists()}


_CLOSE_A_WORLD_AND_SKIP_THE_FINALIZERS = """
import os
import sys
from pathlib import Path

import psutil

from pimm.world import World

with World() as world:
    world.mp_pipes()
processes = psutil.Process().children(recursive=True)
Path(sys.argv[1]).write_text(' '.join(str(process.pid) for process in processes))
os._exit(0)
"""


@pytest.mark.skipif(not os.path.isdir('/proc'), reason='reads child state from /proc')
def test_a_process_that_skips_its_finalizers_after_a_world_leaves_no_process(tmp_path: Path):
    # Python stops a manager in a finalizer, and `os._exit` runs none.
    pids = tmp_path / 'pids'
    subprocess.run([sys.executable, '-c', _CLOSE_A_WORLD_AND_SKIP_THE_FINALIZERS, str(pids)], check=True, timeout=60)
    assert pids.read_text()
    for pid in pids.read_text().split():
        _wait_until_gone(int(pid))


class Camera(ControlSystem):
    """Sends frames once it has a setting, so each side of the World creates a shared-memory buffer."""

    def __init__(self):
        self.setting = ControlSystemReceiver(self)
        self.frames = ControlSystemEmitter(self)

    def run(self, should_stop: SignalReceiver[bool], clock: Clock) -> Iterator[Command]:
        while not should_stop.value:
            if self.setting.read() is not None:
                self.frames.emit(DummySMValue(1))
            yield Sleep(0.01)


def _raise(error: Exception) -> None:
    raise error


@contextmanager
def _signal_handlers_of_a_plain_process() -> Iterator[None]:
    """Set aside the handlers of the test runner."""
    handlers = {signal.SIGINT: signal.default_int_handler, signal.SIGTERM: signal.SIG_DFL}
    previous = {signum: signal.signal(signum, handler) for signum, handler in handlers.items()}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


@pytest.mark.skipif(not os.path.isdir('/proc'), reason='reads the buffers of a process from /proc')
@pytest.mark.parametrize(
    ('end', 'effect'),
    [
        pytest.param(lambda camera_pid: None, nullcontext(), id='return'),
        pytest.param(lambda camera_pid: _raise(ValueError()), pytest.raises(ValueError), id='error'),
        pytest.param(
            lambda camera_pid: signal.raise_signal(signal.SIGINT), pytest.raises(KeyboardInterrupt), id='sigint'
        ),
        pytest.param(lambda camera_pid: signal.raise_signal(signal.SIGTERM), pytest.raises(SystemExit), id='sigterm'),
        pytest.param(
            lambda camera_pid: os.kill(camera_pid, signal.SIGKILL),
            pytest.raises(BackgroundProcessError),
            id='killed_child',
        ),
        pytest.param(lambda camera_pid: os.kill(camera_pid, signal.SIGTERM), nullcontext(), id='terminated_child'),
    ],
)
def test_an_ended_world_leaves_no_buffer(end: Callable[[int], None], effect: AbstractContextManager[object]):
    earlier_buffers = _mapped_buffers(os.getpid())
    camera = Camera()
    with effect, _signal_handlers_of_a_plain_process(), World() as world:
        setting, frames = world.pair(camera.setting), world.pair(camera.frames)
        world.start([], camera)
        setting.emit(DummySMValue(1))
        deadline = time.monotonic() + 60
        while frames.read() is None:
            assert time.monotonic() < deadline, 'the camera sent no frame'
            time.sleep(0.01)
        buffers = _mapped_buffers(os.getpid()) - earlier_buffers
        end(world.background_processes[0].pid)
    assert len(buffers) == 2
    assert not {buffer for buffer in buffers if buffer.exists()}


@pytest.mark.skipif(not os.path.isdir('/proc'), reason='reads child state from /proc')
@pytest.mark.parametrize('attempt', range(5))
def test_a_parent_killed_while_it_reads_the_stop_flag_leaves_no_child_running(tmp_path, attempt):
    # The parent reads the flag nonstop, so the kill lands inside a read most of the time.
    command = [sys.executable, '-m', 'pimm.tests.sigterm_probe', str(tmp_path), POLL_WITHOUT_SLEEP]
    parent = subprocess.Popen(command)
    child = _wait_for_probe_child(parent, tmp_path)
    parent.kill()
    parent.wait(timeout=30)
    _wait_until_gone(child)
    assert (tmp_path / SHUT_DOWN_FILE).exists()


@pytest.mark.skipif(not os.path.isdir('/proc'), reason='reads child state from /proc')
@pytest.mark.parametrize('killed_in', [KILLED_IN_A_READ, KILLED_IN_AN_EMIT, KILLED_IN_A_TIME_WRITE])
def test_a_parent_killed_while_it_copies_a_frame_leaves_no_child_running(tmp_path: Path, killed_in: str):
    parent = subprocess.Popen([sys.executable, '-m', 'pimm.tests.sigterm_probe', str(tmp_path), killed_in])
    child = _wait_for_probe_child(parent, tmp_path)
    assert parent.wait(timeout=30) == -signal.SIGKILL
    _wait_until_gone(child)
    assert (tmp_path / SHUT_DOWN_FILE).exists()


class DiesInACopy(ControlSystem):
    """Sends and reads frames until SIGKILL ends its process inside ``copy_method`` of a frame."""

    def __init__(self, copy_method: str):
        self.copy_method = copy_method
        self.sent = ControlSystemEmitter(self)
        self.received = ControlSystemReceiver(self)

    def run(self, should_stop: SignalReceiver[bool], clock: Clock) -> Iterator[Command]:
        self.sent.emit(DummySMValue(1))
        while self.received.read() is None:
            yield Sleep(0.01)
        with mock.patch.object(DummySMValue, self.copy_method, lambda *_: _kill_own_process(signal.SIGKILL)):
            while True:
                self.sent.emit(DummySMValue(1))
                self.received.read()
                yield Sleep(0.01)


class UsesItsPipesInItsShutdown(ControlSystem):
    shutdown_policy = ShutdownPolicy.WAIT_FOR_COMPLETION

    def __init__(self, shut_down: Event):
        self.shut_down = shut_down
        self.sent = ControlSystemEmitter(self)
        self.received = ControlSystemReceiver(self)

    def run(self, should_stop: SignalReceiver[bool], clock: Clock) -> Iterator[Command]:
        while not should_stop.value:
            self.sent.emit(DummySMValue(1))
            self.received.read()
            yield Sleep(0.01)
        self.sent.emit(DummySMValue(1))
        self.received.read()
        self.shut_down.set()


def _run_a_world_whose_child_dies_in_a_copy(copy_method: str, shut_down: Event) -> None:
    victim, sibling = DiesInACopy(copy_method), UsesItsPipesInItsShutdown(shut_down)
    with pytest.raises(BackgroundProcessError) as raised, World() as world:
        world.connect(victim.sent, sibling.received)
        world.connect(sibling.sent, victim.received)
        of_victim, of_sibling = world.pair(victim.sent), world.pair(sibling.sent)
        world.start([], [victim, sibling])
        while not world.should_stop:
            of_victim.read()
            of_sibling.read()
            time.sleep(0.01)
    assert raised.value.exitcode == -signal.SIGKILL


@pytest.mark.parametrize('copy_method', ['set_to_buffer', 'read_from_buffer'])
def test_a_child_killed_while_it_copies_a_frame_ends_the_world_and_its_siblings(copy_method: str):
    ctx = mp.get_context('spawn')
    shut_down = ctx.Event()
    program = ctx.Process(target=_run_a_world_whose_child_dies_in_a_copy, args=(copy_method, shut_down))
    program.start()
    program.join(timeout=60)
    if program.is_alive():
        for process in [*psutil.Process(program.pid).children(recursive=True), program]:
            process.kill()
        program.join()
    assert program.exitcode == 0
    assert shut_down.is_set()


@pytest.mark.skipif(not os.path.isdir('/proc'), reason='reads child state from /proc')
def test_a_sigterm_to_the_process_group_still_runs_the_protected_child_shutdown(tmp_path):
    parent = subprocess.Popen([sys.executable, '-m', 'pimm.tests.sigterm_probe', str(tmp_path)], start_new_session=True)
    child = _wait_for_probe_child(parent, tmp_path)
    os.killpg(parent.pid, signal.SIGTERM)
    parent.wait(timeout=30)
    _wait_until_gone(child)
    assert (tmp_path / SHUT_DOWN_FILE).exists()


def _becomes_set_within(flag: _StopFlag, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while not flag.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)
    return flag.is_set()


def test_a_child_whose_parent_is_already_gone_stops_at_once():
    stop = _new_stop_flag()
    _stop_when_orphaned(stop, 'probe', parent_pid=os.getpid())
    assert _becomes_set_within(stop, 5)


def test_a_child_whose_parent_is_alive_keeps_running():
    stop = _new_stop_flag()
    _stop_when_orphaned(stop, 'probe', parent_pid=os.getppid())
    try:
        assert not _becomes_set_within(stop, 1.0)
    finally:
        stop.set()


_DEAD_PID = -1


def _lock_of_dead_parent() -> tuple[_PipeLock, _PipeLock]:
    """The lock as the dead parent had it, and as each child has it."""
    of_parent = _PipeLock(mp.get_context('spawn'), _DEAD_PID)
    return of_parent, copy.copy(of_parent)


def _two_children_hold_in_turn(lock: _PipeLock, *, second_comes_in_the_first_hold: bool = False) -> bool:
    held, inside, alone = threading.Lock(), threading.Event(), []

    def hold() -> None:
        with lock:
            got_it = held.acquire(blocking=False)
            inside.set()
            time.sleep(0.2)
            if got_it:
                held.release()
        alone.append(got_it)

    children = [threading.Thread(target=hold, daemon=True) for _ in range(2)]
    children[0].start()
    if second_comes_in_the_first_hold:
        assert inside.wait(5)
    children[1].start()
    for child in children:
        child.join(timeout=5)
    return alone == [True, True]


def _set_under(lock: _PipeLock, flag: _StopFlag) -> None:
    with lock:
        flag.set()


def test_a_child_waits_for_a_long_hold_of_its_live_parent():
    ctx = mp.get_context('spawn')
    lock, entered = _PipeLock(ctx, os.getpid()), _StopFlag(ctx)
    child = ctx.Process(target=_set_under, args=(lock, entered))
    with lock:
        child.start()
        assert not _becomes_set_within(entered, 3)
    assert _becomes_set_within(entered, 30)
    child.join()


def _get_killed_in_the_wait(lock: _PipeLock, started: _StopFlag) -> None:
    with mock.patch('time.sleep', lambda _: os.kill(os.getpid(), signal.SIGKILL)):
        started.set()
        with lock:
            pass


def test_a_child_killed_while_it_waits_for_the_parent_does_not_block_its_sibling():
    ctx = mp.get_context('spawn')
    lock, started, entered = _PipeLock(ctx, os.getpid()), _StopFlag(ctx), _StopFlag(ctx)
    killed = ctx.Process(target=_get_killed_in_the_wait, args=(lock, started))
    sibling = ctx.Process(target=_set_under, args=(lock, entered), daemon=True)
    with lock:
        killed.start()
        assert _becomes_set_within(started, 30)
        killed.join(timeout=2)
        killed.kill()  # for a wait that does not sleep
        killed.join()
        assert killed.exitcode == -signal.SIGKILL
    sibling.start()
    try:
        assert _becomes_set_within(entered, 30)
    finally:
        sibling.kill()
        sibling.join()


def test_a_child_waits_for_a_long_hold_of_a_live_sibling_after_the_parent_died():
    _, lock = _lock_of_dead_parent()
    entered = _new_stop_flag()
    sibling = threading.Thread(target=_set_under, args=(lock, entered), daemon=True)
    with lock:
        sibling.start()
        assert not _becomes_set_within(entered, 1.2)
    assert _becomes_set_within(entered, 5)


def test_children_take_the_lock_of_a_dead_parent_in_turn():
    lock_of_parent, lock = _lock_of_dead_parent()
    lock_of_parent.__enter__()  # nothing releases it
    assert _two_children_hold_in_turn(lock)


def test_children_hold_the_lock_in_turn_where_the_parent_released_it_after_their_wait(monkeypatch: pytest.MonkeyPatch):
    lock_of_parent, lock = _lock_of_dead_parent()
    lock_of_parent.__enter__()
    releases = iter([lock_of_parent])

    def release_and_die(parent_pid: int) -> bool:
        for held in releases:
            held.__exit__()
        return True

    monkeypatch.setattr('pimm.world._parent_is_gone', release_and_die)
    assert _two_children_hold_in_turn(lock, second_comes_in_the_first_hold=True)


def test_children_hold_the_lock_in_turn_where_a_sibling_released_it_after_their_wait(monkeypatch: pytest.MonkeyPatch):
    _, lock = _lock_of_dead_parent()
    waited, released = threading.Event(), threading.Event()

    def sibling() -> None:
        with lock:
            waited.wait(1)
        released.set()

    def is_gone_once_the_sibling_released(parent_pid: int) -> bool:
        waited.set()
        return released.wait(5)

    monkeypatch.setattr('pimm.world._parent_is_gone', is_gone_once_the_sibling_released)
    threading.Thread(target=sibling, daemon=True).start()
    time.sleep(0.1)
    assert _two_children_hold_in_turn(lock, second_comes_in_the_first_hold=True)


def test_an_interrupted_wait_for_the_lock_leaves_it_to_the_siblings(monkeypatch: pytest.MonkeyPatch):
    lock_of_parent, lock = _lock_of_dead_parent()
    lock_of_parent.__enter__()

    def interrupt(parent_pid: int) -> bool:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr('pimm.world._parent_is_gone', interrupt)
        lock.__enter__()
    assert _two_children_hold_in_turn(lock)


def _lock_of_live_parent() -> tuple[_PipeLock, _PipeLock]:
    """The lock as the parent has it, and as each child has it."""
    # The threads of a test stand for the children, so the parent of this process is the live parent.
    of_parent = _PipeLock(mp.get_context('spawn'), os.getppid())
    return of_parent, copy.copy(of_parent)


def test_the_lock_that_a_dead_child_held_is_released_once_for_two_dead_children(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr('pimm.world._LONGEST_HOLD_S', 0.2)
    lock_of_parent, lock = _lock_of_live_parent()
    lock.__enter__()  # nothing releases it
    with ThreadPoolExecutor() as watchers:
        for release in [watchers.submit(lock_of_parent.release_for_dead_child) for _ in range(2)]:
            release.result()
    assert _two_children_hold_in_turn(lock)


def test_the_death_of_a_child_leaves_the_lock_to_a_live_sibling_that_holds_it(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr('pimm.world._LONGEST_HOLD_S', 30.0)
    lock_of_parent, lock = _lock_of_live_parent()
    with ThreadPoolExecutor() as watchers:
        with lock:
            release = watchers.submit(lock_of_parent.release_for_dead_child)
            with pytest.raises(TimeoutError):
                release.result(timeout=0.3)
        release.result()
    assert _two_children_hold_in_turn(lock)


def test_the_death_of_a_child_leaves_the_lock_to_the_parent_that_holds_it(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr('pimm.world._LONGEST_HOLD_S', 3.0)
    lock_of_parent, lock = _lock_of_live_parent()
    entered = _new_stop_flag()
    lock._children.acquire()  # the child died before it took the lock of the pipe
    with ThreadPoolExecutor() as others:
        with lock_of_parent:
            release = others.submit(lock_of_parent.release_for_dead_child)
            others.submit(_set_under, lock, entered)
            assert not _becomes_set_within(entered, 3.5)
        release.result()
    assert entered.is_set()


def _get_killed_in_an_emit_after_the_stop(
    emitter: SignalEmitter[DummySMValue], should_stop: SignalReceiver[bool], clock: Clock
) -> Iterator[Command]:
    emitter.emit(DummySMValue(1))
    while not should_stop.value:
        yield Sleep(0.01)
    with mock.patch.object(DummySMValue, 'set_to_buffer', lambda *_: _kill_own_process(signal.SIGKILL)):
        emitter.emit(DummySMValue(1))


def test_a_child_killed_in_an_emit_after_the_stop_leaves_the_lock_free():
    world = World()
    with pytest.raises(BackgroundProcessError), world:
        emitter, receiver = world.mp_pipes(transport=TransportMode.SHARED_MEMORY)
        assert isinstance(receiver, MultiprocessReceiver)
        world.start_in_subprocess(partial(_get_killed_in_an_emit_after_the_stop, emitter))
        while receiver.read() is None and not world.should_stop:
            time.sleep(0.01)
    assert _two_children_hold_in_turn(copy.copy(world._pipe_locks[0]))


def test_a_child_that_returned_leaves_the_lock_to_a_sibling_that_holds_it_long(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr('pimm.world._LONGEST_HOLD_S', 0.0)
    with World() as world:
        world.mp_pipes()
        lock, entered = copy.copy(world._pipe_locks[0]), _new_stop_flag()
        with ThreadPoolExecutor() as sibling, lock:
            world.start([], Finisher(1))
            world._exit_watchers[world.background_processes[0]].join(timeout=30)
            sibling.submit(_set_under, lock, entered)
            assert not _becomes_set_within(entered, 0.3)
        assert entered.is_set()


def _mark_started(marker, should_stop, clock) -> Iterator[Command]:
    marker.touch()
    yield Yield()


def _run_wrapper_in_a_child(tmp_path, parent_pid: int, *, stopped: bool = False):
    """Run `_bg_wrapper` in a spawned child that names `parent_pid` as its parent; return the marker and stop flag."""
    ctx = mp.get_context('spawn')
    stop, marker = _StopFlag(ctx), tmp_path / 'started'
    if stopped:
        stop.set()
    loop_ended = ctx.RawValue(ctypes.c_bool, False)
    policy = ShutdownPolicy.BEST_EFFORT
    args = (partial(_mark_started, marker), stop, SystemClock(), 'probe', {}, policy, parent_pid, loop_ended)
    child = ctx.Process(target=_bg_wrapper, args=args)
    child.start()
    child.join(timeout=30)
    assert child.exitcode == 0
    return marker, stop


def test_a_child_whose_parent_is_gone_before_it_starts_never_runs_its_loop(tmp_path):
    # The child's real parent is this process, so any other pid reads as a parent that is gone.
    marker, stop = _run_wrapper_in_a_child(tmp_path, parent_pid=os.getppid())
    assert not marker.exists()
    assert stop.is_set()


def test_a_child_whose_world_stopped_before_it_starts_never_runs_its_loop(tmp_path):
    marker, stop = _run_wrapper_in_a_child(tmp_path, parent_pid=os.getpid(), stopped=True)
    assert not marker.exists()
    assert stop.is_set()


def test_a_child_whose_parent_is_alive_runs_its_loop(tmp_path):
    marker, stop = _run_wrapper_in_a_child(tmp_path, parent_pid=os.getpid())
    assert marker.exists()
    assert stop.is_set()


class YieldsNone(ControlSystem):
    def __init__(self, policy):
        self.shutdown_policy = policy

    def run(self, should_stop, clock) -> Iterator[Command]:
        yield None  # pyright: ignore[reportReturnType]


@pytest.mark.parametrize('policy', list(ShutdownPolicy))
def test_a_foreground_loop_that_yields_none_fails_under_either_policy(policy):
    with World() as world, pytest.raises(AttributeError):
        world.run([YieldsNone(policy)])
