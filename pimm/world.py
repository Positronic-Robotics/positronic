"""Implementation of multiprocessing channels."""

import contextlib
import ctypes
import functools
import gc
import heapq
import logging
import multiprocessing as mp
import multiprocessing.connection
import multiprocessing.shared_memory
import os
import pickle
import secrets
import signal
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from enum import IntEnum
from multiprocessing.connection import Connection
from multiprocessing.context import BaseContext
from multiprocessing.managers import SyncManager
from multiprocessing.process import BaseProcess
from queue import Empty, Queue
from types import FrameType
from typing import Any, TypeVar, cast, overload

from .calls import ControlSystemCaller, ControlSystemHandler, handlers_of
from .core import (
    Clock,
    Command,
    ControlLoop,
    ControlSystem,
    ControlSystemEmitter,
    ControlSystemReceiver,
    FakeEmitter,
    FakeReceiver,
    Message,
    ShutdownPolicy,
    SignalEmitter,
    SignalError,
    SignalReceiver,
    Sleep,
    Yield,
)
from .logging import component_log_levels, configure_process_logging
from .shared_memory import SMCompliant
from .time import SystemClock, Time, VirtualClock
from .utils import identity

logger = logging.getLogger(__name__)

# A scope that every background process opens around its loop, given the process's name. It is pickled into each
# child, so it must be a module-level callable.
ProcessScope = Callable[[str], contextlib.AbstractContextManager[object]]

T = TypeVar('T')
Req = TypeVar('Req')
Res = TypeVar('Res')

# Consecutive single-instant rounds with no clock-mover after which ``interleave`` warns of a stall.
# Far above any real cooperative burst, reached near-instantly by a true hang (loops yielding forever
# with no sleeper).
_STALL_WARNING_ROUNDS = 100_000


class TransportMode(IntEnum):
    UNDECIDED = 0
    QUEUE = 1
    SHARED_MEMORY = 2


MAX_PICKLED_TIME_BYTES = 4096


class _SharedTime:
    """A ``Time | None`` in shared memory, pickled. Read and write it under the pipe's lock."""

    def __init__(self, ctx: BaseContext):
        self._size = ctx.RawValue(ctypes.c_uint32, 0)
        self._buffer = ctx.RawArray(ctypes.c_char, MAX_PICKLED_TIME_BYTES)

    @property
    def is_set(self) -> bool:
        return self._size.value != 0

    def get(self) -> Time:
        return pickle.loads(memoryview(self._buffer).cast('B')[: self._size.value])

    @staticmethod
    def pickled(time: Time) -> bytes:
        payload = pickle.dumps(time, protocol=pickle.HIGHEST_PROTOCOL)
        if len(payload) > MAX_PICKLED_TIME_BYTES:
            raise ValueError(f'{time!r} pickles to {len(payload)} bytes; a pipe holds {MAX_PICKLED_TIME_BYTES}')
        return payload

    def set(self, payload: bytes) -> None:
        memoryview(self._buffer).cast('B')[: len(payload)] = payload
        self._size.value = len(payload)

    def clear(self) -> None:
        self._size.value = 0


_LOCK_RETRY_S = 1e-5
# Far longer than a live process holds the lock of a pipe, for one copy of a payload.
_LONGEST_HOLD_S = 1.0


class _PipeLock:
    """The lock of a pipe. A child takes it over from a parent that died with it, and the parent releases it for a
    child that died with it.

    A process killed while it holds a lock never releases it, so the other processes of the pipe could wait forever.
    """

    _release_for_dead_child_lock = threading.Lock()

    def __init__(self, ctx: BaseContext, parent_pid: int):
        self._lock = ctx.Lock()
        # A child takes ``_lock`` only while it holds this one, so a child that finds ``_lock`` taken knows that the
        # parent has it.
        self._children = ctx.Lock()
        self._parent_pid = parent_pid
        self._in_child = False

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._in_child = True

    def __enter__(self) -> None:
        if not self._in_child:
            self._lock.acquire()
            return
        while not self._try_enter():
            time.sleep(_LOCK_RETRY_S)

    def _try_enter(self) -> bool:
        entered = False
        self._children.acquire()
        try:
            entered = self._lock.acquire(block=False)
            if not entered and _parent_is_gone(self._parent_pid):
                # The parent can release the lock after the try and then die, so take it if it is free.
                self._lock.acquire(block=False)
                entered = True
            return entered
        finally:
            if not entered:
                self._children.release()

    def __exit__(self, *_: object) -> None:
        try:
            self._lock.release()
        finally:
            if self._in_child:
                self._children.release()

    def release_for_dead_child(self) -> None:
        """Release what a dead child holds. Only the parent calls it."""
        # Two releases at once would release the lock of one dead child twice. Each takes two bounded waits at most.
        with self._release_for_dead_child_lock:
            if not self._children.acquire(timeout=_LONGEST_HOLD_S):
                logger.warning('A background process died inside a read or an emit; releasing the lock of its pipe')
                # The dead child has ``_children``, so only it or the parent can have ``_lock``.
                self._lock.acquire(timeout=_LONGEST_HOLD_S)
                self._lock.release()
            self._children.release()


class MultiprocessEmitter(SignalEmitter[T]):
    """Signal emitter that transparently bridges processes.

    The emitter owns the queue transport. It creates the shared-memory buffer
    (when selected), and the World unlinks it. It defers the transport choice until the first payload
    unless ``forced_mode`` pins the decision. A ``SignalError`` does not choose the transport: it goes on the
    queue, and it clears the shared-memory time, so a receiver reads the queue until the next payload.

    Broadcast emitting is supported by allowing queues, up_values and sm_queues be lists.
    """

    def __init__(
        self,
        clock: Clock,
        queues: list[deque[bytes]],
        mode_value: ctypes.c_int,
        lock: _PipeLock,
        time_value: _SharedTime,
        up_values: list[ctypes.c_bool],
        error_flags: list[ctypes.c_bool],
        sm_queues: list[Queue[bytes]],
        buffer_name: str,
        *,
        forced_mode: TransportMode | None = None,
    ):
        self._clock = clock
        self._queues = queues
        self._mode_value = mode_value
        self._forced_mode = forced_mode
        self._mode = forced_mode or TransportMode.UNDECIDED

        # Shared memory state
        self._data_type: type[SMCompliant] | None = None
        self._lock = lock
        self._time_value = time_value
        self._up_values = up_values
        self._error_flags = error_flags
        self._sm_queues = sm_queues
        self.buffer_name = buffer_name
        self._sm: multiprocessing.shared_memory.SharedMemory | None = None
        self._expected_buf_size: int | None = None
        self._closed = False
        if forced_mode is not None:
            self._mode_value.value = int(forced_mode)

    @property
    def transport_mode(self) -> TransportMode:
        if self._mode is TransportMode.UNDECIDED:
            self._mode = TransportMode(self._mode_value.value)
        return self._mode

    @property
    def uses_shared_memory(self) -> bool:
        return self.transport_mode is TransportMode.SHARED_MEMORY

    def _set_mode(self, mode: TransportMode) -> None:
        self._mode = mode
        self._mode_value.value = int(mode)

    def _ensure_mode(self, data: T) -> TransportMode:
        """Choose the data transport based on the first piece of data emitted"""
        if self._mode is not TransportMode.UNDECIDED:
            return self._mode

        if isinstance(data, SMCompliant):
            self._set_mode(TransportMode.SHARED_MEMORY)
        else:
            self._set_mode(TransportMode.QUEUE)
        return self._mode

    def _emit_queue(self, data: T, time: Time) -> None:
        payload = pickle.dumps(Message(data, time), protocol=pickle.HIGHEST_PROTOCOL)
        for q in self._queues:
            q.append(payload)

    def _emit_shared_memory(self, data: SMCompliant, time: Time) -> bool:
        if self._data_type is None:
            self._data_type = type(data)
        elif not isinstance(data, self._data_type):
            raise TypeError(f'Data type mismatch: {type(data)} != {self._data_type}')

        buf_size = data.buf_size()

        if self._sm is None:
            self._expected_buf_size = buf_size
            self._sm = multiprocessing.shared_memory.SharedMemory(self.buffer_name, create=True, size=buf_size)

            # support multiple receivers
            for sm_q in self._sm_queues:
                metadata = (self._sm.name, buf_size, self._data_type, data.instantiation_params())
                sm_q.put(pickle.dumps(metadata, protocol=pickle.HIGHEST_PROTOCOL))
        else:
            assert self._expected_buf_size == buf_size, (
                f'Buffer size mismatch: expected {self._expected_buf_size}, got {buf_size}. '
                'All data instances must have the same buffer size for a given channel.'
            )

        # A time too large for the pipe raises here, before the last frame is touched.
        pickled_time = _SharedTime.pickled(time)
        with self._lock:
            # A kill in the copy leaves part of a time or of a frame, which no receiver may take for a new one.
            for up_value in self._up_values:
                up_value.value = False
            self._time_value.set(pickled_time)
            data.set_to_buffer(self._sm.buf)
            for up_value in self._up_values:
                up_value.value = True

        return True

    def _emit(self, data: T, time: Time):
        if isinstance(data, SignalError):
            with self._lock:
                self._time_value.clear()
                self._emit_queue(data, time)
                for error_flag in self._error_flags:
                    error_flag.value = True
            return
        mode = self._ensure_mode(data)

        if mode is TransportMode.SHARED_MEMORY:
            if not isinstance(data, SMCompliant):
                raise TypeError('Shared memory transport selected; data must implement SMCompliant')
            self._emit_shared_memory(data, time)
            return

        self._emit_queue(data, time)

    def close(self) -> None:
        """Unmap the buffer. The World unlinks it."""
        if self._closed:
            return
        self._closed = True

        if self._sm is not None:
            try:
                self._sm.close()
            except BufferError:
                # Receiver may still hold a view; let GC handle once released.
                pass
            self._sm = None

    def __del__(self):
        # Last-resort cleanup when user code forgets to close the emitter.
        self.close()


class MultiprocessReceiver(SignalReceiver[T]):
    """Signal receiver companion for :class:`MultiprocessEmitter`.

    Shared-memory views are initialized on first delivery. Cached reads retain
    that receiver's receipt coordinates until another value arrives.
    """

    def __init__(
        self,
        queue: deque[bytes],
        clock: Clock,
        mode_value: ctypes.c_int,
        lock: _PipeLock,
        time_value: _SharedTime,
        up_value: ctypes.c_bool,
        error_flag: ctypes.c_bool,
        sm_queue: Queue[bytes],
        *,
        forced_mode: TransportMode | None = None,
    ):
        self._queue = queue
        self._clock = clock
        self._mode_value = mode_value
        self._forced_mode = forced_mode
        self._mode = forced_mode or TransportMode.UNDECIDED

        # Shared memory state
        self._lock = lock
        self._time_value = time_value
        self._up_value = up_value
        self._error_flag = error_flag
        self._sm_queue = sm_queue
        self._sm: multiprocessing.shared_memory.SharedMemory | None = None
        self._out_value: SMCompliant | None = None
        self._readonly_buffer: memoryview | None = None

        self._last_queue_message: Message[T] | None = None
        self._last_shared_message: Message[T] | None = None
        self._closed = False
        if forced_mode is not None:
            self._mode_value.value = int(forced_mode)

    @property
    def transport_mode(self) -> TransportMode:
        if self._mode is TransportMode.UNDECIDED:
            self._mode = TransportMode(self._mode_value.value)
        return self._mode

    @property
    def uses_shared_memory(self) -> bool:
        return self.transport_mode is TransportMode.SHARED_MEMORY

    def _read_queue(self) -> Message[T] | None:
        try:
            payload = self._queue.popleft()
        except IndexError:
            message = None
        else:
            message = pickle.loads(payload)
            self._last_queue_message = message._received(self._clock)
            if self._mode is TransportMode.UNDECIDED and not isinstance(message.data, SignalError):
                self._mode = TransportMode.QUEUE
            return self._last_queue_message

        if self._last_queue_message is None:
            return None

        return Message(self._last_queue_message.data, self._last_queue_message.time, False)

    def _ensure_shared_memory_initialized(self) -> bool:
        if self._out_value is not None:
            return True

        try:
            sm_name, buf_size, data_type, instantiation_params = pickle.loads(self._sm_queue.get_nowait())
        except Empty:
            return False

        # FOOTGUN: do not unregister the buffer from the resource tracker. The processes of a World share one tracker,
        # and it unlinks the buffer of a killed World from the one record that the emitter made.
        self._sm = multiprocessing.shared_memory.SharedMemory(name=sm_name)

        if self._sm.size < buf_size:
            raise RuntimeError(f'Shared memory buffer size mismatch: expected at least {buf_size}, got {self._sm.size}')

        # macOS may return buffers slightly larger than requested; constrain the view.
        self._readonly_buffer = self._sm.buf.toreadonly()[:buf_size]
        self._out_value = data_type(*instantiation_params)
        return True

    def _read_shared_memory(self) -> Message[T] | None:
        if not self._ensure_shared_memory_initialized():
            return self._read_queue()

        with self._lock:
            if not self._time_value.is_set:
                return self._read_queue()

            assert self._readonly_buffer is not None
            assert self._out_value is not None
            if self._up_value.value:
                self._out_value.read_from_buffer(self._readonly_buffer)
                time = self._time_value.get()
                self._last_shared_message = Message(cast(T, self._out_value), time)._received(self._clock)
                self._up_value.value = False
                self._drop_errors()
                return self._last_shared_message
            if self._last_shared_message is None:
                return None
            return Message(self._last_shared_message.data, self._last_shared_message.time, False)

    def _drop_errors(self) -> None:
        """Drop each ``SignalError`` that a newer shared-memory payload replaces."""
        self._last_queue_message = None
        if not self._error_flag.value:
            return
        self._error_flag.value = False
        self._queue.clear()

    def read(self) -> Message[T] | None:
        mode = self.transport_mode

        if mode is TransportMode.SHARED_MEMORY:
            return self._read_shared_memory()

        message = self._read_queue()
        if message is not None:
            return message

        if mode is TransportMode.UNDECIDED:
            # No data yet; underlying transport still undecided.
            return None
        return None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        if self._readonly_buffer is not None:
            self._readonly_buffer.release()
            self._readonly_buffer = None

        if self._sm is not None:
            self._sm.close()
            self._sm = None

    def __del__(self):
        # Ensure shared-memory buffers are released on GC.
        self.close()


class LocalQueueEmitter(SignalEmitter[T]):
    def __init__(self, queue: deque, clock: Clock):
        """Emitter that allows to emit messages to deque.

        Args:
            queue: (deque) Queue to emit to.
            clock: (Clock) Clock to use for timestamps.
        """
        self._queue = queue
        self._clock = clock

    def _emit(self, data: T, time: Time):
        self._queue.append(Message(data, time))


class LocalQueueReceiver(SignalReceiver[T]):
    def __init__(self, queue: deque, clock: Clock | None = None):
        """Reader that allows to read messages from deque.

        Args:
            queue: (deque) Queue to read from.
        """
        self._queue = queue
        self._clock = clock if clock is not None else SystemClock()
        self._last_value: Message[T] | None = None

    def read(self) -> Message[T] | None:
        if self._queue:
            self._last_value = self._queue.popleft()._received(self._clock)
            return self._last_value
        if self._last_value is None:
            return None
        return Message(self._last_value.data, self._last_value.time, False)


class _StopFlag:
    """A World's stop flag in shared memory, read and set with no lock.

    A process killed while it holds a lock never releases it, so a lock here would block every other process of
    the World.
    """

    def __init__(self, ctx: BaseContext):
        self._value = ctx.RawValue(ctypes.c_bool, False)

    def is_set(self) -> bool:
        return self._value.value

    def set(self) -> None:
        self._value.value = True


class StopFlagReceiver(SignalReceiver[bool]):
    def __init__(self, stop_flag: _StopFlag, clock: Clock):
        self._stop_flag = stop_flag
        self._clock = clock
        self._last_value: Message[bool] | None = None

    def read(self) -> Message[bool] | None:
        value = self._stop_flag.is_set()
        if self._last_value is None or value != self._last_value.data:
            self._last_value = Message(value)._received(self._clock)
            return self._last_value
        return Message(value, self._last_value.time, False)


class _CallAnsweringLoop:
    """A control system's loop, answering the calls its handlers never reached once it ends.

    A class rather than a closure: a background system is pickled into the subprocess that runs it.
    """

    def __init__(self, cs: ControlSystem):
        self.cs = cs
        self.__name__ = f'{type(cs).__name__}.run'

    def __call__(self, should_stop: SignalReceiver, clock: Clock) -> Iterator[Command]:
        interrupted = False
        try:
            yield from self.cs.run(should_stop, clock)
        except KeyboardInterrupt:
            # An interrupt can tear a manager connection: its next read gets the reply of another call.
            interrupted = True
            raise
        finally:
            if not interrupted:
                for handler in handlers_of(self.cs):
                    handler.fail_queued()


_ORPHAN_POLL_S = 0.5
_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


def _parent_is_gone(parent_pid: int) -> bool:
    return os.getppid() != parent_pid


def _stop_when_orphaned(stop_flag: _StopFlag, name: str, parent_pid: int) -> None:
    """Stop this child's World once its parent is gone."""

    def watch() -> None:
        while not stop_flag.is_set():
            if _parent_is_gone(parent_pid):
                logger.warning(f'{name}: the parent process {parent_pid} is gone; stopping')
                stop_flag.set()
                return
            time.sleep(_ORPHAN_POLL_S)

    threading.Thread(target=watch, name=f'{name}.orphan-watch', daemon=True).start()


def _bg_wrapper(
    run_func: ControlLoop,
    stop_flag: _StopFlag,
    clock: Clock,
    name: str,
    parent_component_levels: Mapping[str, int],
    shutdown_policy: ShutdownPolicy,
    parent_pid: int,
    loop_ended: ctypes.c_bool,
    process_scope: ProcessScope | None = None,
    manager_lease: Connection | None = None,
):
    """``manager_lease`` stays open until this process ends (see ``World._exit_without_a_lease``). ``loop_ended`` is set
    once the loop ended, so a process that ends with it unset died, perhaps inside a pipe's lock."""
    if shutdown_policy is ShutdownPolicy.WAIT_FOR_COMPLETION:
        # Stop only on the parent's stop flag, so the device finishes its shutdown.
        for signum in _STOP_SIGNALS:
            signal.signal(signum, signal.SIG_IGN)
    try:
        # A freshly spawned subprocess carries no logging configuration, so set one up. It is inside
        # the `try` because a failure here must still reach the `finally` that stops the World.
        configure_process_logging(parent_component_levels)
        # The parent can die, or stop the World, while this child imports.
        if _parent_is_gone(parent_pid):
            logger.warning(f'{name}: the parent process {parent_pid} is gone; not starting')
            return
        if stop_flag.is_set():
            logger.info(f'{name}: the World stopped before this process started; not starting')
            return
        _stop_when_orphaned(stop_flag, name, parent_pid)
        scope = process_scope(name) if process_scope is not None else contextlib.nullcontext()
        # A spawned process imports the parent's main module again, so its heap is as large as the parent's.
        with scope, World._heap_out_of_collections():
            for command in run_func(StopFlagReceiver(stop_flag, clock), clock):
                match command:
                    case Sleep(seconds):
                        time.sleep(seconds)
                    case Yield():
                        time.sleep(0)  # hand the OS scheduler a turn, like a zero-length sleep
                    case _:
                        raise ValueError(f'Unknown command: {command}')
    except KeyboardInterrupt:
        # Silently handle KeyboardInterrupt in background processes
        pass
    except Exception:
        print(f'\n{"=" * 60}', file=sys.stderr)
        print(f"ERROR in background process '{name}':", file=sys.stderr)
        print(f'{"=" * 60}', file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        print(f'{"=" * 60}\n', file=sys.stderr)
        logger.error(f'Error in control system {name}:\n{traceback.format_exc()}')
        sys.exit(1)
    finally:
        # Whatever ended this loop — a return, a raise, an interrupt — ends the WORLD: every other
        # control system reads this flag, in this process and in the parent.
        logger.info(f'Stopping background process by {name}')
        stop_flag.set()
        loop_ended.value = True


class _WallOnlyClock(SystemClock):
    """A host clock without access to the world's time."""

    def time(self) -> Time:
        return Time(wall=self.now_ns())


class _PipeManager(SyncManager):
    """A ``SyncManager`` that also serves ``deque``, the store of each queue transport.

    Each message and each description of a shared-memory buffer reaches the manager pickled, so the manager imports no
    module of a payload. Such an import blocks the emit that causes it, for seconds on a loaded host. The store is slow:
    each read and each emit to each receiver is a round trip to the manager process. A pickled message in a
    shared-memory slot, as ``_SharedTime`` keeps a time, would cost no round trip. The manager stays because it needs
    no server code in a pimm process.
    """

    deque: Callable[..., deque[Any]]


# A full deque drops its oldest message in the call that appends, so a reader never finds the store empty.
_PipeManager.register('deque', deque)


class BackgroundProcessError(RuntimeError):
    """The process of a background control system ended with a non-zero exit code or by a signal."""

    def __init__(self, name: str, pid: int, exitcode: int):
        super().__init__(name, pid, exitcode)
        self.name = name
        self.pid = pid
        self.exitcode = exitcode

    def __str__(self) -> str:
        process = f'Background process {self.name!r} (pid {self.pid})'
        if self.exitcode < 0:
            signum = -self.exitcode
            return f'{process} ended by signal {signum} ({signal.strsignal(signum)})'
        return f'{process} exited with code {self.exitcode}'


class World:
    """Utility class to bind and run control loops."""

    def __init__(self, *, virtual_time: bool = False, process_scope: ProcessScope | None = None):
        """``process_scope`` opens in each background process around its loop, under the process's name. No two
        background processes of one World share a name."""
        # Enforce "spawn" multiprocessing context. This makes process boundaries explicit:
        # background control systems must be picklable, and fork-only implicit state sharing
        # is disallowed (catching many cross-process foot-guns early).
        self._mp_ctx = mp.get_context('spawn')

        # virtual_time runs a VirtualClock the world advances itself (simulation); otherwise a SystemClock
        # follows wall time (real hardware). This single flag is the only sim-vs-real switch.
        self._clock: Clock = VirtualClock() if virtual_time else SystemClock()

        self._stop_flag = _StopFlag(self._mp_ctx)
        self.background_processes = []
        self._process_scope = process_scope
        self._background_names: Counter[str] = Counter()
        self._shutdown_policies = {}
        self._exit_watchers: dict[BaseProcess, threading.Thread] = {}
        self._protected_foreground_loops: list[Iterator[Command]] = []
        self._foreground_cleanup: list[Callable[[], None]] = []
        self._cleanup_emitters_readers = []
        self._pipe_locks: list[_PipeLock] = []
        self._manager_lease = None
        self.entered = False
        self._previous_handlers: dict[int, Callable[[int, FrameType | None], object] | int] = {}
        self._signal_scope = contextlib.ExitStack()
        self._stopped_by_signal: int | None = None
        self._connections = []

    def __enter__(self):
        self.entered = True
        self._stopped_by_signal = None
        self._signal_scope = contextlib.ExitStack()
        if threading.current_thread() is threading.main_thread():
            self._take_signals()
        return self

    @property
    def _protects_a_shutdown(self) -> bool:
        return bool(self._protected_foreground_loops) or (
            ShutdownPolicy.WAIT_FOR_COMPLETION in self._shutdown_policies.values()
        )

    def _take_signals(self) -> None:
        """Handle SIGINT and SIGTERM until ``__exit__``. A handler that the block sets wins inside it."""
        read_fd, write_fd = os.pipe()
        relay = threading.Thread(target=self._relay_signals, args=(read_fd,), name='pimm.World.signals', daemon=True)
        relay.start()
        self._signal_scope.callback(relay.join)
        self._signal_scope.callback(os.close, write_fd)

        def on_signal(signum: int, frame: FrameType | None) -> None:
            if not self._protects_a_shutdown:
                self._deliver_signal(signum, frame)
                return
            if self._stopped_by_signal is None:
                self._stopped_by_signal = signum
            # FOOTGUN: a handler runs wherever the main thread stopped, so it only writes to the pipe.
            # The relay thread logs and raises the stop.
            os.write(write_fd, bytes([signum]))

        self._previous_handlers = {}
        for signum in _STOP_SIGNALS:
            previous = signal.getsignal(signum)
            # A signal the process ignores stays ignored, and a handler set outside Python is left alone.
            if callable(previous) or previous == signal.SIG_DFL:
                self._previous_handlers[signum] = previous
                signal.signal(signum, on_signal)
                self._signal_scope.callback(signal.signal, signum, previous)

    def _relay_signals(self, read_fd: int) -> None:
        """Stop the World for each signal that ``on_signal`` writes to the pipe, until the pipe closes."""
        with open(read_fd, 'rb', buffering=0) as received:
            while signum := received.read(1):
                name = signal.Signals(signum[0]).name
                logger.warning(f'{name}: stopping the World once each protected shutdown completes')
                self.request_stop()

    def _deliver_signal(self, signum: int, frame: FrameType | None) -> None:
        """What the signal does once nothing is left to protect: the earlier handler runs. With no earlier handler,
        SIGTERM exits and SIGINT raises ``KeyboardInterrupt``."""
        previous = self._previous_handlers[signum]
        if callable(previous):
            previous(signum, frame)
        elif signum == signal.SIGTERM:
            raise SystemExit(128 + signum)
        else:
            signal.default_int_handler(signum, frame)

    def _drive(self, loop: Iterator[Command]) -> None:
        real_time = not isinstance(self._clock, VirtualClock)
        for command in loop:
            if real_time:
                # Sleep its duration; a Yield() becomes sleep(0) — an OS yield, not a busy-spin.
                time.sleep(command.seconds if isinstance(command, Sleep) else 0)

    def _finish_foreground_shutdown(self) -> None:
        errors: list[BaseException] = []

        def finish(loop: Iterator[Command]) -> Iterator[Command]:
            try:
                yield from loop
            except BaseException as exc:
                errors.append(exc)

        self._drive(self._interleave([finish(loop) for loop in self._protected_foreground_loops]))
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise BaseExceptionGroup('Foreground shutdown failed', errors)

    def _join_background_processes(self) -> None:
        logger.info(f'Waiting for {len(self.background_processes)} background processes to terminate...')
        errors: list[BackgroundProcessError] = []
        for process in self.background_processes:
            policy = self._shutdown_policies[process]
            process.join(timeout=None if policy is ShutdownPolicy.WAIT_FOR_COMPLETION else 90.0)
            if process.is_alive():
                logger.warning(f'Process {process.name} (pid {process.pid}) did not respond, terminating...')
                process.terminate()
                process.join(timeout=2.0)
                if process.is_alive():
                    logger.warning(f'Process {process.name} (pid {process.pid}) still alive, killing...')
                    process.kill()
                    process.join()
            # A stop signal ends a process with no error, as it ends the World.
            elif (exitcode := process.exitcode) and -exitcode not in _STOP_SIGNALS:
                errors.append(BackgroundProcessError(process.name, process.pid, exitcode))
            self._exit_watchers[process].join()
            logger.info(f'Process {process.name} (pid {process.pid}) finished')
            process.close()
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ExceptionGroup('Background processes failed', errors)

    def __exit__(self, exc_type, exc_value, traceback):
        def close_foreground() -> None:
            errors: list[BaseException] = []
            while self._foreground_cleanup:
                try:
                    self._foreground_cleanup.pop()()
                except BaseException as exc:
                    errors.append(exc)
            if len(errors) == 1:
                raise errors[0]
            if errors:
                raise BaseExceptionGroup('Foreground shutdown failed', errors)

        self.entered = False
        errors: list[BaseException] = []
        logger.info('Stopping background processes...')
        self.request_stop()
        cleanup = [self._finish_foreground_shutdown, close_foreground, self._join_background_processes]
        for emitter, receivers in self._cleanup_emitters_readers:
            cleanup.extend(receiver.close for receiver in (receivers if isinstance(receivers, list) else [receivers]))
            cleanup.append(emitter.close)
        cleanup += [self._unlink_buffers, self._signal_scope.close]
        for finish in cleanup:
            try:
                finish()
            except BaseException as exc:
                errors.append(exc)
        if errors and exc_value is not None:
            errors.insert(0, exc_value)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise BaseExceptionGroup('World shutdown failed', errors)
        if exc_value is None and self._stopped_by_signal is not None:
            # A signal that stopped a protected World takes effect after its shutdown, unless something else raised.
            self._deliver_signal(self._stopped_by_signal, None)

    def _unlink_buffers(self) -> None:
        """Unlink the buffer of each pipe, whichever process created it and however that process ended."""
        for emitter, _ in self._cleanup_emitters_readers:
            try:
                buffer = multiprocessing.shared_memory.SharedMemory(emitter.buffer_name)
            except FileNotFoundError:
                # The pipe carried no shared-memory payload.
                continue
            buffer.close()
            buffer.unlink()

    def request_stop(self):
        self._stop_flag.set()

    @property
    def clock(self) -> Clock:
        """The clock this world schedules against (wall or virtual)."""
        return self._clock

    @property
    def _background_clock(self) -> Clock:
        return _WallOnlyClock() if isinstance(self._clock, VirtualClock) else self._clock

    @property
    def should_stop(self) -> bool:
        return self._stop_flag.is_set()

    def should_stop_reader(self) -> SignalReceiver[bool]:
        return StopFlagReceiver(self._stop_flag, self._clock)

    def _advance_to(self, target_ns: int) -> None:
        """Move simulated time forward to ``target_ns``. Wall time advances on its own,
        so this does nothing for a SystemClock world.
        """
        if isinstance(self._clock, VirtualClock):
            self._clock.advance_to_ns(target_ns)

    def interleave(self, *loops: ControlLoop) -> Iterator[Command]:
        """Run control loops cooperatively along one shared timeline.

        Every loop due at the current instant runs once, in index order, and yields
        either ``Sleep(s)`` (wake me ``s`` seconds from now) or ``Yield()`` (run me
        again at the next instant, without advancing time). The clock then moves to the
        nearest scheduled ``Sleep`` wake; loops that yielded ``Yield`` ride along to it,
        so they run once per tick instead of spinning.

        The timeline is integer nanoseconds (the resolution recorded timestamps use), so
        a ``Sleep`` advances at least one nanosecond and distinct instants never round to
        the same recorded timestamp. Each sleep starts when its loop yields; on a wall
        clock, work done before yielding shifts that loop's next wake-up.

        In a virtual-time world the world owns the clock and advances it here, so
        simulated time runs as fast as the machine allows. In a wall-clock world time
        passes on its own; the yielded ``Sleep`` is the wait the caller honours so each
        loop keeps its real rate (a ``Yield`` means "no wait, run again now").

        When a loop finishes (``StopIteration``) the stop flag is set so the others can
        observe ``should_stop`` and exit. The iterator ends once no loop is left. A BACKGROUND
        process ending sets the same flag, however it ends, so any control system — background or
        foreground — ending by returning, raising, being interrupted or crashing stops the world.

        A ``Yield`` is only legitimate when another loop in the same instant sleeps to pace it.
        A round where every due loop yields and none sleeps cannot move the clock; finite yield-only
        work resolves in a few such rounds (someone soon sleeps or finishes), but if rounds keep
        resolving at one instant with no loop ever sleeping or finishing, the clock cannot advance —
        a stall (a hang in virtual time, a busy-spin on a wall clock) that ``interleave`` warns about.
        """

        def run_loops() -> Generator[Command, None, None]:
            yield from self._interleave([iter(loop(self.should_stop_reader(), self._clock)) for loop in loops])

        scheduler = run_loops()
        self._foreground_cleanup.append(scheduler.close)
        return scheduler

    # Worlds can run in threads of one process, and the freeze belongs to the process.
    _heap_freeze_lock = threading.Lock()
    _schedulers_running_in_process = 0

    @staticmethod
    @contextlib.contextmanager
    def _heap_out_of_collections() -> Iterator[None]:
        """Keep the objects that exist when the first loop driver of the process starts out of each collection.

        A full collection stops every loop of the process while it scans. An import heap of about 140,000 objects
        takes about 100 ms to scan on an ARM robot computer. The last driver unfreezes the whole permanent
        generation: a freeze has no owner, and CPython 3.12 freezes objects at startup.
        """
        with World._heap_freeze_lock:
            if World._schedulers_running_in_process == 0:
                # No collection first: it would stop the process for as long as the passes this freeze avoids.
                gc.freeze()
            World._schedulers_running_in_process += 1
        try:
            yield
        finally:
            with World._heap_freeze_lock:
                World._schedulers_running_in_process -= 1
                if World._schedulers_running_in_process == 0:
                    gc.unfreeze()

    def _interleave(self, iters: list[Iterator[Command]]) -> Generator[Command, None, None]:
        with contextlib.ExitStack() as scope:

            def close_loops() -> None:
                errors: list[BaseException] = []
                for loop in reversed(iters):
                    if isinstance(loop, Generator):
                        try:
                            loop.close()
                        except BaseException as exc:
                            errors.append(exc)
                if len(errors) == 1:
                    raise errors[0]
                if errors:
                    raise BaseExceptionGroup('Foreground shutdown failed', errors)

            self._foreground_cleanup.append(scope.close)
            scope.enter_context(self._heap_out_of_collections())
            scope.callback(close_loops)
            scheduler = self._schedule(iters)
            scope.callback(scheduler.close)
            try:
                yield from scheduler
            except BaseException as exc:
                try:
                    scope.close()
                except BaseException as close_error:
                    if isinstance(exc, GeneratorExit):
                        raise
                    raise BaseExceptionGroup('Foreground shutdown failed', [exc, close_error]) from None
                raise

    def _schedule(self, iters: list[Iterator[Command]]) -> Generator[Command, None, None]:
        ready = list(range(len(iters)))  # loop indices due at the current instant
        pq: list[tuple[int, int]] = []  # min-heap of (wake_ns, loop_index)
        stalled_rounds = 0  # consecutive rounds with no clock-mover (no sleeper, no loop finished)

        while ready:
            carried = []  # loops that yield; they run again at the next instant
            finished = False
            for i in sorted(ready):
                try:
                    command = next(iters[i])
                except StopIteration:
                    self.request_stop()
                    finished = True
                    continue
                if isinstance(command, Yield):
                    carried.append(i)
                else:
                    heapq.heappush(pq, (self._clock.now_ns() + max(1, round(command.seconds * 1e9)), i))

            # A pending sleep (this round or earlier) or a finishing loop is progress toward the clock
            # advancing; an all-yield round with neither stalls it. Persistent stalling means no loop is
            # pacing — a hang in virtual time, a busy-spin on a wall clock — so warn once it crosses the bound.
            stalled_rounds = 0 if pq or finished else stalled_rounds + 1
            if stalled_rounds == _STALL_WARNING_ROUNDS:
                logger.warning(
                    'Scheduler stalled: %d rounds resolved at one instant with every due control loop '
                    'yielding and none sleeping or finishing, so the clock is not advancing. A Yield() is '
                    'only valid when another loop in the same instant sleeps to pace it — ensure a '
                    'time-master (e.g. the simulator) sleeps each turn.',
                    stalled_rounds,
                )

            # The next instant is the nearest future wake, or now if only carried loops remain.
            target_ns = pq[0][0] if pq else self._clock.now_ns()
            ready = carried
            while pq and pq[0][0] <= target_ns:
                ready.append(heapq.heappop(pq)[1])
            if not ready:
                break

            wait_ns = max(0, target_ns - self._clock.now_ns())
            self._advance_to(target_ns)
            yield Sleep(wait_ns / 1e9) if wait_ns else Yield()

    def connect(
        self,
        source: ControlSystemEmitter[T] | ControlSystemCaller[Req, Res],
        target: ControlSystemReceiver[T] | ControlSystemHandler[Req, Res],
        *,
        emitter_wrapper: Callable[[SignalEmitter[T]], SignalEmitter[T]] = identity,
        receiver_wrapper: Callable[[SignalReceiver[T]], SignalReceiver[T]] = identity,
    ) -> None:
        """Declare a logical connection: an Emitter feeding a Receiver, or a Caller invoking a Handler.

        The world inspects the ownership of both endpoints when ``start`` is
        called and chooses an appropriate transport (local queue vs.
        multiprocessing pipe). Each Receiver may only be connected once; a
        Handler serves one Caller and a Caller reaches one Handler.

        Args:
            source: The control system emitter or caller to connect from
            target: The control system receiver or handler to connect to
            emitter_wrapper: Optional function to wrap the underlying SignalEmitter
                           before binding. Defaults to identity function.
            receiver_wrapper: Optional function to wrap the underlying SignalReceiver
                            before binding. Defaults to identity function.

        The wrapper functions allow for transformation or decoration of the
        underlying signal transport mechanisms, such as adding logging,
        filtering, or other middleware functionality. They apply to signals only.
        """
        if isinstance(source, ControlSystemCaller):
            assert isinstance(target, ControlSystemHandler)
            assert emitter_wrapper is identity and receiver_wrapper is identity, 'Wrappers do not apply to calls'
            assert not self._is_connected(target.requests), 'Handler can serve only one Caller'
            assert not self._is_connected(source.replies), 'Caller can be connected only to one Handler'
            self.connect(source.requests, target.requests)
            self.connect(target.replies, source.replies)
            return
        assert isinstance(source, ControlSystemEmitter)
        assert isinstance(target, ControlSystemReceiver)
        assert not self._is_connected(target), 'Receiver can be connected only to one Emitter'
        if not isinstance(source, FakeEmitter) and not isinstance(target, FakeReceiver):
            self._connections.append((source, target, emitter_wrapper, receiver_wrapper))

    def _is_connected(self, receiver: ControlSystemReceiver) -> bool:
        return any(receiver is connected for _, connected, _, _ in self._connections)

    @overload
    def pair(
        self,
        connector: ControlSystemEmitter[T],
        *,
        emitter_wrapper: Callable[[SignalEmitter], SignalEmitter] = ...,
        receiver_wrapper: Callable[[SignalReceiver], SignalReceiver] = ...,
    ) -> ControlSystemReceiver[T]: ...

    @overload
    def pair(
        self,
        connector: ControlSystemReceiver[T],
        *,
        emitter_wrapper: Callable[[SignalEmitter], SignalEmitter] = ...,
        receiver_wrapper: Callable[[SignalReceiver], SignalReceiver] = ...,
    ) -> ControlSystemEmitter[T]: ...

    @overload
    def pair(self, connector: ControlSystemCaller[Req, Res]) -> ControlSystemHandler[Req, Res]: ...

    @overload
    def pair(self, connector: ControlSystemHandler[Req, Res]) -> ControlSystemCaller[Req, Res]: ...

    def pair(
        self,
        connector: ControlSystemEmitter | ControlSystemReceiver | ControlSystemCaller | ControlSystemHandler,
        *,
        emitter_wrapper: Callable[[SignalEmitter], SignalEmitter] = identity,
        receiver_wrapper: Callable[[SignalReceiver], SignalReceiver] = identity,
    ):
        """Create the complementary connector for an existing endpoint.

        ``World`` infers whether the peer should live locally or in another
        process by looking at the owning control system of each endpoint. To
        keep that inference consistent, ``pair`` instantiates the opposite
        connector class with the same owner and immediately wires the two via
        :meth:`connect`.

        Args:
            connector: Any side of a control-system connection that needs a matching peer.
            emitter_wrapper: Optional callable applied to the transport bound to the
                emitter side before the link is registered. Signals only.
            receiver_wrapper: Optional callable applied to the transport bound to the
                receiver side before the link is registered. Signals only.

        Returns:
            The freshly created counterpart: an emitter for a receiver, a receiver for an
            emitter, a handler for a caller, a caller for a handler.

        Raises:
            ValueError: If ``connector`` is none of the four.
        """
        match connector:
            case ControlSystemEmitter():
                # We put the same owner, so that both ends are always either local or remote
                receiver = ControlSystemReceiver(connector.owner)
                self.connect(connector, receiver, emitter_wrapper=emitter_wrapper, receiver_wrapper=receiver_wrapper)
                return receiver
            case ControlSystemReceiver():
                emitter = ControlSystemEmitter(connector.owner)
                self.connect(emitter, connector, emitter_wrapper=emitter_wrapper, receiver_wrapper=receiver_wrapper)
                return emitter
            case ControlSystemCaller():
                handler = ControlSystemHandler(connector.owner)
                self.connect(connector, handler)
                return handler
            case ControlSystemHandler():
                caller = ControlSystemCaller(connector.owner)
                self.connect(caller, connector)
                return caller
            case _:
                raise ValueError(f'Unsupported connector type: {type(connector)}.')

    def _run_foreground(self, cs: ControlSystem) -> Iterator[Command]:
        loop = _CallAnsweringLoop(cs)(self.should_stop_reader(), self._clock)
        if cs.shutdown_policy is not ShutdownPolicy.WAIT_FOR_COMPLETION:
            yield from loop
            return
        self._protected_foreground_loops.append(loop)
        # Stepped by hand: closing this generator must not close the device's loop, which `__exit__` finishes.
        while True:
            try:
                command = next(loop)
            except StopIteration:
                return
            yield command

    def _bind_multiprocess_connections(self, connections, local_cs: set[ControlSystem]) -> None:
        background_clock = self._background_clock
        grouped_mp_connections = defaultdict(list)
        for emitter, emitter_wrp, receiver, receiver_wrp, maxsize, clock in connections:
            grouped_mp_connections[emitter].append((emitter_wrp, receiver_wrp, receiver, maxsize, clock))

        for emitter_logical, receivers_logical in grouped_mp_connections.items():
            num_receivers = len(receivers_logical)
            emitter_wrp, _, _, maxsize, clock = receivers_logical[0]  # parameters the same for all receivers

            for wrapper, _, _, _, _ in receivers_logical[1:]:
                if wrapper != emitter_wrp:
                    raise ValueError(
                        f'Conflicting emitter wrappers detected for emitter owned by '
                        f"'{type(emitter_logical.owner).__name__}'. "
                        'When broadcasting to multiple processes, all connections must use the same emitter wrapper. '
                        "Use 'receiver_wrapper' instead to transform data for specific receivers."
                    )

            kwargs = {'maxsize': maxsize} if maxsize is not None else {}
            emitter_physical, receivers_physical = self.mp_pipes(
                clock=clock,
                num_receivers=num_receivers,
                receiver_clocks=[
                    self._clock if receiver.owner in local_cs else background_clock
                    for _, _, receiver, _, _ in receivers_logical
                ],
                **kwargs,
            )

            emitter_logical._bind(emitter_wrp(emitter_physical), clock=clock)

            if not isinstance(receivers_physical, list):
                receivers_physical = [receivers_physical]

            for (_, receiver_wrp, logical, _, _), physical in zip(receivers_logical, receivers_physical, strict=True):
                logical._bind(receiver_wrp(physical))

    def _bind_connections(self, local_cs: set[ControlSystem], all_cs: set[ControlSystem]) -> None:
        background_clock = self._background_clock
        local_connections, mp_connections = [], []
        for emitter, receiver, emitter_wrp, receiver_wrp in self._connections:
            if emitter.owner in local_cs and receiver.owner in local_cs:
                local_connections.append((emitter, emitter_wrp, receiver, receiver_wrp, receiver.maxsize, None))
            elif emitter.owner not in all_cs:
                raise ValueError(f'Emitter {emitter.owner} is not in any control system')
            elif receiver.owner not in all_cs:
                raise ValueError(f'Receiver {receiver.owner} is not in any control system')
            else:
                clock = self._clock if emitter.owner in local_cs else background_clock
                mp_connections.append((emitter, emitter_wrp, receiver, receiver_wrp, receiver.maxsize, clock))

        for emitter, emitter_wrp, receiver, receiver_wrp, maxsize, _clock in local_connections:
            kwargs = {'maxsize': maxsize} if maxsize is not None else {}
            em, re = self.local_pipe(**kwargs)
            emitter._bind(emitter_wrp(em), clock=self._clock)
            receiver._bind(receiver_wrp(re))

        self._bind_multiprocess_connections(mp_connections, local_cs)

    def start(
        self,
        main_process: ControlSystem | list[ControlSystem | None],
        background: ControlSystem | list[ControlSystem | None] | None = None,
    ) -> Iterator[Command]:
        """Bind declared connections and launch control systems.

        ``main_process`` control systems are scheduled cooperatively in the
        current process, while ``background`` systems are spawned in separate
        processes. Based on the connection map registered via ``connect`` the
        world wires control system emitters and receivers together using local
        queues or multiprocessing queues. Returns an iterator produced by
        ``interleave`` so callers can drive the cooperative scheduler.

        A control system may appear only once across ``main_process`` and ``background``.
        """
        main_process = main_process if isinstance(main_process, list) else [main_process]
        background = background if isinstance(background, list) else [background]
        in_process = [cs for cs in main_process if cs is not None]
        spawned = [cs for cs in background if cs is not None]

        dupes = [cs for cs, n in Counter(in_process + spawned).items() if n > 1]
        if dupes:
            raise ValueError(
                f'Control systems listed more than once: {[type(cs).__name__ for cs in dupes]}. '
                'A control system owns its ports and runs exactly once — if one device fills two roles, list it once.'
            )

        local_cs = set(in_process)
        all_cs = local_cs | set(spawned)

        self._bind_connections(local_cs, all_cs)

        for cs in spawned:
            self.start_in_subprocess(_CallAnsweringLoop(cs), shutdown_policy=cs.shutdown_policy)
        scheduler = self._interleave([self._run_foreground(cs) for cs in in_process])
        self._foreground_cleanup.append(scheduler.close)
        return scheduler

    def run(
        self,
        main_process: ControlSystem | list[ControlSystem | None],
        background: ControlSystem | list[ControlSystem | None] | None = None,
    ) -> None:
        """Drive the cooperative scheduler to completion.

        On a wall-clock world, honour each yielded ``Sleep`` so loops keep their real
        rate. On a virtual-time world the clock is advanced inside ``interleave``, so
        there is nothing to wait for — just pump as fast as the machine allows.

        Runs until the scheduler is exhausted: when any loop finishes — here or in a
        background process — it sets ``should_stop``. The scheduler continues until every
        remaining loop completes its shutdown.
        """
        self._drive(self.start(main_process, background))

    def _watch_end(self, process: BaseProcess, loop_ended: ctypes.c_bool) -> threading.Thread:
        """Stop the World once ``process`` ends, however it ends. Release the pipe locks that it died with."""
        name, sentinel = process.name, process.sentinel

        def watch() -> None:
            multiprocessing.connection.wait([sentinel])
            if not self._stop_flag.is_set():
                logger.warning(f'{name}: the background process ended without a stop; stopping the World')
                self.request_stop()
            if not loop_ended.value:
                for lock in self._pipe_locks:
                    lock.release_for_dead_child()

        watcher = threading.Thread(target=watch, name=f'{name}.exit-watch', daemon=True)
        watcher.start()
        return watcher

    def start_in_subprocess(
        self, *background_loops: ControlLoop, shutdown_policy: ShutdownPolicy = ShutdownPolicy.BEST_EFFORT
    ):
        """Starts background control loops. Can be called multiple times for different control loops.

        Use `start` whenever possible, as this method is internal.
        """
        parent_component_levels = component_log_levels()
        for bg_loop in background_loops:
            if hasattr(bg_loop, '__self__'):
                name = f'{bg_loop.__self__.__class__.__name__}.{bg_loop.__name__}'
            else:
                name = getattr(bg_loop, '__name__', 'anonymous')
            self._background_names[name] += 1
            if self._background_names[name] > 1:
                name = f'{name}.{self._background_names[name]}'
            loop_ended = self._mp_ctx.RawValue(ctypes.c_bool, False)
            p = self._mp_ctx.Process(
                target=_bg_wrapper,
                args=(
                    bg_loop,
                    self._stop_flag,
                    self._background_clock,
                    name,
                    parent_component_levels,
                    shutdown_policy,
                    os.getpid(),
                    loop_ended,
                    self._process_scope,
                    self._manager_lease,
                ),
                daemon=True,
                name=name,
            )
            # Registered before the spawn, so a signal during it finds the World protected.
            self._shutdown_policies[p] = shutdown_policy
            try:
                p.start()
            except Exception as e:
                # With spawn, starting a subprocess requires all arguments (incl. bg_loop)
                # to be picklable. Provide a clearer error than "can't pickle local object".
                raise RuntimeError(
                    f'Failed to spawn background process for {name!r}. '
                    f'Current pid={os.getpid()}. '
                    'Background control systems must be picklable under spawn. '
                    'If you captured closures, lambdas, bound methods with non-picklable state, '
                    'or hold OS resources (e.g. sockets/GUI handles), refactor to construct them '
                    'inside the background process or run them in the main process.'
                ) from e
            self.background_processes.append(p)
            self._exit_watchers[p] = self._watch_end(p, loop_ended)
            logger.info(f'Started background process {name} (pid {p.pid})')

    def local_pipe(self, maxsize: int = 1) -> tuple[SignalEmitter[T], SignalReceiver[T]]:
        """Create a queue-based communication channel within the same process.

        When possible, use `connect` or `pair` instead, as this method is somewhat internal.
        Args:
            maxsize: (int) Maximum queue size (0 for unlimited). Default is 1.

        Returns:
            Tuple of (emitter, reader) for local communication
        """
        q = deque(maxlen=maxsize or None)
        return LocalQueueEmitter(q, self._clock), LocalQueueReceiver(q, self._clock)

    @staticmethod
    def _exit_without_a_lease(leases: Connection) -> None:
        """End this manager process once no process of its World holds the other end of ``leases``.

        A background process uses the pipes in its shutdown, after a kill of the parent or a SIGTERM to the process
        group. So neither one ends the manager.
        """
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

        def watch() -> None:
            multiprocessing.connection.wait([leases])
            os._exit(0)

        threading.Thread(target=watch, name='pimm.World.manager-lease', daemon=True).start()

    @functools.cached_property
    def _manager(self):
        """A spawn-context manager, so queues and values behave synchronously even within a single process."""
        # It runs as a process of its own, so a world that opens no mp pipe never starts one.
        manager = _PipeManager(ctx=self._mp_ctx)
        leases, lease = self._mp_ctx.Pipe(duplex=False)
        with leases:
            manager.start(self._exit_without_a_lease, (leases,))
        self._manager_lease = lease
        return manager

    def mp_pipes(
        self,
        maxsize: int = 1,
        clock: Clock | None = None,
        *,
        num_receivers: int = 1,
        receiver_clocks: Sequence[Clock] | None = None,
        transport: TransportMode = TransportMode.UNDECIDED,
    ) -> tuple[SignalEmitter[T], SignalReceiver[T] | list[SignalReceiver[T]]]:
        """Create an inter-process channel with optional transport override.

        When possible, use `connect` or `pair` instead, as this method is somewhat internal.

        ``transport`` defaults to ``TransportMode.UNDECIDED`` so the first emitted
        payload decides between queue and shared memory. Passing
        :class:`TransportMode.QUEUE` or :class:`TransportMode.SHARED_MEMORY`
        forces a specific transport upfront.

        Args:
            maxsize: Maximum queue size (0 for unlimited). Default is 1.
            clock: Optional clock override for timestamp generation when the
                emitter lives in another process.
            num_receivers: number of receivers to emit. i.e broadcast if > 1
            receiver_clocks: Clock at each receiving endpoint; defaults to this world clock.
            transport: Transport override. ``TransportMode.UNDECIDED`` enables
                adaptive selection; ``TransportMode.QUEUE`` or
                ``TransportMode.SHARED_MEMORY`` pins the transport.

        Returns:
            Tuple of (emitter, reader-s) suitable for inter-process communication.
        """
        if transport is TransportMode.SHARED_MEMORY and not self.entered:
            raise AssertionError('Shared memory transport is only available after entering the world context.')

        forced_mode: TransportMode | None
        forced_mode = transport if transport in (TransportMode.QUEUE, TransportMode.SHARED_MEMORY) else None

        receiver_clocks = receiver_clocks if receiver_clocks is not None else [self._clock] * num_receivers
        if len(receiver_clocks) != num_receivers:
            raise ValueError('Each receiver needs one clock')

        message_queues = [self._manager.deque(maxlen=maxsize or None) for _ in range(num_receivers)]
        sm_queues = [self._manager.Queue() for _ in range(num_receivers)]
        # Every emit and read touches these, and a manager proxy costs a round trip per access.
        lock = _PipeLock(self._mp_ctx, os.getpid())
        self._pipe_locks.append(lock)
        time_value = _SharedTime(self._mp_ctx)
        up_values = [self._mp_ctx.RawValue(ctypes.c_bool, False) for _ in range(num_receivers)]
        error_flags = [self._mp_ctx.RawValue(ctypes.c_bool, False) for _ in range(num_receivers)]
        initial_mode = forced_mode or TransportMode.UNDECIDED
        mode_value = self._mp_ctx.RawValue(ctypes.c_int, int(initial_mode))

        # macOS allows 31 characters in the name of a buffer, its leading slash included.
        buffer_name = f'pimm_{secrets.token_hex(8)}'

        emitter_clock = clock or self._clock
        emitter = MultiprocessEmitter(
            emitter_clock,
            message_queues,
            mode_value,
            lock,
            time_value,
            up_values,
            error_flags,
            sm_queues,
            buffer_name,
            forced_mode=forced_mode,
        )

        receivers = []
        for m_queue, up_value, error_flag, sm_queue, receiver_clock in zip(
            message_queues, up_values, error_flags, sm_queues, receiver_clocks, strict=True
        ):
            receiver = MultiprocessReceiver(
                m_queue,
                receiver_clock,
                mode_value,
                lock,
                time_value,
                up_value,
                error_flag,
                sm_queue,
                forced_mode=forced_mode,
            )
            receivers.append(receiver)

        self._cleanup_emitters_readers.append((emitter, receivers))

        return emitter, receivers if num_receivers > 1 else receivers[0]
