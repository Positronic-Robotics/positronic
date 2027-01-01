"""Threaded policy execution with answer visibility on the episode's clock."""

import concurrent.futures
import contextvars
import logging
import math
import time
from collections.abc import Callable
from concurrent.futures import CancelledError, ThreadPoolExecutor
from concurrent.futures import Executor as WorkerExecutor
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum, auto
from functools import partial
from typing import Any, ParamSpec, TypeVar

from positronic import telemetry, telemetry_keys
from positronic.eval import InferenceCharge
from positronic.policy.base import Answer, NotAnswered, QueueFull, Runtime, Wake
from positronic.policy.keys import OBS
from positronic.utils import check_positive_int

P = ParamSpec('P')
T = TypeVar('T')
DEFAULT_MAX_IN_FLIGHT = 16


_SERVER_TIMES_NS: ContextVar[list[int] | None] = ContextVar('server_times_ns', default=None)


def report_server_time(seconds: float) -> None:
    """Add the server's compute time to the current SERVER call. Other calls ignore reports."""
    reports = _SERVER_TIMES_NS.get()
    if reports is not None:
        reports.append(round(seconds * 1e9))


class _WorkerAnswer(Answer[T]):
    """One submitted call. Its duration excludes work before submission; its delivery time includes it."""

    def __init__(
        self,
        pool: WorkerExecutor,
        function: Callable[[], T],
        charge: InferenceCharge | None,
        clock: Callable[[], int],
        wall_offset_ns: int | None,
    ) -> None:
        self.workers = pool
        self._elapsed_ns = 0
        self._execution_ns = 0
        self._ready_ns: int | None = None
        self.result_read = False
        self.cancel_requested = False
        self.visible = False
        self.completion_reported = False

        self._charge = charge
        self._submitted_wall_ns = time.monotonic_ns()
        # Direct submissions outside an outer send have their own clock origin.
        if charge is InferenceCharge.WALL and wall_offset_ns is None:
            wall_offset_ns = clock() - self._submitted_wall_ns
        self._wall_offset_ns = wall_offset_ns
        self._server_start_ns = clock() if charge is InferenceCharge.SERVER else None
        self.call = pool.submit(contextvars.copy_context().run, self._run, function)

    @telemetry.traced(telemetry_keys.SPAN_POLICY_SUBMIT)
    def _run(self, function: Callable[[], T]) -> T:
        if self._charge is InferenceCharge.ZERO:
            return function()
        if self._server_start_ns is not None:
            reports: list[int] = []
            _SERVER_TIMES_NS.set(reports)
            try:
                return function()
            finally:
                cost_ns = sum(reports) if reports else time.monotonic_ns() - self._submitted_wall_ns
                self._elapsed_ns = self._execution_ns = cost_ns
                self._ready_ns = self._server_start_ns + cost_ns
                telemetry.set_span_attrs(
                    telemetry_keys.SPAN_POLICY_SUBMIT, **{telemetry_keys.ATTR_CHARGED_MS: cost_ns / 1e6}
                )

        started_ns = time.monotonic_ns()
        try:
            return function()
        finally:
            finished_ns = time.monotonic_ns()
            self._elapsed_ns = finished_ns - self._submitted_wall_ns
            self._execution_ns = finished_ns - started_ns
            if self._wall_offset_ns is not None:
                self._ready_ns = finished_ns + self._wall_offset_ns

    def _ready_at(self, now_ns: int) -> bool:
        return self.call.done() and (self._ready_ns is None or now_ns >= self._ready_ns)

    def _delay_sec(self, now_ns: int, wall_ns: int) -> float:
        """How far episode time leads this unfinished WALL call."""
        assert self._wall_offset_ns is not None
        return (now_ns - (wall_ns + self._wall_offset_ns)) / 1e9

    def done(self) -> bool:
        return self.visible

    def _require_duration(self) -> None:
        if not self.done():
            raise NotAnswered('The call has not answered on the episode clock')
        if self.call.cancelled():
            raise CancelledError()

    @property
    def elapsed_sec(self) -> float:
        self._require_duration()
        return self._elapsed_ns / 1e9

    @property
    def execution_sec(self) -> float:
        self._require_duration()
        return self._execution_ns / 1e9

    def result(self) -> T:
        if not self.done():
            raise NotAnswered('The call has not answered on the episode clock')
        self.result_read = True
        return self.call.result()

    def cancel(self) -> None:
        """Discard the answer; a function already running must finish before releasing its slot."""
        self.cancel_requested = True
        if not self.call.cancel() and self.call.done():
            self.discard()

    def discard(self) -> None:
        """Consume a completed answer and report an unread failure."""
        if self.result_read or self.call.cancelled():
            return
        self.result_read = True
        if (exc := self.call.exception()) is not None:
            logging.error('A submitted function failed without its result being read: %s', exc)


class WaitStatus(Enum):
    ANSWERS_READY = auto()
    CAN_ADVANCE = auto()
    TIMED_OUT = auto()


@dataclass(frozen=True)
class WaitResult:
    """Why a wait ended and any answers it reports."""

    status: WaitStatus
    completed: tuple[Answer[Any], ...] = ()

    def wakes(self, wake: Wake) -> bool:
        """A requested answer may already be visible or have just become eligible for the next snapshot."""
        return not wake.answers.isdisjoint(self.completed) or any(answer.done() for answer in wake.answers)


class ExecutionRuntime(Runtime):
    """Own workers and a call limit while sharing the enclosing runtime's episode state."""

    def __init__(self, runtime: Runtime, *, max_in_flight: int = DEFAULT_MAX_IN_FLIGHT):
        check_positive_int(max_in_flight, 'max_in_flight')
        self._runtime = runtime
        self._limit = max_in_flight
        self._workers = ThreadPoolExecutor(max_workers=max_in_flight, thread_name_prefix='policy-fn')
        self._closed = False

    def submit(self, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Answer[T]:
        if self._closed:
            raise RuntimeError('Policy execution is closed')
        return self._runtime._submit_on(self._workers, self._limit, function, *args, **kwargs)

    def _submit_on(
        self, workers: WorkerExecutor, limit: int, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Answer[T]:
        return self._runtime._submit_on(workers, limit, function, *args, **kwargs)

    def close(self) -> None:
        """Drain this execution's workers before its resources close."""
        self._closed = True
        self._workers.shutdown(wait=True, cancel_futures=True)


# The clock time that a paced clock saves while it runs under its rate, and may then run ahead of the rate: about one
# action chunk, so the jitter of single steps does not slow a clock whose mean rate is under the cap.
_PACE_CREDIT_NS = 1_000_000_000


class _Pace:
    """Holds a simulated clock to at most ``factor`` clock seconds per wall second, with a credit of
    ``_PACE_CREDIT_NS``."""

    def __init__(self, factor: float, clock_ns: int) -> None:
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError(f'max_real_time_factor must be positive and finite, not {factor}')
        self._factor = factor
        self._clock_ns = clock_ns
        # The wall time at which the clock may pass ``_clock_ns``.
        self._due_wall_ns = time.monotonic_ns()

    def delay_sec(self, clock_ns: int) -> float:
        """The wall time to wait before the clock may pass ``clock_ns``."""
        wall_ns = time.monotonic_ns()
        if clock_ns != self._clock_ns:
            # The wall time of the advance itself counts toward its own pace, so the credit is clipped after it.
            earliest_ns = wall_ns - round(_PACE_CREDIT_NS / self._factor)
            self._due_wall_ns = max(self._due_wall_ns + round((clock_ns - self._clock_ns) / self._factor), earliest_ns)
            self._clock_ns = clock_ns
        return max(0.0, (self._due_wall_ns - wall_ns) / 1e9)


class Executor(Runtime):
    """Run submitted functions on worker threads and expose their answers on ``clock``.

    Workers finish independently. Each outer resumption starts with a fixed set of visible answers. In
    simulation, ``WALL`` charges each outer send and each submitted call from its own start, preserving overlap.
    ``SERVER`` charges the server time reported with ``report_server_time`` and ``ZERO`` holds
    the simulator until the worker finishes. ``max_real_time_factor`` holds a simulated clock to at most that many
    seconds per wall second, in ``hold_pace``. Submission and result reads belong to the control thread; submitted
    functions must not mutate episode state.

    ``max_in_flight`` bounds local calls until their results are read or cancelled calls finish.
    Each ``ExecutionRuntime`` owns an independent limit and workers; every answer participates in
    this runtime's timing, completion delivery and shutdown.
    """

    def __init__(
        self,
        clock: Callable[[], int],
        *,
        simulated: bool,
        charge: InferenceCharge,
        max_real_time_factor: float | None = None,
        max_in_flight: int = DEFAULT_MAX_IN_FLIGHT,
    ) -> None:
        self._clock = clock
        self._charge = charge if simulated else None
        self._pace = _Pace(max_real_time_factor, clock()) if simulated and max_real_time_factor is not None else None
        self._wall_offset_ns: int | None = None
        self._tick = -1
        self._tick_time_ns: int | None = None
        self._closed = False
        self._execution = ExecutionRuntime(self, max_in_flight=max_in_flight)
        self._answers: set[_WorkerAnswer[Any]] = set()

    def start_resumption(self) -> dict[str, int]:
        """Fix answer visibility and the decision clock for one outer resumption. Equal times share a tick."""
        now_ns = self._clock()
        for answer in self._answers:
            if not answer.visible and answer._ready_at(now_ns):
                answer.visible = True
        if now_ns != self._tick_time_ns:
            self._tick += 1
            self._tick_time_ns = now_ns
        return {OBS.TIME_NS: now_ns, OBS.TICK: self._tick}

    def start_tick(self) -> None:
        """Map wall instants during this outer send and its submitted calls to episode time."""
        if self._charge is InferenceCharge.WALL:
            assert self._tick_time_ns is not None, 'Take the resumption snapshot before timing the policy'
            self._wall_offset_ns = self._tick_time_ns - time.monotonic_ns()

    def finish_tick(self) -> int | None:
        """Return the episode time the decision must wait for, or None if it can be applied now."""
        offset_ns = self._wall_offset_ns
        self._wall_offset_ns = None
        if offset_ns is None:
            return None
        ready_ns = time.monotonic_ns() + offset_ns
        return ready_ns if ready_ns > self._clock() else None

    @property
    def has_pending(self) -> bool:
        """Whether any submitted call still has an unreported completion."""
        return any(not answer.completion_reported for answer in self._answers)

    def take_completed(self) -> tuple[Answer[Any], ...]:
        """Report each completion once, independently of resumption and result reads.

        Failures and cancellations also complete a call. Only ``start_resumption`` makes answers visible.
        """
        now_ns = self._clock()
        completed = tuple(
            answer for answer in self._answers if not answer.completion_reported and answer._ready_at(now_ns)
        )
        for answer in completed:
            answer.completion_reported = True
            if answer.cancel_requested:
                answer.discard()
        self._answers = {
            answer
            for answer in self._answers
            if not (answer.completion_reported and answer.visible and (answer.result_read or answer.call.cancelled()))
        }
        return completed

    def submit(self, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Answer[T]:
        return self._execution.submit(function, *args, **kwargs)

    def _submit_on(
        self, workers: WorkerExecutor, limit: int, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Answer[T]:
        if self._closed:
            raise RuntimeError('Policy execution is closed')
        outstanding = sum(
            not answer.call.done() or not (answer.result_read or answer.cancel_requested)
            for answer in self._answers
            if answer.workers is workers
        )
        if outstanding >= limit:
            raise QueueFull('Policy execution is at capacity')
        work = partial(function, *args, **kwargs)
        answer = _WorkerAnswer(workers, work, self._charge, self._clock, self._wall_offset_ns)
        self._answers.add(answer)
        return answer

    def wait(self, timeout_sec: float) -> WaitResult:
        """Check for new answers, waiting at most ``timeout_sec`` real seconds. Zero only checks.

        Returns:
            ANSWERS_READY: ``completed`` contains new completion notifications, each reported once.
            CAN_ADVANCE: no new answers; time can advance.
            TIMED_OUT: simulation must keep waiting.

        This method never advances the clock. On a real rig, it returns immediately.
        """
        deadline_ns = time.monotonic_ns() + round(timeout_sec * 1e9)
        while True:
            # A worker finishing during the check must either be reported or wake the wait.
            pending = [a for a in self._answers if not a.call.done()] if self._charge is not None else []
            if completed := self.take_completed():
                return WaitResult(WaitStatus.ANSWERS_READY, completed)
            if not pending:
                return WaitResult(WaitStatus.CAN_ADVANCE)
            delay_sec = float('inf')
            if self._charge is InferenceCharge.WALL:
                now_ns = self._clock()
                wall_ns = time.monotonic_ns()
                delay_sec = max(answer._delay_sec(now_ns, wall_ns) for answer in pending)
                if delay_sec <= 0:
                    return WaitResult(WaitStatus.CAN_ADVANCE)
            remaining_sec = (deadline_ns - time.monotonic_ns()) / 1e9
            if remaining_sec <= 0:
                return WaitResult(WaitStatus.TIMED_OUT)
            concurrent.futures.wait(
                [answer.call for answer in pending],
                timeout=min(delay_sec, remaining_sec),
                return_when=concurrent.futures.FIRST_COMPLETED,
            )

    def hold_pace(self) -> None:
        """Wait in wall time until ``max_real_time_factor`` allows the clock's current time. The caller holds the
        pace after each advance of the clock and before it acts at the new time."""
        if self._pace is not None:
            time.sleep(self._pace.delay_sec(self._clock()))

    def close(self) -> None:
        """Cancel queued calls, drain running calls, and report failures whose results were never read."""
        self._closed = True
        for answer in self._answers:
            answer.call.cancel()
        self._execution.close()
        concurrent.futures.wait([answer.call for answer in self._answers if not answer.call.done()])
        for answer in self._answers:
            answer.discard()
        self._answers.clear()


def _episode_executor(runtime: Runtime) -> Executor | None:
    while isinstance(runtime, ExecutionRuntime):
        runtime = runtime._runtime
    return runtime if isinstance(runtime, Executor) else None


def check_synchronous_inference(runtime: Runtime) -> None:
    """SERVER accounting needs a submitted call to carry the server's charge."""
    executor = _episode_executor(runtime)
    if executor is not None and executor._charge is InferenceCharge.SERVER:
        raise ValueError('Synchronous inference in a simulation requires InferenceCharge.ZERO or InferenceCharge.WALL')
