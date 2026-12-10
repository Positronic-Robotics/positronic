"""Threaded policy execution with answer visibility on the episode's clock."""

import concurrent.futures
import contextvars
import logging
import math
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import CancelledError, ThreadPoolExecutor
from concurrent.futures import Executor as WorkerExecutor
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum, StrEnum, auto
from functools import partial
from typing import Any, ParamSpec, TypeVar

from positronic_policy import telemetry, telemetry_keys
from positronic_policy.base import Answer, NotAnswered, Policy, QueueFull, Runtime
from positronic_policy.frames import EEFrame, parse_ee_frames, stated_frames
from positronic_policy.keys import NEEDS
from positronic_policy.needs import Needs, joined_needs, stated_needs
from positronic_policy.signal_keys import EE_FRAMES
from positronic_policy.utils import check_positive_int, merge_compatible

P = ParamSpec('P')
T = TypeVar('T')
DEFAULT_MAX_IN_FLIGHT = 16


class InferenceCharge(StrEnum):
    """What a model call costs a simulated episode on its clock."""

    # The world holds still until the call answers, so the call costs no episode time.
    NONE = 'none'
    # The wall time the call took, with every wait on its way: the network and a queue at a shared server.
    WALL = 'wall'
    # The time the server reports it computed for the call, without its wait for a slot that other sessions hold.
    # A call that reports no server time costs its wall time.
    SERVER = 'server'


class _UnchargedAnswer(Answer[T]):
    """A function's result, readable as soon as its worker finishes."""

    def __init__(self, pool: WorkerExecutor, function: Callable[[], T], *, charge_time: bool = True) -> None:
        self.workers = pool
        self._charge_time = charge_time
        self._submitted_wall_ns = time.monotonic_ns()
        self._elapsed_ns = 0
        self._execution_ns = 0
        self.result_read = False
        self.cancel_requested = False
        self.completion_reported = False
        self.call = pool.submit(self._run, function)

    def _run(self, function: Callable[[], T]) -> T:
        started_ns = time.monotonic_ns()
        try:
            return function()
        finally:
            finished_ns = time.monotonic_ns()
            if self._charge_time:
                self._elapsed_ns = finished_ns - self._submitted_wall_ns
                self._execution_ns = finished_ns - started_ns

    def done(self) -> bool:
        return self.call.done()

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

    def _delay_sec(self, until_ns: int) -> float:
        """Wall time still owed before advancing the clock; infinity requires worker completion."""
        return 0.0 if self.call.done() else float('inf')


class _ChargedAnswer(_UnchargedAnswer[T]):
    """A worker result visible after the episode clock pays for queueing and execution."""

    def __init__(self, pool: WorkerExecutor, clock: Callable[[], int], function: Callable[[], T]) -> None:
        self._clock = clock
        self._submitted_ns = clock()
        super().__init__(pool, function)

    def done(self) -> bool:
        if not self.call.done():
            return False
        if self.call.cancelled():
            return True
        return self._clock() >= self._submitted_ns + self._elapsed_ns

    def _delay_sec(self, until_ns: int) -> float:
        if self.call.done():
            return 0.0
        remaining_ns = until_ns - self._submitted_ns - (time.monotonic_ns() - self._submitted_wall_ns)
        return max(remaining_ns / 1e9, 0.0)


# The charge of the call that runs in this context. Each call runs in its own copy of the submitter's context.
_CALL_CHARGE: ContextVar['_CallCharge | None'] = ContextVar('call_charge', default=None)


class _CallCharge:
    """The episode time one call costs under ``InferenceCharge.SERVER``.

    That is the server time that the call's function reports with ``report_server_time``, or the wall time from
    submission to completion where it reports none.
    """

    def __init__(self) -> None:
        self._submitted_wall_ns = time.monotonic_ns()
        self.reported_ns: int | None = None
        self.charged_ns = 0

    def run(self, function: Callable[[], T]) -> T:
        _CALL_CHARGE.set(self)
        try:
            return function()
        finally:
            wall_ns = time.monotonic_ns() - self._submitted_wall_ns
            self.charged_ns = wall_ns if self.reported_ns is None else self.reported_ns


def report_server_time(seconds: float) -> None:
    """Add a server's own compute time to the charge of the call that runs here.

    It changes nothing outside a call that the episode charges by ``InferenceCharge.SERVER``.
    """
    charge = _CALL_CHARGE.get()
    if charge is not None:
        charge.reported_ns = (charge.reported_ns or 0) + round(seconds * 1e9)


class _ServerChargedAnswer(_ChargedAnswer[T]):
    """A worker result visible after the episode clock pays the call's ``_CallCharge``.

    The charge is known only when the call ends, and it can be shorter than any wall time, so the world holds still
    while the call runs.
    """

    def __init__(
        self, pool: WorkerExecutor, clock: Callable[[], int], function: Callable[[], T], charge: _CallCharge
    ) -> None:
        self._charge = charge
        super().__init__(pool, clock, function)

    def _run(self, function: Callable[[], T]) -> T:
        try:
            return function()
        finally:
            self._elapsed_ns = self._execution_ns = self._charge.charged_ns

    def _delay_sec(self, until_ns: int) -> float:
        return 0.0 if self.call.done() else float('inf')


class WaitStatus(Enum):
    ANSWERS_READY = auto()
    CAN_ADVANCE = auto()
    TIMED_OUT = auto()


@dataclass(frozen=True)
class WaitResult:
    """Why a wait ended and any answers it reports."""

    status: WaitStatus
    completed: tuple[Answer[Any], ...] = ()


class ExecutionRuntime(Runtime):
    """Own workers and a call limit while sharing the enclosing runtime's episode state."""

    def __init__(self, runtime: Runtime, *, max_in_flight: int = DEFAULT_MAX_IN_FLIGHT):
        check_positive_int(max_in_flight, 'max_in_flight')
        self._runtime = runtime
        self._limit = max_in_flight
        self._workers = ThreadPoolExecutor(max_workers=max_in_flight, thread_name_prefix='policy-fn')
        self._closed = False

    @property
    def time_ns(self) -> int:
        return self._runtime.time_ns

    @property
    def tick(self) -> int:
        return self._runtime.tick

    @property
    def observed_ns(self) -> int | None:
        return self._runtime.observed_ns

    @observed_ns.setter
    def observed_ns(self, value: int | None) -> None:
        self._runtime.observed_ns = value

    def set_metadata(self, name: str, value: Any) -> None:
        self._runtime.set_metadata(name, value)

    def has_ready_answers(self) -> bool:
        return self._runtime.has_ready_answers()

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


class ChildRuntime(ExecutionRuntime):
    """The runtime of a policy that another policy runs, such as a source or a call of ``run_policy``: its own
    workers, its metadata under its name, the pose frames and the needs that it states in ``meta()`` and as it starts,
    and the number of calls of each name that ``run_policy`` made on it."""

    def __init__(self, runtime: Runtime, name: str, meta: dict[str, Any]):
        super().__init__(runtime)
        self._name = name
        self.frames = stated_frames(meta)
        self.needs = stated_needs(meta)
        self.calls: Counter[str] = Counter()

    def set_metadata(self, name: str, value: Any) -> None:
        if name == EE_FRAMES:
            # TODO: Revisit this metadata merge if each pose carries its own frame.
            self.frames = merge_compatible(self.frames, parse_ee_frames(value))
        elif name == NEEDS:
            self.needs = joined_needs(self.needs, Needs.model_validate(value))
        super().set_metadata(f'{self._name}.{name}', value)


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

    Real execution exposes completed futures immediately and never waits for simulated time. In
    simulation, ``charge`` says what a call costs on ``clock``: ``WALL`` calls include queueing and execution
    time, ``SERVER`` calls the server time that they report with ``report_server_time``, and ``NONE`` calls hold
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
        self._simulated = simulated
        self._charge = charge
        self._pace = _Pace(max_real_time_factor, clock()) if simulated and max_real_time_factor is not None else None
        self._tick = -1
        self._tick_time_ns: int | None = None
        self._closed = False
        self._execution = ExecutionRuntime(self, max_in_flight=max_in_flight)
        self._answers: set[_UnchargedAnswer[Any]] = set()
        self._metadata: dict[str, Any] = {}
        self._observed_ns: int | None = None
        # The frames that the host set for the policy.
        self.frames: dict[str, EEFrame] = {}
        # The number of calls of each name that ``run_policy`` made on this runtime.
        self.calls: Counter[str] = Counter()

    def set_metadata(self, name: str, value: Any) -> None:
        self._metadata[name] = deepcopy(value)

    def metadata_snapshot(self) -> dict[str, Any]:
        """Return an independent copy of the episode metadata."""
        return deepcopy(self._metadata)

    @property
    def time_ns(self) -> int:
        return self._clock()

    @property
    def tick(self) -> int:
        """The zero-based control-tick index, unchanged when calls occur at the same clock time."""
        return self._tick

    @property
    def observed_ns(self) -> int | None:
        return self._observed_ns

    @observed_ns.setter
    def observed_ns(self, value: int | None) -> None:
        self._observed_ns = value

    def start_tick(self, observed_ns: int | None) -> None:
        """Count a new tick if the episode clock has advanced since the previous call.

        ``observed_ns`` is the episode-clock time at which the tick's observation was captured, or ``None`` when
        unknown. Each call that the tick submits stamps the age of the observation in ``observed_ns``.
        """
        self._observed_ns = observed_ns
        now_ns = self.time_ns
        if now_ns != self._tick_time_ns:
            self._tick += 1
            self._tick_time_ns = now_ns

    @property
    def has_pending(self) -> bool:
        """Whether any submitted call still has an unreported completion."""
        return any(not answer.completion_reported for answer in self._answers)

    def has_ready_answers(self) -> bool:
        return any(not answer.result_read and not answer.cancel_requested and answer.done() for answer in self._answers)

    def take_completed(self) -> tuple[Answer[Any], ...]:
        """Consume each completion once, when its answer becomes visible on the episode clock.

        Reading a result and consuming its completion are independent. Failures and cancellations
        also complete a call; callers observe them through ``Answer.result``.
        """
        completed = tuple(answer for answer in self._answers if not answer.completion_reported and answer.done())
        for answer in completed:
            answer.completion_reported = True
            if answer.cancel_requested:
                answer.discard()
        self._answers = {
            answer
            for answer in self._answers
            if not (answer.completion_reported and (answer.result_read or answer.call.cancelled()))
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
        context = contextvars.copy_context()

        def invoke() -> T:
            return function(*args, **kwargs)

        charge = _CallCharge() if self._simulated and self._charge is InferenceCharge.SERVER else None
        if charge is not None:
            invoke = partial(charge.run, invoke)
        if telemetry.enabled():
            invoke = partial(self._traced_call, invoke, self._observed_ns, charge)
        work = partial(context.run, invoke)
        answer: _UnchargedAnswer[T]
        if charge is not None:
            answer = _ServerChargedAnswer(workers, self._clock, work, charge)
        elif self._simulated and self._charge is InferenceCharge.WALL:
            answer = _ChargedAnswer(workers, self._clock, work)
        else:
            answer = _UnchargedAnswer(workers, work, charge_time=not self._simulated)
        self._answers.add(answer)
        return answer

    def _traced_call(self, call: Callable[[], T], observed_ns: int | None, charge: _CallCharge | None) -> T:
        """Run ``call`` in a ``policy.submit`` span that holds the age of the observation when the call starts.

        Under a ``charge``, the span also holds the episode time that the call costs.
        """
        attrs = {} if observed_ns is None else {telemetry_keys.ATTR_OBS_AGE_MS: (self._clock() - observed_ns) / 1e6}
        with telemetry.span(telemetry_keys.SPAN_POLICY_SUBMIT, **attrs) as span:
            try:
                return call()
            finally:
                if charge is not None:
                    telemetry.set_attrs(span, **{telemetry_keys.ATTR_CHARGED_MS: charge.charged_ns / 1e6})

    def wait(self, timeout_sec: float) -> WaitResult:
        """Check for new answers, waiting at most ``timeout_sec`` real seconds. Zero only checks.

        Returns:
            ANSWERS_READY: ``completed`` contains newly available answers, each reported once.
            CAN_ADVANCE: no new answers; time can advance.
            TIMED_OUT: simulation must keep waiting.

        This method never advances the clock. On a real rig, it returns immediately.
        """
        deadline_ns = time.monotonic_ns() + round(timeout_sec * 1e9)
        while True:
            if completed := self.take_completed():
                return WaitResult(WaitStatus.ANSWERS_READY, completed)
            if not self._simulated:
                return WaitResult(WaitStatus.CAN_ADVANCE)
            now_ns = self.time_ns
            delay_sec = max((answer._delay_sec(now_ns) for answer in self._answers), default=0.0)
            if delay_sec == 0:
                return WaitResult(WaitStatus.CAN_ADVANCE)
            remaining_sec = (deadline_ns - time.monotonic_ns()) / 1e9
            if remaining_sec <= 0:
                return WaitResult(WaitStatus.TIMED_OUT)
            pending = tuple(answer.call for answer in self._answers if not answer.call.done())
            concurrent.futures.wait(
                pending, timeout=min(delay_sec, remaining_sec), return_when=concurrent.futures.FIRST_COMPLETED
            )

    def hold_pace(self) -> None:
        """Wait in wall time until ``max_real_time_factor`` allows the clock's current time. The caller holds the
        pace after each advance of the clock and before it acts at the new time."""
        if self._pace is not None:
            time.sleep(self._pace.delay_sec(self.time_ns))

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


def policy_frames(policy: Policy, runtime: Executor) -> dict[str, EEFrame]:
    """The frames that ``policy`` states. Call it after ``runtime.start(policy)``, before the first observation.

    The policy states its frames as ``EE_FRAMES`` in ``meta()``, or its run writes them to ``runtime`` as it
    starts, as a remote run does once its session opens. Raise when both state the frame of one pose signal.
    """
    stated, recorded = stated_frames(policy.meta()), stated_frames(runtime.metadata_snapshot())
    if both := stated.keys() & recorded.keys():
        raise ValueError(f'Only one component of the policy may state the {EE_FRAMES} of {sorted(both)}')
    return stated | recorded
