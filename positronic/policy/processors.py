"""Policy processors for scheduling, fault handling, and ending a run.

Constructors hold configuration. ``run(runtime, capabilities, *dependencies)`` creates an episode generator whose
locals hold its state. Control processors yield a ``Step`` with commands and the next wake-up time.

Describe a local stack without creating episode state::

    from positronic.policy.base import prepare, select
    from positronic.policy.sequential import Sequential

    definition = Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=20))
    with prepare(definition.run(runtime, capabilities, infer)) as run:
        step = run.send(select(obs, run.signature))
"""

import time
from abc import ABC, abstractmethod
from bisect import bisect_right, insort
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from enum import Enum
from functools import partial
from math import inf
from statistics import fmean
from sys import maxsize
from typing import Any, Self, TypeVar

import numpy as np
from attr import asdict, dataclass, evolve
from positronic_model_server.serialization import check_int_range
from positronic_model_server.spec import ARGS, NAME, VERSION

from positronic import keys, telemetry, telemetry_keys
from positronic.dataset.serializers import Serializers, expand_suffixed
from positronic.drivers.roboarm import RobotStatus
from positronic.eval import keys as eval_keys
from positronic.policy import keys as policy_keys
from positronic.policy.base import (
    Answer,
    At,
    Capabilities,
    Commands,
    Obs,
    OnAnswer,
    Policy,
    PolicyEnd,
    PolicyGenerator,
    QueueFull,
    Runtime,
    Signature,
    Step,
    Wake,
    prepare,
    select,
)
from positronic.policy.codecs import UnpackSamples
from positronic.policy.episode_log import ARRAY_KINDS
from positronic.policy.executor import _episode_executor, check_synchronous_inference
from positronic.policy.keys import ACTION_FPS, END, OBS, PlanLog
from positronic.utils import check_finite_nonnegative, check_finite_positive
from positronic.utils.lazy import LazyDict, OverlayMapping


class EndOnField(Policy):
    """End the run when a step of the inner run carries the reserved field ``END``.

    An end-only step returns its ``PolicyEnd`` immediately. If there are other commands or outputs, the run yields
    them first. A schedule can drop the element that holds ``END`` before it plays, so a model that ends puts
    ``END``, with the same value, on every element of every later answer.
    """

    WIRE_NAME = 'end_on_field'
    WIRE_VERSION = 1

    @telemetry.instrument(profile=telemetry.Level.STEP)
    def run(self, runtime: Runtime, capabilities: Capabilities, child: Policy) -> PolicyGenerator:
        with prepare(child.run(runtime, capabilities)) as inner:
            obs = yield Signature.merge(capabilities, Signature(required=(OBS.TIME_NS,)), inner.signature)
            while True:
                try:
                    step = inner.send(select(obs, inner.signature))
                except StopIteration as stop:
                    return stop.value
                if step is not None and END in step.commands:
                    commands = dict(step.commands)
                    end = PolicyEnd(commands.pop(END))
                    if commands or step.outputs:
                        yield Step(commands, At(obs[OBS.TIME_NS]), outputs=step.outputs)
                    return end
                obs = yield step

    def to_spec(self) -> dict[str, Any]:
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION}


T = TypeVar('T')


def _timed_inference(
    runtime: Runtime, infer: Callable[[Obs], T], sample_ns: int, span_name: str = telemetry_keys.SPAN_POLICY_SUBMIT
) -> Callable[[Obs], T]:
    """Stamp the call at entry, so the age includes time spent waiting for a worker."""
    if not telemetry.enabled():
        return infer
    executor = _episode_executor(runtime)
    if executor is None:
        return infer

    def call(obs: Obs) -> T:
        age_ms = (executor._clock() - sample_ns) / 1e6
        telemetry.set_span_attrs(span_name, **{telemetry_keys.ATTR_SAMPLE_AGE_MS: age_ms})
        return infer(obs)

    return call


class HoldLatestCommands(Policy):
    """Poll for one set of commands at a time and emit it until the next reply replaces it.

    An empty command mapping releases all commands. With ``synchronous``, every poll completes in the
    step that supplied its observation. Use it only for bounded calls that need the current state at a switch.
    """

    WIRE_NAME = 'hold_latest_commands'
    WIRE_VERSION = 2
    ASYNC_VERSION = 1

    def __init__(self, fps: float, *, synchronous: bool = False) -> None:
        check_finite_positive(fps, 'fps')
        self._period_ns = max(1, round(1e9 / fps))
        self._synchronous = synchronous

    @telemetry.instrument(profile=telemetry.Level.STEP)
    def run(
        self, runtime: Runtime, capabilities: Capabilities, infer: Callable[[Obs], Sequence[Commands]]
    ) -> PolicyGenerator:
        if self._synchronous:
            check_synchronous_inference(runtime)
        span_name = telemetry.component_name(self) if self._synchronous else telemetry_keys.SPAN_POLICY_SUBMIT
        latest: Commands = {}
        pending: Answer[Sequence[Commands]] | None = None
        obs = yield Signature(required=(OBS.TIME_NS,), optional=capabilities.observations)
        next_poll_ns = obs[OBS.TIME_NS]
        try:
            while True:
                now_ns = obs[OBS.TIME_NS]
                if pending is not None and pending.done():
                    (latest,) = pending.result()
                    pending = None
                if now_ns >= next_poll_ns:
                    if pending is None and END not in latest:
                        request = OverlayMapping(obs, remove=OBS.TIME_KEYS)
                        call = _timed_inference(runtime, infer, obs.get(policy_keys.OBS_TIME_NS, now_ns), span_name)
                        if self._synchronous:
                            (latest,) = call(request)
                        else:
                            pending = runtime.submit(call, request)
                    next_poll_ns = now_ns + self._period_ns
                wake = At(next_poll_ns)
                if pending is not None:
                    wake |= OnAnswer(pending)
                obs = yield Step(latest, wake)
        finally:
            if pending is not None:
                pending.cancel()

    def meta(self) -> dict[str, Any]:
        return {ACTION_FPS: 1e9 / self._period_ns}

    def to_spec(self) -> dict[str, Any]:
        fps = 1e9 / self._period_ns
        if not self._synchronous:
            return {NAME: self.WIRE_NAME, VERSION: self.ASYNC_VERSION, ARGS: {'fps': fps}}
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: {'fps': fps, 'synchronous': True}}


class DurationEstimateRun(ABC):
    """One episode's inference-delay history and duration estimates."""

    @abstractmethod
    def update(self, delay_sec: float) -> float:
        """Record a completed call's elapsed duration and return the updated estimate."""


class DurationEstimate(ABC):
    """A reusable strategy for estimating durations from completed inference delays."""

    @abstractmethod
    def run(self) -> DurationEstimateRun:
        """Create an estimator with independent delay history for one episode."""

    def to_spec(self) -> float | dict[str, Any]:
        """Serialize configuration without the observed delays."""
        raise NotImplementedError(f'{type(self).__name__} has no wire spec')

    @staticmethod
    def from_spec(spec: float | Mapping[str, Any]) -> 'DurationEstimate':
        if isinstance(spec, Mapping):
            return DelayEstimate(**{
                **spec,
                DelayEstimate.STATISTIC_ARG: DelayEstimate.Statistic(spec[DelayEstimate.STATISTIC_ARG]),
            })
        return ConstantDuration(spec)


class ConstantDuration(DurationEstimate):
    """A fixed duration, independent of inference delays."""

    class _Run(DurationEstimateRun):
        def __init__(self, strategy: 'ConstantDuration') -> None:
            self._strategy = strategy

        def update(self, delay_sec: float) -> float:
            return self._strategy._seconds

    def __init__(self, seconds: float = 0.0) -> None:
        check_finite_nonnegative(seconds, 'seconds')
        self._seconds = seconds

    def run(self) -> DurationEstimateRun:
        return self._Run(self)

    def to_spec(self) -> float:
        return self._seconds


class DelayEstimate(DurationEstimate):
    """A serializable statistic of recent inference delays, capped in seconds."""

    class Statistic(Enum):
        MEAN = 'mean'
        MAX = 'max'

    STATISTIC_ARG = 'statistic'
    LAST_ARG = 'last'
    MAX_SEC_ARG = 'max_sec'

    class _Run(DurationEstimateRun):
        def __init__(self, strategy: 'DelayEstimate') -> None:
            self._strategy = strategy
            self._delays: deque[float] = deque(maxlen=strategy._last)

        def update(self, delay_sec: float) -> float:
            self._delays.append(delay_sec)
            strategy = self._strategy
            value = fmean(self._delays) if strategy._statistic is strategy.Statistic.MEAN else max(self._delays)
            return min(value, strategy._max_sec)

    def __init__(self, statistic: Statistic, last: int, max_sec: float) -> None:
        check_int_range(last, 1, maxsize, 'last')
        check_finite_nonnegative(max_sec, 'max_sec')
        self._statistic = statistic
        self._last = last
        self._max_sec = max_sec

    def run(self) -> DurationEstimateRun:
        return self._Run(self)

    def to_spec(self) -> dict[str, Any]:
        return {self.STATISTIC_ARG: self._statistic.value, self.LAST_ARG: self._last, self.MAX_SEC_ARG: self._max_sec}

    @classmethod
    def mean(cls, last: int = 5, max_sec: float = 0.4) -> 'DelayEstimate':
        """The mean of the last `last` delays, capped at `max_sec`. Use `last=1` for the latest delay."""
        return cls(cls.Statistic.MEAN, last, max_sec)

    @classmethod
    def max(cls, last: int = 5, max_sec: float = 0.4) -> 'DelayEstimate':
        """The longest of the last `last` delays, capped at `max_sec`. The RTC paper does this."""
        return cls(cls.Statistic.MAX, last, max_sec)


@dataclass(frozen=True)
class Waypoint:
    """Commands held from ``due_ns`` until the next waypoint."""

    commands: Commands
    due_ns: int


@dataclass
class Trajectory:
    """Commands spaced by ``1 / fps`` from ``start_ns``, with an effective scheduling end.

    ``end_ns`` can shorten the final command's period: at 10 Hz, commands at 0 and 100 ms
    can cover a 150 ms horizon, rather than the 200 ms implied by their count and rate.
    The robot keeps holding its last issued command after this scheduling boundary.
    """

    commands: Sequence[Commands]
    start_ns: int
    fps: float
    end_ns: int

    @property
    def period_ns(self) -> float:
        """Time between commands in nanoseconds."""
        return (1 / self.fps) * 1e9

    def due_ns(self, index: int) -> int:
        """Scheduled time of the command at ``index``."""
        return self.start_ns + round(index * self.period_ns)

    def waypoints(self) -> list[Waypoint]:
        """Commands paired with their scheduled times, without copying command values."""
        return [Waypoint(command, self.due_ns(i)) for i, command in enumerate(self.commands)]

    def __attrs_post_init__(self) -> None:
        check_finite_positive(self.fps, 'fps')
        if not self.start_ns <= self.end_ns <= self.start_ns + round(len(self.commands) / self.fps * 1e9):
            raise ValueError('end_ns must lie within the trajectory duration')


class TrajectoryPlayer(Policy):
    """Play an inner run's timed trajectories independently of its inference cadence.

    The inner run yields a ``Step`` whose command dictionary contains the fields of ``Trajectory``.
    The player converts it to a ``Trajectory`` and emits due commands. It advances the inner run
    at its requested deadline or when any runtime answer is ready. A waypoint deadline alone
    does not advance the inner run.

    A new trajectory replaces the plan from its start time, skipping elapsed actions.
    Empty step commands keep the plan; a trajectory with no commands removes its future
    from that start time. Auxiliary outputs pass through unchanged.

    Args:
        plan_key: Observation field containing the remaining plan as a list of ``Waypoint`` values.
            It includes the command held now, followed by future commands. The last emitted
            command stays in context until replaced or recovery clears it. ``None`` omits this context.
        record_stats: Record scheduled, emitted and dropped waypoint counts, command lateness,
            gaps between emissions, and holds between chunks in episode metadata. Each hold also records a
            ``waypoints.hold`` span.
        replan_on_error: Clear the plan on an arm's ``ERROR`` status and advance the inner run
            immediately with ``replan_now=True``. Pending calls from the inner run are not cancelled.
            Further resets are suppressed until commands are emitted; ``False`` leaves playback unchanged by arm errors.
    """

    WIRE_NAME = 'trajectory_player'
    WIRE_VERSION = 1

    def __init__(
        self, *, plan_key: str | None = None, record_stats: bool = True, replan_on_error: bool = False
    ) -> None:
        self._plan_key = plan_key
        self._record_stats = record_stats
        self._replan_on_error = replan_on_error

    @dataclass(frozen=True)
    class _Waypoint(Waypoint):
        """A queued waypoint; ``starts_chunk`` resets gap statistics on emission."""

        starts_chunk: bool
        chunk_end_ns: int

    @classmethod
    def _update_plan(cls, plan: deque[_Waypoint], update: Trajectory, now_ns: int) -> int:
        incoming = [
            cls._Waypoint(command, update.due_ns(i), starts_chunk=i == 0, chunk_end_ns=update.end_ns)
            for i, command in enumerate(update.commands)
        ]
        planned = len(incoming)
        if update.start_ns <= now_ns:
            plan.clear()
            running = max(0, bisect_right(incoming, now_ns, key=lambda point: point.due_ns) - 1)
            incoming = incoming[running:]
            if incoming:
                first = incoming[0]
                incoming[0] = cls._Waypoint(
                    first.commands, first.due_ns, starts_chunk=True, chunk_end_ns=first.chunk_end_ns
                )
        while plan and plan[-1].due_ns >= update.start_ns:
            plan.pop()
        # A retained chunk now ends where the new one starts.
        for index in range(len(plan) - 1, -1, -1):
            if plan[index].chunk_end_ns <= update.start_ns:
                break
            plan[index] = evolve(plan[index], chunk_end_ns=update.start_ns)
        plan.extend(incoming)
        return planned

    @staticmethod
    def _remaining_plan(plan: Sequence[Waypoint], current: Waypoint | None, now_ns: int) -> list[Waypoint]:
        running = bisect_right(plan, now_ns, key=lambda point: point.due_ns) - 1
        if running >= 0:
            remaining = plan[running:]
        else:
            remaining = [current, *plan] if current is not None else plan
        return [Waypoint(point.commands, point.due_ns) for point in remaining]

    class _Stats:
        """How the schedule played its waypoints.

        A round sends the commands of every due waypoint, and on each channel the last one wins. The due
        waypoints before the last one count as dropped, also when one of their channels went out. The due
        waypoints that a new chunk replaces count as dropped too.

        A hold is the time from the end of the plan to the first command of the next chunk. The arm keeps its last
        target during a hold, also through a waypoint with no commands. The wait for the first chunk and a hold that
        the episode end cuts do not count. Each hold longer than zero records a span on the wall clock. It starts at
        the first round at or after the end of the plan, and ends at the round that sends the next chunk. Its
        ``hold.ms`` is the hold on the runtime clock.
        """

        def __init__(self) -> None:
            self._scheduled = 0
            self._sorted_late_ns: list[int] = []
            self._late_sum_ns = 0
            self._gap_max_ns = 0
            self._last_emit_ns: int | None = None
            self._round_due_ns: int | None = None
            # The end of the chunk that plays now, and of the chunk whose first round comes next.
            self._played_end_ns: int | None = None
            self._starting_chunk_end_ns: int | None = None
            self._hold_start_wall_ns: int | None = None
            self._hold_sum_ns = 0
            self._hold_max_ns = 0

        def record_trajectory(self, trajectory: Trajectory, now_ns: int) -> None:
            self.cut_plan(max(trajectory.start_ns, now_ns))

        def cut_plan(self, cut_ns: int) -> None:
            """End the plan at ``cut_ns`` at the latest."""
            if self._played_end_ns is not None:
                self._played_end_ns = min(self._played_end_ns, cut_ns)

        def record_waypoint(self, point: 'TrajectoryPlayer._Waypoint') -> None:
            self._round_due_ns = point.due_ns
            if point.starts_chunk:
                self._last_emit_ns = None
                self._starting_chunk_end_ns = point.chunk_end_ns

        def count_round(self, planned: int | None, now_ns: int, queued: int, *, sent: bool) -> None:
            """Count new waypoints and the due commands emitted together at ``now_ns``; ``sent`` if any went out."""
            if self._hold_start_wall_ns is None and self._played_end_ns is not None and now_ns >= self._played_end_ns:
                self._hold_start_wall_ns = time.time_ns()
            if planned is None and self._round_due_ns is None:
                return
            if planned is not None:
                self._scheduled += planned
            if self._round_due_ns is not None:
                late_ns = now_ns - self._round_due_ns
                insort(self._sorted_late_ns, late_ns)
                self._late_sum_ns += late_ns
                if sent:
                    if self._last_emit_ns is None:
                        self._end_hold(now_ns)
                    else:
                        self._gap_max_ns = max(self._gap_max_ns, now_ns - self._last_emit_ns)
                    self._last_emit_ns = now_ns
                self._round_due_ns = None
            self._write(queued)

        def _end_hold(self, now_ns: int) -> None:
            if self._starting_chunk_end_ns is None:
                return
            if self._played_end_ns is not None:
                hold_ns = max(0, now_ns - self._played_end_ns)
                self._hold_sum_ns += hold_ns
                self._hold_max_ns = max(self._hold_max_ns, hold_ns)
                if hold_ns > 0 and self._hold_start_wall_ns is not None:
                    attrs = {telemetry_keys.ATTR_HOLD_MS: hold_ns / 1e6}
                    telemetry.record_anchored_span(
                        telemetry_keys.SPAN_WAYPOINTS_HOLD, self._hold_start_wall_ns, time.time_ns(), **attrs
                    )
            self._played_end_ns = max(self._starting_chunk_end_ns, now_ns)
            self._hold_start_wall_ns = None
            self._starting_chunk_end_ns = None

        def _write(self, queued: int) -> None:
            values: dict[str, float] = {
                eval_keys.SCHEDULED: self._scheduled,
                eval_keys.EMITTED: len(self._sorted_late_ns),
                eval_keys.DROPPED: self._scheduled - len(self._sorted_late_ns) - queued,
                eval_keys.LATE_SUM_MS: self._late_sum_ns / 1e6,
                eval_keys.HOLD_SUM_MS: self._hold_sum_ns / 1e6,
                eval_keys.HOLD_MAX_MS: self._hold_max_ns / 1e6,
            }
            if self._sorted_late_ns:
                values[eval_keys.LATE_P50_MS] = self._percentile_of_sorted(self._sorted_late_ns, 0.5) / 1e6
                values[eval_keys.LATE_P90_MS] = self._percentile_of_sorted(self._sorted_late_ns, 0.9) / 1e6
                values[eval_keys.LATE_MAX_MS] = self._sorted_late_ns[-1] / 1e6
                values[eval_keys.GAP_MAX_MS] = self._gap_max_ns / 1e6
            telemetry.set_static(eval_keys.SCHEDULE, values)

        @staticmethod
        def _percentile_of_sorted(values: Sequence[int], fraction: float) -> float:
            """``np.percentile``'s linear interpolation in constant time: the control thread calls it each round."""
            position = fraction * (len(values) - 1)
            low = int(position)
            high = min(low + 1, len(values) - 1)
            return values[low] + (values[high] - values[low]) * (position - low)

    def _need_recover(self, obs: Obs) -> bool:
        # TODO(#638): Read status from domain values when the harness preserves their types.
        return self._replan_on_error and any(
            RobotStatus(obs[name]) is RobotStatus.ERROR for name in obs if keys.is_robot_status(name)
        )

    def _with_plan(self, obs: Obs, plan: deque[_Waypoint], current: _Waypoint | None, now_ns: int) -> Obs:
        if self._plan_key is None:
            return obs
        return OverlayMapping(
            obs, add=LazyDict({}, {self._plan_key: partial(self._remaining_plan, tuple(plan), current, now_ns)})
        )

    @telemetry.instrument(profile=telemetry.Level.STEP)
    def run(self, runtime: Runtime, capabilities: Capabilities, child: Policy) -> PolicyGenerator:
        names = capabilities.observations
        if self._plan_key is not None:
            names = names | {self._plan_key}
        if self._replan_on_error:
            names = names | {policy_keys.REPLAN_NOW}
        with prepare(child.run(runtime, Capabilities(names))) as inner:
            unpack = UnpackSamples()
            plan: deque[TrajectoryPlayer._Waypoint] = deque()
            current_wp: TrajectoryPlayer._Waypoint | None = None
            inner_wake = At(0)
            recovering = False
            stats = self._Stats() if self._record_stats else None
            optional = {policy_keys.REPLAN_NOW}
            if self._replan_on_error:
                optional.update(filter(keys.is_robot_status, capabilities.observations))
            own = Signature(required=(OBS.TIME_NS,), optional=optional)
            supplied = {} if self._plan_key is None else {self._plan_key: None}
            obs = yield Signature.merge(capabilities, own, Signature.remap(inner.signature, supplied))
            while True:
                now_ns = obs[OBS.TIME_NS]
                planned = None
                if not recovering and self._need_recover(unpack.encode(obs)):
                    plan.clear()
                    current_wp = None
                    planned, recovering = 0, True
                    if stats is not None:
                        stats.cut_plan(now_ns)
                    obs = OverlayMapping(obs, add={policy_keys.REPLAN_NOW: True})

                outputs: Mapping[str, Any] = {}
                if inner_wake.ready(now_ns) or obs.get(policy_keys.REPLAN_NOW, False):
                    try:
                        offered = self._with_plan(obs, plan, current_wp, now_ns)
                        step = inner.send(select(offered, inner.signature))
                    except StopIteration as end:
                        return end.value
                    if step is None:
                        raise TypeError('TrajectoryPlayer requires its inner run to yield a Step')
                    inner_wake, outputs = step.wake, step.outputs
                    if step.commands:
                        update = Trajectory(**step.commands)
                        planned = self._update_plan(plan, update, now_ns)
                        if stats is not None:
                            stats.record_trajectory(update, now_ns)

                commands: dict[str, Any] = {}
                while plan and plan[0].due_ns <= now_ns:
                    current_wp = plan.popleft()
                    commands.update(current_wp.commands)
                    if stats is not None:
                        stats.record_waypoint(current_wp)
                recovering = recovering and not commands
                if stats is not None:
                    stats.count_round(planned, now_ns, queued=len(plan), sent=bool(commands))
                wake = inner_wake | At(plan[0].due_ns) if plan else inner_wake
                obs = yield Step(commands, wake, outputs=outputs)

    def to_spec(self) -> dict[str, Any]:
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {
                'plan_key': self._plan_key,
                'record_stats': self._record_stats,
                'replan_on_error': self._replan_on_error,
            },
        }


class Periodic(Policy):
    """Sample observations on a fixed grid while allowing answers to be handled between samples.

    ``fps`` sets the sampling rate, independently of action playback. Each sample copies the latest
    observation and adds ``SAMPLE_INDEX`` and its actual sampling time under ``obs_time_key`` (nanoseconds).
    Late ticks skip grid positions; unchanged camera frames are still sampled. Answer wakeups reuse
    the last sample with the current ``OBS.TIME_NS`` and ``OBS.TICK``. Inner request deadlines are serviced on
    sampling ticks; ``REPLAN_NOW`` is forwarded immediately.
    """

    WIRE_NAME = 'periodic'
    WIRE_VERSION = 1

    def __init__(self, fps: float, *, obs_time_key: str = policy_keys.OBS_TIME_NS) -> None:
        check_finite_positive(fps, 'fps')
        if fps > 1e9:
            raise ValueError('sampling fps must be at most 1 GHz')
        self._fps = fps
        self._obs_time_key = obs_time_key

    @telemetry.instrument(profile=telemetry.Level.STEP)
    def run(self, runtime: Runtime, capabilities: Capabilities, child: Policy) -> PolicyGenerator:
        offered = Capabilities(capabilities.observations | {policy_keys.SAMPLE_INDEX, self._obs_time_key})
        with prepare(child.run(runtime, offered)) as inner:
            own = Signature(required=OBS.TIME_KEYS, optional=(policy_keys.REPLAN_NOW,))
            inputs = Signature.remap(inner.signature, {policy_keys.SAMPLE_INDEX: None, self._obs_time_key: None})
            obs = yield Signature.merge(capabilities, own, inputs)
            origin_ns = next_sample_ns = obs[OBS.TIME_NS]
            period_ns = (1 / self._fps) * 1e9
            next_index = 0
            sample: Obs = {}
            wake = At(next_sample_ns)
            while True:
                now_ns = obs[OBS.TIME_NS]
                sampling = now_ns >= next_sample_ns
                if sampling:
                    index = max(next_index, int((now_ns - origin_ns) / period_ns))
                    sampled = OverlayMapping(obs, remove=(*OBS.TIME_KEYS, policy_keys.REPLAN_NOW))
                    sample = {**deepcopy(dict(sampled)), policy_keys.SAMPLE_INDEX: index, self._obs_time_key: now_ns}
                    next_index = index + 1
                    next_sample_ns = origin_ns + round(next_index * period_ns)
                if wake.ready(now_ns) or obs.get(policy_keys.REPLAN_NOW, False):
                    current = {key: obs[key] for key in OBS.TIME_KEYS}
                    if policy_keys.REPLAN_NOW in obs:
                        current[policy_keys.REPLAN_NOW] = obs[policy_keys.REPLAN_NOW]
                    inner_obs = OverlayMapping(sample, add=current)
                    try:
                        result = inner.send(select(inner_obs, inner.signature))
                    except StopIteration as end:
                        return end.value
                    if result is None:
                        raise TypeError('Periodic requires its inner run to yield a Step')
                    wake = Wake(next_sample_ns, result.wake.answers)
                    step = Step(result.commands, wake, outputs=result.outputs)
                else:
                    step = Step({}, wake)
                obs = yield step

    def to_spec(self) -> dict[str, Any]:
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {'fps': self._fps, 'obs_time_key': self._obs_time_key},
        }


class RequestTiming:
    """Choose when to request inference: periodically, after a trajectory starts, or before it ends.

    ``every(seconds)`` keeps a fixed rhythm from the first submission. ``after_start(seconds)`` uses
    the returned trajectory's start; ``before_end()`` uses its end minus the estimated inference time.
    """

    class Reference(Enum):
        BEFORE_END = 'before_end'
        AFTER_START = 'after_start'
        EVERY = 'every'

    def __init__(self, reference: Reference, seconds: float = 0.0) -> None:
        check_finite_nonnegative(seconds, 'seconds')
        self._reference = reference
        self.duration_ns = seconds * 1e9
        if reference is self.Reference.EVERY and self.duration_ns < 1:
            raise ValueError('request interval must be at least one nanosecond')

    @classmethod
    def before_end(cls) -> Self:
        """Request before the trajectory ends, using the estimated duration as the lead."""
        return cls(cls.Reference.BEFORE_END)

    @classmethod
    def after_start(cls, seconds: float) -> Self:
        """Request a fixed interval after the trajectory starts."""
        return cls(cls.Reference.AFTER_START, seconds)

    @classmethod
    def every(cls, seconds: float) -> Self:
        """Request on a fixed grid from the first submission, skipping missed slots."""
        return cls(cls.Reference.EVERY, seconds)

    class _Run:
        def __init__(self, strategy: 'RequestTiming') -> None:
            self._strategy = strategy
            self._first_call_ns: int | None = None
            self._last_obs_ns: int | None = None
            self.next_call_ns: int | None = 0

        def is_due(self, obs_time_ns: int) -> bool:
            inference_due = self.next_call_ns is not None and obs_time_ns >= self.next_call_ns
            new_obs = self._last_obs_ns is None or obs_time_ns > self._last_obs_ns
            return inference_due and new_obs

        def update_after_attempt(self, obs_time_ns: int | None, now_ns: int, *, pending: bool) -> None:
            """Advance timing after a submission attempt, including a skipped sample."""
            self._last_obs_ns = obs_time_ns
            self.next_call_ns = None if pending else now_ns
            if self._strategy._reference is not RequestTiming.Reference.EVERY:
                return
            sample_time_ns = now_ns if obs_time_ns is None else obs_time_ns
            if self._first_call_ns is None:
                self._first_call_ns = sample_time_ns
            periods = int((sample_time_ns - self._first_call_ns) / self._strategy.duration_ns) + 1
            self.next_call_ns = self._first_call_ns + round(periods * self._strategy.duration_ns)
            if self.next_call_ns <= sample_time_ns:
                self.next_call_ns = self._first_call_ns + round((periods + 1) * self._strategy.duration_ns)

        def update_after_answer(self, trajectory: Trajectory | None, estimated_latency_sec: float, now_ns: int) -> None:
            if self.next_call_ns is not None:
                return
            self.next_call_ns = now_ns
            if trajectory is None:
                return
            if self._strategy._reference is RequestTiming.Reference.AFTER_START:
                self.next_call_ns = trajectory.start_ns + round(self._strategy.duration_ns)
            elif self._strategy._reference is RequestTiming.Reference.BEFORE_END and trajectory.commands:
                lead_ns = min(estimated_latency_sec * 1e9, trajectory.end_ns - trajectory.start_ns)
                self.next_call_ns = trajectory.end_ns - round(lead_ns)

        def request_now(self, now_ns: int) -> None:
            if self.next_call_ns is not None:
                self.next_call_ns = now_ns

    def run(self) -> _Run:
        """Create timing for one episode, anchoring periodic calls at the first submission."""
        return self._Run(self)

    def to_spec(self) -> dict[str, Any]:
        return {'reference': self._reference.value, 'seconds': self.duration_ns / 1e9}

    @classmethod
    def from_spec(cls, spec: Mapping[str, Any]) -> Self:
        return cls(cls.Reference(spec['reference']), spec.get('seconds', 0.0))


class TrajectoryMerge:
    """Place predictions on the playback timeline and limit their duration."""

    class Start(Enum):
        AFTER_PREVIOUS = 'after_previous'
        OBSERVATION = 'observation'

    def __init__(self, start: Start, horizon_sec: float | None = None) -> None:
        if horizon_sec is not None:
            check_finite_positive(horizon_sec, 'horizon_sec')
        self._start = start
        self.horizon_sec = horizon_sec

    @classmethod
    def after_previous(cls, horizon_sec: float | None = None) -> Self:
        """Start after the preceding trajectory, or now if its end has passed."""
        return cls(cls.Start.AFTER_PREVIOUS, horizon_sec)

    @classmethod
    def at_observation(cls) -> Self:
        """Start at the request's observation time, except the first prediction starts now."""
        return cls(cls.Start.OBSERVATION)

    def to_spec(self) -> dict[str, Any]:
        return {'start': self._start.value, 'horizon_sec': self.horizon_sec}

    @classmethod
    def from_spec(cls, spec: Mapping[str, Any]) -> Self:
        return cls(cls.Start(spec['start']), spec.get('horizon_sec'))

    def plan(
        self, chunk: Sequence[Commands], fps: float, previous: Trajectory | None, now_ns: int, obs_time_ns: int
    ) -> Trajectory:
        if previous is None:
            start_ns = now_ns
        elif self._start is self.Start.OBSERVATION:
            start_ns = obs_time_ns
        else:
            start_ns = max(now_ns, previous.end_ns)
        duration_sec = min(len(chunk) / fps, self.horizon_sec or inf)
        trajectory = Trajectory(chunk, start_ns, fps, start_ns + round(duration_sec * 1e9))
        if self.horizon_sec is not None:
            trajectory.commands = [
                command for i, command in enumerate(chunk) if trajectory.due_ns(i) < trajectory.end_ns
            ]
        return trajectory


class _PlanRecord:
    """Record the series of ``PlanLog`` for each answer that one run reads.

    Each chunk has the number of steps of the first chunk of the run: a longer chunk is cut, and a shorter one has NaN
    rows.
    """

    def __init__(self) -> None:
        self._steps: int | None = None

    @staticmethod
    def _numeric_row(value: Any) -> np.ndarray | None:
        """``value`` as a row of a chunk table, when it is a number or a numeric array of at most one dimension."""
        if not isinstance(value, np.ndarray | np.generic | bool | int | float):
            return None
        array = np.asarray(value)
        return array.ravel() if array.dtype.kind in ARRAY_KINDS and array.ndim <= 1 else None

    @staticmethod
    def _chunk_values(chunk: Sequence[Commands], steps: int) -> dict[str, np.ndarray]:
        """Each numeric command value in ``chunk[:steps]``, as f'{PlanLog.CHUNK}.<channel><suffix>'.

        A value is the ``(steps, width)`` table of the steps in row order, made flat; a step with no value of that width
        has NaN in its row.
        """
        columns: defaultdict[str, list[np.ndarray | None]] = defaultdict(lambda: [None] * steps)
        for step, commands in enumerate(chunk[:steps]):
            for channel, command in commands.items():
                serialized = Serializers.command(command)
                # Only a mapping keyed by suffixes expands into names.
                if isinstance(serialized, dict) and not all(isinstance(suffix, str) for suffix in serialized):
                    continue
                for name, value in expand_suffixed(channel, serialized):
                    if (row := _PlanRecord._numeric_row(value)) is not None:
                        columns[name][step] = row
        values = {}
        for name, column in columns.items():
            width = next(row.size for row in column if row is not None)
            table = np.full((steps, width), np.nan)
            for step, row in enumerate(column):
                if row is not None and row.size == width:
                    table[step] = row
            values[f'{PlanLog.CHUNK}.{name}'] = table.ravel()
        return values

    def __call__(self, call_id: int, chunk: Sequence[Commands] | None, placed: Trajectory | None) -> None:
        values: dict[str, Any] = {
            PlanLog.ID: call_id,
            PlanLog.USED: placed is not None,
            PlanLog.LEN: 0 if chunk is None else len(chunk),
        }
        if placed is not None:
            values[PlanLog.START_NS] = placed.start_ns
        if chunk:
            self._steps = self._steps or len(chunk)
            values |= self._chunk_values(chunk, self._steps)
        telemetry.append(PlanLog.NAME, values)


class InferenceSchedule(Policy):
    """Schedule inference calls and publish completed predictions as trajectories.

    Optional observation fields ``PLAN`` and ``REPLAN_NOW`` provide playback context and request
    replanning. ``PLAN`` becomes RTC context; ``REPLAN_NOW`` remains available to inference codecs.
    ``RequestTiming.every(seconds)`` queues calls at a fixed interval. Other timing strategies keep at
    most one call outstanding. Answers are consumed in submission order, one per resumption.
    ``obs_time_key`` selects the observation timestamp in nanoseconds for request eligibility and
    trajectory placement; without that field, the current runtime time is used.
    Runtime capacity bounds outstanding calls. Samples at capacity are skipped and counted in
    episode metadata; recovery intent is retained until a call can carry it.
    Replanning ignores predictions from earlier calls while letting those calls finish.
    Each accepted call carries a per-run ``call_id`` and unreported completions in ``call_timings``.
    Each answer that a run reads records the series of ``policy_keys.PlanLog`` with ``telemetry.append``.
    """

    WIRE_NAME = 'inference_schedule'
    WIRE_VERSION = 1

    def __init__(
        self,
        fps: float,
        *,
        request_timing: RequestTiming,
        merge: TrajectoryMerge,
        latency_estimate: DurationEstimate,
        obs_time_key: str = policy_keys.OBS_TIME_NS,
    ) -> None:
        check_finite_positive(fps, 'fps')
        self._fps = fps
        self._request_timing = request_timing
        self._merge = merge
        self._latency_estimate = latency_estimate
        self._obs_time_key = obs_time_key

    def _call_obs(
        self, obs: Obs, trajectory: Trajectory | None, obs_time_ns: int, *, update: Trajectory | None, replan: bool
    ) -> Obs:
        if replan:
            obs = OverlayMapping(obs, add={policy_keys.REPLAN_NOW: True})
        if policy_keys.PLAN not in obs:
            return obs
        plan = update.waypoints() if update is not None else obs[policy_keys.PLAN]
        start_ns = obs_time_ns if trajectory is None else trajectory.start_ns
        end_ns = obs_time_ns if trajectory is None else trajectory.end_ns
        running = max(0, bisect_right(plan, obs_time_ns, key=lambda point: point.due_ns) - 1)
        remaining = plan[running:] if obs_time_ns < end_ns else ()
        due_ns = remaining[0].due_ns if remaining else end_ns
        prefix = {
            policy_keys.RTC.PREFIX_ACTIONS: [dict(point.commands) for point in remaining],
            policy_keys.RTC.CHUNK_OFFSET_SEC: round((due_ns - start_ns) * self._fps / 1e9) / self._fps,
            policy_keys.RTC.OBSERVATION_OFFSET_SEC: (due_ns - obs_time_ns) / 1e9,
        }
        return OverlayMapping(obs, add={policy_keys.RTC.ACTION_PREFIX: prefix}, remove=(policy_keys.PLAN,))

    class _CallQueue:
        """Consume calls in submission order and carry completed timings into accepted submissions."""

        @dataclass(frozen=True)
        class _PendingCall:
            answer: Answer[Sequence[Commands] | None]
            observation_time_ns: int
            call_id: int

        def __init__(self, runtime: Runtime):
            self._runtime = runtime
            self._pending: deque[InferenceSchedule._CallQueue._PendingCall] = deque()
            self._timings: list[dict[str, int | float]] = []
            self.next_call_id = 0

        def __bool__(self) -> bool:
            return bool(self._pending)

        def submit(self, infer: Callable[[Obs], Sequence[Commands] | None], obs: Obs, observation_time_ns: int) -> None:
            obs = OverlayMapping(
                obs,
                add={policy_keys.CALL_ID: self.next_call_id, policy_keys.CALL_TIMINGS: self._timings},
                remove=OBS.TIME_KEYS,
            )
            call = _timed_inference(self._runtime, infer, observation_time_ns)
            self._pending.append(
                self._PendingCall(
                    answer=self._runtime.submit(call, obs),
                    observation_time_ns=observation_time_ns,
                    call_id=self.next_call_id,
                )
            )
            self.next_call_id += 1
            self._timings = []

        def wake(self, next_call_ns: int | None) -> Wake:
            wake = Wake(at_ns=next_call_ns)
            if self._pending:
                wake |= OnAnswer(self._pending[0].answer)
            return wake

        def pop_ready(self) -> _PendingCall | None:
            if not self._pending or not self._pending[0].answer.done():
                return None
            call = self._pending.popleft()
            self._timings.append({policy_keys.CALL_ID: call.call_id, policy_keys.ELAPSED_SEC: call.answer.elapsed_sec})
            return call

        def close(self) -> None:
            for call in self._pending:
                call.answer.cancel()

    @telemetry.instrument(profile=telemetry.Level.STEP)
    def run(
        self, runtime: Runtime, capabilities: Capabilities, infer: Callable[[Obs], Sequence[Commands] | None]
    ) -> PolicyGenerator:
        duration = self._latency_estimate.run()
        timing = self._request_timing.run()
        calls = self._CallQueue(runtime)
        record_plan = _PlanRecord()
        first_valid_call_id = 0
        previous: Trajectory | None = None
        skipped = 0
        replan = False
        obs = yield Signature(required=(OBS.TIME_NS,), optional=capabilities.observations)
        try:
            while True:
                now_ns = obs[OBS.TIME_NS]
                update = None
                if obs.get(policy_keys.REPLAN_NOW, False):
                    first_valid_call_id = calls.next_call_id
                    previous = None
                    timing.request_now(now_ns)
                    replan = True
                sample_time_ns: int = obs.get(self._obs_time_key, now_ns)

                if (call := calls.pop_ready()) is not None:
                    estimated_latency_sec = duration.update(call.answer.elapsed_sec)
                    check_finite_nonnegative(estimated_latency_sec, 'duration estimate')
                    chunk = call.answer.result()
                    if chunk is not None and call.call_id >= first_valid_call_id:
                        update = self._merge.plan(chunk, self._fps, previous, now_ns, call.observation_time_ns)
                        previous = update
                    record_plan(call.call_id, chunk, update)
                    timing.update_after_answer(update, estimated_latency_sec, now_ns)

                if timing.is_due(sample_time_ns):
                    try:
                        call_obs = self._call_obs(obs, previous, sample_time_ns, update=update, replan=replan)
                        calls.submit(infer, call_obs, sample_time_ns)
                        replan = False
                    except QueueFull:
                        skipped += 1
                        telemetry.set_static(policy_keys.SKIPPED_SAMPLES, skipped)
                    timing.update_after_attempt(obs.get(self._obs_time_key), now_ns, pending=bool(calls))
                if update is not None and now_ns >= update.end_ns:
                    update = Trajectory([], update.start_ns, update.fps, update.start_ns)
                commands = {} if update is None else asdict(update, recurse=False)
                obs = yield Step(commands, calls.wake(timing.next_call_ns))
        finally:
            calls.close()

    def meta(self) -> dict[str, Any]:
        meta: dict[str, Any] = {ACTION_FPS: self._fps, policy_keys.REQUEST_TIMING: self._request_timing.to_spec()}
        try:
            meta[policy_keys.LATENCY_ESTIMATE] = self._latency_estimate.to_spec()
        # rules-allow: swallowed-error — a local estimate has no wire spec by design, and the meta then has no key.
        except NotImplementedError:
            pass
        if self._merge.horizon_sec is not None:
            meta[policy_keys.ACTION_HORIZON_SEC] = self._merge.horizon_sec
        return meta

    def to_spec(self) -> dict[str, Any]:
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {
                'fps': self._fps,
                'request_timing': self._request_timing.to_spec(),
                'merge': self._merge.to_spec(),
                'latency_estimate': self._latency_estimate.to_spec(),
                'obs_time_key': self._obs_time_key,
            },
        }

    @classmethod
    def from_spec_args(cls, **args: Any) -> Self:
        args['request_timing'] = RequestTiming.from_spec(args['request_timing'])
        args['merge'] = TrajectoryMerge.from_spec(args['merge'])
        args['latency_estimate'] = DurationEstimate.from_spec(args['latency_estimate'])
        return cls(**args)


class ChunkedSchedule(InferenceSchedule):
    """Request action chunks asynchronously and return timed trajectories for playback.

        step                0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15 16 17
        observation T0      ^
        inference           |--------|
        answer                       ^
        old chunk                    o0 o1 o2 o3 o4 o5 o6 o7 o8 o9
        inference_lead                              |--------------|
        observation T1                              ^
        inference                                   |--------|
        answer                                               ^
        answer waits                                         |-----|
        old chunk ends                                             ^
        new chunk                                                  n0 n1 n2 n3 n4
        robot executes      -- -- -- o0 o1 o2 o3 o4 o5 o6 o7 o8 o9 n0 n1 n2 n3 n4

    The drawing uses ``fps=10`` and ``inference_lead=ConstantDuration(0.5)``. Each step is
    100 ms. The old chunk starts at step 3 and ends at step 13, after o9's full period.
    The next request starts five periods before that end, at step 8. Its answer arrives
    at step 11 and waits until step 13: all old actions run, then the new chunk starts at n0.
    If the answer arrives after the old chunk ends, the last target stays in force until
    the answer is read. A zero lead starts the next request at step 13 instead.

    ``infer`` returns command sets or ``None`` to leave playback unchanged, and must not mutate episode state. The first
    command is due when the completed answer is read; regular playback waits for the previous chunk to end.
    Subsequent commands are spaced by ``1 / fps``. A chunk of K commands covers K periods, including the
    final command's execution period. ``horizon_sec`` limits that duration and discards commands at or
    beyond the horizon.

    At most one call is pending. ``inference_lead`` estimates how many seconds before a chunk ends to
    request the next one, bounded by the chunk's duration. The default is zero: request at the end. A lead of the
    whole chunk requests the next one in the round that reads the answer.
    The first request starts immediately. Later deadlines use the delays of completed calls in this
    episode. An early answer waits behind the remaining commands; the new chunk starts from its first
    action. The observation is read at the request, before commands emitted in that same round.

    Inference observations include completed call timings; the lead estimate stays local.

    The optional observation argument ``replan_now`` defaults to ``False``. When true, inference is due
    immediately and its answer can start immediately. An existing pending call is kept. The argument
    remains available to inference codecs.
    """

    FPS_ARG = 'fps'
    HORIZON_SEC_ARG = 'horizon_sec'
    INFERENCE_LEAD_ARG = 'inference_lead'

    def __init__(
        self, fps: float, horizon_sec: float | None = None, inference_lead: DurationEstimate | None = None
    ) -> None:
        super().__init__(
            fps,
            request_timing=RequestTiming.before_end(),
            merge=TrajectoryMerge.after_previous(horizon_sec),
            latency_estimate=ConstantDuration() if inference_lead is None else inference_lead,
        )


class RTCSchedule(InferenceSchedule):
    """Request overlapping trajectories for an outer ``TrajectoryPlayer`` to execute.

    One handover at 10 fps, with ``call_after_sec=0.5`` and inference taking 0.3 seconds::

        step              0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15 16 17
        observation T0    ^
        inference         |--------|
        answer                     ^
        old chunk                  o0 o1 o2 o3 o4 o5 o6 o7 o8 o9
        call_after_sec             |--------------|
        observation T1                            ^
        prefix                                    o5 o6 o7 o8 o9
        inference                                 |--------|
        answer                                             ^
        new chunk                                 n0 n1 n2 n3 n4 n5 n6 n7 n8 n9
        robot executes    -- -- -- o0 o1 o2 o3 o4 o5 o6 o7 n3 n4 n5 n6 n7 n8 n9

    A chunk holds one action per ``1 / fps`` seconds. The first chunk starts when its answer
    arrives: there is no preceding plan to execute while waiting. Later chunks start at their
    observation time, so action i is due at ``observation_time + i / fps``.

    ``call_after_sec`` after the chunk starts, the policy takes observation T1 and requests
    another prediction. The request includes the entire remaining plan, including the action
    currently running: o5 through o9 in the drawing. These are planned commands, with their
    original values and spacing. The server chooses which of them to use for conditioning.

    Two offsets locate the prefix. ``chunk_offset_sec`` is the first action's time within the
    preceding prediction: 0.5 seconds for o5. ``observation_offset_sec`` is that action's due
    time minus T1: zero in the drawing. If T1 falls 0.02 seconds after o5 became due, the prefix
    still starts with o5 and this offset is -0.02. The scheduler does not resample the plan.

    Completed call timings travel separately from the prefix, in seconds. The server estimates
    how long to freeze actions. Before the first answer, the timings and prefix are empty.

    Until the answer arrives, the player executes the old chunk. On arrival, it switches to the
    new chunk at the action due now: n0 through n2 have elapsed, so it starts with n3. If the old
    chunk ends before the answer arrives, playback emits no commands while waiting.

    Only one call runs at a time. If an answer arrives after the next request is already due,
    that request starts immediately. Composed codecs prepare the observation and planned commands
    for the model and decode its reply into commands. ``None`` leaves the trajectory unchanged.

    When the observation contains ``PLAN``, the scheduler consumes it to prepare the model prefix,
    excluding the held command once its prediction has expired. Without ``PLAN``, no prefix is added.
    """

    CALL_AFTER_ARG = 'call_after_sec'
    LATENCY_ESTIMATE_ARG = 'latency_estimate'

    def __init__(self, fps: float, call_after_sec: float, latency_estimate: DurationEstimate) -> None:
        super().__init__(
            fps,
            request_timing=RequestTiming.after_start(call_after_sec),
            merge=TrajectoryMerge.at_observation(),
            latency_estimate=latency_estimate,
        )
