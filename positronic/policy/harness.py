import gc
import logging
import math
import multiprocessing
import threading
import time
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import AbstractContextManager, ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from functools import cache, partial
from typing import Any

import numpy as np
from opentelemetry.trace import Span

import pimm
from pimm.shared_memory import NumpySMAdapter
from pimm.time import EMITTED_WALL, EMITTED_WORLD, RECEIVED_WALL, RECEIVED_WORLD, emission_time
from positronic import keys, telemetry, telemetry_keys
from positronic.dataset.dataset import DatasetWriter
from positronic.dataset.episode import EpisodeWriter
from positronic.dataset.serializers import Serializer, Serializers, expand_suffixed
from positronic.drivers.camera import CAMERAS, CAPTURE_TIME, HANDOFF_TIME
from positronic.drivers.faults import DeviceFault, FaultKind
from positronic.drivers.recording import (
    COMMAND_EMITTED_WALL,
    HARNESS_STEP,
    HARNESS_WALL,
    HARNESS_WORLD,
    is_joint_request,
)
from positronic.drivers.roboarm.command import CartesianDelta, CartesianPosition
from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.keys import EE_FRAMES, WORKSPACE_BOUNDS
from positronic.drivers.roboarm.models import EEFrame
from positronic.eval import Embodiment, InferenceCharge, Task, only_keep_written_signals
from positronic.eval import keys as eval_keys
from positronic.policy import keys as policy_keys
from positronic.policy.base import Answer, Commands, Obs, Policy, PolicyEnd, PolicyRun, Sample
from positronic.policy.codecs import PolicyCommandError
from positronic.policy.episode_log import EpisodeLog
from positronic.policy.executor import Executor, WaitStatus
from positronic.policy.keys import OBS
from positronic.policy.needs import Needs, check, joined_needs, stated_needs
from positronic.utils import flatten_dict, frozen_view, merge_dicts
from positronic.utils.lazy import OverlayMapping
from positronic.utils.opening import cancel_opening_if

# Harness wake-up intervals on the world's clock.
POLL_PERIOD_SEC = 0.1
MIN_POLL_PERIOD_SEC = 0.005
MAX_POLL_PERIOD_SEC = 1.0
# The most time that one pass of the episode loop spends to move logged values into the recording.
LOG_DRAIN_BUDGET_NS = 1_000_000


@dataclass
class Rollout:
    """One trial, its policy definition, its unopened recording writer, and the cap on the rate of its clock.

    The harness creates and owns the runtime and the generator returned by
    ``policy.run(runtime)``. The policy supplies its own dependencies.
    A ``writer`` of ``None`` records nothing. ``max_real_time_factor`` is the most seconds the trial's clock advances
    per wall second; ``None`` lets a sim run as fast as the machine allows, and a real rig ignores it.
    Opening waits can poll ``cancelled`` until the policy first yields. If the rollout crosses a process boundary,
    the callback must be picklable and read shared state, such as a multiprocessing manager event.
    """

    task: Task
    policy: Policy
    writer: DatasetWriter | None
    max_real_time_factor: float | None = None
    # TODO: Let the harness cancel a pending policy start while RemotePolicy opens its session.
    # Once the runtime exposes startup separately from the ready run, remove this callback from Rollout.
    cancelled: Callable[[], bool] | None = None


class _MsCounts:
    """Count durations in milliseconds: all of them, the ones at or above each bound, and their sum."""

    def __init__(self, count_attr: str, buckets: tuple[tuple[str, float], ...], sum_attr: str) -> None:
        self._count_attr = count_attr
        self._buckets = tuple(sorted(buckets, key=lambda bucket: bucket[1]))
        self._bounds = tuple(bound for _, bound in self._buckets)
        self._sum_attr = sum_attr
        self.clear()

    def clear(self) -> None:
        # One bin per gap between the bounds: `add` adds 1 to one bin, and `attrs` sums the bins.
        self._bins = [0] * (len(self._bounds) + 1)
        self._sum_ms = 0.0

    def add(self, ms: float) -> None:
        self._bins[bisect_right(self._bounds, ms)] += 1
        self._sum_ms += ms

    def attrs(self) -> dict[str, Any]:
        return {
            self._count_attr: sum(self._bins),
            **{attr: n for (attr, _), n in zip(self._buckets, _EpisodeTelemetry._at_or_above(self._bins), strict=True)},
            self._sum_attr: self._sum_ms,
        }


@dataclass
class _EpisodeEncodes:
    """The encodes of one episode: one bin per gap between the bounds, and the sum of their durations."""

    bins: list[int]
    sum_ns: int = 0


class _EpisodeTelemetry:
    """Parent reset, inference, and recorder spans to one episode; count its steps, late steps, encodes, frame waits,
    frame driver times, and virtual duration."""

    # The episode span counts the steps that start this many milliseconds or more after their due time, by attribute.
    # Sorted by bound, as `bisect` needs.
    _LATE_STEP_BUCKETS = tuple(
        sorted(
            (
                (telemetry_keys.ATTR_EPISODE_STEPS_LATE_GE_1MS, 1.0),
                (telemetry_keys.ATTR_EPISODE_STEPS_LATE_GE_2MS, 2.0),
                (telemetry_keys.ATTR_EPISODE_STEPS_LATE_GE_5MS, 5.0),
                (telemetry_keys.ATTR_EPISODE_STEPS_LATE_GE_10MS, 10.0),
                (telemetry_keys.ATTR_EPISODE_STEPS_LATE_GE_20MS, 20.0),
                (telemetry_keys.ATTR_EPISODE_STEPS_LATE_GE_50MS, 50.0),
            ),
            key=lambda bucket: bucket[1],
        )
    )
    _LATE_STEP_MS = tuple(bound for _, bound in _LATE_STEP_BUCKETS)
    # The episode span counts the encodes that take more than this many nanoseconds, by attribute. Sorted by bound.
    _SLOW_ENCODE_BUCKETS = tuple(
        sorted(
            (
                (telemetry_keys.ATTR_EPISODE_ENCODES_GT_5MS, 5_000_000),
                (telemetry_keys.ATTR_EPISODE_ENCODES_GT_10MS, 10_000_000),
                (telemetry_keys.ATTR_EPISODE_ENCODES_GT_15MS, 15_000_000),
                (telemetry_keys.ATTR_EPISODE_ENCODES_GT_30MS, 30_000_000),
                (telemetry_keys.ATTR_EPISODE_ENCODES_GT_60MS, 60_000_000),
            ),
            key=lambda bucket: bucket[1],
        )
    )
    _SLOW_ENCODE_NS = tuple(bound for _, bound in _SLOW_ENCODE_BUCKETS)

    @staticmethod
    def _scalars(fields: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in fields.items() if isinstance(v, (bool, int, float, str))}

    def __init__(self) -> None:
        self._span: Span | None = None
        self._index = -1
        self._steps = 0
        # One bin per gap between the thresholds: a step or an encode adds 1 to one bin, and `end` sums the bins.
        self._late_steps = [0] * (len(self._LATE_STEP_MS) + 1)
        # The policy workers count encodes too.
        self._encodes_lock = threading.Lock()
        self._encodes = _EpisodeEncodes([0] * (len(self._SLOW_ENCODE_NS) + 1))
        # The waits of the camera frames that the steps read, from the hand-off to the read.
        self._frame_waits = _MsCounts(
            telemetry_keys.ATTR_EPISODE_FRAME_READS,
            (
                (telemetry_keys.ATTR_EPISODE_FRAME_READS_WAIT_GE_5MS, 5.0),
                (telemetry_keys.ATTR_EPISODE_FRAME_READS_WAIT_GE_10MS, 10.0),
                (telemetry_keys.ATTR_EPISODE_FRAME_READS_WAIT_GE_20MS, 20.0),
                (telemetry_keys.ATTR_EPISODE_FRAME_READS_WAIT_GE_50MS, 50.0),
                (telemetry_keys.ATTR_EPISODE_FRAME_READS_WAIT_GE_100MS, 100.0),
            ),
            telemetry_keys.ATTR_EPISODE_FRAME_READS_WAIT_SUM_MS,
        )
        # The driver times of the camera frames, from the capture to the hand-off.
        self._frame_drivers = _MsCounts(
            telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_TIMED,
            (
                (telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_GE_10MS, 10.0),
                (telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_GE_20MS, 20.0),
                (telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_GE_50MS, 50.0),
                (telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_GE_100MS, 100.0),
                (telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_GE_200MS, 200.0),
            ),
            telemetry_keys.ATTR_EPISODE_FRAMES_DRIVER_SUM_MS,
        )
        # The capture stamp of the last frame of each camera that `_frame_drivers` counts.
        self._counted_capture_by_signal: dict[str, int] = {}
        self._virtual_start: float | None = None

    def begin(self, params: dict[str, Any]) -> None:
        """Open the episode span before preparation. Inert when telemetry is unbound."""
        self._index += 1
        self._steps = 0
        self._late_steps = [0] * (len(self._LATE_STEP_MS) + 1)
        # A new record: each sink adds to the record of its own episode.
        self._encodes = _EpisodeEncodes([0] * (len(self._SLOW_ENCODE_NS) + 1))
        self._frame_waits.clear()
        self._frame_drivers.clear()
        self._counted_capture_by_signal.clear()
        self._virtual_start = None
        attrs: dict[str, Any] = {telemetry_keys.ATTR_EPISODE_INDEX: self._index}
        attrs.update(self._scalars(params))
        self._span = telemetry.start_span(telemetry_keys.SPAN_EPISODE, **attrs)
        telemetry.push_anchor(self._span)

    def describe_policy(self, recorded_policy_meta: Callable[[], dict[str, Any]]) -> None:
        """Copy the scalar fields of the policy's recorded metadata onto the open episode span.

        Takes a callable so that an unbound run does not build the metadata.
        """
        if self._span is None or not telemetry.enabled():
            return
        telemetry.set_attrs(self._span, **self._scalars(recorded_policy_meta()))

    def start_rollout(self, virtual_now: float) -> None:
        """Exclude preparation from the rollout's virtual duration."""
        self._virtual_start = virtual_now

    def step(self) -> None:
        self._steps += 1

    def late_step(self, late_ms: float) -> None:
        self._late_steps[bisect_right(self._LATE_STEP_MS, late_ms)] += 1

    def frame_read(self, wait_ms: float) -> None:
        self._frame_waits.add(wait_ms)

    def frame_driver(self, name: str, capture_ns: int, driver_ms: float) -> None:
        """Count the driver time of the frame of camera ``name`` that ``capture_ns`` stamps, once per episode."""
        if self._counted_capture_by_signal.get(name) == capture_ns:
            return
        self._counted_capture_by_signal[name] = capture_ns
        self._frame_drivers.add(driver_ms)

    @contextmanager
    def counting_encodes(self) -> Iterator[None]:
        """Count the encodes of the policy calls that the block submits, also the calls that end after the block."""
        if not telemetry.enabled():
            yield
            return
        # A worker keeps the sink after the episode ends, so the sink holds this episode's record.
        with telemetry.timings_to(partial(self._count_encode, self._encodes)):
            yield

    def _count_encode(self, encodes: _EpisodeEncodes, name: str, start_ns: int, end_ns: int) -> None:
        if name != telemetry_keys.SPAN_POLICY_ENCODE:
            return
        encode_ns = end_ns - start_ns
        with self._encodes_lock:  # two integer adds; the workers and the harness thread count at once
            encodes.bins[bisect_left(self._SLOW_ENCODE_NS, encode_ns)] += 1
            encodes.sum_ns += encode_ns

    @staticmethod
    def _at_or_above(histogram: list[int]) -> list[int]:
        """The count of each threshold from a histogram whose bin `i + 1` starts at threshold `i`."""
        counts = []
        total = 0
        for n in reversed(histogram[1:]):
            total += n
            counts.append(total)
        return counts[::-1]

    @staticmethod
    def _process_usage_attrs() -> dict[str, int | float]:
        """The usage of this process and of each of its multiprocessing children, by process name."""
        attrs: dict[str, int | float] = {}
        for process in [multiprocessing.current_process(), *multiprocessing.active_children()]:
            if process.pid is None:
                continue
            try:
                usage = telemetry.process_usage(process.pid)
            except (OSError, ValueError, IndexError) as error:
                # A failed read loses the attributes of one process; the episode and its other attributes stay.
                logging.error(
                    f'Episode telemetry: cannot read the usage of {process.name} (pid {process.pid}): {error!r}'
                )
                continue
            if usage is None:
                continue
            prefix = f'{telemetry_keys.ATTR_EPISODE_PROCESS_PREFIX}{process.name}.'
            attrs.update({f'{prefix}{field}': value for field, value in usage._asdict().items()})
        return attrs

    def end(self, virtual_now: float, *, partial: bool = False) -> None:
        """Export the episode, including incomplete episodes interrupted by an error or shutdown."""
        if self._span is None:
            return
        virtual_s = virtual_now - self._virtual_start if self._virtual_start is not None else 0.0
        with self._encodes_lock:  # one list copy; the span gets each count and the sum of the same encodes
            encodes = list(self._encodes.bins)
            encode_ns = self._encodes.sum_ns
        attrs = {
            telemetry_keys.ATTR_EPISODE_STEPS: self._steps,
            telemetry_keys.ATTR_EPISODE_VIRTUAL_S: virtual_s,
            **{
                attr: n
                for (attr, _), n in zip(self._LATE_STEP_BUCKETS, self._at_or_above(self._late_steps), strict=True)
            },
            telemetry_keys.ATTR_EPISODE_ENCODES: sum(encodes),
            **{attr: n for (attr, _), n in zip(self._SLOW_ENCODE_BUCKETS, self._at_or_above(encodes), strict=True)},
            telemetry_keys.ATTR_EPISODE_ENCODES_SUM_MS: encode_ns / 1e6,
            **self._frame_waits.attrs(),
            **self._frame_drivers.attrs(),
        }
        if self._span.is_recording():
            attrs.update(self._process_usage_attrs())
        if partial:
            attrs[telemetry_keys.ATTR_EPISODE_PARTIAL] = True
        telemetry.set_attrs(self._span, **attrs)
        self._span.end()
        telemetry.pop_anchor(self._span)
        self._span = None
        telemetry.force_flush()


class _GcPhase(StrEnum):
    """The phase that ``gc`` passes to a ``gc.callbacks`` entry."""

    START = 'start'
    STOP = 'stop'


class _GcMeter:
    """Sum this process's garbage-collection time, and count its collections by generation.

    A collection in any thread stops the harness thread too. Each collection costs two clock reads and integer sums,
    and the meter records no span, because young-generation collections run often.
    """

    def __init__(self) -> None:
        self._collection_started_ns = 0
        self.ns = 0
        self.collections = [0] * len(gc.get_count())

    def __call__(self, phase: str, info: dict[str, int]) -> None:
        match _GcPhase(phase):
            case _GcPhase.START:
                self._collection_started_ns = time.perf_counter_ns()
            case _GcPhase.STOP:
                self.ns += time.perf_counter_ns() - self._collection_started_ns
                self.collections[info['generation']] += 1

    @contextmanager
    def counting(self) -> Iterator[None]:
        gc.callbacks.append(self)
        try:
            yield
        finally:
            gc.callbacks.remove(self)


class _GcSteps:
    """Stamp each step span of one rollout with the collection time before the step and inside it.

    The wait window of a step opens when the previous step ends. For the first step, it opens when the rollout starts.
    """

    def __init__(self, meter: _GcMeter) -> None:
        self._meter = meter
        self._step_ended_ns = meter.ns
        self._step_ended_collections = tuple(meter.collections)

    @contextmanager
    def step(self, span: Span) -> Iterator[None]:
        started_ns = self._meter.ns
        try:
            yield
        finally:
            ended_ns, collections = self._meter.ns, tuple(self._meter.collections)
            collected = [
                g
                for g, (now, before) in enumerate(zip(collections, self._step_ended_collections, strict=True))
                if now > before
            ]
            if collected:
                telemetry.set_attrs(
                    span,
                    **{
                        telemetry_keys.ATTR_STEP_GC_WAIT_MS: (started_ns - self._step_ended_ns) / 1e6,
                        telemetry_keys.ATTR_STEP_GC_MS: (ended_ns - started_ns) / 1e6,
                        telemetry_keys.ATTR_STEP_GC_GENERATION: max(collected),
                    },
                )
            self._step_ended_ns, self._step_ended_collections = ended_ns, collections


class _RecordWait:
    """Sum the time that the samples between two steps spend in the recorder, and stamp it on the next step span.

    A sample between steps records no span of its own.
    """

    def __init__(self) -> None:
        self._ns: int | None = None

    @contextmanager
    def timing(self) -> Iterator[None]:
        started_ns = time.perf_counter_ns()
        try:
            yield
        finally:
            self._ns = (self._ns or 0) + time.perf_counter_ns() - started_ns

    def stamp(self, step_ms: dict[str, float]) -> None:
        """Put the time summed since the previous stamp into ``step_ms``, when a sample recorded in that time."""
        if self._ns is not None:
            step_ms[telemetry_keys.ATTR_STEP_RECORD_WAIT_MS] = self._ns / 1e6
        self._ns = None


@dataclass(frozen=True)
class _PolicyEnded:
    """What a policy run returned, and the episode time at which it returned."""

    end: PolicyEnd
    time_ns: int


def next_wake_ns(started_at_ns: int, resume_at_ns: int) -> int:
    """When a step that started at ``started_at_ns`` and asks to resume at ``resume_at_ns`` reads sensors again.

    The period between the two is clamped to ``MIN_POLL_PERIOD_SEC`` and ``MAX_POLL_PERIOD_SEC``.
    """
    period_sec = min(MAX_POLL_PERIOD_SEC, max(MIN_POLL_PERIOD_SEC, (resume_at_ns - started_at_ns) / 1e9))
    return started_at_ns + round(period_sec * 1e9)


def policy_end(end: StopIteration) -> PolicyEnd:
    """The ``PolicyEnd`` that a policy run returned as it raised ``end``. Raise ``ValueError`` for another value."""
    if not isinstance(end.value, PolicyEnd):
        raise ValueError(f'a policy run returned {end.value!r}, which is not a PolicyEnd') from None
    return end.value


def policy_frames(policy: Policy, runtime: Executor) -> dict[str, EEFrame]:
    """The frames that ``policy`` states. Call it after priming the run, before the first observation.

    The policy states its frames as ``EE_FRAMES`` in ``meta()``, or its run writes them to ``runtime`` as it
    starts, as a remote run does once its session opens. Raise when both state the frame of one pose signal.
    """
    stated, recorded = ee_frames(policy.meta()), ee_frames(runtime.metadata_snapshot())
    if both := stated.keys() & recorded.keys():
        raise ValueError(f'Only one component of the policy may state the {EE_FRAMES} of {sorted(both)}')
    return stated | recorded


def policy_needs(policy: Policy, runtime: Executor) -> Needs:
    """The needs that ``policy`` states. Call it after priming the run, before the first observation.

    The policy states its needs as ``NEEDS`` in ``meta()``, and its run can write more to ``runtime`` as it starts, as a
    remote run does once its session opens.
    """
    return joined_needs(stated_needs(policy.meta()), stated_needs(runtime.metadata_snapshot()))


def stated_pose_signals(declared: dict[str, EEFrame], rig: dict[str, EEFrame]) -> frozenset[str]:
    """The pose signals of ``rig`` whose frame ``declared`` states. A policy observes and commands only these poses.

    Raise when the policy states another site than the rig, or states frames on a rig that states none, such as an
    arm with no model.
    """
    if declared and not rig:
        raise ValueError(
            f'The rig states no {EE_FRAMES}, so it runs only a policy that speaks joints, and the policy states '
            f'frames for {sorted(declared)}'
        )
    mismatched = {
        name: (frame.site, rig[name].site)
        for name, frame in declared.items()
        if name in rig and frame.site != rig[name].site
    }
    if mismatched:
        raise ValueError(
            'The policy declares poses at a site the rig does not report them at, as {signal: (declared, rig)}: '
            f'{mismatched}'
        )
    return frozenset(declared.keys() & rig.keys())


def refuse_unstated_pose_commands(commands: Commands, stated_poses: Collection[str]) -> None:
    """Raise when ``commands`` holds a pose command on a channel whose pose signal is not in ``stated_poses``."""
    unstated = sorted(
        name
        for name, command in commands.items()
        if isinstance(command, CartesianPosition | CartesianDelta) and f'{name}{keys.POSE_SUFFIX}' not in stated_poses
    )
    if unstated:
        raise PolicyCommandError(
            f'The policy sends a pose command on {unstated}, and states no {EE_FRAMES} entry for the pose of that '
            'channel. State the frame of each pose that the policy reads or commands.'
        )


# The device faults that end an episode at their first read and keep its record, with the terminal payload of each:
# a person pressed the e-stop, or the station parks an arm whose motors are too hot.
_ENDING_FAULTS: dict[FaultKind, dict[str, Any]] = {
    FaultKind.E_STOP: {eval_keys.ENDED_BY: eval_keys.EndedBy.OPERATOR, eval_keys.TERMINATED: True},
    FaultKind.OVERHEAT: {
        eval_keys.ENDED_BY: eval_keys.EndedBy.STATION,
        eval_keys.TERMINATED: True,
        eval_keys.FAULT: FaultKind.OVERHEAT.value,
    },
}


class Harness(pimm.ControlSystem):
    """Run episode lifecycles and emit each policy step's commands immediately.

    The policy sets the next wake-up time, clamped to 5 ms–1 s from the policy call's start. Without a
    policy step, a real rig polls every 100 ms. Simulation checks deadlines and preparation on simulator
    ticks. Every newly available answer can call the policy before its requested wake-up time.
    Real execution polls for completions at most every 5 ms while work is pending. Uncharged simulation
    handles completions before advancing time, including unrestricted chains of calls at one instant.

    Recording samples observations and privileged inputs before policy calls and at ``recording_hz`` between them. Each
    pass resets the sampling deadline. The episode statics count the error messages of each privileged input under
    ``policy_keys.PRIVILEGED_FAULTS``, the time it held an error under ``policy_keys.PRIVILEGED_FAULT_NS`` and its
    recorded samples under ``policy_keys.PRIVILEGED_SAMPLES``. Harness appends commands after emission and waits for
    writer finalization before answering the rollout. Without a writer, profiling keeps static values but no series.
    Each pass of the episode loop moves values reported with ``telemetry.append`` into the recording for at most
    ``LOG_DRAIN_BUDGET_NS``, and the episode end moves the rest. A ``done`` payload that names an item outside
    ``eval_keys.NAMESPACE`` fails the episode.

    Each ``perform_task`` call runs one ``Rollout`` until its deadline, a truthy ``done`` signal, an ending fault, or
    the return of the policy run. A ``done`` or a return after the deadline counts as a timeout. When a ``done`` and a
    return come in one iteration, the ``done`` ends the episode. A ``done`` that came before the prepare handlers of an
    episode answered does not end it. The answer of the call carries the terminal payload, or the error that failed the
    episode. The caller decides whether that error ends the run. Between episodes, manual commands pass through. Before
    each episode the harness asks every device to be ready, then prepares what the task names. A device that answers
    ready with an error fails the episode before it starts, except a camera that the embodiment does not observe. A
    ``pimm.SignalError`` on an observation fails the episode before the policy reads that value, except a
    ``DeviceFault`` of a kind in ``_ENDING_FAULTS``: ``FaultKind.E_STOP`` or ``FaultKind.OVERHEAT``. The harness keeps
    the first one that a step or a sample of the record reads, and ends the episode at that read, before a ``done``, the
    deadline and the error of another device. After that read it does not call the policy, and it sends no command. The
    answer is the payload of that kind in ``_ENDING_FAULTS``, the record stays, and the harness does not move the rig
    back. Between episodes the harness repairs a device in error (``_ready_devices_in_error``). ``between_episodes`` is
    False from the ready call of an episode until the harness answers the call, and True after.
    """

    def __init__(
        self, embodiment: Embodiment, *, static_meta: dict[str, Any] | None = None, recording_hz: float = 1000
    ):
        if not math.isfinite(recording_hz) or not 0 < recording_hz <= 1e9:
            raise ValueError('recording_hz must be positive and at most 1 GHz')
        self._embodiment = embodiment
        self._static_meta = static_meta or {}
        names = [*embodiment.observations, *embodiment.commands]
        if len(names) != len(set(names)):
            raise ValueError('Observation and command signal names must be distinct')
        if unowned := sorted(
            name
            for name in embodiment.observations
            if name.startswith(keys.IMAGE_PREFIX) and keys.camera_of(name) not in embodiment.observations
        ):
            raise ValueError(
                f'The observations {unowned} are neither a camera nor an output of a camera that the embodiment '
                'observes'
            )
        self._recording_period_ns = round(1e9 / recording_hz)
        self._writer: EpisodeWriter | None = None
        self._recording_started_wall_ns: int
        self._recorded_signals: set[str] = set()
        # The privileged inputs read in this episode. A receiver can hold a message across episodes, so the first
        # read records it even when it is not updated.
        self._read_privileged: set[str] = set()
        self._privileged_faults: dict[str, int] = {}
        self._privileged_fault_ns: dict[str, int] = {}
        self._privileged_samples: dict[str, int] = {}
        # The sample time at which each privileged input that holds an error began to hold it.
        self._privileged_fault_since_ns: dict[str, int] = {}
        self._obs_by_signal: dict[str, dict[str, Any] | pimm.SignalError | None] = {}
        # The first fault of a kind in ``_ENDING_FAULTS`` that a signal carried in this episode.
        self._ending_fault: DeviceFault | None = None
        self._camera_delivery = 0
        # The last instruction this episode recorded, so a sample goes in only when the instruction changes.
        self._recorded_instruction: str | None = None
        # The count of the steps that the policy gave in this episode, which each sample has on ``HARNESS_STEP``. It
        # goes up after the commands of a step, so each sample of a step and each input that it reads have its number.
        self._step_number = 0
        self._instruction: str | None = None
        self._clock: pimm.Clock | None = None
        self._telemetry = _EpisodeTelemetry()
        self._gc = _GcMeter()
        self._record_wait = _RecordWait()
        # A ready call the harness made between episodes, by device name, until the device answers it.
        self._repairs: dict[str, pimm.calls.Answer[None]] = {}

        self.observations = pimm.ReceiverDict(self, names=embodiment.observations)
        self.commands = pimm.EmitterDict(self, names=embodiment.commands)
        self.privileged = pimm.ReceiverDict(self)
        self.ready = pimm.calls.CallerDict[None, None](self, names=embodiment.ready_handlers)
        self.prepare = pimm.calls.CallerDict[Any, Any](self, names=embodiment.prepare_handlers)

        self.perform_task = pimm.calls.ControlSystemHandler[Rollout, dict[str, Any]](self)
        self.manual_command = pimm.ControlSystemReceiver(self)
        self.deadline_ns = pimm.ControlSystemEmitter[int | None](self)
        self.between_episodes = pimm.ControlSystemEmitter[bool](self)
        self.robot_meta_in = pimm.DefaultingReceiver(self, default={})
        self.arm_meta_in = pimm.ReceiverDict(self, names=embodiment.arm_meta_sources)
        self.camera_meta_in = pimm.ReceiverDict(self, names=embodiment.camera_meta_sources)
        self.instruction = pimm.ControlSystemReceiver[str](self)
        self.done = pimm.DefaultingReceiver[dict](self, default={})

    def _yield(self, delay_sec: float = POLL_PERIOD_SEC) -> pimm.Command:
        """Yield one simulator tick, or sleep for ``delay_sec`` on a real rig."""
        return pimm.Yield() if self._embodiment.simulated else pimm.Sleep(delay_sec)

    def _wait(self, should_stop: pimm.SignalReceiver, answer: pimm.calls.Answer[Any]) -> pimm.Run[None]:
        """Wait until ``answer`` is done or the world stops. Raise the error ``answer`` carries."""
        while not answer.done() and not should_stop.value:
            yield self._yield()
        if answer.done():
            answer.result()

    def _ready_devices(self, should_stop: pimm.SignalReceiver) -> pimm.Run[None]:
        """Ask every device to be ready and wait for all the answers. Raise the first error that a device answers, and
        log the error of a camera that the embodiment does not observe."""
        first_error = None
        answers = {name: ready(None) for name, ready in self.ready.items()}
        for name, answer in answers.items():
            # rules-allow: swallowed-error — the policy does not read this camera, so the episode runs without it.
            try:
                yield from self._wait(should_stop, answer)
            except Exception as e:
                if keys.is_camera(name) and name not in self._embodiment.observations:
                    logging.error(f'{name} is not ready, and the policy does not observe it: {e}')
                elif first_error is None:
                    first_error = e
        if first_error is not None:
            raise first_error

    def _ready_devices_in_error(self) -> None:
        """Ask each device whose observation or privileged input of the same name carries a ``pimm.SignalError`` to be
        ready.

        Log the error of a device that does not repair. The next call finds its error and asks again.
        """
        for name, answer in list(self._repairs.items()):
            if not answer.done():
                continue
            del self._repairs[name]
            # rules-allow: swallowed-error — the device keeps its error, so the next call asks it again.
            try:
                answer.result()
            except Exception as e:
                logging.error(f'{name} is not ready after the harness asked: {e}')
        for name in self.ready.keys() - self._repairs.keys():
            if name in self._embodiment.observations:
                message = self.observations[name].read()
            elif name in self.privileged:
                message = self.privileged[name].read()
            else:
                continue
            if message is not None and isinstance(message.data, pimm.SignalError):
                logging.warning(f'{name} sends an error, so the harness asks it to be ready: {message.data}')
                self._repairs[name] = self.ready[name](None)

    def _prepare(self, should_stop: pimm.SignalReceiver, args: dict[str, Any]) -> pimm.Run[None]:
        """Prepare only the named devices and wait for them. Empty args leave every device as it is."""
        unknown = sorted(set(args) - set(self.prepare))
        if unknown:
            rig = self._embodiment.descriptor or 'this rig'
            raise ValueError(f'{unknown} is not something {rig} readies; it readies {sorted(self.prepare)}')
        yield from self._wait(should_stop, pimm.calls.all_of([self.prepare[name](arg) for name, arg in args.items()]))

    def _statics(self) -> dict[str, Any]:
        statics = self._embodiment.static_meta | self._static_meta | self.robot_meta_in.value | self._arm_statics()
        if opened := self._camera_statics():
            cameras = statics.get(CAMERAS, {})
            statics[CAMERAS] = cameras | {name: cameras.get(name, {}) | meta for name, meta in opened.items()}
        return statics

    def _camera_statics(self) -> dict[str, dict[str, Any]]:
        """The meta that each camera emitted at its last open, keyed by its image signal."""
        return {
            name: msg.data for name, receiver in self.camera_meta_in.items() if (msg := receiver.read()) is not None
        }

    def _arm_statics(self) -> dict[str, dict[str, Any]]:
        """The meta that each arm has emitted, in the shape ``Embodiment.arm_meta_sources`` states."""
        statics: dict[str, dict[str, Any]] = {}
        for joint_signal, receiver in self.arm_meta_in.items():
            if (msg := receiver.read()) is not None:
                merge_dicts(statics, {key: {joint_signal: value} for key, value in msg.data.items()})
        return statics

    @staticmethod
    def _recorded_policy_meta(
        own_meta: dict[str, Any], runtime_meta: dict[str, Any], statics: dict[str, Any]
    ) -> dict[str, Any]:
        """Include static telemetry only in the recording and spans, never in the policy's startup declarations."""
        merged = flatten_dict(statics) | deepcopy(flatten_dict(own_meta)) | flatten_dict(runtime_meta)
        return {f'{policy_keys.POLICY_META}.{k}': v for k, v in merged.items()}

    def _now_ns(self) -> int:
        assert self._clock is not None, 'the episode clock is available only inside run'
        return self._clock.now_ns()

    def _build_episode_meta(self, rollout: Rollout, policy_meta: dict[str, Any]) -> dict[str, Any]:
        task = rollout.task
        meta = self._statics()
        meta[eval_keys.UNIVERSE] = 'sim' if self._embodiment.simulated else 'real'
        meta[eval_keys.EMBODIMENT] = self._embodiment.descriptor
        charge = task.inference_charge if self._embodiment.simulated else InferenceCharge.WALL
        meta[eval_keys.INFERENCE_CHARGE] = charge.value
        if self._embodiment.simulated and rollout.max_real_time_factor is not None:
            meta[eval_keys.MAX_REAL_TIME_FACTOR] = rollout.max_real_time_factor
        if task.timeout_sec is not None:  # the recorder takes no nulls, and an unbounded episode has none
            meta[eval_keys.TIMEOUT] = task.timeout_sec
        meta.update(policy_meta)
        meta.update(task.meta)
        now_ns = self._now_ns()
        for name in self.privileged:
            # An error that the input still holds at the end counts until now.
            held_ns = now_ns - self._privileged_fault_since_ns.get(name, now_ns)
            meta[f'{policy_keys.PRIVILEGED_FAULTS}.{name}'] = self._privileged_faults.get(name, 0)
            meta[f'{policy_keys.PRIVILEGED_FAULT_NS}.{name}'] = self._privileged_fault_ns.get(name, 0) + held_ns
            meta[f'{policy_keys.PRIVILEGED_SAMPLES}.{name}'] = self._privileged_samples.get(name, 0)
        if self._instruction is not None:
            meta[keys.TASK] = self._instruction
        return meta

    @staticmethod
    def _record_io_span() -> AbstractContextManager[object]:
        return telemetry.span(telemetry_keys.SPAN_RECORD_IO, telemetry.Level.STEP)

    def _append(
        self,
        values: Mapping[str, Any],
        timestamps: pimm.Time,
        timing: Callable[[], AbstractContextManager[object]] = _record_io_span,
    ) -> None:
        if self._writer is None:
            return
        with timing():
            for name, value in values.items():
                self._writer.append(name, value, timestamps)
                self._recorded_signals.add(name)

    def _harness_coordinates(self, world_ns: int, wall_ns: int) -> dict[str, int]:
        """The harness's timelines of a sample that it reads, makes or sends at ``world_ns`` and ``wall_ns``."""
        return {HARNESS_WORLD: world_ns, HARNESS_WALL: wall_ns, HARNESS_STEP: self._step_number}

    def _record_time(self) -> pimm.Time:
        assert self._clock is not None, 'an episode records only inside run'
        emitted = emission_time(self._clock)
        return pimm.Time(**emitted, **self._harness_coordinates(emitted[EMITTED_WORLD], emitted[EMITTED_WALL]))

    def _record_instruction(self, instruction: str) -> None:
        """Record the instruction that the policy gets, at the harness's time, when it differs from the last one."""
        if self._writer is None or instruction == self._recorded_instruction:
            return
        self._append({eval_keys.INSTRUCTION: instruction}, self._record_time())
        self._recorded_instruction = instruction

    def _convert_and_record(
        self,
        name: str,
        message: pimm.Message,
        serializer: Serializer | None,
        step_ms: dict[str, float] | None = None,
        timing: Callable[[], AbstractContextManager[object]] = _record_io_span,
    ) -> dict[str, Any]:
        stamp = message.time
        if self._writer is not None and not message.updated:
            assert self._clock is not None, 'an episode records only inside run'
            # A held message arrived before this read, so it records at the read.
            stamp = emission_time(self._clock)
        started_ns = time.perf_counter_ns()
        value = serializer(message.data) if serializer is not None else message.data
        values = {
            full_name: entry.copy() if isinstance(entry, np.ndarray) else entry
            for full_name, entry in expand_suffixed(name, value)
            if entry is not None
        }
        if step_ms is not None:
            step_ms[telemetry_keys.ATTR_STEP_CONVERT_MS_PREFIX + name] = (time.perf_counter_ns() - started_ns) / 1e6
        if self._writer is not None:
            for signal in values:
                if signal.startswith(policy_keys.OUTPUT_PREFIX):
                    raise ValueError(f'Signal {signal!r} uses the reserved policy output prefix')
            world, wall = (RECEIVED_WORLD, RECEIVED_WALL) if RECEIVED_WORLD in stamp else (EMITTED_WORLD, EMITTED_WALL)
            timestamps = pimm.Time(**message.time, **self._harness_coordinates(stamp[world], stamp[wall]))
            self._append(values, timestamps, timing)
        return values

    def _number_camera_outputs(self, values: dict[str, Any]) -> None:
        """Give each image from one grab the same number. An independent port advances on its own."""
        self._camera_delivery += 1
        for image in tuple(values):
            if keys.camera_of(image) is None:
                continue
            delivery = keys.camera_delivery(image)
            if delivery in values:
                raise ValueError(f'The camera output {delivery!r} is reserved for the delivery number')
            values[delivery] = self._camera_delivery

    def _time_frame(
        self, name: str, stamps: pimm.Time, emitted_ns: int | None, step_ms: dict[str, float] | None
    ) -> None:
        """Count the driver time of camera frame ``name`` on the episode, once per frame. In a step, also put the two
        parts of the age of the frame into ``step_ms`` and count its wait on the episode.

        The wait from the hand-off ``emitted_ns`` to the read, before any conversion, is on the runtime clock. The
        driver's time from capture to hand-off is on the camera's clock, and is absent when the driver stamps no
        capture time.
        """
        driver_ms = None
        if CAPTURE_TIME in stamps and HANDOFF_TIME in stamps:
            driver_ms = (stamps[HANDOFF_TIME] - stamps[CAPTURE_TIME]) / 1e6
            self._telemetry.frame_driver(name, stamps[CAPTURE_TIME], driver_ms)
        if step_ms is None:
            return
        if emitted_ns is not None and self._clock is not None:
            wait_ms = (self._clock.now_ns() - emitted_ns) / 1e6
            step_ms[telemetry_keys.ATTR_STEP_FRAME_WAIT_MS_PREFIX + name] = wait_ms
            self._telemetry.frame_read(wait_ms)
        if driver_ms is not None:
            step_ms[telemetry_keys.ATTR_STEP_FRAME_DRIVER_MS_PREFIX + name] = driver_ms

    def _is_new_privileged_sample(self, name: str, message: pimm.Message) -> bool:
        if is_joint_request(name):
            # A manual or unrecorded command can reach the driver after the next recording starts.
            sent = message.time.get(COMMAND_EMITTED_WALL)
            return message.updated and sent is not None and sent > self._recording_started_wall_ns
        return message.updated or name not in self._read_privileged

    def _sample_privileged(
        self, name: str, message: pimm.Message, timing: Callable[[], AbstractContextManager[object]]
    ) -> None:
        """Record and count a new message of the privileged input ``name``, or count the error it carries and time how
        long it holds one."""
        first_read = message.updated or name not in self._read_privileged
        is_new_sample = self._is_new_privileged_sample(name, message)
        self._read_privileged.add(name)
        now_ns = self._now_ns()
        if isinstance(message.data, pimm.SignalError):
            self._privileged_fault_since_ns.setdefault(name, now_ns)
            if first_read:
                self._privileged_faults[name] = self._privileged_faults.get(name, 0) + 1
            return
        if (since_ns := self._privileged_fault_since_ns.pop(name, None)) is not None:
            self._privileged_fault_ns[name] = self._privileged_fault_ns.get(name, 0) + now_ns - since_ns
        if is_new_sample:
            is_frame = keys.camera_of(name) is not None and isinstance(message.data, NumpySMAdapter)
            serializer = Serializers.camera_images if is_frame else None
            if self._convert_and_record(name, message, serializer, timing=timing):
                self._privileged_samples[name] = self._privileged_samples.get(name, 0) + 1

    def _sample(
        self,
        step_ms: dict[str, float] | None = None,
        timing: Callable[[], AbstractContextManager[object]] = _record_io_span,
    ) -> None:
        """Read each observation, and record each new message. ``timing`` brackets each append to the recorder."""
        for name, obs in self._embodiment.observations.items():
            read_started_ns = time.perf_counter_ns()
            message = self.observations[name].read()
            if step_ms is not None:
                step_ms[telemetry_keys.ATTR_STEP_READ_MS_PREFIX + name] = (
                    time.perf_counter_ns() - read_started_ns
                ) / 1e6
            if message is None or isinstance(message.data, pimm.SignalError):
                error = message.data if message is not None else None
                self._obs_by_signal[name] = error
                if self._ending_fault is None and isinstance(error, DeviceFault) and error.kind in _ENDING_FAULTS:
                    self._ending_fault = error
            else:
                emitted_ns = message.time.get(EMITTED_WORLD if self._embodiment.simulated else EMITTED_WALL)
                if keys.is_camera(name):
                    self._time_frame(name, message.time, emitted_ns, step_ms)
                if message.updated or not isinstance(self._obs_by_signal.get(name), dict):
                    values = self._convert_and_record(name, message, obs.serializer, step_ms, timing)
                    received_ns = message.time.get(RECEIVED_WORLD if self._embodiment.simulated else RECEIVED_WALL)
                    if emitted_ns is not None or received_ns is not None:
                        values = {key: Sample(value, emitted_ns, received_ns) for key, value in values.items()}
                    if keys.camera_of(name) is not None:
                        self._number_camera_outputs(values)
                    self._obs_by_signal[name] = values
        if self._writer is not None:
            for name, receiver in self.privileged.items():
                if (message := receiver.read()) is not None:
                    self._sample_privileged(name, message, timing)

    def read_obs(self, withheld_poses: frozenset[str], step_ms: dict[str, float]) -> Obs | None:
        """Read sensors, reusing each signal's serialized fields until a new message arrives. Leave out every pose
        in ``withheld_poses``. Timestamped signal fields are ``Sample`` instances. The task, statics and camera
        delivery numbers remain plain values.

        Copy updated arrays because devices may reuse their buffers while inference still reads them.
        Return ``None`` if a required signal has no message, or after the episode read a fault of ``_ENDING_FAULTS``.
        Raise the ``pimm.SignalError`` a signal carries, and ``ValueError`` when two observations give one key.
        Conversion errors propagate.
        Put each signal's read and conversion durations into ``step_ms``.
        Record the latest instruction for this episode when a returned observation uses it for the first time.
        Add the workspace box of each arm that holds one, keyed by its joint signal. It is not a recorded signal.
        Add the meta of each observed camera of the statics under its camera meta key (``keys.camera_meta_of``). It is
        not a recorded signal either.
        """
        if (instruction := pimm.value_updated(self.instruction)) is not None:
            self._instruction = instruction
        self._sample(step_ms)
        if self._ending_fault is not None:
            return None
        inputs: dict[str, Any] = {}
        complete = True
        for name, values in self._obs_by_signal.items():
            if isinstance(values, pimm.SignalError):
                # Repeated raises of a cached error must not accumulate traceback frames.
                raise values.with_traceback(None)
            if values is None:
                complete = False
            elif shared := sorted(inputs.keys() & values.keys()):
                raise ValueError(f'The observation {name} gives the keys {shared}, and another observation gives them')
            else:
                inputs.update(values)
        if not complete:
            return None
        for name in withheld_poses:
            inputs.pop(name, None)
        if self._instruction is not None:
            inputs[keys.TASK] = self._instruction
            self._record_instruction(self._instruction)
        inputs[keys.DESCRIPTOR] = self._embodiment.descriptor
        if (bounds := self._arm_statics().get(WORKSPACE_BOUNDS)) is not None:
            inputs[WORKSPACE_BOUNDS] = bounds
        for image, meta in self._statics().get(CAMERAS, {}).items():
            if image in self._embodiment.observations:
                inputs[keys.camera_meta_of(image)] = meta
        return frozen_view(inputs)

    def _signal_ages(self, obs: Obs, step_ms: dict[str, float]) -> None:
        """Read stamps from the deliveries, without evaluating lazy observation fields."""
        now_ns = obs[OBS.TIME_NS]
        for fields in self._obs_by_signal.values():
            if not isinstance(fields, dict):
                continue
            for name, field in fields.items():
                if isinstance(field, Sample) and field.emitted_ns is not None and name in obs:
                    step_ms[telemetry_keys.ATTR_SIGNAL_AGE_MS_PREFIX + name] = (now_ns - field.emitted_ns) / 1e6

    def _step(
        self,
        withheld_poses: frozenset[str],
        stated_poses: frozenset[str],
        needs: Needs,
        runtime: Executor,
        policy_run: PolicyRun,
        due_ns: int | None,
        gc_steps: _GcSteps,
    ) -> int | _PolicyEnded | None:
        """Read sensors, call the policy, emit commands, and return its clamped next wake-up time. Return a
        ``_PolicyEnded`` when the policy run returns, and ``None`` without an observation, as after an e-stop.

        ``due_ns`` is the wake-up time the previous step returned, or ``None`` for the first step. The step span
        records the step's durations, and the garbage-collection time before and inside the step. A pose command on a
        channel whose pose is not in ``stated_poses`` fails the step. A first observation that does not give ``needs``
        fails the step before the policy gets it.
        """
        step_ms: dict[str, float] = {}
        with telemetry.span(telemetry_keys.SPAN_HARNESS_STEP, telemetry.Level.STEP) as span, gc_steps.step(span):
            self._record_wait.stamp(step_ms)
            try:
                if due_ns is not None and (now_ns := self._now_ns()) >= due_ns:
                    step_ms[telemetry_keys.ATTR_STEP_LATE_MS] = late_ms = (now_ns - due_ns) / 1e6
                    self._telemetry.late_step(late_ms)
                observe_started_ns = time.perf_counter_ns()
                obs = self.read_obs(withheld_poses, step_ms)
                policy_started_ns = time.perf_counter_ns()
                step_ms[telemetry_keys.ATTR_STEP_OBSERVE_MS] = (policy_started_ns - observe_started_ns) / 1e6
                if obs is None:
                    return None
                obs = OverlayMapping(obs, add=runtime.start_tick())
                if due_ns is None:
                    check(needs, obs.keys(), helpers=())
                started_at_ns = obs[OBS.TIME_NS]
                if span.is_recording():
                    self._signal_ages(obs, step_ms)
                try:
                    step = policy_run.send(obs)
                except StopIteration as end:
                    return _PolicyEnded(policy_end(end), self._now_ns())
                finally:
                    step_ms[telemetry_keys.ATTR_STEP_POLICY_MS] = (time.perf_counter_ns() - policy_started_ns) / 1e6
                assert step is not None, 'a policy must yield a Step for each observation'
                if unknown := sorted(step.commands.keys() - self._embodiment.commands.keys()):
                    raise PolicyCommandError(
                        f'The step names {unknown}, and the embodiment takes only {sorted(self._embodiment.commands)}'
                    )
                refuse_unstated_pose_commands(step.commands, stated_poses)
                if nested := sorted(name for name, value in step.outputs.items() if isinstance(value, Mapping)):
                    raise ValueError(f'The step gives the outputs {nested} as mappings, and an output must be plain')
                if logged := sorted(
                    name for name in step.outputs if name == policy_keys.LOG or name.startswith(f'{policy_keys.LOG}.')
                ):
                    raise ValueError(f'The step gives the outputs {logged}, and the policy log owns {policy_keys.LOG}')
                emit_started_ns = time.perf_counter_ns()
                self._telemetry.step()
                output_time = self._record_time() if self._writer is not None and step.outputs else None
                messages = {name: self.commands[name].emit(value) for name, value in step.commands.items()}
                step_ms[telemetry_keys.ATTR_STEP_EMIT_MS] = (time.perf_counter_ns() - emit_started_ns) / 1e6
                if self._writer is not None:
                    if output_time is not None:
                        # The policy can write into its output arrays after the step.
                        outputs = {
                            f'{policy_keys.OUTPUT_PREFIX}{k}': v.copy() if isinstance(v, np.ndarray) else v
                            for k, v in step.outputs.items()
                        }
                        self._append(outputs, output_time)
                    for name, message in messages.items():
                        self._convert_and_record(name, message, self._embodiment.commands[name].serializer)
                self._step_number += 1
            finally:
                if span.is_recording():
                    telemetry.set_attrs(span, **step_ms)
        return next_wake_ns(started_at_ns, step.resume_at_ns)

    @staticmethod
    def _trial_terminal(
        done: pimm.Message[dict] | None, ended: _PolicyEnded | None, now_ns: int, deadline_ns: int | None, timeline: str
    ) -> dict[str, Any] | None:
        """A done signal or a policy end after the deadline counts as a timeout, not a success.

        The env's ``done`` is its ground truth, so it ends the episode in place of a policy end of the same iteration.
        """
        if done is not None and (
            outside := sorted(name for name in done.data if not name.startswith(f'{eval_keys.NAMESPACE}.'))
        ):
            raise ValueError(f'The done payload names {outside}, which are not under {eval_keys.NAMESPACE!r}')
        if done is not None and done.data and (deadline_ns is None or done.time[timeline] <= deadline_ns):
            return {**done.data, eval_keys.TERMINATED: True}
        if ended is not None and (deadline_ns is None or ended.time_ns <= deadline_ns):
            return {
                eval_keys.ENDED_BY: eval_keys.EndedBy.POLICY,
                eval_keys.POLICY_END: ended.end.value,
                eval_keys.TERMINATED: True,
            }
        if deadline_ns is not None and now_ns >= deadline_ns:
            return {eval_keys.TERMINATED: False}
        return None

    def _wait_for_next_tick(self, runtime: Executor, resume_at_ns: int) -> pimm.Run[tuple[Answer[Any], ...]]:
        """Return completions before advancing time; otherwise follow simulator ticks or poll real time.

        Shutdown is checked between episode iterations. Pending inference may delay shutdown;
        this wait intentionally does not poll should_stop. KeyboardInterrupt propagates through normal cleanup.
        """
        while True:
            result = runtime.wait(timeout_sec=POLL_PERIOD_SEC)
            match result.status:
                case WaitStatus.ANSWERS_READY:
                    return result.completed
                case WaitStatus.CAN_ADVANCE:
                    break
                case WaitStatus.TIMED_OUT:
                    continue
        # A positive real-time sleep gives this loop its own wake-up, independent of other loops' timers.
        delay_ns = max(1, resume_at_ns - self._now_ns())
        if runtime.has_pending:
            delay_ns = min(delay_ns, round(MIN_POLL_PERIOD_SEC * 1e9))
        yield self._yield(delay_ns / 1e9)
        runtime.hold_pace()
        return runtime.take_completed()

    @contextmanager
    def _recording(self, dataset_writer: DatasetWriter | None) -> Iterator[None]:
        try:
            with ExitStack() as stack:
                if dataset_writer is not None:
                    with telemetry.span(telemetry_keys.SPAN_RECORD_IO):
                        dataset = stack.enter_context(dataset_writer)
                        writer = dataset.new_episode()
                        self._writer = writer.__enter__()
                        stack.push(telemetry.traced(telemetry_keys.SPAN_RECORD_IO)(writer.__exit__))
                        self._recording_started_wall_ns = self._record_time()[EMITTED_WALL]
                yield
        finally:
            self._writer = None
            self._recorded_signals.clear()
            self._read_privileged.clear()
            self._privileged_faults.clear()
            self._privileged_fault_ns.clear()
            self._privileged_samples.clear()
            self._privileged_fault_since_ns.clear()
            self._obs_by_signal.clear()
            self._ending_fault = None
            self._recorded_instruction = None
            self._step_number = 0
            self._record_wait = _RecordWait()

    def _drain_log(self, log: EpisodeLog | None, budget_ns: int | None) -> None:
        """Move the values of ``log`` into the recording for ``budget_ns`` at most, or all of them for ``None``."""
        if log is None or self._writer is None or not log:
            return
        with self._record_io_span():
            log.drain(self._append_logged, budget_ns)

    def _append_logged(self, series: str, value: Any, timestamps: pimm.Time) -> None:
        assert self._writer is not None, 'the log drains only into an open recording'
        signal = f'{policy_keys.LOG_PREFIX}{series}'
        self._writer.append(signal, value, timestamps)
        self._recorded_signals.add(signal)

    def _finish_log(self, log: EpisodeLog | None) -> dict[str, Any]:
        """Close ``log``, move all its values into the recording, and return its static items."""
        if log is None:
            return {}
        log.close()
        self._drain_log(log, None)
        return {
            # The version of the names and timelines of the policy log in a recording.
            f'{policy_keys.LOG_META}.{policy_keys.LOG_VERSION}': 1,
            f'{policy_keys.LOG_META}.{policy_keys.LOG_DROPPED}': log.dropped,
            f'{policy_keys.LOG_META}.{policy_keys.LOG_REJECTED}': log.rejected,
        }

    def _rollout(
        self,
        should_stop: pimm.SignalReceiver,
        withheld_poses: frozenset[str],
        stated_poses: frozenset[str],
        needs: Needs,
        runtime: Executor,
        policy_run: PolicyRun,
        deadline_ns: int | None,
        gc_steps: _GcSteps,
        log: EpisodeLog | None,
    ) -> pimm.Run[dict[str, Any] | None]:
        payload = None
        resume_at_ns = None
        ended = None
        sample_at_ns = self._now_ns()
        completed = ()
        while not should_stop.value and payload is None:
            sampled_ns = self._now_ns()
            if completed or resume_at_ns is None or sampled_ns >= resume_at_ns:
                with telemetry.records_to(log):
                    stepped = self._step(
                        withheld_poses, stated_poses, needs, runtime, policy_run, resume_at_ns, gc_steps
                    )
                if isinstance(stepped, _PolicyEnded):
                    ended = stepped
                else:
                    resume_at_ns = stepped
                sample_at_ns = sampled_ns + self._recording_period_ns
            elif self._writer is not None and sampled_ns >= sample_at_ns:
                # The summed wait goes on the next step span, so it is timed only while step spans record.
                self._sample(
                    timing=self._record_wait.timing if telemetry.enabled(telemetry.Level.STEP) else self._record_io_span
                )
                sample_at_ns = sampled_ns + self._recording_period_ns
            self._drain_log(log, LOG_DRAIN_BUDGET_NS)
            if self._ending_fault is not None:
                break
            # No complete observation yet: read the sensors again after one poll period.
            wake_at_ns = self._now_ns() + round(POLL_PERIOD_SEC * 1e9) if resume_at_ns is None else resume_at_ns
            if ended is not None:
                wake_at_ns = ended.time_ns
            if self._writer is not None:
                wake_at_ns = min(wake_at_ns, sample_at_ns)
            if deadline_ns is not None:
                wake_at_ns = min(wake_at_ns, deadline_ns)
            completed = yield from self._wait_for_next_tick(runtime, wake_at_ns)
            if call := next(self.perform_task.incoming(), None):
                call.set_exception(RuntimeError('An episode is already running'))
            pimm.read_updated(self.manual_command)
            payload = self._trial_terminal(
                pimm.read_updated(self.done),
                ended,
                self._now_ns(),
                deadline_ns,
                EMITTED_WORLD if self._embodiment.simulated else EMITTED_WALL,
            )
        self._sample()
        if (fault := self._ending_fault) is not None:
            logging.warning(f'A {fault.kind.value} fault ends the episode: {fault}')
            payload = dict(_ENDING_FAULTS[fault.kind])
        return payload

    def _pose_signals(self) -> frozenset[str]:
        """Every pose signal of the rig."""
        # The embodiment lists every pose its serializers write; an arm with no model states none of them.
        return frozenset(self._embodiment.static_meta.get(eval_keys.POSE_SIGNALS, ())).union(ee_frames(self._statics()))

    def _run_episode(
        self, clock: pimm.Clock, should_stop: pimm.SignalReceiver, rollout: Rollout
    ) -> pimm.Run[dict[str, Any] | None]:
        """Prepare, run and record the episode, and return the rig, except after an ending fault. Return None when
        stopped without a terminal payload."""
        task = rollout.task
        self._telemetry.begin(task.meta)
        # Name the policy before the reset, so that an episode that ends in its reset still names it.
        self._telemetry.describe_policy(lambda: self._recorded_policy_meta(rollout.policy.meta(), {}, {}))
        with telemetry.span(telemetry_keys.SPAN_RESET):
            yield from self._prepare(should_stop, task.prepare_args)
        if should_stop.value:
            return None
        # A done signal that came before the episode starts, such as a key press while the scene was set, must not
        # end it. A goal that came while the scene was set stays, so the policy gets it from the first observation.
        pimm.read_updated(self.done)

        log = None
        if rollout.writer is not None:
            log = EpisodeLog(self._record_time)
        elif telemetry.enabled():
            log = EpisodeLog()
        runtime = Executor(
            clock.now_ns,
            simulated=self._embodiment.simulated,
            charge=task.inference_charge,
            max_real_time_factor=rollout.max_real_time_factor,
        )

        @cache
        def final_policy_meta() -> dict[str, Any]:
            """The recording and the episode span share one snapshot, even if a worker reports later."""
            return self._recorded_policy_meta(
                rollout.policy.meta(), runtime.metadata_snapshot(), log.statics if log is not None else {}
            )

        # Start the policy in the scope, so that the calls it submits before its first step count too.
        with self._telemetry.counting_encodes():
            policy_run = None
            try:
                with cancel_opening_if(rollout.cancelled), telemetry.records_to(log):
                    policy_run = rollout.policy.run(runtime)
                    next(policy_run)
                stated_poses = stated_pose_signals(policy_frames(rollout.policy, runtime), ee_frames(self._statics()))
                withheld_poses = self._pose_signals() - stated_poses
                needs = policy_needs(rollout.policy, runtime)
                deadline_ns = clock.now_ns() + round(task.timeout_sec * 1e9) if task.timeout_sec is not None else None
                self.deadline_ns.emit(deadline_ns)
                self._telemetry.start_rollout(clock.now())
                gc_steps = _GcSteps(self._gc)
                try:
                    with self._recording(rollout.writer):
                        payload = yield from self._rollout(
                            should_stop,
                            withheld_poses,
                            stated_poses,
                            needs,
                            runtime,
                            policy_run,
                            deadline_ns,
                            gc_steps,
                            log,
                        )
                        ended_by_fault = self._ending_fault is not None
                        if self._writer is not None:
                            log_meta = self._finish_log(log)
                            static = only_keep_written_signals(
                                self._build_episode_meta(rollout, final_policy_meta()) | log_meta | (payload or {}),
                                self._recorded_signals,
                            )
                            for name, value in static.items():
                                self._writer.set_static(name, value)
                finally:
                    self.deadline_ns.emit(None)
            finally:
                if log is not None:
                    log.close()
                # Write the server's metadata before cleanup, so that a cleanup failure keeps it on the span.
                self._telemetry.describe_policy(final_policy_meta)
                # Cleanup stops at the first error. Later resources may remain open; do not add nested
                # finally blocks to guarantee their closure.
                logging.info('Closing the policy runtime')
                runtime.close()
                logging.info('Policy runtime closed')
                if policy_run is not None:
                    logging.info('Closing the policy')
                    with telemetry.records_to(log):
                        policy_run.close()
                    logging.info('Policy closed')

        self._telemetry.end(clock.now())
        # After an e-stop, a person can be in reach of the arm, and the move back would move it with no request. After
        # an overheat, the move back would drive a motor that is too hot.
        if payload is not None and not ended_by_fault:
            back_args = {k: v for k, v in task.prepare_args.items() if k != eval_keys.SCENE}
            # rules-allow: swallowed-error — the move back is cleanup, and the recording is already complete.
            try:
                yield from self._prepare(should_stop, back_args)
            except Exception as exc:
                logging.error(f'The rig failed to go back after the episode: {exc}')
        return payload

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> pimm.Run[None]:
        self._clock = clock
        for emitter in self.commands.values():
            # A command without a device receiver still needs the world's emission timestamps.
            emitter._clock = clock
        # Episode spans must end before leaving the scope that closes the telemetry provider.
        with telemetry.bind_from_env(telemetry_keys.HARNESS_PROCESS), ExitStack() as gc_scope:
            if telemetry.enabled(telemetry.Level.STEP):
                gc_scope.enter_context(self._gc.counting())
            while not should_stop.value:
                call = next(self.perform_task.incoming(), None)
                manual = pimm.value_updated(self.manual_command)
                # An idle done signal must not terminate the next episode.
                pimm.read_updated(self.done)
                if call is not None:
                    payload = None
                    failure: BaseException = pimm.calls.HandlerStopped()
                    # rules-allow: swallowed-error — the answer carries the error; the caller decides if the run ends
                    try:
                        self.between_episodes.emit(False)
                        yield from self._ready_devices(should_stop)
                        payload = yield from self._run_episode(clock, should_stop, call.request)
                    except Exception as exc:
                        failure = exc
                    finally:
                        self._instruction = None
                        pimm.read_updated(self.instruction)
                        self.between_episodes.emit(True)
                        self._telemetry.end(clock.now(), partial=True)
                        if payload is None:
                            call.set_exception(failure)
                    if payload is not None:
                        call.set_result(payload)
                elif manual is not None:
                    for name, value in manual.items():
                        self.commands[name].emit(value)
                if not should_stop.value:
                    self._ready_devices_in_error()
                    yield self._yield()
