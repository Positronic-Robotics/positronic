"""Wall-clock telemetry sidecars for ``positronic eval run --timing``.

A sim eval runs on a virtual clock, so the virtual time a rollout advances says nothing about the real
compute it cost. This module captures that operational signal — nested wall-clock spans and a free-running
machine-load sampler (CPU, memory, GPU) — as sidecar files next to the recorded dataset, never mixed into it.
The dataset records the robot's world; these files describe the machinery around it, in wall time.

The mechanism is domain-blind: it knows spans, anchors and files, and nothing about episodes, passes or
inference. A long-running span's lifecycle belongs to whoever owns that phase — the harness opens and closes
the rollout's span, the eval CLI the pass's.

That splits the contract literals by **who writes the bytes they name**. This module owns the names of what it
writes itself: the machine-load sample's fields, the sidecar suffixes, the telemetry subdirectory. The span
names and attribute keys are written by eval-domain code THROUGH the span helpers, which pass them opaquely
and never match on them, so they live in ``positronic.telemetry_keys`` — holding them here would mean knowing
what an episode is.

Storage is one set of files per process under ``<out_dir>/telemetry/``: ``<process>.spans.jsonl``
(OTLP/JSON-lines spans, whose resource block carries the process identity) and ``<process>.stats.jsonl`` (one
machine-load sample per line). The env server writes its own set; nothing rides over the wire.

Use ``append`` for event series and ``set_static`` for the latest value. A ``scope`` names both and labels spans.
For wall-clock profiling use ``with telemetry.span('reset'):`` or ``@telemetry.instrument(profile=...)``.
Spans need no caller-side check: without an exporter or a ``timings_to`` sink they emit nothing.

Each span has a ``Level``, and a bound process records the spans at or below its active level. A span above it
returns a shared inert span: it builds no attributes and queues nothing for export.
The pass-level report is an offline reduce over the raw files (``positronic.cli.eval.timing_report``).

An instrumented call site needs only the OTel API, a default dependency, for the no-op span surface. The
``telemetry`` extra adds the OTel SDK and pynvml; ``bind`` and ``StatsSampler`` raise without it, and a
recording run warns.
"""

import enum
import functools
import inspect
import io
import json
import logging
import os
import re
import socket
import threading
import time
import uuid
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, NamedTuple, ParamSpec, Protocol, TypeVar, cast

import pyarrow as pa
from opentelemetry import trace as otel
from opentelemetry.context import Context
from opentelemetry.trace import Span

# The resource-block attribute keys are defined by the stdlib-only env-server writer — the isolated env
# interpreter cannot import positronic, so the constrained side owns the names and this one follows them.
from positronic.simulator.env_server.telemetry import (
    ATTR_HOST_NAME,
    ATTR_PROCESS_NAME,
    ATTR_PROCESS_PID,
    ATTR_RUN_ID,
    ENV_RUN_ID,
    ENV_TELEMETRY_DIR,
    SPANS_SUFFIX,
)

if TYPE_CHECKING:
    import psutil
    import pynvml
    from opentelemetry.sdk.trace import TracerProvider

logger = logging.getLogger(__name__)

_SCOPE = 'positronic'

_MISSING_EXTRA = (
    'span recording needs the telemetry extra: `uv sync --extra telemetry` (or `pip install positronic[telemetry]`)'
)

# The subdirectory under a run's output dir where every process's sidecars live. The eval CLI writer, a
# launched env server (via the env-var it is handed) and the offline reduce all resolve to this same dir.
TELEMETRY_SUBDIR = 'telemetry'
# The level that a bound process records at, by its name in lower case. A process that a run spawns inherits it.
ENV_TELEMETRY_LEVEL = 'POSITRONIC_TELEMETRY_LEVEL'
# The attribute count that a recorded span keeps.
SPAN_ATTRIBUTE_LIMIT = 1024
# A span file compressed as one zstd frame.
COMPRESSED_SPANS_SUFFIX = f'{SPANS_SUFFIX}.zst'

# The machine-load sample's field names, and the suffix of the file holding one such sample per line. Owned
# here because ``StatsSampler`` writes them; the reduce, their only reader, imports them.
STATS_SUFFIX = '.stats.jsonl'
STAT_T_NS = 't_ns'
STAT_CPU_SYS_PCT = 'cpu_sys_pct'
STAT_IOWAIT_PCT = 'iowait_pct'
STAT_MEM_SYS_USED_B = 'mem_sys_used_b'
STAT_CPU_PROC_PCT = 'cpu_proc_pct'
STAT_RSS_PROC_B = 'rss_proc_b'
STAT_GPU_COUNT = 'gpu_count'
STAT_GPUS = 'gpus'
STAT_PROCS = 'procs'

# The fields of one ``STAT_PROCS`` entry: one process of the sampled tree.
PROC_NAME = 'name'
PROC_PID = 'pid'
PROC_CPU_PCT = 'cpu_pct'
PROC_RSS_B = 'rss_b'

# The per-device fields of one ``STAT_GPUS`` entry.
GPU_INDEX = 'i'
GPU_UTIL_PCT = 'util_pct'
GPU_MEM_USED_B = 'mem_used_b'
GPU_MEM_TOTAL_B = 'mem_total_b'
GPU_POWER_W = 'power_w'
GPU_PROC_MEM_B = 'proc_mem_b'
GPU_PROC_UTIL_PCT = 'proc_util_pct'


class Level(enum.IntEnum):
    """How often a span opens. A bound process records each span whose level is at or below its active level.

    ``CALL`` records the spans of a pass, an episode, a reset and a policy call: a few spans for each call.
    ``STEP`` adds the spans of each control step, of each processor in it and of each device command: hundreds of
    spans each second on a real robot. The environment variable ``POSITRONIC_TELEMETRY_LEVEL`` holds the name in
    lower case, ``call`` or ``step``.
    """

    CALL = 1
    STEP = 2


def level_from_env(default: Level) -> Level:
    """The level that ``POSITRONIC_TELEMETRY_LEVEL`` names, or ``default`` when it is unset or empty."""
    name = os.environ.get(ENV_TELEMETRY_LEVEL, '')
    if not name:
        return default
    try:
        return Level[name.upper()]
    except KeyError:
        names = ', '.join(level.name.lower() for level in Level)
        raise ValueError(f'{ENV_TELEMETRY_LEVEL}={name!r} names no telemetry level; use one of: {names}') from None


# The bound provider is process-global; the anchor stack is per-context. An anchor is a long-running span its
# owner holds open (a pass, a rollout).
#
# - A span opened while no span of the bound trace is active parents to the innermost anchor.
# - A span opened inside another parents to that one.
# - With nothing anchored, a span roots.
# - A copied context carries the anchors it was copied with; a push or pop after the copy does not reach it.
# - The stack stands in for OTel's ambient context, which does not survive the scheduler's generator hops.
_provider: 'TracerProvider | None' = None
# The level of the bound provider. Unbound, a timing sink gets every span.
_level = Level.STEP
_anchors: ContextVar[tuple[Span, ...]] = ContextVar('positronic_telemetry_anchors', default=())
_active_spans: ContextVar[tuple[tuple[str, Span], ...]] = ContextVar('positronic_active_spans', default=())


# The unbound fallback is a PRIVATE no-op, never ``otel.get_tracer``: a host application embedding this code
# may have configured OTel's global provider, and an untimed run must not export spans through it.
_NOOP_TRACER = otel.NoOpTracer()

# The load of a Tegra integrated GPU (a Jetson), in tenths of a percent, at its path on an Orin. Other Jetson models
# put the file elsewhere, so `StatsSampler` takes the path as an argument.
TEGRA_GPU_LOAD_PATH = Path('/sys/devices/platform/gpu.0/load')

# NVML's uint64 "value not available" sentinel. On a driver that cannot attribute a process's GPU memory, the
# query succeeds and pynvml surfaces this raw value in ``usedGpuMemory`` rather than ``None``.
_NVML_VALUE_NOT_AVAILABLE = 2**64 - 1


def _tracer() -> otel.Tracer:
    """The bound provider's tracer while a run is timed, else a private no-op tracer."""
    return _provider.get_tracer(_SCOPE) if _provider is not None else _NOOP_TRACER


def spans_path(out_dir: Path | str, process: str) -> Path:
    """Where ``process`` writes its span sidecar under a run's output dir."""
    return Path(out_dir) / TELEMETRY_SUBDIR / f'{process}{SPANS_SUFFIX}'


def stats_path(out_dir: Path | str, process: str) -> Path:
    """Where ``process`` writes its machine-load sidecar under a run's output dir."""
    return Path(out_dir) / TELEMETRY_SUBDIR / f'{process}{STATS_SUFFIX}'


def _attr_value(value: Any) -> Any:
    """One span-attribute value coerced to what OTel accepts: a flat scalar or a homogeneous scalar list.
    Anything nested is JSON-encoded, so a call site can pass a trial param value without a shape check."""
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        items = list(value)
        # OTel drops an array whose elements disagree in type, so a mixed sequence goes the JSON route: the
        # value survives as text rather than the attribute vanishing from the span.
        scalars = all(isinstance(item, (bool, int, float, str)) for item in items)
        if scalars and len({type(item) for item in items}) <= 1:
            return items
    return json.dumps(value)


def _encode_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
    return {key: _attr_value(value) for key, value in attrs.items()}


@contextmanager
def _bind_to(path: Path, process: str, run_id: str, level: Level) -> Generator['TracerProvider', None, None]:
    """Provider lifecycle for one process's telemetry: stream the spans up to ``level`` to ``path`` under a
    resource block carrying this process's identity, and register the provider so ``span`` records. The batch
    processor is flushed and shut down on exit — an abrupt exit would otherwise lose its queued tail."""
    global _provider, _level
    try:  # the OTel SDK and its file exporter ship in the optional `telemetry` extra
        from opentelemetry.exporter.otlp.json.file import FileSpanExporter  # noqa: PLC0415
        from opentelemetry.sdk.resources import Resource  # noqa: PLC0415
        from opentelemetry.sdk.trace import SpanLimits, TracerProvider  # noqa: PLC0415
        from opentelemetry.sdk.trace.export import BatchSpanProcessor  # noqa: PLC0415
        from opentelemetry.sdk.trace.sampling import ALWAYS_ON  # noqa: PLC0415
    except ImportError as error:
        raise RuntimeError(_MISSING_EXTRA) from error
    path.parent.mkdir(parents=True, exist_ok=True)
    resource = Resource.create({
        ATTR_RUN_ID: run_id,
        ATTR_PROCESS_NAME: process,
        ATTR_PROCESS_PID: os.getpid(),
        ATTR_HOST_NAME: socket.gethostname(),
    })
    # Sample every span. Left to its default the SDK reads OTEL_TRACES_SAMPLER, so a host application's
    # `always_off` or ratio setting would silence this provider too — the sidecar comes back empty or partial
    # and the report reads a timed run as untimed. What this provider records goes to its own file and nowhere
    # else, so there is nothing for a sampling budget to protect.
    # At its full count a span evicts its oldest attribute for each new one, with no error. The SDK default of 128 is
    # too small for an `episode` span: it carries each trial parameter, each scalar of the policy metadata, and three
    # values for each process of the tree.
    limits = SpanLimits(max_span_attributes=SPAN_ATTRIBUTE_LIMIT)
    provider = TracerProvider(resource=resource, sampler=ALWAYS_ON, span_limits=limits)

    # A killed predecessor can leave a truncated final line; seal it so the appending exporter starts a fresh
    # line — otherwise read_spans merges the first new record into the fragment and skips both.
    _seal_truncated_line(path)
    provider.add_span_processor(BatchSpanProcessor(FileSpanExporter(path)))
    logger.info('telemetry: recording the spans up to the %s level to %s', level.name.lower(), path)
    _provider, _level = provider, level
    try:
        yield provider
    finally:
        provider.force_flush()
        provider.shutdown()
        _provider, _level = None, Level.STEP


@contextmanager
def bind(
    out_dir: Path | str, process: str, run_id: str, level: Level | None = None
) -> Generator['TracerProvider', None, None]:
    """``_bind_to`` for a run's output directory, which holds the spans at ``<process>.spans.jsonl``.

    A caller of ``bind`` asked for telemetry, so ``level`` defaults to the environment's level, else ``STEP``.
    """
    level = level if level is not None else level_from_env(Level.STEP)
    with _bind_to(spans_path(out_dir, process), process, run_id, level) as provider:
        yield provider


@contextmanager
def bind_from_env(process: str) -> Iterator[None]:
    """Bind ``process``'s sidecar from the telemetry environment, for a binary that is not the eval CLI.

    The directory turns recording on, and ``process`` names the file, as it does for the env server. This
    mints a run id when the environment sets none. Every record holds the run id in its resource block, and
    the reduce keys an episode by it. Two runs that share one file therefore stay apart.

    The level is the environment's level, else ``CALL``: a run that records episodes writes this sidecar
    whether or not its user asked for timing, so it pays for the spans of each step only on request. A level
    name that is not valid raises.

    Inert while the directory is unset, while a provider is already bound, and where the sidecar refuses to
    open: a run this fails on still delivers its episodes. ``bind`` serves a caller that asked for telemetry
    and still raises.
    """
    directory = os.environ.get(ENV_TELEMETRY_DIR)
    if directory is None or _provider is not None:
        yield
        return
    level = level_from_env(Level.CALL)
    run_id = os.environ.get(ENV_RUN_ID) or uuid.uuid4().hex
    path = Path(directory) / f'{process}{SPANS_SUFFIX}'
    with ExitStack() as opened:
        try:
            opened.enter_context(_bind_to(path, process, run_id, level))
        except Exception as error:
            # rules-allow: swallowed-error — the warning IS the report; there is no caller to raise to that
            # would not also lose the episodes.
            logger.warning('recording no telemetry: the sidecar %s did not open: %s', path, error)
        yield


@contextmanager
def one_run_id() -> Iterator[None]:
    """Hold one run id in the environment while the block runs, so this process and each process it spawns bind
    under the same id. A non-empty run id set before the block is kept. The environment is restored on exit."""
    previous = os.environ.get(ENV_RUN_ID)
    if not previous:
        os.environ[ENV_RUN_ID] = uuid.uuid4().hex
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(ENV_RUN_ID, None)
        else:
            os.environ[ENV_RUN_ID] = previous


def force_flush() -> None:
    """Flush the batch processor's queue so a crash after this point loses no already-ended span; the owner of
    a long-running span flushes as it closes, so a later crash loses at most that span's tail. Inert while
    unbound."""
    if _provider is not None:
        _provider.force_flush()


ATTR_SCOPE = 'scope'
_scope: ContextVar[str] = ContextVar('positronic_telemetry_scope', default='')


def _scoped_name(name: str) -> str:
    parent = _scope.get()
    return f'{parent}.{name}' if parent else name


@contextmanager
def scope(name: str | None) -> Iterator[None]:
    """Prefix recordings and label spans with the current path. ``None`` starts at the root."""
    token = _scope.set('' if name is None else _scoped_name(name))
    try:
        yield
    finally:
        _scope.reset(token)


class Recorder(Protocol):
    """Destination for scoped series and static values. Submitted workers may write concurrently."""

    def append(self, name: str, value: Any, *, lossless: bool = False) -> None:
        """Record a sample. A lossless series must be written in full or fail the recording."""
        ...

    def set_static(self, name: str, value: Any) -> None: ...


_recorder: ContextVar[Recorder | None] = ContextVar('positronic_recorder', default=None)


@contextmanager
def records_to(recorder: Recorder | None) -> Iterator[None]:
    """Send records to ``recorder`` in this context and its copies. ``None`` disables recording."""
    token = _recorder.set(recorder)
    try:
        yield
    finally:
        _recorder.reset(token)


def append(name: str, value: Any, *, lossless: bool = False) -> None:
    """Append to a scoped series. Without a series recorder this does nothing, even for lossless series.

    Use ``lossless=True`` on every sample of a series that the recording must not drop. Writing it can
    delay the control loop. A value the recorder cannot write fails the recording.
    """
    recorder = _recorder.get()
    if recorder is None:
        return
    if lossless:
        recorder.append(_scoped_name(name), value, lossless=True)
    else:
        recorder.append(_scoped_name(name), value)


def set_static(name: str, value: Any) -> None:
    """Keep the latest scoped value without a timestamp. Do not mutate it after publishing."""
    recorder = _recorder.get()
    if recorder is not None:
        recorder.set_static(_scoped_name(name), value)


def push_anchor(anchor: Span) -> None:
    """Make ``anchor`` the innermost anchor: spans opened outside it from now on parent to it."""
    _anchors.set((*_anchors.get(), anchor))


def pop_anchor(anchor: Span) -> None:
    """Drop ``anchor`` from the stack, wherever in it it sits — a failure path can close anchors out of order,
    and a stale one would go on parenting later spans into a finished span's trace."""
    _anchors.set(tuple(held for held in _anchors.get() if held is not anchor))


def _anchor_context() -> Any:
    """The context parenting a span to the innermost anchor, or a root context when nothing is anchored.

    Rooting is explicit rather than ``None``: a host application's current span would adopt the span into a
    foreign trace, and under parent-based sampling an unsampled one silences the whole sidecar.
    """
    anchors = _anchors.get()
    return otel.set_span_in_context(anchors[-1]) if anchors else Context()


def _anchor_parent() -> Any:
    """Use the ambient parent only within an owned trace; otherwise use the explicit anchor."""
    anchors = _anchors.get()
    active = _active_spans.get()
    if not anchors and not active:
        return _anchor_context()
    parent = anchors[-1] if anchors else active[-1][1]
    current = otel.get_current_span().get_span_context()
    if current.is_valid and current.trace_id == parent.get_span_context().trace_id:
        return None
    return _anchor_context()


def _span_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
    encoded = _encode_attrs(attrs)
    if prefix := _scope.get():
        encoded[ATTR_SCOPE] = prefix
    return encoded


def start_span(name: str, level: Level = Level.CALL, /, **attrs: Any) -> Span:
    """Start a span its caller holds and ends itself, without entering it as the OTel-current span. A no-op
    while unbound, or above the active level, returns an invalid span the caller ends harmlessly."""
    if level > _level:
        return otel.INVALID_SPAN
    return _tracer().start_span(name, context=_anchor_context(), attributes=_span_attrs(attrs))


def set_attrs(span: Span, **attrs: Any) -> None:
    """Stamp attributes on a span the caller holds, coerced to what OTel accepts. Inert on a span that records
    nothing."""
    if span.is_recording():
        span.set_attributes(_encode_attrs(attrs))


def set_span_attrs(name: str, /, **attrs: Any) -> None:
    """Stamp the nearest enclosing ``span`` or ``instrument`` scope named ``name``, if present."""
    for scope, span in reversed(_active_spans.get()):
        if scope == name:
            set_attrs(span, **attrs)
            return


_timing_sink: ContextVar[Callable[[str, int, int], None] | None] = ContextVar('timing_sink', default=None)


def enabled(level: Level = Level.CALL) -> bool:
    """Whether a span at ``level`` records: an exporter or a timing sink is active, and ``level`` is not above the
    active level."""
    return level <= _level and (_provider is not None or _timing_sink.get() is not None)


@contextmanager
def timings_to(sink: Callable[[str, int, int], None]) -> Iterator[None]:
    """Send scoped spans' names and wall-clock bounds to ``sink``, even without a file exporter."""
    token = _timing_sink.set(sink)
    try:
        yield
    finally:
        _timing_sink.reset(token)


# What ``span`` returns for a span that records nothing. One shared object, so an inert span allocates nothing.
_INERT_SPAN: AbstractContextManager[Span] = nullcontext(otel.INVALID_SPAN)


def span(name: str, level: Level = Level.CALL, /, **attrs: Any) -> AbstractContextManager[Span]:
    """Time a block and make it the parent of nested spans. Inert without an exporter or timing sink, and above
    the active level."""
    if not enabled(level):
        return _INERT_SPAN
    return _recorded_span(name, attrs)


@contextmanager
def _recorded_span(name: str, attrs: dict[str, Any]) -> Iterator[Span]:
    sink = _timing_sink.get()
    started = time.time_ns() if sink is not None else 0
    try:
        with _tracer().start_as_current_span(name, context=_anchor_parent(), attributes=_span_attrs(attrs)) as current:
            token = _active_spans.set((*_active_spans.get(), (name, current)))
            try:
                yield current
            finally:
                _active_spans.reset(token)
    finally:
        if sink is not None:
            sink(name, started, time.time_ns())


def component_name(component: object) -> str:
    """The component's class name in snake_case, without a leading underscore."""
    name = re.sub(r'(.)([A-Z][a-z]+)', r'\1_\2', type(component).__name__.lstrip('_'))
    return re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', name).lower()


P = ParamSpec('P')
R = TypeVar('R')


def _scope_or_null(prefix: str | None) -> AbstractContextManager[None]:
    return scope(prefix) if prefix is not None else nullcontext()


def _instrumented_generator(
    run: Generator[Any, Any, Any], prefix: str | None, name: str, profile: Level | None, attrs: dict[str, Any]
) -> Generator[Any, Any, Any]:
    """Scope every entry, timing only the resumptions after the initial yield."""
    try:
        with _scope_or_null(prefix):
            try:
                result = next(run)
            except StopIteration as end:
                return end.value
        while True:
            try:
                value = yield result
            except GeneratorExit:
                raise
            except BaseException as exc:
                resume = functools.partial(run.throw, exc)
            else:
                resume = functools.partial(run.send, value)
            timing = span(name, profile, **attrs) if profile is not None else nullcontext()
            with _scope_or_null(prefix), timing:
                try:
                    result = resume()
                except StopIteration as end:
                    return end.value
    finally:
        with _scope_or_null(prefix):
            run.close()


def _trace_name(func: Callable[..., Any]) -> str | None:
    """An instance method needs its receiver, which is not yet available at decoration time."""
    if inspect.ismethod(func):
        return component_name(func.__self__)
    if inspect.isfunction(func) and next(iter(inspect.signature(func).parameters), None) == 'self':
        return None
    if inspect.isfunction(func) or inspect.isbuiltin(func):
        return func.__name__
    return component_name(func)


def instrument(
    *, profile: Level | None = None, scope: str | None = None, name: str | None = None, **attrs: Any
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Independently scope records and profile calls, or resumptions of a generator function.

    ``scope`` is the local name under the caller's scope. ``profile`` enables spans at the given level;
    their name defaults to the concrete component for instance methods and the function name otherwise.
    A regular function returning a generator is a factory: only the function call is instrumented.
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        fixed_name = _trace_name(func) if name is None else name
        generator = inspect.isgeneratorfunction(func)

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            level = profile if profile is not None and enabled(profile) else None
            if scope is None and level is None:
                return func(*args, **kwargs)
            span_name = fixed_name if fixed_name is not None else component_name(args[0] if args else kwargs['self'])
            if generator:
                run = cast(Generator[Any, Any, Any], func(*args, **kwargs))
                return cast(R, _instrumented_generator(run, scope, span_name, level, attrs))
            timing = _recorded_span(span_name, attrs) if level is not None else nullcontext()
            with _scope_or_null(scope), timing:
                return func(*args, **kwargs)

        return wrapper

    return decorator


def traced(name: str, level: Level = Level.CALL, /, **attrs: Any) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Profile a callable with an explicit span name."""
    return instrument(profile=level, name=name, **attrs)


def record_span(name: str, start_ns: int, end_ns: int, level: Level = Level.CALL, /, **attrs: Any) -> None:
    """Record a completed span with explicit wall-clock bounds. Parents like ``span``, and reaches a timing sink.
    Inert without an exporter or timing sink, and above the active level."""
    if not enabled(level):
        return
    sink = _timing_sink.get()
    if sink is not None:
        sink(name, start_ns, end_ns)
    recorded = _tracer().start_span(name, context=_anchor_parent(), start_time=start_ns, attributes=_span_attrs(attrs))
    recorded.end(end_time=end_ns)


def _seal_truncated_line(path: Path) -> None:
    """Seal a predecessor's truncated final line (a killed run can die mid-write) with a newline before
    appending, so the first new record does not merge into the fragment and get skipped along with it."""
    try:
        with open(path, 'rb') as file:
            file.seek(-1, os.SEEK_END)
            sealed = file.read(1) == b'\n'
    except (FileNotFoundError, OSError):
        return  # absent or empty: nothing to seal
    if not sealed:
        with open(path, 'ab') as file:
            file.write(b'\n')


class SpanRec(NamedTuple):
    """One parsed span: hex ``span_id``/``parent_id`` (``parent_id`` is ``None`` for a root), wall-clock
    epoch-ns bounds, the flat attribute map, and the recording process's name and run id (the ``process.name``
    and ``run.id`` resource attributes every sidecar writer stamps — ``''`` when a file carries none).

    A reduce reads a telemetry directory whole, so it needs the run id to tell two runs in it apart: a run
    that opens no ``eval.pass`` span leaves every episode a root, and no other field separates them.
    """

    name: str
    start_ns: int
    end_ns: int
    attrs: dict[str, Any]
    span_id: str
    parent_id: str | None
    process: str = ''
    run_id: str = ''


def _decode_value(value: dict[str, Any]) -> Any:
    if 'stringValue' in value:
        return value['stringValue']
    if 'boolValue' in value:
        return value['boolValue']
    if 'intValue' in value:
        return int(value['intValue'])
    if 'doubleValue' in value:
        return value['doubleValue']
    if 'arrayValue' in value:
        return [_decode_value(item) for item in value['arrayValue'].get('values', [])]
    return None


def _decode_attrs(attributes: list[dict[str, Any]]) -> dict[str, Any]:
    return {attr['key']: _decode_value(attr['value']) for attr in attributes}


def _open_spans(path: Path) -> IO[str]:
    if not path.name.endswith(COMPRESSED_SPANS_SUFFIX):
        return open(path)
    return io.TextIOWrapper(pa.input_stream(str(path), compression='zstd'))


def read_spans(path: Path | str) -> Iterator[SpanRec]:
    """Parse the OTLP/JSON-lines spans file, plain or `*.spans.jsonl.zst`, yielding each span. A truncated final
    line (crash mid-write) is tolerated: an unparseable line is skipped rather than raising."""
    with _open_spans(Path(path)) as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                continue
            for resource_spans in doc.get('resourceSpans', []):
                resource_attrs = _decode_attrs(resource_spans.get('resource', {}).get('attributes', []))
                process = str(resource_attrs.get(ATTR_PROCESS_NAME, ''))
                run_id = str(resource_attrs.get(ATTR_RUN_ID, ''))
                for scope_spans in resource_spans.get('scopeSpans', []):
                    for span_data in scope_spans.get('spans', []):
                        yield SpanRec(
                            name=span_data['name'],
                            start_ns=int(span_data['startTimeUnixNano']),
                            end_ns=int(span_data['endTimeUnixNano']),
                            attrs=_decode_attrs(span_data.get('attributes', [])),
                            span_id=span_data['spanId'],
                            parent_id=span_data.get('parentSpanId') or None,
                            process=process,
                            run_id=run_id,
                        )


def read_stats(path: Path | str) -> Iterator[dict[str, Any]]:
    """Parse the machine-load stats file, one sample per line. A truncated final line is skipped."""
    with open(path) as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


class _Nvml:
    """NVML device handles, initialised once. Degrades to no GPUs when the driver/library is absent, and to
    device-only fields when per-process memory is unavailable (a PID namespace without ``--pid=host``); each
    degradation logs once."""

    def __init__(self) -> None:
        self._handles: list[Any] = []
        self._proc_mem_warned = False
        self._power_warned = False
        self._device_warned: set[int] = set()
        self._ok = False
        try:
            pynvml.nvmlInit()
            self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
            self._ok = True
        except pynvml.NVMLError as error:
            logger.info('telemetry: NVML unavailable (%s); GPU stats disabled', error)

    @property
    def device_count(self) -> int:
        """The configured GPU count (the number of NVML device handles), authoritative even when a device is
        omitted from a sample after a mid-run query error. ``0`` when NVML is unavailable."""
        return len(self._handles)

    def sample(self, tree_pids: set[int]) -> list[dict[str, Any]]:
        gpus: list[dict[str, Any]] = []
        for index, handle in enumerate(self._handles):
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            except pynvml.NVMLError as error:
                # A device can refuse a query outright (MIG) or drop mid-run (transiently lost). Skip it and
                # keep sampling — one device's failure must not kill the whole stats stream.
                if index not in self._device_warned:
                    logger.info('telemetry: GPU %d stats unavailable (%s); device skipped', index, error)
                    self._device_warned.add(index)
                continue
            gpus.append({
                GPU_INDEX: index,
                GPU_UTIL_PCT: float(util.gpu),
                GPU_MEM_USED_B: int(memory.used),
                GPU_MEM_TOTAL_B: int(memory.total),
                GPU_POWER_W: self._power_w(handle),
                GPU_PROC_MEM_B: self._process_memory(handle, tree_pids),
                # Per-process GPU utilisation is not reliably attributable under MPS / co-location, so it is
                # left unmeasured (device util above is real); per-process memory is attributed.
                GPU_PROC_UTIL_PCT: None,
            })
        return gpus

    def _power_w(self, handle: Any) -> float | None:
        try:
            return pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
        except pynvml.NVMLError as error:
            # Not every GPU supports the power query; a dead optional field must not kill the sampler thread.
            if not self._power_warned:
                logger.info('telemetry: GPU power unavailable (%s); power_w left null', error)
                self._power_warned = True
            return None

    def _process_memory(self, handle: Any, tree_pids: set[int]) -> int | None:
        # Compute AND graphics contexts: a renderer (Isaac's Vulkan/GL) holds its memory as a graphics
        # context, so the compute list alone misses the sim's biggest GPU consumer.
        try:
            procs = [
                *pynvml.nvmlDeviceGetComputeRunningProcesses(handle),
                *pynvml.nvmlDeviceGetGraphicsRunningProcesses(handle),
            ]
        except pynvml.NVMLError as error:
            if not self._proc_mem_warned:
                logger.info('telemetry: per-process GPU memory unavailable (%s); proc_mem_b left null', error)
                self._proc_mem_warned = True
            return None
        # NVML reports host pids. In a PID namespace without ``--pid=host`` the tree pids are namespace-local,
        # so every membership test below misses and the device reads a confident 0 — a GPU-heavy eval published
        # as using no VRAM. The host mapping is unreadable from inside the namespace, so translating is out;
        # but a reported pid that resolves to no process here is that mismatch. Every reported pid must resolve:
        # a namespace-local pid can collide with an unrelated host pid, and one such collision is enough to make
        # the whole set look comparable and charge a stranger's memory to this eval. On the host they all
        # resolve, including other tenants', so a device this eval does not touch still reads 0.
        if procs and not all(psutil.pid_exists(proc.pid) for proc in procs):
            if not self._proc_mem_warned:
                logger.info('telemetry: GPU processes live in another PID namespace; proc_mem_b left null')
                self._proc_mem_warned = True
            return None
        # A process with both context types (Isaac: CUDA + Vulkan) appears in BOTH lists, and drivers commonly
        # report the process's total in each — merge by pid with max, which never double-counts.
        used_by_pid: dict[int, int] = {}
        for proc in procs:
            if proc.pid not in tree_pids or proc.usedGpuMemory is None:
                continue
            # A driver that cannot attribute this process's memory returns NVML's uint64 sentinel (~18 EiB), not
            # ``None``. Summing it would publish garbage, so treat it as unattributable: return ``None`` for the
            # whole device — the same signal as an NVMLError — so the reduce counts the sample as incomplete.
            if proc.usedGpuMemory == _NVML_VALUE_NOT_AVAILABLE:
                if not self._proc_mem_warned:
                    logger.info('telemetry: per-process GPU memory unavailable (NVML sentinel); proc_mem_b left null')
                    self._proc_mem_warned = True
                return None
            used_by_pid[proc.pid] = max(used_by_pid.get(proc.pid, 0), int(proc.usedGpuMemory))
        return sum(used_by_pid.values())

    def shutdown(self) -> None:
        if self._ok:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass


class _TegraGpu:
    """The load of a Jetson's integrated GPU, from sysfs. Absent on any other box. The GPU shares the host's memory and
    has no power sensor of its own, so only its load is a reading."""

    def __init__(self, path: Path) -> None:
        self._path: Path | None = path if os.access(path, os.R_OK) else None
        self._warned = False

    @property
    def device_count(self) -> int:
        return 0 if self._path is None else 1

    def sample(self) -> list[dict[str, Any]]:
        if self._path is None:
            return []
        try:
            load = int(self._path.read_text())
        except (OSError, ValueError) as error:
            # A stats sample must not stop the run it measures; one error per process keeps the log readable.
            if not self._warned:
                logger.error(
                    'telemetry: Tegra GPU load at %s unreadable (%r); GPU sample left empty', self._path, error
                )
                self._warned = True
            return []
        return [
            {
                GPU_INDEX: 0,
                GPU_UTIL_PCT: load / 10.0,
                GPU_MEM_USED_B: None,
                GPU_MEM_TOTAL_B: None,
                GPU_POWER_W: None,
                GPU_PROC_MEM_B: None,
                GPU_PROC_UTIL_PCT: None,
            }
        ]


class ProcessUsage(NamedTuple):
    """The resident memory, the processor time (user and system) and the thread count of one process."""

    rss_b: int
    cpu_s: float
    threads: int


def process_usage(pid: int) -> ProcessUsage | None:
    """The usage of process ``pid`` from ``/proc/<pid>/stat``, or None when the process is gone or the box has no
    procfs. A stat line that does not parse raises ``ValueError`` or ``IndexError``."""
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    # The command name sits in parentheses and can hold both a space and a ')', so the fields start after the last ')'.
    # Field 3 of proc_pid_stat(5) is at index 0.
    fields = stat[stat.rindex(')') + 1 :].split()
    utime, stime, threads, rss_pages = int(fields[11]), int(fields[12]), int(fields[17]), int(fields[21])
    return ProcessUsage(
        rss_b=rss_pages * os.sysconf('SC_PAGE_SIZE'), cpu_s=(utime + stime) / os.sysconf('SC_CLK_TCK'), threads=threads
    )


class StatsSampler:
    """A daemon thread sampling host CPU/memory, this process tree's CPU/memory, and per-GPU load at ``hz``,
    writing one JSON line per sample to ``out_path`` (flushed per line, so a crash keeps every prior sample).
    It free-runs on wall time — no span context, no episode boundary — so no sample is lost at a phase edge.
    It runs as an in-process daemon thread, not a subprocess: ``os.getpid()`` gives exact process-tree
    attribution and the lifecycle stays trivial, at the cost of going blind if the harness itself hard-hangs —
    load-of-a-hang forensics this profiling does not need.

    Each sample also lists every process of the tree by name. ``process_names`` maps a pid to a name for it; a pid
    it omits takes the OS process name. It is called from the sampler thread, so it reads only state that is safe
    to read from another thread.

    A box with a readable ``tegra_gpu_load_path`` is a Jetson: its GPU sample comes from that file, because a
    Jetson's NVML refuses every utilisation query. Every other box samples its GPUs through NVML."""

    def __init__(
        self,
        out_path: Path | str,
        hz: float = 1.0,
        process_names: Callable[[], Mapping[int, str]] | None = None,
        tegra_gpu_load_path: Path = TEGRA_GPU_LOAD_PATH,
    ) -> None:
        global psutil, pynvml
        try:  # the sampler's probes ship in the optional `telemetry` extra
            import psutil  # noqa: PLC0415
            import pynvml  # noqa: PLC0415
        except ImportError as error:
            raise RuntimeError(_MISSING_EXTRA) from error
        self._path = Path(out_path)
        self._interval = 1.0 / hz
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name='telemetry-stats', daemon=True)
        self._nvml = _Nvml()
        self._tegra = _TegraGpu(tegra_gpu_load_path)
        self._self = psutil.Process(os.getpid())
        self._proc_cache: dict[int, psutil.Process] = {}
        self._process_names = process_names
        psutil.cpu_percent(interval=None)  # prime the host CPU counter so the first sample is a real delta

    def __enter__(self) -> 'StatsSampler':
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._nvml.shutdown()

    def _tree(self) -> tuple[set[int], list[dict[str, Any]]]:
        """This process tree's pids, and one ``PROC_*`` reading per live process. Process objects are cached
        across samples so ``cpu_percent`` reads a real interval delta; dead processes are dropped."""
        try:
            processes = [self._self, *self._self.children(recursive=True)]
        except psutil.Error:
            processes = [self._self]
        pids = {proc.pid for proc in processes}
        for pid in list(self._proc_cache):
            if pid not in pids:
                del self._proc_cache[pid]
        names = self._process_names() if self._process_names is not None else {}
        readings = []
        for proc in processes:
            try:
                if proc.pid not in self._proc_cache:
                    self._proc_cache[proc.pid] = proc
                    proc.cpu_percent(interval=None)  # prime; the first read is meaningless
                cached = self._proc_cache[proc.pid]
                readings.append({
                    PROC_NAME: names.get(proc.pid) or cached.name(),
                    PROC_PID: proc.pid,
                    PROC_CPU_PCT: cached.cpu_percent(interval=None),
                    PROC_RSS_B: cached.memory_info().rss,
                })
            except psutil.NoSuchProcess:
                self._proc_cache.pop(proc.pid, None)
            except psutil.Error as error:
                logger.error('telemetry: dropping pid %d from the process-tree sample: %r', proc.pid, error)
                self._proc_cache.pop(proc.pid, None)
        return pids, readings

    def _sample(self) -> dict[str, Any]:
        cpu_times = psutil.cpu_times_percent(interval=None)
        tree_pids, procs = self._tree()
        return {
            STAT_T_NS: time.time_ns(),
            STAT_CPU_SYS_PCT: psutil.cpu_percent(interval=None),
            STAT_IOWAIT_PCT: float(getattr(cpu_times, 'iowait', 0.0)),
            STAT_MEM_SYS_USED_B: int(psutil.virtual_memory().used),
            STAT_CPU_PROC_PCT: sum(proc[PROC_CPU_PCT] for proc in procs),
            STAT_RSS_PROC_B: sum(proc[PROC_RSS_B] for proc in procs),
            STAT_GPU_COUNT: self._tegra.device_count or self._nvml.device_count,
            STAT_GPUS: self._tegra.sample() if self._tegra.device_count else self._nvml.sample(tree_pids),
            STAT_PROCS: procs,
        }

    def _loop(self) -> None:
        _seal_truncated_line(self._path)
        with open(self._path, 'a') as file:
            while not self._stop.is_set():
                file.write(json.dumps(self._sample(), separators=(',', ':')) + '\n')
                file.flush()
                self._stop.wait(self._interval)
