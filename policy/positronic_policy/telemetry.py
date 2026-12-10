"""Wall-clock spans for the policy layer, and the anchors they parent to.

``positronic.telemetry`` binds a process to a span file, and re-exports this module's names. A bound process sets
its provider and level here through ``set_provider``. Unbound, a span records nothing, or reaches only a timing sink.

Instrumented code sees one seam: ``with telemetry.span('reset'):``. Spans need no caller-side check: without a
provider or a ``timings_to`` sink they emit nothing. Each span has a ``Level``, and a bound process records the spans
at or below its active level. A span above it returns a shared inert span: it builds no attributes and queues
nothing for export.

This module needs only the OTel API, for the no-op span surface.
"""

import enum
import functools
import json
import re
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import Span

_SCOPE = 'positronic'


class Level(enum.IntEnum):
    """How often a span opens. A bound process records each span whose level is at or below its active level.

    ``CALL`` records the spans of a pass, an episode, a reset and a policy call: a few spans for each call.
    ``STEP`` adds the spans of each control step, of each processor in it and of each device command: hundreds of
    spans each second on a real robot. The environment variable ``POSITRONIC_TELEMETRY_LEVEL`` holds the name in
    lower case, ``call`` or ``step``.
    """

    CALL = 1
    STEP = 2


# The bound provider is process-global; the anchor stack is per-context. An anchor is a long-running span its
# owner holds open (a pass, a rollout).
#
# - A span opened while no span of the bound trace is active parents to the innermost anchor.
# - A span opened inside another parents to that one.
# - With nothing anchored, a span roots.
# - A copied context carries the anchors it was copied with; a push or pop after the copy does not reach it.
# - The stack stands in for OTel's ambient context, which does not survive the scheduler's generator hops.
_provider: trace.TracerProvider | None = None
# The level of the bound provider. Unbound, a timing sink gets every span.
_level = Level.STEP
_anchors: ContextVar[tuple[Span, ...]] = ContextVar('positronic_telemetry_anchors', default=())
_active_span: ContextVar[Span | None] = ContextVar('positronic_active_span', default=None)


# The unbound fallback is a PRIVATE no-op, never ``trace.get_tracer``: a host application embedding this code
# may have configured OTel's global provider, and an untimed run must not export spans through it.
_NOOP_TRACER = trace.NoOpTracer()


def _tracer() -> trace.Tracer:
    """The bound provider's tracer while a run is timed, else a private no-op tracer."""
    return _provider.get_tracer(_SCOPE) if _provider is not None else _NOOP_TRACER


def set_provider(provider: trace.TracerProvider | None, level: Level) -> None:
    """Send the spans up to ``level`` to ``provider``. ``positronic.telemetry`` calls it to bind a process, and with
    ``None`` and ``Level.STEP`` to unbind it."""
    global _provider, _level
    _provider, _level = provider, level


def provider() -> trace.TracerProvider | None:
    """The provider that the process is bound to, or ``None`` while it is unbound."""
    return _provider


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
    return trace.set_span_in_context(anchors[-1]) if anchors else Context()


def _anchor_parent() -> Any:
    """Use the ambient parent only within an owned trace; otherwise use the explicit anchor."""
    anchors = _anchors.get()
    parent = anchors[-1] if anchors else _active_span.get()
    if parent is not None:
        current = trace.get_current_span().get_span_context()
        if current.is_valid and current.trace_id == parent.get_span_context().trace_id:
            return None
    return _anchor_context()


def start_span(name: str, level: Level = Level.CALL, /, **attrs: Any) -> Span:
    """Start a span its caller holds and ends itself, without entering it as the OTel-current span. A no-op
    while unbound, or above the active level, returns an invalid span the caller ends harmlessly."""
    if level > _level:
        return trace.INVALID_SPAN
    return _tracer().start_span(name, context=_anchor_context(), attributes=_encode_attrs(attrs))


def set_attrs(span: Span, **attrs: Any) -> None:
    """Stamp attributes on a span the caller holds, coerced to what OTel accepts. Inert on a span that records
    nothing."""
    if span.is_recording():
        span.set_attributes(_encode_attrs(attrs))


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
_INERT_SPAN: AbstractContextManager[Span] = nullcontext(trace.INVALID_SPAN)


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
        with _tracer().start_as_current_span(
            name, context=_anchor_parent(), attributes=_encode_attrs(attrs)
        ) as current:
            token = _active_span.set(current)
            try:
                yield current
            finally:
                _active_span.reset(token)
    finally:
        if sink is not None:
            sink(name, started, time.time_ns())


def component_name(component: object) -> str:
    """The component's class name in snake_case, without a leading underscore."""
    name = re.sub(r'(.)([A-Z][a-z]+)', r'\1_\2', type(component).__name__.lstrip('_'))
    return re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', name).lower()


def traced(name: str, level: Level = Level.CALL, /, **attrs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator form of ``span``, timing the whole function call."""

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not enabled(level):
                return func(*args, **kwargs)
            with _recorded_span(name, attrs):
                return func(*args, **kwargs)

        return wrapper

    return decorator


def record_span(name: str, start_ns: int, end_ns: int, level: Level = Level.CALL, /, **attrs: Any) -> None:
    """Record a completed span with explicit wall-clock bounds. Parents like ``span``, and reaches a timing sink.
    Inert without an exporter or timing sink, and above the active level."""
    if not enabled(level):
        return
    sink = _timing_sink.get()
    if sink is not None:
        sink(name, start_ns, end_ns)
    recorded = _tracer().start_span(
        name, context=_anchor_parent(), start_time=start_ns, attributes=_encode_attrs(attrs)
    )
    recorded.end(end_time=end_ns)
