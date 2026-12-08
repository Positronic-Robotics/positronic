"""Cancellation of waits while a caller opens a session or starts a policy."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MethodType


@dataclass(eq=False)
class _OpeningScope:
    enclosing: tuple['_OpeningScope', ...]
    signal: Callable[[], bool] | None

    def __call__(self) -> bool:
        # By the time a signal runs, all enclosing signals have answered False.
        token = _cancelled.set(None)
        try:
            polled: set[int | tuple[int, int]] = set()
            for scope in (*self.enclosing, self):
                signal = scope.signal
                if signal is None:
                    continue
                key = (id(signal.__self__), id(signal.__func__)) if isinstance(signal, MethodType) else id(signal)
                if key not in polled:
                    polled.add(key)
                    if signal():
                        return True
            return False
        finally:
            _cancelled.reset(token)


_cancelled: ContextVar[_OpeningScope | None] = ContextVar('opening_cancelled', default=None)


def opening_cancelled() -> bool:
    """Whether a caller in the current opening scope has requested cancellation."""
    cancellation_requested = _cancelled.get()
    return cancellation_requested is not None and cancellation_requested()


@contextmanager
def cancel_opening_if(cancelled: Callable[[], bool] | None) -> Iterator[Callable[[], bool] | None]:
    """Yield a live check for this block and its enclosing scopes, or None if no caller supplied one."""
    outer = _cancelled.get()
    enclosing = (*outer.enclosing, outer) if outer is not None else ()
    if cancelled is None or cancelled is opening_cancelled or any(cancelled is scope for scope in enclosing):
        yield outer
        return

    scope = _OpeningScope(enclosing, cancelled)
    token = _cancelled.set(scope)
    try:
        yield scope
    finally:
        # A worker may hold a copy of this context after the opening has finished.
        scope.signal = None
        _cancelled.reset(token)
