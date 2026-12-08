"""Cancellation of waits while a caller opens a session or starts a policy."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_cancelled: ContextVar[Callable[[], bool] | None] = ContextVar('opening_cancelled', default=None)


def opening_cancelled() -> bool:
    """Whether a caller in the current opening scope has requested cancellation."""
    cancellation_requested = _cancelled.get()
    return cancellation_requested is not None and cancellation_requested()


@contextmanager
def cancel_opening_if(cancelled: Callable[[], bool] | None) -> Iterator[Callable[[], bool] | None]:
    """Yield a live check for this block and its enclosing scopes, or None if no caller supplied one."""
    outer = _cancelled.get()
    if cancelled is None or cancelled is outer or cancelled is opening_cancelled:
        yield outer
        return

    def cancellation_requested() -> bool:
        if outer is not None and outer():
            return True
        signal = cancelled
        if signal is None:
            return False
        # A predicate consulting opening_cancelled() sees the enclosing scope's result for this poll.
        token = _cancelled.set(None)
        try:
            return signal()
        finally:
            _cancelled.reset(token)

    token = _cancelled.set(cancellation_requested)
    try:
        yield cancellation_requested
    finally:
        # A worker may hold a copy of this context after the opening has finished.
        cancelled = None
        _cancelled.reset(token)
