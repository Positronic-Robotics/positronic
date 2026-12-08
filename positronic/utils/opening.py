"""Cancellation of waits while a caller opens a session or starts a policy."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_cancelled: ContextVar[Callable[[], bool] | None] = ContextVar('opening_cancelled', default=None)


def opening_cancelled() -> bool:
    """Whether a caller in the current opening scope has requested cancellation."""
    check = _cancelled.get()
    return check is not None and check()


@contextmanager
def cancel_opening_if(cancelled: Callable[[], bool] | None) -> Iterator[Callable[[], bool] | None]:
    """Yield a live check for this block and its enclosing scopes, or None if no caller supplied one."""
    outer = _cancelled.get()
    if cancelled is None:
        yield outer
        return

    def check() -> bool:
        signal = cancelled
        return (signal is not None and signal()) or (outer is not None and outer())

    token = _cancelled.set(check)
    try:
        yield check
    finally:
        # A worker may hold a copy of this context after the opening has finished.
        cancelled = None
        _cancelled.reset(token)
