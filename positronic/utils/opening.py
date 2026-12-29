"""The discard signal for the rollout whose policy is starting."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class _Opening:
    discarded: Callable[[], bool] | None

    def __call__(self) -> bool:
        signal = self.discarded
        return signal is not None and signal()


_opening: ContextVar[_Opening | None] = ContextVar('opening', default=None)


def opening_cancellation(default: Callable[[], bool] | None = None) -> Callable[[], bool] | None:
    """Return the rollout's discard check during startup, or the standalone caller's check."""
    opening = _opening.get()
    return opening if opening is not None and opening.discarded is not None else default


@contextmanager
def cancel_opening_if(cancelled: Callable[[], bool] | None) -> Iterator[None]:
    opening = _Opening(cancelled)
    token = _opening.set(opening)
    try:
        yield
    finally:
        # A worker can retain a copy of the startup context after the first yield.
        opening.discarded = None
        _opening.reset(token)
