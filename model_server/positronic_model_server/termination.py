"""How a process that serves a model ends on SIGTERM."""

import asyncio
import signal
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import FrameType


@contextmanager
def sigterm_calls(shutdown: Callable[[], None]) -> Iterator[None]:
    """SIGTERM calls ``shutdown`` within the block, and reaches the handler that it had before once the block ends."""
    # Python sets a signal handler on the main thread only.
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    received = False

    def call_shutdown(_signum: int, _frame: FrameType | None) -> None:
        nonlocal received
        received = True
        try:
            # The loop does not wake for a future that a handler on its own thread cancels.
            asyncio.get_running_loop().call_soon_threadsafe(shutdown)
        except RuntimeError:
            shutdown()

    # Uvicorn raises SIGTERM again as it stops, and the default handler would end the process there.
    previous = signal.signal(signal.SIGTERM, call_shutdown)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
    if received:
        signal.raise_signal(signal.SIGTERM)
