"""The values that the runs of one episode record with ``Runtime.record``, queued for the episode recording."""

import logging
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping
from threading import Lock
from typing import Any, NamedTuple

import numpy as np

from pimm.time import Time

logger = logging.getLogger(__name__)

# The memory that the queued values of one episode may take.
MAX_QUEUED_BYTES = 64 * 1024 * 1024
# The size that each queued value counts beside its data: its entry and its stamp.
ENTRY_BYTES = 64
# The most keys of one recorded mapping, which bounds the work under the queue lock.
MAX_KEYS = 64
_NUMBERS = (bool, float, np.bool_, np.integer, np.floating)
# The range of a Python int that the recording stores.
_INT64 = range(-(2**63), 2**63)
# The dtype kinds of an array that the log keeps: bool, signed integer, unsigned integer and float.
_ARRAY_KINDS = 'biuf'


def _queued_bytes(value: Any) -> int | None:
    """The size that ``value`` counts in the queue, or ``None`` for a value that the log refuses.

    The log keeps an array of one dimension, as a vector signal of the recording does.
    """
    if isinstance(value, _NUMBERS) or (isinstance(value, int) and value in _INT64):
        return ENTRY_BYTES
    if isinstance(value, str | bytes):
        return ENTRY_BYTES + len(value)
    if isinstance(value, np.ndarray) and value.ndim == 1 and value.dtype.kind in _ARRAY_KINDS:
        return ENTRY_BYTES + value.nbytes
    return None


class _Entry(NamedTuple):
    series: str
    value: Any
    time: Time
    size: int


class EpisodeLog:
    """A bounded queue of the values that the runs of one episode record, with the counts of the values it lost.

    ``put`` returns at once on any thread, and stamps the value with ``stamp`` under the lock that orders the queue, so
    each series leaves in time order. A full queue drops the new value, and a value that the log or the writer refuses
    is rejected. After ``close``, ``put`` loses each value and logs the first loss. ``clock_ns`` bounds a ``drain``.
    """

    def __init__(
        self,
        stamp: Callable[[], Time],
        *,
        max_bytes: int = MAX_QUEUED_BYTES,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        self._stamp = stamp
        self._max_bytes = max_bytes
        self._clock_ns = clock_ns
        self._lock = Lock()
        self._queue: deque[_Entry] = deque()
        self._bytes = 0
        self._closed = False
        self._dropped: Counter[str] = Counter()
        self._rejected: Counter[str] = Counter()
        self._reported_series: set[str] = set()
        self._reported_loss = False

    def __len__(self) -> int:
        return len(self._queue)

    @property
    def dropped(self) -> dict[str, int]:
        """The count of the values that a full queue dropped, by series."""
        with self._lock:  # one copy of a counter with an entry per series
            return dict(self._dropped)

    @property
    def rejected(self) -> dict[str, int]:
        """The count of the values that the log or the writer refused, by series."""
        with self._lock:  # one copy of a counter with an entry per series
            return dict(self._rejected)

    def put(self, name: str, value: Any) -> None:
        """Queue ``value`` as the next value of the series ``name``, or of ``<name>.<key>`` for each mapping key.

        A mapping of more than ``MAX_KEYS`` keys is rejected as one value of ``name``.
        """
        if isinstance(value, Mapping) and len(value) <= MAX_KEYS:
            leaves = {f'{name}.{key}': leaf for key, leaf in value.items()}
        else:
            leaves = {name: value}
        kept = {
            series: (leaf.copy() if isinstance(leaf, np.ndarray) else leaf, size)
            for series, leaf in leaves.items()
            if (size := _queued_bytes(leaf)) is not None
        }
        refused = [series for series in leaves if series not in kept]
        with self._lock:  # one clock read, then at most MAX_KEYS counter updates or appends
            closed = self._closed
            if not closed:
                now = self._stamp()
                self._rejected.update(refused)
                for series, (leaf, size) in kept.items():
                    if self._bytes + size > self._max_bytes:
                        self._dropped[series] += 1
                    else:
                        self._queue.append(_Entry(series, leaf, now, size))
                        self._bytes += size
        if closed:
            self._report_loss(name)
            return
        for series in refused:
            self._report_reject(series, f'the log keeps no such {type(leaves[series]).__name__}')

    def drain(self, write: Callable[[str, Any, Time], None], budget_ns: int | None = None) -> None:
        """Pass the queued values to ``write`` in their order, until the queue is empty or ``budget_ns`` has passed.

        ``write`` raises ``ValueError`` or ``TypeError`` for a value that it refuses.
        """
        deadline_ns = None if budget_ns is None else self._clock_ns() + budget_ns
        while deadline_ns is None or self._clock_ns() < deadline_ns:
            with self._lock:  # one pop
                if not self._queue:
                    return
                entry = self._queue.popleft()
                self._bytes -= entry.size
            # A refused value costs its series only that value, so the episode goes on.
            try:
                write(entry.series, entry.value, entry.time)
            except (ValueError, TypeError) as refusal:
                with self._lock:  # one counter update
                    self._rejected[entry.series] += 1
                self._report_reject(entry.series, str(refusal))

    def close(self) -> None:
        """Lose each value that ``put`` gets from now on. The queued values stay for ``drain``."""
        with self._lock:  # one flag
            self._closed = True

    def _report_reject(self, series: str, reason: str) -> None:
        with self._lock:  # one set lookup and insert
            first = series not in self._reported_series
            self._reported_series.add(series)
        if first:
            logger.error('The policy log rejects a value of %s, and counts each reject: %s', series, reason)

    def _report_loss(self, name: str) -> None:
        with self._lock:  # one flag
            first, self._reported_loss = not self._reported_loss, True
        if first:
            logger.warning('The episode recording closed, so the policy log loses the values of %s and later', name)
