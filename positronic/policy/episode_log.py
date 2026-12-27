"""Static values and timestamped series reported during one episode."""

import logging
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping
from threading import Lock
from typing import Any, NamedTuple

import numpy as np

from pimm.time import Time

logger = logging.getLogger(__name__)

# The byte budget for best-effort samples of one episode.
MAX_QUEUED_BYTES = 64 * 1024 * 1024
# The size that each queued value counts beside its data: its entry and its stamp.
ENTRY_BYTES = 64
# The most keys of one recorded mapping, which bounds the work under the queue lock.
MAX_KEYS = 64
_NUMBERS = (bool, float, np.bool_, np.integer, np.floating)
# The range of a Python int that the recording stores.
_INT64 = range(-(2**63), 2**63)
# The dtype kinds of an array that the log keeps: bool, signed integer, unsigned integer and float.
ARRAY_KINDS = 'biuf'
# The bytes of the widest NumPy number that the recording stores.
_WIDEST_NUMBER = 8


class _Entry(NamedTuple):
    series: str
    value: Any
    time: Time
    size: int


class EpisodeLog:
    """Keep the latest static values and, when given a ``stamp``, queue series for the episode writer.

    ``append`` stamps values under the lock that orders the queue, so each series leaves in time order.
    Lossless series bypass the byte budget and drain first. For best-effort series the log counts
    drops and rejections. Without a stamp, ``append`` ignores all series.
    ``set_static`` retains values by reference, outside the queue. Read ``statics`` after ``close`` or
    when no writers are active.
    """

    def __init__(
        self,
        stamp: Callable[[], Time] | None = None,
        *,
        max_bytes: int = MAX_QUEUED_BYTES,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        self.statics: dict[str, Any] = {}
        self._stamp = stamp
        self._max_bytes = max_bytes
        self._clock_ns = clock_ns
        self._lock = Lock()
        self._lossless_by_series: dict[str, bool] = {}
        self._lossless: list[_Entry | ValueError] = []
        self._queue: deque[_Entry] = deque()
        self._bytes = 0
        self._closed = False
        self._dropped: Counter[str] = Counter()
        self._rejected: Counter[str] = Counter()
        self._reported_series: set[str] = set()
        self._reported_loss = False

    def __len__(self) -> int:
        return len(self._lossless) + len(self._queue)

    @property
    def dropped(self) -> dict[str, int]:
        """The count of the values that a full queue dropped, by series. Read it after ``close``."""
        return self._final(self._dropped)

    @property
    def rejected(self) -> dict[str, int]:
        """The count of the values that the log or the writer refused, by series. Read it after ``close``.

        ``drain`` still counts the values that the writer refuses, so read it on the thread that drains.
        """
        return self._final(self._rejected)

    def _final(self, counts: Counter[str]) -> dict[str, int]:
        # After close no append changes a count, so the copy takes no lock.
        if not self._closed:
            raise RuntimeError('The policy log counts its losses until it closes')
        return dict(counts)

    def set_static(self, name: str, value: Any) -> None:
        """Replace the value of ``name`` until the episode closes."""
        with self._lock:  # one lookup and replacement ordered against close
            if not self._closed:
                # Keep the old value alive until the lock is released; its destructor may itself record.
                _previous = self.statics.get(name)
                self.statics[name] = value
                return
        self._report_loss(name)

    @staticmethod
    def _owned(value: Any) -> Any:
        """``value``, with an array copied in the native byte order, which the recording stores."""
        return value.astype(value.dtype.newbyteorder('=')) if isinstance(value, np.ndarray) else value

    def append(self, name: str, value: Any, *, lossless: bool = False) -> None:
        """Queue ``value`` as the next value of the series ``name``, or of ``<name>.<key>`` for each mapping key.

        Keep ``lossless`` constant per series. A mapping of more than ``MAX_KEYS`` keys is rejected as one value.
        """
        if self._stamp is None:
            return
        if isinstance(value, Mapping) and len(value) <= MAX_KEYS:
            leaves = {f'{name}.{key}': leaf for key, leaf in value.items()}
        else:
            leaves = {name: value}
        sizes = {series: self._queued_bytes(leaf) for series, leaf in leaves.items()}
        reserved = self._reserve(sizes, lossless)
        if reserved is not None:
            for series, size in sizes.items():
                if size is None and not lossless:
                    self._report_reject(series, f'the log keeps no such {type(leaves[series]).__name__}')
            kept = [(series, self._owned(leaves[series]), size) for series, size in reserved.items()]
            if not kept or self._append(kept, lossless):
                return
        if lossless:
            raise RuntimeError(f'Cannot record lossless series {name} after the episode closed')
        self._report_loss(name)

    @staticmethod
    def _queued_bytes(value: Any) -> int | None:
        """The size that ``value`` counts in the queue, or ``None`` for a value that the log refuses.

        The log keeps an array of one dimension, as a vector signal of the recording does.
        """
        if isinstance(value, np.number | np.ndarray) and value.dtype.itemsize > _WIDEST_NUMBER:
            return None
        if isinstance(value, _NUMBERS) or (isinstance(value, int) and value in _INT64):
            return ENTRY_BYTES
        if isinstance(value, str | bytes):
            return ENTRY_BYTES + len(value)
        if isinstance(value, np.ndarray) and value.ndim == 1 and value.dtype.kind in ARRAY_KINDS:
            return ENTRY_BYTES + value.nbytes
        return None

    def _reserve(self, sizes: Mapping[str, int | None], lossless: bool) -> dict[str, int] | None:
        """Reserve bytes for best-effort values. Report errors to the drain even for unobserved worker calls."""
        with self._lock:  # at most MAX_KEYS counter updates or reservations
            if self._closed:
                return None
            reserved = {}
            for series, size in sizes.items():
                if self._lossless_by_series.setdefault(series, lossless) != lossless:
                    self._lossless.append(ValueError(f'Series {series} mixes lossless and best-effort samples'))
                elif lossless and size is None:
                    self._lossless.append(ValueError(f'Unsupported value for lossless series {series}'))
                elif lossless:
                    reserved[series] = 0
                elif size is None:
                    self._rejected[series] += 1
                elif self._bytes + size > self._max_bytes:
                    self._dropped[series] += 1
                else:
                    reserved[series] = size
                    self._bytes += size
            return reserved

    def _append(self, kept: list[tuple[str, Any, int]], lossless: bool) -> bool:
        """Queue each ``(series, value, size)`` of ``kept`` with one stamp, or free their bytes after ``close``."""
        assert self._stamp is not None, 'only a timestamped log queues series'
        with self._lock:  # one clock read, then at most MAX_KEYS appends
            if self._closed:
                self._bytes -= sum(size for _, _, size in kept)
                return False
            now = self._stamp()
            queue = self._lossless if lossless else self._queue
            queue.extend(_Entry(series, value, now, size) for series, value, size in kept)
            return True

    def drain(self, write: Callable[[str, Any, Time], None], budget_ns: int | None = None) -> None:
        """Write pending lossless values first. Use the remaining budget for best-effort values.

        ``write`` raises ``ValueError`` or ``TypeError`` for a value that it refuses.
        """
        deadline_ns = None if budget_ns is None else self._clock_ns() + budget_ns
        with self._lock:  # detach one batch so concurrent appends cannot prolong this pass
            pending, self._lossless = self._lossless, []
        for sample in pending:
            if isinstance(sample, ValueError):
                raise sample
            write(sample.series, sample.value, sample.time)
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
        """Stop accepting series and static values. The queued values stay for ``drain``."""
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
