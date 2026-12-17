"""One Optimist episode: the samples of the last seconds, when the next chunk is due, and the request that asks for it.

Optimist reads 16 composites over the last 1.5 s and the gripper poses at fixed lags. The client stack sends a sample
at a fixed rate, and most calls only add a sample to the history. A call asks Optimist for a chunk after the client
plays the last chunk and the arms settle, as Optimist's own client does (`apps/planner_harness/rig_client`).
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from positronic.vendors.optimist.wire import HISTORY_CONTRACT_VERSION, Field, grasp_points, state_between

HISTORY_FRAMES = 16
HISTORY_SECONDS = 1.5
# The history keeps this much more than it reads, so the oldest query has a sample on each side.
HISTORY_SLACK_S = 0.25
# A time this much before the first sample is still on it (`past_samples.START_TIME_TOLERANCE_S`).
START_TOLERANCE_NS = 1
NS = 1e9


def to_ns(seconds: Sequence[float] | np.ndarray) -> np.ndarray:
    """`seconds` as whole nanoseconds."""
    return np.round(np.asarray(seconds, dtype=np.float64) * NS).astype(np.int64)


def frame_offsets_s() -> np.ndarray:
    """The offsets of the history composites from now, oldest first: 16 frames spread over the 1.5 s before now."""
    spacing = HISTORY_SECONDS / HISTORY_FRAMES
    return -HISTORY_SECONDS + spacing * np.arange(HISTORY_FRAMES)


@dataclass(frozen=True)
class Sample:
    """One sample of the client: its time on the client's clock, its composite and its gripper poses."""

    time_ns: int
    composite: np.ndarray
    poses: np.ndarray


class History:
    """The samples of the last `horizon_s` and `HISTORY_SLACK_S` of one episode. `horizon_s` is at least
    `HISTORY_SECONDS`, the reach of the composites.

    A composite at a query time is the one of the nearest sample, and of the earlier one of two at the same distance
    (`past_samples.nearest_sample_indices`). A pose at a query time is between the poses of the two samples around it
    (`wire.state_between`). A time before the first sample of the episode takes the first sample.
    """

    def __init__(self, horizon_s: float):
        self._keep_ns = round((max(horizon_s, HISTORY_SECONDS) + HISTORY_SLACK_S) * NS)
        self._samples: deque[Sample] = deque()
        self._start_ns: int | None = None

    def push(self, sample: Sample) -> None:
        if self._samples and sample.time_ns <= self._samples[-1].time_ns:
            raise ValueError(f'Sample times must increase: {sample.time_ns} after {self._samples[-1].time_ns}')
        if self._start_ns is None:
            self._start_ns = sample.time_ns
        self._samples.append(sample)
        oldest_ns = sample.time_ns - self._keep_ns
        while self._samples[0].time_ns < oldest_ns:
            self._samples.popleft()

    @property
    def latest(self) -> Sample:
        return self._samples[-1]

    def covers(self, time_ns: int) -> bool:
        """Whether the episode has a sample at least `HISTORY_SECONDS` before `time_ns`."""
        return self._start_ns is not None and self._start_ns <= time_ns - round(HISTORY_SECONDS * NS)

    def _times(self) -> np.ndarray:
        return np.array([sample.time_ns for sample in self._samples], dtype=np.int64)

    def _nearest(self, query_ns: np.ndarray) -> list[Sample]:
        times = self._times()
        after = np.clip(np.searchsorted(times, query_ns), 0, len(times) - 1)
        before = np.clip(after - 1, 0, len(times) - 1)
        nearest = np.where(np.abs(times[before] - query_ns) <= np.abs(times[after] - query_ns), before, after)
        return [self._samples[index] for index in nearest]

    def composites(self, time_ns: int) -> np.ndarray:
        """The composites at `frame_offsets_s` from `time_ns`, oldest first."""
        return np.stack([sample.composite for sample in self._nearest(time_ns + to_ns(frame_offsets_s()))])

    def _poses_at(self, query_ns: int) -> np.ndarray:
        after = int(np.searchsorted(self._times(), query_ns))
        if after == 0:
            return self._samples[0].poses
        if after == len(self._samples):
            return self._samples[-1].poses
        earlier, later = self._samples[after - 1], self._samples[after]
        if later.time_ns == query_ns:
            return later.poses
        return state_between(
            earlier.poses, later.poses, (query_ns - earlier.time_ns) / (later.time_ns - earlier.time_ns)
        )

    def poses(self, time_ns: int, lags_s: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """The gripper poses `lags_s` before `time_ns`, and which lags reach before the first sample."""
        query_ns = time_ns - to_ns(lags_s)
        rows = np.stack([self._poses_at(int(query)) for query in query_ns]).astype(np.float32)
        assert self._start_ns is not None, 'An empty history has no poses'
        return rows, query_ns < self._start_ns - START_TOLERANCE_NS

    def speed(self, time_ns: int, window_s: float) -> float:
        """The higher grasp-point speed of the two arms, in m/s, over the last `window_s` before `time_ns`; an infinite
        speed with no earlier sample."""
        (then,) = self._nearest(time_ns - to_ns([window_s]))
        now = self.latest
        if then.time_ns >= now.time_ns:
            return np.inf
        seconds = (now.time_ns - then.time_ns) / NS
        return float(np.linalg.norm(grasp_points(now.poses) - grasp_points(then.poses), axis=1).max()) / seconds


@dataclass(frozen=True)
class Settle:
    """When the arms count as settled after a chunk: both grasp points move slower than `speed_m_s` over the last
    `window_s`, or `timeout_s` passed after the chunk played. The defaults are those of Optimist's own client."""

    speed_m_s: float = 0.02
    window_s: float = 0.12
    timeout_s: float = 2.0


class ChunkClock:
    """When the next chunk is due, on the client's clock.

    A chunk starts when the client reads its answer, which the client reports as the time of the call. The next chunk
    is due after the chunk plays and the arms settle. Before the first chunk and after the client drops its plan, a
    chunk is due at once.
    """

    def __init__(self, chunk_s: float, settle: Settle):
        self._chunk_ns = round(chunk_s * NS)
        self._settle = settle
        # The call that asked for the last chunk and its time, until the client reports how long that call took.
        self._asked: tuple[int, int] | None = None
        self._end_ns: int | None = None

    def asked(self, call_id: int, time_ns: int) -> None:
        self._asked, self._end_ns = (call_id, time_ns), None

    def finished(self, calls: dict[int, float]) -> None:
        """Read the seconds that the finished `calls` took, by call id."""
        if self._asked is not None and self._asked[0] in calls:
            call_id, asked_ns = self._asked
            self._end_ns = asked_ns + round(calls[call_id] * NS) + self._chunk_ns
            self._asked = None

    def drop(self) -> None:
        """Forget the last chunk: the client dropped its plan."""
        self._asked = self._end_ns = None

    def due(self, time_ns: int, history: History) -> bool:
        if self._asked is not None:
            return False
        if self._end_ns is None:
            return True
        if time_ns < self._end_ns:
            return False
        timed_out = time_ns >= self._end_ns + round(self._settle.timeout_s * NS)
        return timed_out or history.speed(time_ns, self._settle.window_s) < self._settle.speed_m_s


def request(history: History, lags_s: Sequence[float], prompt: str) -> dict:
    """Optimist's request for the latest sample of `history`, with the history that the server's contract asks for."""
    now = history.latest
    poses, is_pad = history.poses(now.time_ns, lags_s)
    return {
        Field.COMPOSITE: now.composite,
        Field.HISTORY_COMPOSITE: history.composites(now.time_ns),
        Field.STATE: now.poses,
        Field.STATE_HISTORY: poses,
        Field.STATE_HISTORY_LAGS: np.asarray(lags_s, dtype=np.float64),
        Field.STATE_HISTORY_IS_PAD: is_pad,
        Field.HISTORY_CONTRACT_VERSION: HISTORY_CONTRACT_VERSION,
        Field.PROMPT: prompt,
    }
