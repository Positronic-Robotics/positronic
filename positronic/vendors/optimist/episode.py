"""One Optimist episode: the samples of the last seconds, when the next chunk is due, and the request that asks for it.

Optimist reads 16 composites over the last 1.5 s and the gripper poses at fixed lags. The client stack sends a sample
at a fixed rate, and most calls only add a sample to the history. A call asks Optimist for a chunk after the client
plays the last chunk and the arms settle, as Optimist's own client does (`apps/planner_harness/rig_client`).

The history runs on its own clock, which stops while the arms are parked (`HistoryClock`). So the history of a request
shows the last 1.5 s in which the arms moved, and the request's current sample is the latest one.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from positronic.vendors.optimist.wire import FPS, HISTORY_CONTRACT_VERSION, Field, grasp_points, state_between

HISTORY_FRAMES = 16
HISTORY_SECONDS = 1.5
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


def speed(earlier: Sample, later: Sample) -> float:
    """The higher grasp-point speed of the two arms from `earlier` to `later`, in m/s."""
    seconds = (later.time_ns - earlier.time_ns) / NS
    return float(np.linalg.norm(grasp_points(later.poses) - grasp_points(earlier.poses), axis=1).max()) / seconds


class History:
    """The samples of the last `horizon_s` of one episode, and the last sample before them, so the oldest query has a
    sample on each side. `horizon_s` is at least `HISTORY_SECONDS`, the reach of the composites.

    A composite at a query time is the one of the nearest sample, and of the earlier one of two at the same distance
    (`past_samples.nearest_sample_indices`). A pose at a query time is between the poses of the two samples around it
    (`wire.state_between`). A time before the first sample of the episode takes the first sample.
    """

    def __init__(self, horizon_s: float):
        self._horizon_ns = round(max(horizon_s, HISTORY_SECONDS) * NS)
        self._samples: deque[Sample] = deque()
        self._start_ns: int | None = None

    def push(self, sample: Sample) -> None:
        if self._samples and sample.time_ns <= self._samples[-1].time_ns:
            raise ValueError(f'Sample times must increase: {sample.time_ns} after {self._samples[-1].time_ns}')
        if self._start_ns is None:
            self._start_ns = sample.time_ns
        self._samples.append(sample)
        oldest_ns = sample.time_ns - self._horizon_ns
        while len(self._samples) > 1 and self._samples[1].time_ns <= oldest_ns:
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
        if then.time_ns >= self.latest.time_ns:
            return np.inf
        return speed(then, self.latest)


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

    def __init__(self, settle: Settle):
        self._settle = settle
        # The call that asked for the last chunk, its time and the seconds of the chunk, until the client reports how
        # long that call took.
        self._asked: tuple[int, int, float] | None = None
        # The start and the end of the last chunk.
        self._played: tuple[int, int] | None = None

    def asked(self, call_id: int, time_ns: int, chunk_s: float) -> None:
        self._asked, self._played = (call_id, time_ns, chunk_s), None

    def finished(self, calls: dict[int, float]) -> None:
        """Read the seconds that the finished `calls` took, by call id."""
        if self._asked is not None and self._asked[0] in calls:
            call_id, asked_ns, chunk_s = self._asked
            start_ns = asked_ns + round(calls[call_id] * NS)
            self._played = start_ns, start_ns + round(chunk_s * NS)
            self._asked = None

    def drop(self) -> None:
        """Forget the last chunk: the client dropped its plan."""
        self._asked = self._played = None

    @property
    def start_ns(self) -> int | None:
        """The start of the last chunk, once the client reports it."""
        return None if self._played is None else self._played[0]

    def playing(self, time_ns: int) -> bool:
        return self._played is not None and self._played[0] <= time_ns < self._played[1]

    def due(self, time_ns: int, live: History) -> bool:
        """Whether the next chunk is due at `time_ns`. `live` holds the samples on the client's clock."""
        if self._asked is not None:
            return False
        if self._played is None:
            return True
        end_ns = self._played[1]
        if time_ns < end_ns:
            return False
        timed_out = time_ns >= end_ns + round(self._settle.timeout_s * NS)
        return timed_out or live.speed(time_ns, self._settle.window_s) < self._settle.speed_m_s


class HistoryClock:
    """The time of the history of one episode, as Optimist's own client keeps it (`client.RigClient._advance_history`).

    The clock follows the client's clock. It stops while the arms are parked and the history covers its window: no
    chunk plays, and both grasp points move at most at the settle speed since the last sample. The arms hold while a
    chunk call runs, so that time is parked too.
    """

    def __init__(self, settle_speed_m_s: float):
        self._settle_speed = settle_speed_m_s
        self.time_ns = 0
        self._last: Sample | None = None

    def advance(self, sample: Sample, chunks: ChunkClock, covered: bool) -> bool:
        """Follow the client's clock to `sample`, and tell whether the time of the history moved. `covered` tells
        whether the history covers its window."""
        last, self._last = self._last, sample
        if last is None:
            self.time_ns = sample.time_ns
            return True
        since_ns = last.time_ns
        if covered:
            # No sample comes while a chunk call runs.
            if chunks.start_ns is not None and since_ns < chunks.start_ns <= sample.time_ns:
                since_ns = chunks.start_ns
            if not chunks.playing(since_ns) and speed(last, sample) <= self._settle_speed:
                return False
        if sample.time_ns <= since_ns:
            return False
        self.time_ns += sample.time_ns - since_ns
        return True


@dataclass(frozen=True)
class HistorySweep:
    """The move of both grippers before the first chunk, so that the history of the first request shows the arms move.
    The grippers go back by `distance_m` along their approach axes, and then forward again, each move over `seconds`.
    The defaults are those of Optimist's YAM rig (`rigs/yam_example.json`, `--history-sweep-s`)."""

    seconds: float = 1.5
    distance_m: float = 0.05

    @property
    def rows(self) -> int:
        """The rows of each move at 30 Hz, from the start pose to the end pose."""
        return round(self.seconds * FPS) + 1


def request(current: Sample, history: History, time_ns: int, lags_s: Sequence[float], prompt: str) -> dict:
    """Optimist's request for the `current` sample, with the history at `time_ns` that the server's contract asks
    for."""
    poses, is_pad = history.poses(time_ns, lags_s)
    return {
        Field.COMPOSITE: current.composite,
        Field.HISTORY_COMPOSITE: history.composites(time_ns),
        Field.STATE: current.poses,
        Field.STATE_HISTORY: poses,
        Field.STATE_HISTORY_LAGS: np.asarray(lags_s, dtype=np.float64),
        Field.STATE_HISTORY_IS_PAD: is_pad,
        Field.HISTORY_CONTRACT_VERSION: HISTORY_CONTRACT_VERSION,
        Field.PROMPT: prompt,
    }
