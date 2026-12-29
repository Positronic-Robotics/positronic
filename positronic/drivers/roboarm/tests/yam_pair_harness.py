"""A harness that drives both YAM arms of the bimanual station on one mock clock, with random commands and chain faults.

With the arm-to-arm guard on, the pose port of each arm reaches the other arm through a link that loses, delays or
stops messages, and keeps the newest message as a pimm port does. The Menagerie judge measures how near the arms come
to each other and to the desk.

Run many cases and print what the judge found: ``uv run --locked python -m
positronic.drivers.roboarm.tests.yam_pair_harness --cases 200 --workers 4 --guard``.
"""

import argparse
import collections
import dataclasses
import functools
import json
import logging
import multiprocessing
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Generic, TypeVar

import numpy as np

import pimm
from pimm.tests.testing import MockClock
from positronic.drivers.faults import DeviceFault
from positronic.drivers.roboarm.arm_to_arm import ArmPose, SharedSpace
from positronic.drivers.roboarm.guard import BOUNDS_AT_REST_S
from positronic.drivers.roboarm.motion import Motion
from positronic.drivers.roboarm.tests import yam_harness as harness
from positronic.drivers.roboarm.tests.menagerie_judge import (
    ArmGap,
    MenagerieYam,
    MenagerieYamPair,
    PairVerdict,
    Source,
    judge,
    judge_gap,
)
from positronic.drivers.roboarm.yam.driver import DEFAULT_MOTION
from positronic.drivers.roboarm.yam.guard import yam_box
from positronic.drivers.utils import MoveAbandoned, MoveStatus
from positronic.tests.testing_coutils import RecordingEmitter

T = TypeVar('T')

MOUNTS = (harness.LEFT_MOUNT, harness.RIGHT_MOUNT)
# With two arms the desk is the only side: the arms meet over the middle of the desk.
SIDES = (harness.DESK_TOP,)


@dataclass(frozen=True)
class LinkFaults:
    """How the link between the pose ports of the two arms fails."""

    drop_rate: float = 0.0  # the part of the messages that the link loses once a newer message is sent
    delay_s: float = 0.0  # each message comes up to this late, so messages can come out of order
    stop_at_s: float | None = None  # the process of one arm stops this long after the start
    stopped_arm: int = 0  # which arm stops: 0 the left, 1 the right


@dataclass(frozen=True)
class PairCase:
    seed: int
    arms: tuple[harness.Case, harness.Case]  # the left arm, then the right arm
    link: LinkFaults
    duration_s: float


@dataclass
class PairTrace:
    case: PairCase
    traces: tuple[harness.Trace, harness.Trace]
    poses: tuple[list[ArmPose], list[ArmPose]]  # each pose that each arm sent
    answered_at: tuple[list[float], list[float]]  # when each blocking move of each arm had its answer
    other_arm_bindings: tuple[list[int], list[int]]  # each count that each arm sent of its commands that the other held


# Each arm reaches across the middle more often than in the cases of one arm
_PAIR_WEIGHTS = (3, 2, 3, 2, 6, 1, 1, 1)


def random_pair_case(seed: int) -> PairCase:
    """Random commands for each arm, chain faults, and a link that loses, delays and, at times, stops."""
    rng = np.random.default_rng(seed)
    duration_s = float(rng.uniform(4.0, 8.0))
    left, right = (harness.random_case(int(rng.integers(2**31)), mount, _PAIR_WEIGHTS, duration_s) for mount in MOUNTS)
    link = LinkFaults(
        drop_rate=float(rng.uniform(0.0, 0.5)) if rng.random() < 0.5 else 0.0,
        delay_s=float(rng.uniform(0.0, 0.03)) if rng.random() < 0.5 else 0.0,
        stop_at_s=float(rng.uniform(0.5, duration_s)) if rng.random() < 0.2 else None,
        stopped_arm=int(rng.integers(2)),
    )
    return PairCase(seed, (left, right), link, duration_s)


@dataclass(frozen=True)
class _InFlight(Generic[T]):
    comes_at: float
    count: int
    data: T
    lost: bool  # the next message replaces it


class _Link(pimm.SignalEmitter[T], pimm.SignalReceiver[T]):
    """One way of the link: the emitter of one arm, and the receiver of the other arm. A read gives the newest message
    that has come. As a pimm port does, the link keeps the newest message: it loses a message only when a newer one
    replaces it."""

    def __init__(self, clock: MockClock, faults: LinkFaults, rng: np.random.Generator):
        self.clock, self.faults, self.rng = clock, faults, rng
        self.in_flight: list[_InFlight[T]] = []
        self.sent: list[tuple[float, T]] = []  # each message that the arm sent, lost or not
        self.last: pimm.Message[T] | None = None
        self.stopped = False

    def _emit(self, data: T, time: pimm.Time) -> None:
        if self.stopped:
            return
        self.sent.append((self.clock.now(), data))
        lost = bool(self.rng.random() < self.faults.drop_rate)
        comes_at = self.clock.now() + self.rng.uniform(0.0, self.faults.delay_s)
        self.in_flight = [m for m in self.in_flight if not m.lost]
        self.in_flight.append(_InFlight(comes_at, len(self.sent), data, lost))

    def read(self) -> pimm.Message[T] | None:
        now = self.clock.now()
        come = [m for m in self.in_flight if m.comes_at <= now]
        if come:
            self.in_flight = [m for m in self.in_flight if m.comes_at > now]
            self.last = pimm.Message(max(come, key=lambda m: m.count).data)
        return self.last


class _Pair:
    """The two arms on one clock: each tick goes to the arm that wakes first."""

    PARK_S = 15.0  # how long the drivers run after the stop, to park the arms

    def __init__(
        self, runs: list[harness._Run], links: list[_Link], case: PairCase, clock: MockClock, clear_boxes: bool
    ):
        self.runs, self.links, self.case, self.clock = runs, links, case, clock
        self.clear_boxes = clear_boxes
        self.wake = [0.0, 0.0]
        self.calling: list[pimm.calls.Answer[MoveStatus] | None] = [None, None]
        self.answers: list[list[MoveStatus | Exception]] = [[], []]
        self.answered_at: tuple[list[float], list[float]] = ([], [])

    def _live(self) -> list[int]:
        return [k for k in range(2) if not self.runs[k].ended and not self.links[k].stopped]

    def _tick(self) -> None:
        k = min(self._live(), key=lambda arm: self.wake[arm])
        self.clock.set(max(self.clock.now(), self.wake[k]))
        self.wake[k] = self.clock.now() + self.runs[k].wait()

    def _collect(self, k: int) -> None:
        """Keep the answer of the blocking move of arm ``k`` once it has come."""
        calling = self.calling[k]
        if calling is None or not calling.done():
            return
        # rules-allow: swallowed-error — a refused move is an outcome of the case, which the trace keeps
        try:
            self.answers[k].append(calling.result())
        except Exception as exc:
            self.answers[k].append(exc)
        self.answered_at[k].append(self.clock.now())
        self.calling[k] = None

    def _serve(self, k: int, pending: list[harness.Step], elapsed: float) -> None:
        """Send the due steps of arm ``k``; a blocking step waits for its answer before the next step."""
        run = self.runs[k]
        self._collect(k)
        while pending and pending[0].at_s <= elapsed and self.calling[k] is None:
            step = pending.pop(0)
            if step.grip is not None:
                run.grip.push(step.grip)
            if step.kind == harness.Kind.BLOCKING:
                self.calling[k] = run.caller(step.cmd)
            else:
                run.commands.push(step.cmd)

    def _clear_box_of_each_arm(self) -> None:
        """Send each arm a ``set_bounds`` call with no box at rest, and raise where an arm does not answer None."""
        rest_until = self.clock.now() + BOUNDS_AT_REST_S
        while self._live() and self.clock.now() < rest_until:
            self._tick()
        answers = [run.bounds_caller(None) for run in self.runs]
        deadline = self.clock.now() + 1.0
        while self._live() and self.clock.now() < deadline and not all(answer.done() for answer in answers):
            self._tick()
        for answer in answers:
            if (result := answer.result()) is not None:
                raise AssertionError(f'a set_bounds call with no box answered {result}')

    def run(self) -> float:
        """Run the case, and return the clock time at which it starts."""
        deadline = self.clock.now() + 30.0
        while self._live() and self.clock.now() < deadline and not all(r.settled() for r in self.runs):
            self._tick()
        if self.clear_boxes:
            self._clear_box_of_each_arm()
        start, link = self.clock.now(), self.case.link
        for run in self.runs:
            if run.faults.stop_at_s is not None:
                run.chain.stop_at = start + run.faults.stop_at_s
        pending = [list(c.steps) for c in self.case.arms]
        while self._live() and self.clock.now() - start < self.case.duration_s:
            elapsed = self.clock.now() - start
            if link.stop_at_s is not None and elapsed >= link.stop_at_s:
                self.links[link.stopped_arm].stopped = True
            for k in range(2):
                self._serve(k, pending[k], elapsed)
            self._tick()
        for k, run in enumerate(self.runs):
            if not self.links[k].stopped:
                run.stop.stopped = True
        deadline = self.clock.now() + self.PARK_S
        while self._live() and self.clock.now() < deadline:
            self._tick()
            for k in range(2):
                self._collect(k)
        for k in range(2):
            self._collect(k)
        return start


def _box() -> Any:
    import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    return yam_box([sk.Side(name=s.name, kind='surface', n=s.normal, d=s.offset) for s in SIDES])


@harness.collect_after
def run_pair(
    case: PairCase,
    guard: bool,
    clear_boxes: bool = False,
    shared: bool | None = None,
    servo_on: bool = False,
    motion: Motion = DEFAULT_MOTION,
    blocked_timeout_s: float = SharedSpace.blocked_timeout_s,
) -> PairTrace:
    """Run both arms of ``case`` on one mock clock, with the box and the arm-to-arm guard when ``guard``, then stop
    the drivers, which park the arms. With ``clear_boxes``, a ``set_bounds`` call with no box goes to each arm at rest
    before the case. ``shared`` runs the arm-to-arm guard with no box, or the box with no arm-to-arm guard.
    ``servo_on`` runs each stream of world poses on the servo. ``motion`` limits the joints of each arm, and
    ``blocked_timeout_s`` is the ``SharedSpace`` setting of that name."""
    clock = MockClock()
    with pimm.World() as world:
        runs = []
        for arm, (mount, arm_case) in enumerate(zip(MOUNTS, case.arms, strict=True)):
            kwargs: dict[str, Any] = {'base_pose': mount, 'motion': motion}
            if guard:
                kwargs['box'] = _box()
            if guard if shared is None else shared:
                kwargs['shared_space'] = SharedSpace(goes_back=arm == 1, blocked_timeout_s=blocked_timeout_s)
            runs.append(harness._Run(arm_case, world, kwargs, clock=clock, servo_on=servo_on))
        links = [_Link(clock, case.link, np.random.default_rng(case.seed + 10 + k)) for k in range(2)]
        counts: tuple[RecordingEmitter[int], RecordingEmitter[int]] = (RecordingEmitter(), RecordingEmitter())
        for k, link in enumerate(links):
            runs[k].driver.pose._bind(link, clock=clock)
            runs[1 - k].driver.other_pose._bind(link)
            runs[k].driver.other_arm_bindings._bind(counts[k], clock=clock)
        pair = _Pair(runs, links, case, clock, clear_boxes)
        start = pair.run()
    left, right = (
        harness.Trace(
            c,
            np.array(r.chain.times),
            np.array(r.chain.sent),
            np.array(r.chain.where),
            start,
            answers,
            arm_meta=r.arm_metas.emitted[-1][1] if r.arm_metas.emitted else None,
        )
        for c, r, answers in zip(case.arms, runs, pair.answers, strict=True)
    )
    return PairTrace(
        case,
        (left, right),
        ([pose for _, pose in links[0].sent], [pose for _, pose in links[1].sent]),
        pair.answered_at,
        ([count for _, count in counts[0].emitted], [count for _, count in counts[1].emitted]),
    )


def _sampled(trace: harness.Trace, times: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``values`` of ``trace`` at ``times``: the last sample at or before each time, or the first sample."""
    at = np.clip(np.searchsorted(trace.times, times, side='right') - 1, 0, len(trace.times) - 1)
    return values[at]


def judge_pair(pair: PairTrace, model: MenagerieYamPair) -> dict[Source, PairVerdict]:
    """The least gap of the two arms and the count of touching samples: where the arms were, and where the drivers
    sent them, at each command that either chain took."""
    traces = pair.traces
    times = np.union1d(*(t.times for t in traces))
    found = {}
    for source in Source:
        values = [t.where if source is Source.ARM else t.sent for t in traces]
        sampled = [_sampled(t, times, v) for t, v in zip(traces, values, strict=True)]
        found[source] = judge_gap(
            model, times, (sampled[0][:, :6], sampled[1][:, :6]), (sampled[0][:, 6], sampled[1][:, 6]), source
        )
    return found


class MoveEnd(StrEnum):
    """How a blocking move of a case ended."""

    ARRIVED = 'arrived'
    BOUNDED = 'bounded'
    FAULT = 'fault'  # the driver answered a ``DeviceFault``
    ABANDONED = 'abandoned'  # the driver stopped before the move ended
    REFUSED = 'refused'  # the driver refused a malformed command

    @classmethod
    def of(cls, answer: MoveStatus | Exception) -> 'MoveEnd':
        match answer:
            case MoveStatus.ARRIVED:
                return cls.ARRIVED
            case MoveStatus.BOUNDED:
                return cls.BOUNDED
            case DeviceFault():
                return cls.FAULT
            case MoveAbandoned():
                return cls.ABANDONED
            case Exception():
                return cls.REFUSED
        raise ValueError(f'A blocking move does not end {answer}')


@dataclass(frozen=True)
class PairSummary:
    """What the judge found in one case of two arms."""

    seed: int
    guard: bool
    samples: int
    touches_arm: int  # the samples where the arms touch, where the arms were
    touches_sent: int  # the samples where the arms touch, at the joints that the drivers sent
    mutual_hold_s: float  # the longest time for which each arm held the other
    gap_arm: ArmGap
    gap_sent: ArmGap
    desk_m: float  # the least distance of either arm to the desk top, where the arms were
    travel_rad: tuple[float, float]  # how far the joints of each arm moved, summed over the joints
    answers: tuple[tuple[MoveEnd, ...], tuple[MoveEnd, ...]]  # how the blocking moves of each arm ended
    link: LinkFaults


def mutual_hold_s(poses: tuple[list[ArmPose], list[ArmPose]]) -> float:
    """The longest time for which each arm held the other, from the ``poses`` that the two arms sent."""
    left, right = poses
    if not left or not right:
        return 0.0
    before = np.searchsorted([pose.at for pose in left], [pose.at for pose in right], side='right') - 1
    return max(min(left[i].held_s, pose.held_s) for i, pose in zip(before, right, strict=True) if i >= 0)


def _travel(trace: harness.Trace) -> float:
    return float(np.abs(np.diff(trace.where[:, :6], axis=0)).sum())


def _answers(trace: harness.Trace) -> tuple[MoveEnd, ...]:
    return tuple(MoveEnd.of(answer) for answer in trace.answers)


def pair_summary(seed: int, guard: bool) -> PairSummary:
    """Run and judge the pair case of ``seed``, with the guards when ``guard``."""
    pair = run_pair(random_pair_case(seed), guard)
    gaps = judge_pair(pair, MenagerieYamPair(MOUNTS))
    desk = []
    for mount, trace in zip(MOUNTS, pair.traces, strict=True):
        verdict = judge(MenagerieYam(mount), SIDES, trace.times, trace.where[:, :6], trace.where[:, 6], Source.ARM)
        desk.append(verdict.least)
    return PairSummary(
        seed=seed,
        guard=guard,
        samples=sum(len(t.times) for t in pair.traces),
        touches_arm=gaps[Source.ARM].touches,
        touches_sent=gaps[Source.SENT].touches,
        mutual_hold_s=mutual_hold_s(pair.poses),
        gap_arm=gaps[Source.ARM].nearest,
        gap_sent=gaps[Source.SENT].nearest,
        desk_m=float(min(desk)),
        travel_rad=(_travel(pair.traces[0]), _travel(pair.traces[1])),
        answers=(_answers(pair.traces[0]), _answers(pair.traces[1])),
        link=pair.case.link,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Run random cases through both YAM drivers and judge them.')
    parser.add_argument('--cases', type=int, default=100)
    parser.add_argument('--first-seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--guard', action='store_true', help='run the box and the arm-to-arm guard')
    parser.add_argument('--out', type=Path, help='write one JSON line per case to this file')
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)  # a case refuses commands and loses its chain by design
    seeds = range(args.first_seed, args.first_seed + args.cases)
    with multiprocessing.Pool(args.workers) as pool:
        rows = pool.map(functools.partial(pair_summary, guard=args.guard), seeds)
    if args.out:
        with open(args.out, 'w') as out:
            out.writelines(json.dumps(dataclasses.asdict(row)) + '\n' for row in rows)
    touched = [r for r in rows if r.touches_arm or r.touches_sent]
    print(f'{len(rows)} cases, {len(touched)} where the arms touch')
    print(f'each arm held the other for {max(r.mutual_hold_s for r in rows):.2f}s at most')
    gap = min((r.gap_arm for r in rows), key=lambda g: g.distance)
    print(f'least gap where the arms were: {gap.distance * 1e3:.1f} mm, {gap.parts}')
    ended = collections.Counter(a for r in rows for arm in r.answers for a in arm)
    print(f'blocking moves: {", ".join(f"{count} {end}" for end, count in ended.items())}')
    least = min(rows, key=lambda r: r.desk_m)
    print(f'least distance to the desk: {least.desk_m * 1e3:.1f} mm, seed {least.seed}')


if __name__ == '__main__':
    main()
