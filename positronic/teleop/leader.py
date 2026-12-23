"""Leader arms: arms that a person moves by hand, whose joints the teleop service sends as the targets of the follower
arms. A leader and its follower are the same arm model, so a joint target needs no inverse kinematics."""

import logging
import math
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import Protocol

import numpy as np

from positronic.utils import check_finite_nonnegative, check_finite_positive, check_positive_int


@dataclass(frozen=True)
class LeaderReading:
    """The joints in radians and the grip of a leader arm, 1 for closed, and the ``time.monotonic_ns()`` instant at
    which its controller last reported a change of state."""

    joints: np.ndarray
    grip: float
    taken_ns: int


class RestOutcome(Enum):
    """Where a leader arm is after its travel to rest."""

    AT_REST = 'at rest'
    NOT_AT_REST = 'not at rest'


class LeaderArm(Protocol):
    """A leader arm that a context opens: a person moves it by hand, and ``reading`` gives its last reading at once, or
    None before the first."""

    joint_count: int

    def reading(self) -> LeaderReading | None: ...

    def travel_to(self, joints: np.ndarray | None) -> None:
        """Drive the arm by its motors to ``joints`` and hold it there, until ``travel_to(None)`` frees it."""
        ...

    def rest(self) -> RestOutcome:
        """Drive the arm by its motors to rest, and wait for it."""
        ...

    def __enter__(self) -> 'LeaderArm': ...

    def __exit__(self, *exc: object) -> None: ...


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RestCheck:
    """How a leader arm checks its travel to rest: each joint within ``tolerance_rad`` of rest, in a reading taken
    once the travel ends. The travel may start, and the reading may come, ``margin_s`` late. A travel that starts
    again, as after a reconnect, counts as a new travel, and the check ends after ``max_travels`` travels."""

    tolerance_rad: float = 0.05
    margin_s: float = 2.0
    max_travels: int = 3

    def __post_init__(self):
        check_finite_positive(self.tolerance_rad, 'tolerance_rad')
        check_finite_positive(self.margin_s, 'margin_s')
        check_positive_int(self.max_travels, 'max_travels')


# The rest check of a leader arm that names none
DEFAULT_REST_CHECK = RestCheck()


class TravellingLeader(Protocol):
    """A leader arm whose motors drive its travels, and that reports the running travel."""

    def reading(self) -> LeaderReading | None: ...

    def travel_to(self, joints: np.ndarray | None) -> None: ...

    def travel_started(self) -> bool:
        """Whether the arm runs the target of the last ``travel_to``."""
        ...

    def travel_ends(self) -> float:
        """The ``time.monotonic()`` instant at which the running travel ends."""
        ...


def travel_to_rest(
    leader: TravellingLeader, name: str, rest: np.ndarray, check: RestCheck, poll_s: float
) -> RestOutcome:
    """Drive ``leader`` to ``rest``, and wait for the end of that travel and a reading at rest after it. ``name`` names
    the leader in the log, and ``poll_s`` is the time between two looks at the leader."""
    if leader.reading() is None:
        logger.error(f'{name} gave no reading, so it does not travel to rest')
        return RestOutcome.NOT_AT_REST
    leader.travel_to(rest)
    deadline = max(time.monotonic(), leader.travel_ends()) + check.margin_s
    while not leader.travel_started() and time.monotonic() < deadline:
        time.sleep(poll_s)
    if not leader.travel_started():
        logger.error(f'{name} did not start its travel to rest, and it can fall when idle')
        return RestOutcome.NOT_AT_REST
    ends, travels = leader.travel_ends(), 1
    while True:
        latest = leader.travel_ends()
        # A link that is down has no running travel
        if latest != ends and math.isfinite(latest):
            if travels == check.max_travels:
                logger.error(f'{name} started its travel to rest {travels + 1} times, and it can fall when idle')
                return RestOutcome.NOT_AT_REST
            ends, travels = latest, travels + 1
        reading = leader.reading()
        assert reading is not None
        gap = float(np.max(np.abs(reading.joints - rest)))
        if reading.taken_ns >= ends * 1e9 and gap <= check.tolerance_rad:
            logger.info(f'{name} is at rest')
            return RestOutcome.AT_REST
        if time.monotonic() >= ends + check.margin_s:
            logger.error(f'{name} is {gap:.2f} rad from rest, and it can fall when it goes idle')
            return RestOutcome.NOT_AT_REST
        time.sleep(poll_s)


class LinkState(StrEnum):
    """The state of the connection of the leader arms (`LeaderLink`)."""

    CLOSED = 'closed'
    OPENING = 'opening'
    HELD = 'held'
    RELEASING = 'releasing'


class LeaderLink:
    """The connection of the leader arms of a teleop service. A leader session opens it, and a release closes it with
    each leader at rest.

    ``open`` and ``start_opening`` want the leaders: they open them unless they are held. ``release``, and ``idle``
    after ``hold_sec``, want them no more: a held link releases at once, and an opening link releases once it is
    held. A release drives each leader to rest in a thread of its own, and closes the leaders once each one is at
    rest. A leader that is not at rest frees each leader and keeps them all held, until the next release. ``close``
    closes them at the stop, at rest or not. Each change of the state happens under one lock, in bounded steps; the
    opens, the travels and the log run outside it.
    """

    def __init__(self, leaders: Mapping[str | None, LeaderArm], hold_sec: float | None):
        if hold_sec is not None:
            check_finite_positive(hold_sec, 'hold_sec')
        self._leaders = leaders
        self._hold_sec = hold_sec
        self._changed = threading.Condition()
        self.state = LinkState.CLOSED
        self._opened = ExitStack()
        # Whether a session wants the leaders, and a count of the requests, so that a timer of an older idle does
        # nothing
        self._wanted = False
        self._requests = 0
        self._closing = False
        self._timer: threading.Timer | None = None
        # The transitions to log once the lock is free
        self._log_lines: list[str] = []

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Hold the lock for one bounded change of the state, and log its transitions after the lock is free."""
        with self._changed:
            yield
            lines, self._log_lines = self._log_lines, []
        for line in lines:
            logger.info(line)

    def _set(self, state: LinkState) -> None:
        """Hold the lock."""
        self._log_lines.append(f'The leader arms: {self.state} -> {state}')
        self.state = state
        self._changed.notify_all()

    def _request(self, wanted: bool) -> None:
        """Record a new request, and cancel the timer of an older idle. Hold the lock."""
        self._wanted = wanted
        self._requests += 1
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _claim_release(self) -> bool:
        """Claim the release of held leaders that no session wants. Hold the lock."""
        if self.state is not LinkState.HELD or self._wanted or self._closing:
            return False
        self._set(LinkState.RELEASING)
        return True

    def _start_release(self) -> None:
        threading.Thread(target=self._release, args=(False,), name='teleop-leader-release', daemon=True).start()

    def open(self) -> None:
        """Open each leader, unless they are held. Raise the failure of a leader that does not open, with each leader
        closed again."""
        with self._locked():
            self._request(wanted=True)
            self._changed.wait_for(lambda: self.state in (LinkState.CLOSED, LinkState.HELD))
            if self.state is LinkState.HELD:
                return
            self._set(LinkState.OPENING)
        try:
            with ExitStack() as opened:
                for leader in self._leaders.values():
                    opened.enter_context(leader)
                self._opened = opened.pop_all()
        except BaseException:
            with self._locked():
                self._set(LinkState.CLOSED)
            raise
        with self._locked():
            self._set(LinkState.HELD)
            # A release or an idle that came while the leaders opened
            release = self._claim_release()
        if release:
            self._start_release()

    def start_opening(self) -> None:
        """Open each leader in a thread of its own. A failure is in the log, and the next ``open`` tries again."""

        def open_or_log() -> None:
            try:
                self.open()
            # rules-allow: swallowed-error — the next `open` of a leader session opens again and raises the failure
            except Exception:
                logger.exception('The leader arms did not open')

        threading.Thread(target=open_or_log, name='teleop-leader-open', daemon=True).start()

    def idle(self) -> None:
        """Release the leaders ``hold_sec`` from now, unless a request comes first."""
        if self._hold_sec is None:
            return
        with self._locked():
            if self.state not in (LinkState.OPENING, LinkState.HELD):
                return
            self._request(wanted=True)
            self._timer = threading.Timer(self._hold_sec, self._release_after, (self._requests,))
            self._timer.daemon = True
            self._timer.start()

    def _release_after(self, requests: int) -> None:
        with self._locked():
            if requests != self._requests:
                return
            self._wanted = False
            release = self._claim_release()
        if release:
            self._start_release()

    def release(self) -> None:
        """Release the leaders that no session wants now: at once when they are held, or once they are."""
        with self._locked():
            self._request(wanted=False)
            release = self._claim_release()
        if release:
            self._start_release()

    @staticmethod
    def _rest(name: str | None, leader: LeaderArm) -> RestOutcome:
        """Drive ``leader`` to rest. A failure is in the log, and the leader is not at rest."""
        try:
            return leader.rest()
        except Exception:
            logger.exception(f'The leader arm {name} did not travel to rest')
            return RestOutcome.NOT_AT_REST

    def _release(self, final: bool) -> None:
        """Drive each leader to rest, and close the leaders if each one is at rest, or with ``final``. Else free each
        leader, and hold them all."""
        outcomes = [self._rest(name, leader) for name, leader in self._leaders.items()]
        if all(outcome is RestOutcome.AT_REST for outcome in outcomes) or final:
            try:
                self._opened.close()
            finally:
                with self._locked():
                    self._set(LinkState.CLOSED)
            return
        logger.error('A leader arm is not at rest, so the leader arms stay held. The next release tries again')
        for leader in self._leaders.values():
            leader.travel_to(None)
        with self._locked():
            self._set(LinkState.HELD)

    def close(self) -> None:
        """Wait for an open or a release that runs, and close the held leaders, at rest or not."""
        with self._locked():
            self._closing = True
            self._request(wanted=False)
            self._changed.wait_for(lambda: self.state in (LinkState.CLOSED, LinkState.HELD))
            if self.state is LinkState.CLOSED:
                return
            self._set(LinkState.RELEASING)
        self._release(final=True)


class LeaderFollow:
    """Whether a follower arm waits for its leader or follows it. A waiting follower follows once every joint of the
    leader is within ``meet_rad`` of the follower."""

    def __init__(self, meet_rad: float):
        check_finite_positive(meet_rad, 'meet_rad')
        self._meet_rad = meet_rad
        self.waiting = False
        self.on = False
        # The largest joint gap in radians between the leader and the follower at the last check of a wait
        self.gap: float | None = None

    def wait(self) -> None:
        self.waiting, self.on, self.gap = True, False, None

    def turn_off(self) -> None:
        self.waiting, self.on, self.gap = False, False, None

    def meet(self, leader: np.ndarray, follower: np.ndarray) -> None:
        """Start to follow while the follower waits and each joint of ``leader`` is near ``follower``."""
        if len(leader) != len(follower):
            raise ValueError(f'a leader with {len(leader)} joints cannot lead a follower with {len(follower)}')
        if not self.waiting:
            return
        self.gap = float(np.abs(leader - follower).max())
        if self.gap <= self._meet_rad:
            self.waiting, self.on, self.gap = False, True, None


class KeyClutch:
    """A clutch that one key turns on and off, for a station with no pedal. A press arms it, and it holds ``delay_sec``
    later, so the operator can walk from the key to the leader arms. The next press releases it at once, also in the
    countdown."""

    def __init__(self, delay_sec: float):
        check_finite_nonnegative(delay_sec, 'delay_sec')
        self._delay_ns = round(delay_sec * 1e9)
        # The instant at which the clutch holds, from a press until the next press
        self._holds_at_ns: int | None = None

    def press(self, now_ns: int) -> None:
        self._holds_at_ns = now_ns + self._delay_ns if self._holds_at_ns is None else None

    def release(self) -> None:
        self._holds_at_ns = None

    def held(self, now_ns: int) -> bool:
        return self._holds_at_ns is not None and now_ns >= self._holds_at_ns

    def seconds_left(self, now_ns: int) -> float | None:
        """The time until the clutch holds, 0 while it holds, or None while it is off."""
        if self._holds_at_ns is None:
            return None
        return max(0.0, (self._holds_at_ns - now_ns) / 1e9)
