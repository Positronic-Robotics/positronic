"""Leader arms: arms that a person moves by hand, whose joints the teleop service sends as the targets of the follower
arms. A leader and its follower are the same arm model, so a joint target needs no inverse kinematics."""

import logging
import math
import queue
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import Protocol

import numpy as np

from positronic.drivers.roboarm.motion import travel_has_arrived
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
        if travel_has_arrived(reading.joints, reading.taken_ns / 1e9, rest, ends, check.tolerance_rad):
            logger.info(f'{name} is at rest')
            return RestOutcome.AT_REST
        if time.monotonic() >= ends + check.margin_s:
            gap = float(np.max(np.abs(reading.joints - rest)))
            logger.error(f'{name} is {gap:.2f} rad from rest, and it can fall when it goes idle')
            return RestOutcome.NOT_AT_REST
        time.sleep(poll_s)


# The name of the owner thread of a `LeaderLink`
LINK_THREAD_NAME = 'teleop-leader-link'


class LinkState(StrEnum):
    """The state of the connection of the leader arms (`LeaderLink`)."""

    CLOSED = 'closed'
    OPENING = 'opening'
    HELD = 'held'
    RELEASING = 'releasing'


class _Ask(Enum):
    """What a caller asks of the owner thread of a `LeaderLink`."""

    OPEN = 'open'
    START_OPENING = 'start opening'
    RELEASE_LATER = 'release later'
    RELEASE = 'release'
    CLOSE = 'close'


@dataclass(frozen=True)
class _Command:
    ask: _Ask
    # The `time.monotonic()` instant at which the caller sent it
    sent: float
    reply: Future[None]


class LeaderLink:
    """The connection of the leader arms of a teleop service. A leader session opens it, and a release closes it with
    each leader at rest.

    One owner thread holds the state and does each open, travel and close; ``start`` starts it. Each method sends it a
    command in order; ``open`` and ``close`` wait for its reply. ``open`` and ``start_opening`` open the leaders unless
    they are held. ``release`` releases held leaders at once, and ``release_later`` ``hold_sec`` after its call, unless
    a command that comes later cancels it. A release drives each leader to rest, and closes the leaders once each one
    is at rest. A leader that is not at rest frees each leader and keeps them all held, until the next release.
    ``close`` closes them at the stop, at rest or not, and ends the owner thread.
    """

    # The commands whose caller waits for the reply, and so gets their failure
    _WAITED = frozenset({_Ask.OPEN, _Ask.CLOSE})

    def __init__(self, leaders: Mapping[str | None, LeaderArm], hold_sec: float | None):
        if hold_sec is not None:
            check_finite_positive(hold_sec, 'hold_sec')
        self._leaders = leaders
        self._hold_sec = hold_sec
        # Only the owner thread writes the state and the fields below it
        self.state = LinkState.CLOSED
        self._opened = ExitStack()
        # The `time.monotonic()` instant of a later release
        self._release_at: float | None = None
        # Whether a close has ended the work of the owner
        self._closed = False
        self._commands: queue.SimpleQueue[_Command] = queue.SimpleQueue()
        # The lock puts the start and the stop of the owner and each new command in one order, so that no command
        # waits for an owner that does not run
        self._sending = threading.Lock()
        self._running = False
        self._owner = threading.Thread(target=self._own, name=LINK_THREAD_NAME, daemon=True)

    def _set(self, state: LinkState) -> None:
        logger.info(f'The leader arms: {self.state} -> {state}')
        self.state = state

    @staticmethod
    def _rest(name: str | None, leader: LeaderArm) -> RestOutcome:
        """Drive ``leader`` to rest. A failure is in the log, and the leader is not at rest."""
        try:
            return leader.rest()
        except Exception:
            logger.exception(f'The leader arm {name} did not travel to rest')
            return RestOutcome.NOT_AT_REST

    def _open(self) -> None:
        if self.state is LinkState.HELD:
            return
        self._set(LinkState.OPENING)
        try:
            with ExitStack() as opened:
                for leader in self._leaders.values():
                    opened.enter_context(leader)
                self._opened = opened.pop_all()
        except BaseException:
            self._set(LinkState.CLOSED)
            raise
        self._set(LinkState.HELD)

    def _release(self, final: bool) -> None:
        """Drive each held leader to rest, and close the leaders if each one is at rest, or with ``final``. Else free
        each leader, and hold them all."""
        if self.state is not LinkState.HELD:
            return
        self._set(LinkState.RELEASING)
        outcomes = [self._rest(name, leader) for name, leader in self._leaders.items()]
        if all(outcome is RestOutcome.AT_REST for outcome in outcomes) or final:
            try:
                self._opened.close()
            finally:
                self._set(LinkState.CLOSED)
            return
        logger.error('A leader arm is not at rest, so the leader arms stay held. The next release tries again')
        failures: list[Exception] = []
        for leader in self._leaders.values():
            try:
                leader.travel_to(None)
            except Exception as error:
                failures.append(error)
        self._set(LinkState.HELD)
        if failures:
            raise ExceptionGroup('A leader arm is not free', failures)

    def _do(self, command: _Command) -> None:
        match command.ask:
            case _Ask.OPEN | _Ask.START_OPENING:
                self._release_at = None
                self._open()
            case _Ask.RELEASE_LATER:
                if self._hold_sec is not None and self.state is LinkState.HELD:
                    self._release_at = command.sent + self._hold_sec
            case _Ask.RELEASE:
                self._release_at = None
                self._release(final=False)
            case _Ask.CLOSE:
                self._release_at = None
                self._closed = True
                self._release(final=True)

    def _serve(self) -> None:
        """Do the next command, or a later release when its time comes first."""
        timeout = None if self._release_at is None else max(0.0, self._release_at - time.monotonic())
        try:
            command = self._commands.get(timeout=timeout)
        except queue.Empty:
            command = _Command(_Ask.RELEASE, time.monotonic(), Future())
        try:
            self._do(command)
        # rules-allow: swallowed-error — a caller that waits gets the failure, and the next open tries again
        except Exception as error:
            command.reply.set_exception(error)
            if command.ask not in self._WAITED:
                logger.exception(f'The leader arms did not {command.ask.value}')
        except BaseException as error:
            command.reply.set_exception(error)
            raise
        else:
            command.reply.set_result(None)

    @staticmethod
    def _answer_not_running(command: _Command) -> None:
        if command.ask is _Ask.CLOSE:
            command.reply.set_result(None)
        else:
            command.reply.set_exception(RuntimeError('The leader link does not run, so it takes no command'))

    def _own(self) -> None:
        try:
            while not self._closed:
                self._serve()
        finally:
            # Bounded: one flag write
            with self._sending:
                self._running = False
            while True:
                try:
                    self._answer_not_running(self._commands.get_nowait())
                except queue.Empty:
                    break

    def start(self) -> None:
        """Start the owner thread, once. A command before the start or after the close gets an answer at once."""
        # Bounded: one flag write
        with self._sending:
            self._running = True
        self._owner.start()

    def _send(self, ask: _Ask) -> Future[None]:
        command = _Command(ask, time.monotonic(), Future())
        # Bounded: one flag read and one put on a queue with no size limit
        with self._sending:
            running = self._running
            if running:
                self._commands.put(command)
        if not running:
            self._answer_not_running(command)
        return command.reply

    def open(self) -> None:
        """Open each leader, unless they are held. Raise the failure of a leader that does not open, with each leader
        closed again."""
        self._send(_Ask.OPEN).result()

    def start_opening(self) -> None:
        """Open each leader, unless they are held, and do not wait. A failure is in the log, and the next ``open``
        tries again."""
        self._send(_Ask.START_OPENING)

    def release_later(self) -> None:
        """Release held leaders ``hold_sec`` from now, unless a later command comes first."""
        self._send(_Ask.RELEASE_LATER)

    def release(self) -> None:
        """Release held leaders once the commands before it are done, and do not wait."""
        self._send(_Ask.RELEASE)

    def close(self) -> None:
        """Close the held leaders, at rest or not, once the commands before it are done, and end the owner thread."""
        self._send(_Ask.CLOSE).result()
        if self._owner.ident is not None:
            self._owner.join()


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
