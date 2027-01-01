"""Shared by the drivers: the handles a run owns, the moves a device is asked to make, and the rate of its commands."""

import logging
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Generic, TypeVar

import numpy as np

import pimm
from pimm.time import EMITTED_WALL
from positronic import telemetry
from positronic.telemetry_keys import ATTR_COMMAND_AGE_MS, ATTR_COMMAND_SYNC, SPAN_DRIVER_COMMAND

logger = logging.getLogger(__name__)

T = TypeVar('T')


@dataclass(frozen=True)
class SendPeriod:
    """The commands that a driver sent to its device in ``seconds``, and the longest time between two of them."""

    count: int
    seconds: float
    longest_gap_s: float

    @property
    def rate_hz(self) -> float:
        return self.count / self.seconds


class SendRate:
    """Counts the commands that a driver sends to its device, in periods of ``period_s`` or longer. A period ends at the
    command that starts the next one."""

    def __init__(self, period_s: float):
        self._period_s = period_s
        self._begun_at: float | None = None  # None before the first command
        self._sent_at = 0.0
        self._count = 0
        self._longest_gap_s = 0.0

    def sent(self, now: float) -> SendPeriod | None:
        """Count a command sent at ``now``. Return the period that it ends, or None while the period goes on."""
        if self._begun_at is None:
            self._begun_at = self._sent_at = now
            return None
        self._count += 1
        self._longest_gap_s = max(self._longest_gap_s, now - self._sent_at)
        self._sent_at = now
        if now - self._begun_at < self._period_s:
            return None
        period = SendPeriod(self._count, now - self._begun_at, self._longest_gap_s)
        self._begun_at, self._count, self._longest_gap_s = now, 0, 0.0
        return period


class MoveStatus(Enum):
    """Where a move stands. A blocking move answers ARRIVED or BOUNDED."""

    MOVING = auto()
    ARRIVED = auto()
    GAVE_UP = auto()
    BOUNDED = auto()  # the arm settled where a workspace guard shortened the target


class StallRefusal(Enum):
    """What ``Moves.refuse_after_stall`` did."""

    NO_STALL = auto()
    WAITS_FOR_MOVE = auto()  # the loop stalled, and the refusal waits for the move in flight to end
    REFUSED = auto()  # the loop stalled, and each request that waited got the refusal


class RecoveryOutcome(Enum):
    """Whether the device came out of error."""

    CLEARED = auto()
    NOT_CLEARED = auto()


class RecoveryAsReady(pimm.calls.Call[None, None]):
    """A recover call that a driver answers as a ready call: an answer with no error is ``CLEARED``."""

    def __init__(self, call: pimm.calls.Call[None, RecoveryOutcome]):
        self._call = call

    @property
    def request(self) -> None:
        return None

    def set_result(self, value: None) -> None:
        self._call.set_result(RecoveryOutcome.CLEARED)

    def set_exception(self, exc: BaseException) -> None:
        self._call.set_exception(exc)


class RecoveryStep(Enum):
    """The step a recover call is at. The answer to the call says how it ended."""

    IDLE = auto()  # no recover call runs
    CONNECTING = auto()  # the arm is prepared through Desk, and the driver connects to it
    REBOOTING = auto()  # the control box reboots, which takes minutes


class MoveAbandoned(RuntimeError):
    """A move the world came down under."""

    # Defaulted rather than fixed: an exception crossing a process boundary is rebuilt from its ``args``
    def __init__(self, message: str = 'the world stopped before the move arrived'):
        super().__init__(message)


class MoveRefused(RuntimeError):
    """A move the arm would not take: it holds an error the driver could not clear in time.

    ``error_message`` is the arm's own error message. ``moved_rad`` is the largest joint motion the arm
    made while the driver tried to recover.
    """

    def __init__(self, error_message: str, moved_rad: float):
        self.error_message = error_message
        self.moved_rad = moved_rad
        super().__init__(f'the arm refused the move: {error_message}; moved {moved_rad:.3f} rad while recovering')

    # An exception crosses the process boundary rebuilt from this call, so both fields survive it.
    def __reduce__(self):
        return (MoveRefused, (self.error_message, self.moved_rad))


@dataclass
class CommandReceipt:
    """When a driver read one command, for the ``driver.command`` span that ends when the device takes it."""

    read_ns: int  # epoch nanoseconds, the bound a span takes
    sync: bool
    emitted_wall_ns: int | None  # the command's monotonic emission time, absent on a call
    _read_wall_ns: int = field(default_factory=time.monotonic_ns, init=False, repr=False)
    _recorded: bool = field(default=False, init=False, repr=False)

    def applied(self) -> None:
        """Record the ``driver.command`` span from the read to now: the device took the command.

        Call it after the write to the device returns. A second call records nothing.
        """
        if self._recorded:
            return
        self._recorded = True
        if not telemetry.enabled(telemetry.Level.STEP):
            return
        attrs: dict[str, bool | float] = {ATTR_COMMAND_SYNC: self.sync}
        if self.emitted_wall_ns is not None:
            attrs[ATTR_COMMAND_AGE_MS] = (self._read_wall_ns - self.emitted_wall_ns) / 1e6
        telemetry.record_span(SPAN_DRIVER_COMMAND, self.read_ns, time.time_ns(), telemetry.Level.STEP, **attrs)


class Moves(Generic[T]):
    """Both ways a device is asked to move, and the move it has in flight.

    A synchronous move is a call: its asker waits to hear the device arrive, and owns the device until it
    does. An asynchronous move is a streamed setpoint nobody waits on. A driver whose loop can be held for
    the whole travel answers a call within the tick it takes it, and so never has one in flight.
    """

    # A loop run with no yield longer than this refuses each move that waited: its asker may have given up on it.
    STALL_S = 30.0

    def __init__(self, sync_move: pimm.calls.ControlSystemHandler[T, MoveStatus], async_move: pimm.SignalReceiver[T]):
        self._sync_move = sync_move
        self._async_move = async_move
        self._call: pimm.calls.Call[T, MoveStatus] | None = None
        self._target: np.ndarray | float = 0.0
        self._tol = 0.0
        self._deadline = 0.0
        self._arrived = MoveStatus.ARRIVED  # what the move in flight answers once the device reads back at its target
        # A move settled but not yet answered, with what to answer it with
        self._settled: tuple[pimm.calls.Call[T, MoveStatus], MoveStatus | TimeoutError] | None = None
        # Set by a move that does not arrive, cleared by the next that does: the device is not where it was put
        self.errored = False
        self._receipt: CommandReceipt | None = None  # the request read last, until the driver takes its receipt
        self._resumed_at: float | None = None  # when the driver loop last ran again; None before it reports one
        self._stalled = False  # a loop run since the last refusal went past `STALL_S` with no yield

    def __enter__(self) -> 'Moves[T]':
        return self

    def __exit__(self, exc_type, exc: BaseException | None, tb) -> None:
        self.abandon(exc)

    @property
    def active(self) -> bool:
        return self._call is not None

    @property
    def settled(self) -> bool:
        """The move is over and its asker not yet told."""
        return self._settled is not None

    @property
    def busy(self) -> bool:
        """A move owns the device: one is in flight, or one has settled and its asker is still owed the news."""
        return self.active or self.settled

    @property
    def target(self) -> np.ndarray | float:
        """What the move in flight asked for."""
        assert self._call is not None, 'no move is in flight'
        return self._target

    def next_request(self) -> pimm.calls.Call[T, MoveStatus] | T | None:
        """What the device is asked for now: a call whose asker waits to hear it arrive, a streamed setpoint
        nobody waits on, or nothing.

        A call comes first, because a signal holds only its latest value and a setpoint read in the same tick
        would be lost. A device a move already owns is asked for nothing.
        """
        request, emitted_wall_ns = (None, None) if self.busy else self._read_request()
        sync = isinstance(request, pimm.calls.Call)
        self._receipt = None if request is None else CommandReceipt(time.time_ns(), sync, emitted_wall_ns)
        return request

    def take(self) -> CommandReceipt | None:
        """The receipt of the request ``next_request`` returned last, or None when it returned nothing or the receipt
        is taken already."""
        receipt, self._receipt = self._receipt, None
        return receipt

    def _read_request(self) -> tuple[pimm.calls.Call[T, MoveStatus] | T | None, int | None]:
        """The waiting call, else the new setpoint with its emission time."""
        if (call := next(self._sync_move.incoming(), None)) is not None:
            return call, None
        if (msg := pimm.read_updated(self._async_move)) is None:
            return None, None
        return pimm.message_value(msg), msg.time.get(EMITTED_WALL)

    def resumed(self, now: float) -> None:
        """The driver loop runs again at ``now``, after it gave control back to the world."""
        self._resumed_at = now

    def yielded(self, now: float) -> None:
        """The driver loop gives control back to the world at ``now``."""
        self._stalled |= self._resumed_at is not None and now - self._resumed_at > self.STALL_S

    def refuse_after_stall(self, now: float, stalled: BaseException) -> StallRefusal:
        """After a loop run longer than ``STALL_S`` with no yield, answer each call that waits with ``stalled`` and
        drop the setpoint that waits. A move in flight goes on, and the calls behind it get the refusal when it
        ends."""
        if self._resumed_at is None or (not self._stalled and now - self._resumed_at <= self.STALL_S):
            return StallRefusal.NO_STALL
        if self.busy:
            self._stalled = True
            return StallRefusal.WAITS_FOR_MOVE
        self._stalled, self._resumed_at = False, now
        refused = 0
        while (call := next(self._sync_move.incoming(), None)) is not None:
            call.set_exception(stalled)
            refused += 1
        dropped = pimm.read_updated(self._async_move) is not None
        if refused or dropped:
            logger.warning(f'Refused {refused} calls and dropped {int(dropped)} setpoints: {stalled}')
        return StallRefusal.REFUSED

    def drain_async(self) -> None:
        """Discard the streamed setpoint that waits, if there is one."""
        pimm.value_updated(self._async_move)

    def accept(
        self,
        call: pimm.calls.Call[T, MoveStatus],
        target: np.ndarray | float,
        tol: float,
        now: float,
        timeout_s: float,
        arrived: MoveStatus = MoveStatus.ARRIVED,
    ) -> None:
        """Take `call` as the move in flight, aiming at `target` within `tol`, with `timeout_s` to get there.

        `arrived` is the answer once the device reads back at `target`: BOUNDED where a guard shortened the target.
        """
        self._call, self._target, self._tol, self._arrived = call, target, tol, arrived
        self._deadline = now + timeout_s

    def fail(self, exc: BaseException) -> None:
        """Hand a settled move its own outcome, and `exc` to one still in flight. Both, if there are both."""
        self.answer()
        if self._call is None:
            return
        self._call.set_exception(exc)
        self._call, self.errored = None, True

    def abandon(self, exc: BaseException | None) -> None:
        """Answer the move this device took; the world answers what it never reached."""
        self.fail(exc or MoveAbandoned())

    def settle(self, position: np.ndarray | float, now: float) -> MoveStatus:
        """Where the move in flight stands, once the device reads back at ``position``.

        ARRIVED and GAVE_UP end the move without answering it; ``answer`` hands the outcome over.
        """
        assert self._call is not None, 'no move is in flight'
        if bool(np.all(np.abs(np.asarray(position) - np.asarray(self._target)) < self._tol)):
            self._settled, self._call, self.errored = (self._call, self._arrived), None, False
            return MoveStatus.ARRIVED
        if now >= self._deadline:
            short = TimeoutError(f'stopped at {np.round(position, 3)}, short of {np.round(self._target, 3)}')
            self._settled, self._call, self.errored = (self._call, short), None, True
            return MoveStatus.GAVE_UP
        return MoveStatus.MOVING

    def answer(self) -> None:
        """Hand a settled move its outcome, once the state that goes with it is published."""
        if self._settled is None:
            return
        call, outcome = self._settled
        self._settled = None
        if isinstance(outcome, MoveStatus):
            call.set_result(outcome)
        else:
            call.set_exception(outcome)


class DriverRun(Generic[T]):
    """What a driver has only while it runs: the clock it reads, the rate it ticks at, the stop it watches,
    and the moves it is asked to make.

    ``World.start`` pickles a background control system, so none of it survives being built in ``__init__``.
    """

    def __init__(
        self,
        sync_move: pimm.calls.ControlSystemHandler[T, MoveStatus],
        async_move: pimm.SignalReceiver[T],
        should_stop: pimm.SignalReceiver,
        clock: pimm.Clock,
        hz: float,
    ):
        self.should_stop = should_stop
        self.clock = clock
        self.limiter = pimm.RateLimiter(clock, hz=hz)
        self.moves = Moves[T](sync_move, async_move)


@contextmanager
def log_failure(request: object) -> Iterator[None]:
    """Log whatever the block raises against ``request``, the counterpart of ``pimm.calls.raise_to`` for a
    setpoint nobody is waiting on."""
    try:
        yield
    # rules-allow: swallowed-error — a command stream cannot end the run; the next setpoint supersedes
    except Exception as exc:
        logger.warning(f'{request} not applied: {exc}')


_GRIP_TIMEOUT_S = 3.0  # fingers stopped by what they are holding never reach their target
_GRIP_TOL = 0.05  # the fingers report width, so arrival is judged from the reading


def finite_grip(grip: float) -> float:
    """``grip`` as a float; raises what is no width at all."""
    grip = float(grip)
    if not math.isfinite(grip):
        raise ValueError(f'{grip} is not a grip width')
    return grip


def _clamped(grip: float) -> float:
    """``grip`` saturated to the range the fingers report back; raises what is no width at all.

    ``min``/``max`` order NaN by whichever side it lands on, so saturating it silently yields a width.
    """
    return max(0.0, min(1.0, finite_grip(grip)))


def grip_setpoint(moves: Moves[float], grip: float, now: float) -> float | None:
    """The width to command the fingers this tick, or ``None`` to leave the last one standing.

    A move in flight owns the fingers; one that gives up hands back the width they stopped at, which the
    driver writes before calling ``Moves.answer``.
    """
    if moves.active:
        return grip if moves.settle(grip, now) is MoveStatus.GAVE_UP else None
    asked = moves.next_request()
    if isinstance(asked, pimm.calls.Call):
        with pimm.calls.raise_to(asked):  # a width the fingers cannot be put at is the asker's to hear about
            target = _clamped(asked.request)
            moves.accept(asked, target, _GRIP_TOL, now, _GRIP_TIMEOUT_S)
            return target
    elif asked is not None:
        with log_failure(asked):
            return _clamped(asked)
    return None
