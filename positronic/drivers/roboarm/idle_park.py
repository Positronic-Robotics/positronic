"""The parks at rest that the YAM and Trossen drivers share: on shutdown, after a fault, and when nobody commands the
arm."""

import logging
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from enum import Enum, auto
from typing import Generic, TypeVar

import pimm
from positronic.utils import check_finite_positive

logger = logging.getLogger(__name__)

T = TypeVar('T')


class IdleTimer:
    """The time since the last command of an arm, which says when the arm is due for its idle park.

    A park stops the count until the next command, so an arm parks once. While the idle park is off, the count
    starts again on each tick, so a park turned on again counts from then.
    """

    def __init__(self, since: float | None):
        """:param since: The clock time the count starts at; None counts nothing until the first command."""
        self._since = since

    def commanded(self, now: float) -> None:
        self._since = now

    def switched_off(self, now: float) -> None:
        if self._since is not None:
            self._since = now

    def parked(self) -> None:
        self._since = None

    def due(self, now: float, park_after_s: float | None) -> bool:
        """Whether ``park_after_s`` has passed with no command; never for None."""
        return self._since is not None and park_after_s is not None and now - self._since >= park_after_s


def stops_idle_park(park_on: bool, grip: float | None, request: object | None) -> bool:
    """Whether a tick stops an idle park: ``park_on`` off, a ``grip`` for the fingers, or a ``request`` for the arm."""
    return not park_on or grip is not None or request is not None


class ParkTick(Enum):
    """What a tick did to an idle park."""

    STOPPED = auto()  # the tick closed the park that ran
    GOES_ON = auto()  # no park runs, or the park goes on


class IdlePark(Generic[T]):
    """The idle park of an arm, which the run loop of its driver steps once a tick.

    The driver gives the park, a generator that moves its arm to rest and answers how the travel ended. A tick whose
    requests stop the park closes it, and so does the end of a ``with`` block.
    """

    def __init__(self) -> None:
        self._park: Generator[pimm.Command, None, T] | None = None
        self._ended: Callable[[T], None] = lambda answer: None

    def __enter__(self) -> 'IdlePark[T]':
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def running(self) -> bool:
        return self._park is not None

    def start(self, park: Generator[pimm.Command, None, T], ended: Callable[[T], None], idle: IdleTimer) -> None:
        """Run ``park`` from the next ``step``, and stop the count of ``idle``. ``ended`` takes the answer of a park
        that runs to its end."""
        self._park, self._ended = park, ended
        idle.parked()

    def step(self) -> pimm.Command | None:
        """Run the park for one tick, and return its command; None where no park runs or the park ends here."""
        if self._park is None:
            return None
        try:
            return next(self._park)
        except StopIteration as end:
            self._park = None
            self._ended(end.value)
            return None

    def stop_on_request(
        self, park_on: bool, grip: float | None, request: object | None, idle: IdleTimer, now: float
    ) -> ParkTick:
        """Close a park that this tick stops, as ``stops_idle_park`` decides, and count ``idle`` from ``now``: STOPPED
        where it closed one. With ``park_on`` off, ``idle`` counts from ``now`` too."""
        if not park_on:
            idle.switched_off(now)
        if self._park is None or not stops_idle_park(park_on, grip, request):
            return ParkTick.GOES_ON
        self.close()
        idle.commanded(now)
        return ParkTick.STOPPED

    def close(self) -> None:
        """Close a park that runs; its answer goes nowhere."""
        if self._park is not None:
            self._park.close()
            self._park = None


class ParkingArm(pimm.ControlSystem):
    """An arm driver that parks its arm at rest when its run ends, and after ``park_after_idle_s`` with no command
    while ``idle_park_on`` is on. Each driver moves its own arm to rest.
    """

    # The park at rest runs to its end: an arm that lets go anywhere else can fall
    shutdown_policy = pimm.ShutdownPolicy.WAIT_FOR_COMPLETION

    def __init__(self, park_after_idle_s: float | None):
        """:param park_after_idle_s: The seconds with no command before an idle park; None parks only on shutdown."""
        if park_after_idle_s is not None:
            check_finite_positive(park_after_idle_s, 'park_after_idle_s')
        self._park_after_idle_s = park_after_idle_s
        # On until a message says otherwise; the park on shutdown does not read it
        self.idle_park_on = pimm.DefaultingReceiver[bool](self, default=True)


@dataclass(frozen=True)
class RunEnd(Generic[T]):
    """How a run of an arm ended, once the arm is parked."""

    kept: T | None  # what the driver kept of a fault, or None
    fault: Exception | None  # a fault to raise again; None for a run that ended or a kept fault

    def raise_fault(self) -> None:
        if self.fault is not None:
            raise self.fault


def serve_then_park(
    serve: Iterator[pimm.Command],
    park: Callable[[T | None], Iterator[pimm.Command]],
    keep: Callable[[Exception], T | None] = lambda exc: None,
    *,
    arm: str,
) -> Generator[pimm.Command, None, RunEnd[T]]:
    """Run ``serve``, then park the arm by the route of its driver, also after a fault in ``serve``.

    ``keep`` takes the fault and returns what the driver keeps of it, which goes to ``park``. A fault it keeps nothing
    of is logged under the name ``arm`` and comes back in the ``RunEnd``, so that the driver raises it again where its
    arm is released. An interrupt is no fault: it passes with no park.
    """
    kept: T | None = None
    fault: Exception | None = None
    # rules-allow: swallowed-error — a fault comes back in the RunEnd, which the driver raises once the arm is parked
    try:
        yield from serve
    except Exception as exc:
        kept = keep(exc)
        if kept is None:
            fault = exc
            logger.exception(f'{arm} failed during the run; parking the arm before it lets go')
    yield from park(kept)
    return RunEnd(kept, fault)
