"""The parks at rest that the YAM and Trossen drivers share: on shutdown, after a fault, and when nobody commands the
arm."""

import logging
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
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
