"""The parks at rest that the YAM and Trossen drivers share: on shutdown, and when nobody commands the arm."""

import pimm
from positronic.utils import check_finite_positive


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
