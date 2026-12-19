"""When an arm that nobody commands parks: the idle time that YAM and Trossen drivers share."""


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
