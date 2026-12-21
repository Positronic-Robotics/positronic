"""Leader arms: arms that a person moves by hand, whose joints the teleop service sends as the targets of the follower
arms. A leader and its follower are the same arm model, so a joint target needs no inverse kinematics."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from positronic.utils import check_finite_positive


@dataclass(frozen=True)
class LeaderReading:
    """The joints in radians and the grip of a leader arm, 1 for closed, and the ``time.monotonic_ns()`` instant at
    which its controller last reported a change of state."""

    joints: np.ndarray
    grip: float
    taken_ns: int


class LeaderArm(Protocol):
    """A leader arm that a context opens: a person moves it by hand, and ``reading`` gives its last reading at once, or
    None before the first."""

    joint_count: int

    def reading(self) -> LeaderReading | None: ...

    def __enter__(self) -> 'LeaderArm': ...

    def __exit__(self, *exc: object) -> None: ...


class LeaderFollow:
    """Whether a follower arm waits for its leader or follows it. A waiting follower follows once every joint of the
    leader is within ``meet_rad`` of the follower."""

    def __init__(self, meet_rad: float):
        check_finite_positive(meet_rad, 'meet_rad')
        self._meet_rad = meet_rad
        self.waiting = False
        self.on = False

    def wait(self) -> None:
        self.waiting, self.on = True, False

    def turn_off(self) -> None:
        self.waiting, self.on = False, False

    def meet(self, leader: np.ndarray, follower: np.ndarray) -> None:
        """Start to follow while the follower waits and each joint of ``leader`` is near ``follower``."""
        if len(leader) != len(follower):
            raise ValueError(f'a leader with {len(leader)} joints cannot lead a follower with {len(follower)}')
        if self.waiting and np.abs(leader - follower).max() <= self._meet_rad:
            self.waiting, self.on = False, True
