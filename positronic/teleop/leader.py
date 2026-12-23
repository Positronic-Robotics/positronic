"""Leader arms: arms that a person moves by hand, whose joints the teleop service sends as the targets of the follower
arms. A leader and its follower are the same arm model, so a joint target needs no inverse kinematics."""

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np

from positronic.utils import check_finite_nonnegative, check_finite_positive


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
