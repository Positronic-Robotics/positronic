"""The reach-return case of a streamed arm, and the measures that pin how the arm takes it.

The arm holds a target, gets targets that it cannot reach, then a target back in reach far from the held one. A
continuous arm moves no joint past its speed cap in a tick, ramps each joint speed, and keeps its posture.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, NamedTuple, TypeVar

import numpy as np

from positronic import geom

T = TypeVar('T')

# A joint takes at least this long from rest to its speed cap
RAMP_S = 0.25
# The grip of an arm that keeps its posture turns less than this in a case
MAX_GRIP_TURN_RAD = float(np.radians(30.0))
# The float error that a check of a cap allows, as a part of the cap
CAP_ROUNDING = 1e-6


class Timed(NamedTuple, Generic[T]):
    """A target, and when it goes out from the case start."""

    at_s: float
    target: T


@dataclass(frozen=True)
class Timing:
    """How long a case streams the held target, the far one and the one back in reach, and how often."""

    hold_s: float = 2.0
    far_s: float = 3.0
    back_s: float = 2.0
    rate_hz: float = 30.0

    @property
    def duration_s(self) -> float:
        return self.hold_s + self.far_s + self.back_s

    def stream(self, held: T, far: T, back: T) -> list[Timed[T]]:
        """Each target at ``rate_hz`` for its time."""
        stream: list[Timed[T]] = []
        t = 0.0
        for target, end in ((held, self.hold_s), (far, self.hold_s + self.far_s), (back, self.duration_s)):
            while t < end:
                stream.append(Timed(t, target))
                t += 1.0 / self.rate_hz
        return stream


@dataclass(frozen=True)
class Ticks:
    """The joints that went out in each tick of a case, and the time of each tick from the case start."""

    times: np.ndarray
    sent: np.ndarray

    def speeds(self) -> np.ndarray:
        """The speed of each joint in each tick."""
        return np.diff(self.sent, axis=0) / np.diff(self.times)[:, None]

    def accelerations(self) -> np.ndarray:
        """The change of each joint speed from a tick to the next, per second."""
        return np.diff(self.speeds(), axis=0) / np.diff(self.times)[1:, None]


def largest_turn_rad(rotations: Sequence[geom.Rotation]) -> float:
    """The largest angle from the first of ``rotations`` to another."""
    return max((rotations[0].inv * rotation).angle for rotation in rotations)
