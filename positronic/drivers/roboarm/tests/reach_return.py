"""The reach-return case of a streamed arm, and the measures that pin how the arm takes it.

The arm holds a target, gets targets that it cannot reach, then a target back in reach far from the held one. A
continuous arm moves no joint past its speed cap in a tick, ramps each joint speed, and keeps its posture.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from positronic import geom

T = TypeVar('T')

# A joint takes at least this long from rest to its speed cap
RAMP_S = 0.25
# The grip of an arm that keeps its posture turns less than this in a case
MAX_GRIP_TURN_RAD = float(np.radians(30.0))
# The float error that a check of a cap allows, as a part of the cap
CAP_ROUNDING = 1e-6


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

    def stream(self, held: T, far: T, back: T) -> list[tuple[float, T]]:
        """Each target at ``rate_hz`` for its time: the time from the case start, and the target."""
        stream, t = [], 0.0
        for target, end in ((held, self.hold_s), (far, self.hold_s + self.far_s), (back, self.duration_s)):
            while t < end:
                stream.append((t, target))
                t += 1.0 / self.rate_hz
        return stream


def joint_speeds(times: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The speed of each joint in each tick of the joints ``q`` that went out at ``times``."""
    return np.diff(q, axis=0) / np.diff(times)[:, None]


def joint_accelerations(times: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The change of each joint speed from a tick to the next, per second."""
    return np.diff(joint_speeds(times, q), axis=0) / np.diff(times)[1:, None]


def largest_turn_rad(rotations: Sequence[geom.Rotation]) -> float:
    """The largest angle from the first of ``rotations`` to another."""
    return max((rotations[0].inv * rotation).angle for rotation in rotations)
