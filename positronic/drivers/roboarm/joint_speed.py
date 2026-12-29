"""Whether joint targets turn a joint faster than a limit."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SpeedLimit:
    """The highest mean speed of a joint over `seconds`."""

    rad_per_sec: float
    seconds: float


class Speed(Enum):
    WITHIN_LIMIT = auto()
    TOO_FAST = auto()


class SpeedWatch:
    """How far the targets of some joints of a rig turn within the time of a limit.

    `joints` gives the index of each joint, by its name, in the joint vector of the rig. The targets play at `rate_hz`.
    """

    def __init__(self, joints: Mapping[str, int], limit: SpeedLimit, rate_hz: float):
        self._joints = dict(joints)
        self._limit = limit
        self._span = round(limit.seconds * rate_hz)
        self.reset()

    def reset(self) -> None:
        self._recent: np.ndarray | None = None

    def update(self, start: np.ndarray, rows: np.ndarray) -> Speed:
        """Follow the targets `rows`, which play after the earlier ones, or after `start` when there are none."""
        path = np.vstack([start[None] if self._recent is None else self._recent, rows])
        self._recent = path[-self._span :]
        speed = Speed.WITHIN_LIMIT
        for name, joint in self._joints.items():
            targets = path[:, joint]
            turn = max(np.ptp(targets[index : index + self._span + 1]) for index in range(len(targets)))
            if turn > self._limit.rad_per_sec * self._limit.seconds:
                logger.warning('The targets turn %s by %.2f rad within %.1f s', name, turn, self._limit.seconds)
                speed = Speed.TOO_FAST
        return speed
