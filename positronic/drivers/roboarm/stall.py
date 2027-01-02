"""Whether an arm keeps up with its joint targets, or stalls away from them."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Stall:
    """When an arm counts as stalled: one of its joints stays more than `gap_rad` from its target for `seconds`."""

    gap_rad: float
    seconds: float


class Tracking(Enum):
    FOLLOWS = auto()
    STALLED = auto()


class StallWatch:
    """How long each arm of a rig stays away from its joint targets.

    `arms` gives the joints of each arm, by its name, in the joint vector of the rig.
    """

    # The round-off of a sum of update times, which must not delay a stall by one update.
    ROUND_OFF_S = 1e-9

    def __init__(self, arms: Mapping[str, slice], limit: Stall):
        self._arms = dict(arms)
        self._limit = limit
        self.reset()

    def reset(self) -> None:
        self._away_s = dict.fromkeys(self._arms, 0.0)

    def update(self, joints: np.ndarray, targets: np.ndarray, seconds: float) -> Tracking:
        """Add `seconds` to the time of each arm whose measured `joints` are away from `targets`, and start the time
        of each other arm again."""
        tracking = Tracking.FOLLOWS
        for arm, arm_joints in self._arms.items():
            gap = np.abs(joints[arm_joints] - targets[arm_joints]).max()
            self._away_s[arm] = self._away_s[arm] + seconds if gap > self._limit.gap_rad else 0.0
            if self._away_s[arm] >= self._limit.seconds - self.ROUND_OFF_S:
                logger.warning(
                    'The %s arm is stalled: %.2f rad from its targets after %.1f s', arm, gap, self._away_s[arm]
                )
                tracking = Tracking.STALLED
        return tracking
