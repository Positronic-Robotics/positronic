"""Whether the joint targets of an arm swing between two places."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SwingLimit:
    """When an arm swings: `reversals` steps in a row each go back on the step before, and each step is longer than
    `step_rad` over the joints of the arm. A step goes back on the step before when the cosine of the angle between them
    is below `reversal_cos`."""

    step_rad: float
    reversal_cos: float
    reversals: int


class Swing(Enum):
    NONE = auto()
    SWINGS = auto()


class SwingWatch:
    """How many steps in a row the targets of each arm of a rig go back and forth.

    `arms` gives the joints of each arm, by its name, in the joint vector of the rig.
    """

    def __init__(self, arms: Mapping[str, slice], limit: SwingLimit):
        self._arms = dict(arms)
        self._limit = limit
        self.reset()

    def reset(self) -> None:
        self._reversals = dict.fromkeys(self._arms, 0)
        self._steps: dict[str, np.ndarray] = {}

    def _reverses(self, arm: str, step: np.ndarray) -> bool:
        """Whether `step` and the step of `arm` before it are both long, and `step` goes back on it."""
        before = self._steps.get(arm)
        if before is None:
            return False
        length, length_before = np.linalg.norm(step), np.linalg.norm(before)
        if min(length, length_before) <= self._limit.step_rad:
            return False
        return bool(step @ before < self._limit.reversal_cos * length * length_before)

    def update(self, start: np.ndarray, end: np.ndarray) -> Swing:
        """Follow one step of the targets, from `start` to `end`."""
        swing = Swing.NONE
        for arm, arm_joints in self._arms.items():
            step = end[arm_joints] - start[arm_joints]
            self._reversals[arm] = self._reversals[arm] + 1 if self._reverses(arm, step) else 0
            self._steps[arm] = step
            if self._reversals[arm] >= self._limit.reversals:
                logger.warning('The targets of the %s arm went back and forth %d times', arm, self._reversals[arm])
                swing = Swing.SWINGS
        return swing
