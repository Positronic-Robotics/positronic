"""No final success for a RoboLab clone whose goal holds at the reset of an episode, until it fails once.

This module must work in RoboLab's isolated interpreter without Positronic installed.
"""

from collections.abc import Iterable

import numpy as np


class SuccessCredit:
    """Per scene clone, whether the task's final success condition held at the first step of its episode.

    A clone whose first step already satisfies the goal stays blocked from final success until the condition fails
    once in that episode.
    """

    def __init__(self, num_envs: int):
        self._started = np.zeros(num_envs, dtype=bool)
        self._blocked = np.zeros(num_envs, dtype=bool)

    def reset(self, slots: Iterable[int] | None = None) -> None:
        """Start the success credit of ``slots``, or of every clone, again."""
        if slots is None:
            self._started[:] = False
            self._blocked[:] = False
            return
        for slot in slots:
            index = int(slot)
            self._started[index] = False
            self._blocked[index] = False

    def apply(self, fired: np.ndarray) -> np.ndarray:
        """Filter per-clone final success flags ``fired`` through the reset-credit guard."""
        fired_bool = np.asarray(fired, dtype=bool)
        first = ~self._started
        self._blocked[first] = fired_bool[first]
        self._started[first] = True
        self._blocked &= fired_bool
        return fired_bool & ~self._blocked
