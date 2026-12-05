"""Find the start of a contact of an arm from the force on its gripper, so that its controller can buzz."""

from collections import deque
from enum import Enum

import numpy as np

from positronic.utils import check_finite_positive


class ContactChange(Enum):
    """What one frame does to the contact of an arm."""

    NONE = 'none'
    STARTED = 'started'


class ContactSense:
    """Tell when a contact of an arm under control starts.

    A contact starts when the force on the gripper changes by more than ``force`` newtons from the oldest frame that is
    not older than ``window_sec`` seconds. So a slow drift of the force estimate does not count. A stream slower than
    one frame in each window does not buzz. The contact ends when that change falls below half of ``force``. A change
    that brings the force nearer to the force before the last contact is a release, not a start.
    """

    def __init__(self, force: float, window_sec: float):
        check_finite_positive(force, 'force')
        check_finite_positive(window_sec, 'window_sec')
        self.force = force
        self.window_sec = window_sec
        # The instant and the force of each frame of control that is not older than `window_sec`
        self._samples: deque[tuple[float, np.ndarray]] = deque()
        # The force before the last contact, or at the first frame of control before the first contact
        self._base: np.ndarray | None = None
        self._touching = False
        # The change of the force within the window in the last frame, in newtons
        self.change = 0.0

    def update(self, now: float, wrench: np.ndarray | None) -> ContactChange:
        """Take the wrench of the arm in the frame at the instant ``now`` in seconds, the force first: None while
        control is off."""
        if wrench is None:
            self._samples.clear()
            self._base, self._touching, self.change = None, False, 0.0
            return ContactChange.NONE
        force = np.asarray(wrench, dtype=np.float64)[:3]
        if self._base is None:
            self._base = force
        self._samples.append((now, force))
        while self._samples[0][0] < now - self.window_sec:
            self._samples.popleft()
        before = self._samples[0][1]
        self.change = float(np.linalg.norm(force - before))
        if self._touching:
            self._touching = self.change >= self.force / 2
            return ContactChange.NONE
        release = np.linalg.norm(force - self._base) < np.linalg.norm(before - self._base)
        if self.change <= self.force or release:
            return ContactChange.NONE
        self._base, self._touching = before, True
        return ContactChange.STARTED
