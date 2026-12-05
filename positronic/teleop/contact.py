"""Find the start of a contact of an arm from the force on its gripper, so that its controller can buzz."""

from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from positronic.utils import check_finite_positive


class ContactChange(Enum):
    """What one frame does to the contact of an arm."""

    NONE = 'none'
    STARTED = 'started'


@dataclass(frozen=True)
class ContactUpdate:
    """What one frame does to the contact of an arm, and the change of the force within the window in newtons.
    ``non_finite_force`` tells that the frame had a force that is not finite, so the sense skipped it."""

    contact: ContactChange
    force_change: float
    non_finite_force: bool


class ContactSense:
    """Tell when a contact of an arm under control starts.

    A contact starts when the force on the gripper changes by more than ``force`` newtons from the oldest frame that is
    not older than ``window_sec`` seconds. So a slow drift of the force estimate does not count. A stream slower than
    one frame in each window does not buzz. A frame with an all-zero wrench or a force that is not finite does not
    count. The contact ends when that change falls below half of ``force``. A change that brings the force nearer to the
    force before the last contact is a release, not a start.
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

    def update(self, now: float, wrench: np.ndarray | None) -> ContactUpdate:
        """Take the wrench of the arm in the frame at the instant ``now`` in seconds, the force first: None while
        control is off."""
        if wrench is None:
            self._samples.clear()
            self._base, self._touching = None, False
            return ContactUpdate(ContactChange.NONE, 0.0, non_finite_force=False)
        # A Franka sends an all-zero wrench for no estimate (`robot_state.ee_wrench` in docs/connect-your-model.md)
        if not np.any(wrench):
            return ContactUpdate(ContactChange.NONE, 0.0, non_finite_force=False)
        force = np.asarray(wrench, dtype=np.float64)[:3]
        if not np.isfinite(force).all():
            return ContactUpdate(ContactChange.NONE, 0.0, non_finite_force=True)
        if self._base is None:
            self._base = force
        self._samples.append((now, force))
        while self._samples[0][0] < now - self.window_sec:
            self._samples.popleft()
        before = self._samples[0][1]
        change = float(np.linalg.norm(force - before))
        if self._touching:
            self._touching = change >= self.force / 2
            return ContactUpdate(ContactChange.NONE, change, non_finite_force=False)
        release = np.linalg.norm(force - self._base) < np.linalg.norm(before - self._base)
        if change <= self.force or release:
            return ContactUpdate(ContactChange.NONE, change, non_finite_force=False)
        self._base, self._touching = before, True
        return ContactUpdate(ContactChange.STARTED, change, non_finite_force=False)
