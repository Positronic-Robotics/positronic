"""Find the start of a contact of an arm from the force on its gripper, so that its controller can buzz."""

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from positronic.drivers.roboarm import RobotStatus
from positronic.utils import check_finite_positive


class ContactChange(Enum):
    """What one frame does to the contact of an arm."""

    NONE = 'none'
    STARTED = 'started'


@dataclass(frozen=True)
class ContactUpdate:
    """What one frame does to the contact of an arm, and the change of the force in newtons: within the window, or
    from the force before the contact in a frame that starts one. ``non_finite_force`` tells that the frame had a force
    that is not finite, so the sense skipped it."""

    contact: ContactChange
    force_change: float
    non_finite_force: bool


class ContactSense:
    """Tell when a contact of an arm under control starts.

    A change of the force on the gripper by more than ``force`` newtons from the oldest frame that is not older than
    ``window_sec`` seconds starts a contact, if the change from that frame is still at least ``force`` ``hold_sec``
    seconds later, and the change does not fall below half of ``force`` in the time between. So a slow drift and a
    short spike of the force estimate do not count. A stream slower than one frame in each window does not buzz. A
    frame with an all-zero wrench or a force that is not finite does not count. The contact ends when the change within
    the window falls below half of ``force``. A change that brings the force nearer
    to the force before the last contact is a release, not a start.

    A contact gives a buzz only ``gap_sec`` or more after the last buzz, and ``after_error_sec`` or more after the last
    arm error. An arm error is an ERROR status, or a wrench that reads the same for ``frozen_sec``. An arm error forgets
    the force before it, as control off does.
    """

    def __init__(
        self,
        force: float,
        window_sec: float,
        hold_sec: float,
        gap_sec: float,
        after_error_sec: float,
        frozen_sec: float,
    ):
        limits = (
            ('force', force),
            ('window_sec', window_sec),
            ('hold_sec', hold_sec),
            ('gap_sec', gap_sec),
            ('after_error_sec', after_error_sec),
            ('frozen_sec', frozen_sec),
        )
        for name, value in limits:
            check_finite_positive(value, name)
        self.force = force
        self.window_sec = window_sec
        self.hold_sec = hold_sec
        self.gap_sec = gap_sec
        self.after_error_sec = after_error_sec
        self.frozen_sec = frozen_sec
        # The instant and the force of each frame of control that is not older than `window_sec`
        self._samples: deque[tuple[float, np.ndarray]] = deque()
        # The force before the last contact, or at the first frame of control before the first contact
        self._base: np.ndarray | None = None
        self._touching = False
        # The instant that the change crossed `force`, and the force it changed from, until `hold_sec` later
        self._crossing: tuple[float, np.ndarray] | None = None
        # The instant of the first frame of control that read the last wrench, and that wrench
        self._reading: tuple[float, np.ndarray] | None = None
        self._last_buzz = -math.inf
        self._last_error = -math.inf

    def update(self, now: float, wrench: np.ndarray | None, status: RobotStatus) -> ContactUpdate:
        """Take the wrench and the status of the arm in the frame at the instant ``now`` in seconds. The wrench has the
        force first, and is None while control is off."""
        if status is RobotStatus.ERROR:
            return self._arm_error(now)
        if wrench is None:
            self._forget_contact()
            self._reading = None
            return ContactUpdate(ContactChange.NONE, 0.0, non_finite_force=False)
        # A Franka sends an all-zero wrench for no estimate (`robot_state.ee_wrench` in docs/connect-your-model.md)
        if not np.any(wrench):
            return ContactUpdate(ContactChange.NONE, 0.0, non_finite_force=False)
        wrench = np.asarray(wrench, dtype=np.float64)
        if not np.isfinite(wrench[:3]).all():
            return ContactUpdate(ContactChange.NONE, 0.0, non_finite_force=True)
        if self._reading is None or not np.array_equal(wrench, self._reading[1]):
            self._reading = (now, wrench)
        elif now - self._reading[0] >= self.frozen_sec:
            return self._arm_error(now)
        return self._sense(now, wrench[:3])

    def _arm_error(self, now: float) -> ContactUpdate:
        self._last_error = now
        self._forget_contact()
        return ContactUpdate(ContactChange.NONE, 0.0, non_finite_force=False)

    def _forget_contact(self) -> None:
        self._samples.clear()
        self._base, self._touching, self._crossing = None, False, None

    def _sense(self, now: float, force: np.ndarray) -> ContactUpdate:
        if self._base is None:
            self._base = force
        # A pause longer than the window leaves no frame to tell that a change held, so it starts the window again
        if self._samples and now - self._samples[-1][0] > self.window_sec:
            self._samples.clear()
            self._crossing = None
        self._samples.append((now, force))
        while self._samples[0][0] < now - self.window_sec:
            self._samples.popleft()
        before = self._samples[0][1]
        change = float(np.linalg.norm(force - before))
        if self._crossing is not None:
            return self._hold(now, force, change, *self._crossing)
        if self._touching:
            self._touching = change >= self.force / 2
            return ContactUpdate(ContactChange.NONE, change, non_finite_force=False)
        release = np.linalg.norm(force - self._base) < np.linalg.norm(before - self._base)
        if change > self.force and not release:
            self._crossing = (now, before)
        return ContactUpdate(ContactChange.NONE, change, non_finite_force=False)

    def _hold(
        self, now: float, force: np.ndarray, change: float, crossed_at: float, before: np.ndarray
    ) -> ContactUpdate:
        """Start a contact if the change from ``before`` is still at least ``force`` ``hold_sec`` after the crossing,
        and did not fall below half of ``force`` in the time between."""
        if np.linalg.norm(force - before) < self.force / 2:
            self._crossing = None
            return ContactUpdate(ContactChange.NONE, change, non_finite_force=False)
        if now - crossed_at < self.hold_sec:
            return ContactUpdate(ContactChange.NONE, change, non_finite_force=False)
        self._crossing = None
        held = float(np.linalg.norm(force - before))
        if held < self.force:
            return ContactUpdate(ContactChange.NONE, change, non_finite_force=False)
        self._base, self._touching = before, True
        if now - self._last_buzz < self.gap_sec or now - self._last_error < self.after_error_sec:
            return ContactUpdate(ContactChange.NONE, held, non_finite_force=False)
        self._last_buzz = now
        return ContactUpdate(ContactChange.STARTED, held, non_finite_force=False)
