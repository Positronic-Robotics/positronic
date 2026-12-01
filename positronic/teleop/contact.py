"""Find the start of a contact of an arm from the force on its gripper, so that its controller can buzz."""

from enum import Enum

import numpy as np

from positronic.utils import check_finite_positive


class ContactChange(Enum):
    """What one frame does to the contact of an arm."""

    NONE = 'none'
    STARTED = 'started'


class ContactSense:
    """Tell when a contact of an arm under control starts.

    A contact starts when the force on the gripper moves more than ``force`` newtons away from the force at the time
    control came on. So a constant offset of the force estimate does not count. The contact ends when that change falls
    below half of ``force``, so a force near ``force`` starts one contact, not many.
    """

    def __init__(self, force: float):
        check_finite_positive(force, 'force')
        self.force = force
        # The force on the gripper at the first frame of control, or None while control is off
        self._start_force: np.ndarray | None = None
        self._touching = False
        # The change of the force from the start of control in the last frame, in newtons
        self.change = 0.0

    def update(self, wrench: np.ndarray | None) -> ContactChange:
        """Take the wrench of the arm in one frame, the force first: None while control is off."""
        if wrench is None:
            self._start_force, self._touching, self.change = None, False, 0.0
            return ContactChange.NONE
        force = np.asarray(wrench, dtype=np.float64)[:3]
        if self._start_force is None:
            self._start_force = force
        self.change = float(np.linalg.norm(force - self._start_force))
        started = not self._touching and self.change > self.force
        self._touching = self.change > self.force / 2 if self._touching else started
        return ContactChange.STARTED if started else ContactChange.NONE
