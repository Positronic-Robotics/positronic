"""Find the start of a contact of an arm from the force on its gripper and from the lag of the arm behind its target,
so that its controller can buzz."""

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from positronic.drivers.roboarm import RobotStatus
from positronic.utils import check_finite_positive


class ContactChange(Enum):
    """What one frame does to the contact of an arm: no start, or a start by the force or by the lag."""

    NONE = 'none'
    FORCE = 'force'
    LAG = 'lag'


@dataclass(frozen=True)
class ContactUpdate:
    """What one frame does to the contact of an arm, the change of the force in newtons, and the lag in metres.

    The change of the force is within the window, or from the force before the contact in a frame that starts one. The
    lag is the distance from the arm to its target, 0 with no target or with the lag rule off. ``non_finite_force``
    tells that the frame had a force that is not finite, so the sense skipped it."""

    contact: ContactChange
    force_change: float
    lag: float
    non_finite_force: bool


_NO_UPDATE = ContactUpdate(ContactChange.NONE, 0.0, 0.0, non_finite_force=False)


class ContactSense:
    """Tell when a contact of an arm under control starts. A contact starts by the force rule or by the lag rule. A
    ``force`` of None turns the force rule off, and a ``lag`` of None turns the lag rule off. At least one is on. The
    force rule needs the wrench of the arm, so an arm whose driver does not estimate it uses only the lag rule.

    By the force rule, a change of the force on the gripper by more than ``force`` newtons from the oldest frame that is
    not older than ``window_sec`` seconds starts a contact, if the change from that frame is still at least ``force``
    ``hold_sec`` seconds later, and the change does not fall below half of ``force`` in the time between. So a slow
    drift and a short spike of the force estimate do not count. A stream slower than one frame in each window does not
    buzz. A frame with an all-zero wrench or a force that is not finite does not count. The contact ends when the change
    within the window falls below half of ``force``. A change that brings the force nearer to the force before the last
    contact is a release, not a start.

    A frame blocks the arm when its target is ``lag`` metres or more from the arm, the cosine of the angle from straight
    down to the direction from the arm to the target is ``lag_down`` or more, the mean speed of the arm toward the
    target since the newest frame at least ``approach_sec`` old is less than ``approach`` m/s, and, with the force rule
    on, the wrench is not zero and finite. By the lag rule, a block that holds for ``lag_hold_sec`` starts a contact,
    and the contact ends after ``lag_hold_sec`` with no block. A block keeps its start over ``bridge_frames`` frames
    with no block in a row, but not over ``lag_hold_sec`` with no block. The time with no block runs from the last frame
    of the block, and includes the time to the frame that blocks again. So the lag tells a press on a surface that
    makes no change of the force.

    A contact gives a buzz only ``gap_sec`` or more after the last buzz, and ``after_error_sec`` or more after the last
    arm error. An arm error is an ERROR status, or, with the force rule on, a wrench that reads the same for
    ``frozen_sec``. An arm error forgets the force and the block before it, as control off does.
    """

    def __init__(
        self,
        force: float | None,
        window_sec: float,
        hold_sec: float,
        gap_sec: float,
        after_error_sec: float,
        frozen_sec: float,
        lag: float | None,
        lag_down: float,
        approach: float,
        lag_hold_sec: float,
        approach_sec: float,
        bridge_frames: int,
    ):
        if force is None and lag is None:
            raise ValueError('a contact sense needs the force rule, the lag rule or both')
        limits = (
            *(() if force is None else (('force', force),)),
            ('window_sec', window_sec),
            ('hold_sec', hold_sec),
            ('gap_sec', gap_sec),
            ('after_error_sec', after_error_sec),
            ('frozen_sec', frozen_sec),
            *(() if lag is None else (('lag', lag),)),
            ('lag_down', lag_down),
            ('approach', approach),
            ('lag_hold_sec', lag_hold_sec),
            ('approach_sec', approach_sec),
        )
        for name, value in limits:
            check_finite_positive(value, name)
        if lag_down > 1:
            raise ValueError(f'lag_down is a cosine, so it must not exceed 1, got {lag_down:g}')
        if isinstance(bridge_frames, bool) or not isinstance(bridge_frames, int) or bridge_frames < 0:
            raise ValueError(f'bridge_frames must be a count of frames, got {bridge_frames!r}')
        self.force = force
        self.window_sec = window_sec
        self.hold_sec = hold_sec
        self.gap_sec = gap_sec
        self.after_error_sec = after_error_sec
        self.frozen_sec = frozen_sec
        self.lag = lag
        self.lag_down = lag_down
        self.approach = approach
        self.lag_hold_sec = lag_hold_sec
        # The time of the mean speed of the arm toward its target
        self.approach_sec = approach_sec
        # A block keeps its start over this many frames with no block in a row
        self.bridge_frames = bridge_frames
        # The instant and the force of each frame of control that is not older than `window_sec`
        self._samples: deque[tuple[float, np.ndarray]] = deque()
        # The force before the last contact, or at the first frame of control before the first contact
        self._base: np.ndarray | None = None
        self._touching = False
        # The instant that the change crossed `force`, and the force it changed from, until `hold_sec` later
        self._crossing: tuple[float, np.ndarray] | None = None
        # The instant of the first frame of control that read the last wrench, and that wrench
        self._reading: tuple[float, np.ndarray] | None = None
        # The instant and the position of the arm of each frame with a target from the newest frame that is at least
        # `approach_sec` old, so frames further apart than `approach_sec` still give a speed
        self._positions: deque[tuple[float, np.ndarray]] = deque()
        # The instant of the first frame of the block, and of its last frame
        self._blocked_since: float | None = None
        self._last_block: float | None = None
        self._frames_without_block = 0
        self._lag_contact = False
        self._last_buzz = -math.inf
        self._last_error = -math.inf

    def update(
        self,
        now: float,
        wrench: np.ndarray | None,
        status: RobotStatus,
        position: np.ndarray,
        target: np.ndarray | None,
    ) -> ContactUpdate:
        """Take the wrench, the status and the gripper position of the arm in the frame at the instant ``now`` in
        seconds, and the target position of the frame. The wrench has the force first. It comes with the force rule
        only, and is None with the force rule off. The target is None while the controller does not drive the arm."""
        limit, lag_limit = self.force, self.lag
        if (wrench is None) != (limit is None):
            raise ValueError('a frame must have a wrench with the force rule on, and no wrench with the force rule off')
        if status is RobotStatus.ERROR:
            return self._arm_error(now)
        if target is None:
            self._forget_contact()
            self._reading = None
            return _NO_UPDATE
        force_started, force_change, valid, non_finite_force = False, 0.0, True, False
        if limit is not None and wrench is not None:
            wrench = np.asarray(wrench, dtype=np.float64)
            # A Franka sends an all-zero wrench for no estimate (`robot_state.ee_wrench` in docs/connect-your-model.md)
            estimated = bool(np.any(wrench))
            non_finite_force = estimated and not np.isfinite(wrench[:3]).all()
            valid = estimated and not non_finite_force
            if valid:
                if self._reading is None or not np.array_equal(wrench, self._reading[1]):
                    self._reading = (now, wrench)
                elif now - self._reading[0] >= self.frozen_sec:
                    return self._arm_error(now)
                force_started, force_change = self._sense(now, wrench[:3], limit)
        lag_started, lag = False, 0.0
        if lag_limit is not None:
            lag_started, lag = self._sense_lag(now, position, target, valid, lag_limit)
        contact = ContactChange.FORCE if force_started else ContactChange.LAG if lag_started else ContactChange.NONE
        if contact is not ContactChange.NONE:
            if now - self._last_buzz < self.gap_sec or now - self._last_error < self.after_error_sec:
                contact = ContactChange.NONE
            else:
                self._last_buzz = now
        return ContactUpdate(contact, force_change, lag, non_finite_force)

    def _arm_error(self, now: float) -> ContactUpdate:
        self._last_error = now
        self._forget_contact()
        return _NO_UPDATE

    def _forget_contact(self) -> None:
        self._samples.clear()
        self._base, self._touching, self._crossing = None, False, None
        self._forget_lag()

    def _forget_lag(self) -> None:
        self._positions.clear()
        self._blocked_since, self._last_block, self._frames_without_block = None, None, 0
        self._lag_contact = False

    def _sense(self, now: float, force: np.ndarray, limit: float) -> tuple[bool, float]:
        """Whether a contact by the force starts in the frame, and the change of the force. ``limit`` is ``force``."""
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
            return self._hold(now, force, change, limit, *self._crossing)
        if self._touching:
            self._touching = change >= limit / 2
            return False, change
        release = np.linalg.norm(force - self._base) < np.linalg.norm(before - self._base)
        if change > limit and not release:
            self._crossing = (now, before)
        return False, change

    def _hold(
        self, now: float, force: np.ndarray, change: float, limit: float, crossed_at: float, before: np.ndarray
    ) -> tuple[bool, float]:
        """Start a contact if the change from ``before`` is still at least ``limit`` ``hold_sec`` after the crossing,
        and did not fall below half of ``limit`` in the time between."""
        if np.linalg.norm(force - before) < limit / 2:
            self._crossing = None
            return False, change
        if now - crossed_at < self.hold_sec:
            return False, change
        self._crossing = None
        held = float(np.linalg.norm(force - before))
        if held < limit:
            return False, change
        self._base, self._touching = before, True
        return True, held

    def _sense_lag(
        self, now: float, position: np.ndarray, target: np.ndarray, valid: bool, limit: float
    ) -> tuple[bool, float]:
        """Whether a contact by the lag starts in the frame, and the lag. ``valid`` tells that the wrench is not zero
        and finite, or that the force rule is off. ``limit`` is ``lag``."""
        # A pause longer than the window leaves no frame to tell that a block held, so the hold starts again
        if self._positions and now - self._positions[-1][0] > self.window_sec:
            self._forget_lag()
        position = np.asarray(position, dtype=np.float64)
        self._positions.append((now, position))
        while len(self._positions) > 1 and self._positions[1][0] <= now - self.approach_sec:
            self._positions.popleft()
        lag = np.asarray(target, dtype=np.float64) - position
        size = float(np.linalg.norm(lag))
        blocked = (
            valid
            and size >= limit
            and -lag[2] >= self.lag_down * size
            and self._mean_velocity(now, position) @ lag < self.approach * size
        )
        if not blocked:
            self._frames_without_block += 1
            self._end_block(now)
            return False, size
        if self._frames_without_block:
            self._end_block(now)
        if self._blocked_since is None:
            self._blocked_since = now
        self._last_block, self._frames_without_block = now, 0
        if self._lag_contact or now - self._blocked_since < self.lag_hold_sec:
            return False, size
        self._lag_contact = True
        return True, size

    def _end_block(self, now: float) -> None:
        """End the block and the lag contact ``lag_hold_sec`` after the last frame of the block, and end the block
        after more than ``bridge_frames`` frames with no block. The frame at ``now`` has no block, or follows one with
        none."""
        if self._last_block is not None and now - self._last_block >= self.lag_hold_sec:
            self._blocked_since, self._lag_contact = None, False
        elif self._frames_without_block > self.bridge_frames:
            self._blocked_since = None

    def _mean_velocity(self, now: float, position: np.ndarray) -> np.ndarray:
        """The mean velocity of the arm from the newest frame that is at least ``approach_sec`` old, or else the oldest
        frame, to ``now``."""
        then, start = self._positions[0]
        return np.zeros(3) if now == then else (position - start) / (now - then)
