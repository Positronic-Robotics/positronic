"""The guard that finds abrupt arm motion: jumps of the joint target, and a joint speed near its limit."""

from dataclasses import dataclass
from enum import Enum

import numpy as np


@dataclass(frozen=True)
class JointSpeedCurve:
    """The speed limit of each joint, which falls to zero at the stops of the joint: ``sqrt(gain * room) - offset``, at
    most ``cap``, with the ``room`` in rad to the stop that the joint moves to."""

    cap: np.ndarray
    offset: np.ndarray
    gain: np.ndarray
    lower_stop: np.ndarray
    upper_stop: np.ndarray

    def limit(self, joint_pos: np.ndarray, joint_vel: np.ndarray) -> np.ndarray:
        """The speed limit of each joint at ``joint_pos`` in the direction of ``joint_vel``, in rad/s."""
        room = np.where(joint_vel >= 0, self.upper_stop - joint_pos, joint_pos - self.lower_stop)
        return np.clip(np.sqrt(self.gain * np.maximum(room, 0.0)) - self.offset, 0.0, self.cap)


@dataclass(frozen=True)
class MotionLimits:
    """The motion of one arm for which ``MotionGuard`` gives a reason to stop."""

    # The change of one joint target between two successive commands, in rad, above which it is a jump.
    jump_rad: float
    # The number of jumps of an episode at which the guard gives ``TARGET_JUMPS``.
    jumps_to_stop: int
    speed: JointSpeedCurve
    # The part of the speed limit above which the guard gives ``JOINT_SPEED``.
    speed_fraction: float
    # A joint at or below this speed, in rad/s, is never too fast, even where its speed limit is zero.
    still_rad_s: float


class MotionStop(Enum):
    """The reason to stop an episode."""

    TARGET_JUMPS = 'target_jumps'
    JOINT_SPEED = 'joint_speed'


class MotionGuard:
    """Per slot, the target jumps of its episode, and the reason to stop its motion. The caller ends the episode."""

    def __init__(self, num_slots: int, limits: MotionLimits):
        self._limits = limits
        self._last_target = np.full((num_slots, len(limits.speed.cap)), np.nan)
        self._jumps = np.zeros(num_slots, dtype=np.int64)

    def reset(self, slots: list[int] | None = None) -> None:
        """Start the episode of the slots ``slots``, or of every slot."""
        cleared = slice(None) if slots is None else slots
        self._last_target[cleared] = np.nan
        self._jumps[cleared] = 0

    def command(self, targets: np.ndarray, slots: list[int]) -> None:
        """Count the jumps of the joint targets ``targets``, ``(len(slots), joints)``, that the slots ``slots`` step."""
        targets = np.asarray(targets, dtype=np.float64)
        jump = np.abs(targets - self._last_target[slots]).max(axis=1, initial=0.0)
        # The first command of an episode has no last target: its jump is NaN, which counts as no jump.
        self._jumps[slots] += jump > self._limits.jump_rad
        self._last_target[slots] = targets

    def stops(self, joint_pos: np.ndarray, joint_vel: np.ndarray) -> list[MotionStop | None]:
        """Per slot, the reason to stop it at the measured ``(slots, joints)`` arm state, or ``None``.

        The jumps come before the speed.
        """
        joint_pos = np.asarray(joint_pos, dtype=np.float64)
        joint_vel = np.asarray(joint_vel, dtype=np.float64)
        limit = self._limits.speed_fraction * self._limits.speed.limit(joint_pos, joint_vel)
        speed = np.abs(joint_vel)
        too_fast = np.any((speed > limit) & (speed > self._limits.still_rad_s), axis=1).tolist()
        return [
            MotionStop.TARGET_JUMPS if jumps >= self._limits.jumps_to_stop else MotionStop.JOINT_SPEED if fast else None
            for jumps, fast in zip(self._jumps.tolist(), too_fast, strict=True)
        ]
