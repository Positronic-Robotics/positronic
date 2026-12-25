"""The arm motion after which the operator of the real FR3 rig stops an episode, for a sim of that rig to stop it too.

This module must work in an isolated interpreter without Positronic installed, so it uses only Python and numpy.

The values come from the 1179 real competition episodes of December 2026 that command joint targets. 46 of them end
in a safety stop. The operator ended 42 of those, most for abrupt or reckless motion. A guard that stops an episode at
its second target jump above ``JUMP_RAD``, or at a joint speed above ``SPEED_FRACTION`` of the FR3 limit, stops 11
of the 46. It stops 4 of the 605 successes. Of the 37 labeled episodes that it stops, 33 did not succeed. A lower
jump or speed bound stops more successes. The contact wrench does not separate the stops: a force above 40 N
occurs in 9 of the 46 stops and in 15 of the successes. A reflex of the real arm does not end its episode: the
ERROR state occurs in 16 successes.
"""

from collections.abc import Callable

import numpy as np

if __package__:
    from positronic.simulator.env_server import protocol
else:
    import protocol

# The change of one joint target between two successive commands, in rad, that counts as a jump.
JUMP_RAD = 0.4
# The jumps of an episode at which the guard stops it.
JUMPS_TO_STOP = 2
# The part of the FR3 joint speed limit at the measured position above which the guard stops an episode.
SPEED_FRACTION = 0.9
# The joint speed, in rad/s, below which a joint is still. A joint that rests at a position where the FR3 limit is zero
# jitters in the physics, and that jitter is no motion.
STILL_RAD_S = 0.05

# The FR3 joint speed limit at a position, from Franka's "Limits for Franka Research 3" (libfranka 0.15
# ``rate_limiting.h``, without its tolerance term): per joint, a cap, an offset, a gain and the limit position that
# the limit falls to zero at, for the positive and the negative direction.
_SPEED_CAP = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
_SPEED_OFFSET = np.array([0.30, 0.20, 0.20, 0.30, 0.35, 0.35, 0.35])
_SPEED_GAIN = np.array([12.0, 5.17, 7.00, 8.00, 34.0, 11.0, 34.0])
_UPPER_STOP = np.array([2.75010, 1.79180, 2.90650, -0.1458, 2.81010, 4.52050, 3.01960])
_LOWER_STOP = np.array([-2.750100, -1.791800, -2.906500, -3.048100, -2.810100, 0.54092, -3.019600])


def fr3_speed_limit(joint_pos: np.ndarray, joint_vel: np.ndarray) -> np.ndarray:
    """The FR3 speed limit of each joint at ``joint_pos`` in the direction of ``joint_vel``, in rad/s."""
    room = np.where(joint_vel >= 0, _UPPER_STOP - joint_pos, joint_pos - _LOWER_STOP)
    return np.clip(np.sqrt(_SPEED_GAIN * np.maximum(room, 0.0)) - _SPEED_OFFSET, 0.0, _SPEED_CAP)


class MotionGuard:
    """Per slot, the target jumps of its episode, and the fault of its motion.

    ``speed_limit`` gives the speed limit of each joint at a position, in the direction of a velocity, as
    ``fr3_speed_limit`` does.
    """

    def __init__(self, num_slots: int, speed_limit: Callable[[np.ndarray, np.ndarray], np.ndarray], joints: int = 7):
        self._speed_limit = speed_limit
        self._last_target = np.full((num_slots, joints), np.nan)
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
        self._jumps[slots] += jump > JUMP_RAD
        self._last_target[slots] = targets

    def faults(self, joint_pos: np.ndarray, joint_vel: np.ndarray) -> list[str | None]:
        """Per slot, the fault of its motion, or ``None``.

        ``joint_pos`` and ``joint_vel`` are the measured ``(slots, joints)`` arm state. A slot at ``JUMPS_TO_STOP``
        target jumps is ``protocol.FAULT_TARGET_JUMPS``. A joint faster than ``SPEED_FRACTION`` of its speed limit is
        ``protocol.FAULT_JOINT_SPEED``.
        """
        joint_pos = np.asarray(joint_pos, dtype=np.float64)
        joint_vel = np.asarray(joint_vel, dtype=np.float64)
        limit = self._speed_limit(joint_pos, joint_vel)
        speed = np.abs(joint_vel)
        too_fast = np.any((speed > SPEED_FRACTION * limit) & (speed > STILL_RAD_S), axis=1).tolist()
        return [
            protocol.FAULT_TARGET_JUMPS if jumps >= JUMPS_TO_STOP else protocol.FAULT_JOINT_SPEED if fast else None
            for jumps, fast in zip(self._jumps.tolist(), too_fast, strict=True)
        ]
