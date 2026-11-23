"""How a streamed target moves a YAM arm."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StreamTuning:
    """How a streamed target moves this arm, past the joint speed cap that every stream has.

    ``max_joint_accel_rad_s2`` caps the joint acceleration of a followed Cartesian target and of a turn to another
    posture; None caps nothing. A joint target keeps the speed cap alone. A followed target that the nearest pose of
    the posture misses by far for ``turn_after_s``, and that the IK reaches in another posture, turns the arm to that
    posture no faster than ``turn_speed_rad_s``.
    """

    max_joint_accel_rad_s2: float | None = None
    turn_speed_rad_s: float = 1.5
    turn_after_s: float = 0.3

    def __post_init__(self):
        accel = self.max_joint_accel_rad_s2
        if accel is not None and not (np.isfinite(accel) and accel > 0):
            raise ValueError(f'max_joint_accel_rad_s2 needs a finite positive value or None, not {accel}')
        for value in (self.turn_speed_rad_s, self.turn_after_s):
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f'a stream setting needs a finite positive value, not {value}')


# A stream with the joint speed cap and no acceleration cap
UNLIMITED_STREAM = StreamTuning()
