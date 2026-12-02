"""How a streamed target moves a YAM arm."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StreamTuning:
    """How a streamed target moves this arm, past the joint speed cap that every stream has.

    ``max_joint_accel_rad_s2`` caps the joint acceleration of a followed Cartesian target and of a turn to another
    posture; None caps nothing. A joint target keeps the speed cap alone. A followed target that the posture misses
    for ``turn_after_s`` turns the arm to the IK answer in another posture where that answer costs less, at
    ``turn_speed_rad_s``. A joint that moves faster as the turn starts slows to that speed within the acceleration cap,
    and never moves faster than the joint speed cap. The cost of a posture is its miss, a turn of 1 rad weighing as
    0.1 m, plus ``travel_cost_m_per_rad`` for each radian of the joint that travels farthest to it.
    ``search_steps_per_tick`` caps the LM steps of a search of the postures in a tick (``kinematics.FOLLOW_STEPS``).
    """

    max_joint_accel_rad_s2: float | None = None
    turn_speed_rad_s: float = 1.5
    turn_after_s: float = 0.3
    travel_cost_m_per_rad: float = 0.02
    search_steps_per_tick: int = 10

    def __post_init__(self):
        accel = self.max_joint_accel_rad_s2
        if accel is not None and not (np.isfinite(accel) and accel > 0):
            raise ValueError(f'max_joint_accel_rad_s2 needs a finite positive value or None, not {accel}')
        for value in (self.turn_speed_rad_s, self.turn_after_s, self.travel_cost_m_per_rad):
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f'a stream setting needs a finite positive value, not {value}')
        steps = self.search_steps_per_tick
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError(f'search_steps_per_tick needs an int of 1 or more, not {steps!r}')


# A stream with the joint speed cap and no acceleration cap
UNLIMITED_STREAM = StreamTuning()
