"""How a streamed target moves a YAM arm."""

from dataclasses import dataclass

import numpy as np

from .kinematics import FOLLOW_ITERATIONS, FOLLOW_STEPS


@dataclass(frozen=True)
class StreamTuning:
    """How a streamed target moves this arm, past the joint speed cap that every stream has.

    ``max_joint_accel_rad_s2`` caps the joint acceleration of a followed Cartesian target and of a turn to another
    posture; None caps nothing. A joint target keeps the speed cap alone. A followed target that the posture misses for
    ``turn_after_s`` turns the arm to the IK answer in another posture where that answer costs less, at
    ``turn_speed_rad_s``. The turn holds after ``turn_after_s`` with no command. A joint that moves faster as the turn
    starts slows to that speed within the acceleration cap, and never moves faster than the joint speed cap. The cost of
    a posture is its miss, a turn of 1 rad weighing as 0.1 m, plus ``travel_cost_m_per_rad`` for each radian of the
    joint that travels farthest to it.
    ``search_steps_per_tick`` caps the LM steps of a search of the postures in a tick; it holds one follow
    (``kinematics.FOLLOW_STEPS``) at least, the largest piece of a search.
    ``follow_iterations`` sets the damped least squares steps that follow the target in each tick; the follows of a
    search keep ``kinematics.FOLLOW_ITERATIONS``.
    """

    max_joint_accel_rad_s2: float | None = None
    turn_speed_rad_s: float = 1.5
    turn_after_s: float = 0.3
    travel_cost_m_per_rad: float = 0.02
    search_steps_per_tick: int = 10
    follow_iterations: int = FOLLOW_ITERATIONS

    def __post_init__(self):
        accel = self.max_joint_accel_rad_s2
        if accel is not None and (isinstance(accel, bool) or not (np.isfinite(accel) and accel > 0)):
            raise ValueError(f'max_joint_accel_rad_s2 needs a finite positive value or None, not {accel!r}')
        for value in (self.turn_speed_rad_s, self.turn_after_s, self.travel_cost_m_per_rad):
            if isinstance(value, bool) or not (np.isfinite(value) and value > 0):
                raise ValueError(f'a stream setting needs a finite positive value, not {value!r}')
        for count, least in ((self.search_steps_per_tick, FOLLOW_STEPS), (self.follow_iterations, 1)):
            if isinstance(count, bool) or not isinstance(count, int) or count < least:
                raise ValueError(f'a count of steps needs an int of {least} or more, not {count!r}')


# The stream defaults: the joint speed cap, and no acceleration cap
DEFAULT_STREAM = StreamTuning()
