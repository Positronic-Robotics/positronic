"""How a streamed target moves a YAM arm."""

from dataclasses import dataclass

import numpy as np

from ..mjcf_kinematics import FOLLOW_ITERATIONS, FOLLOW_STEPS
from ..servo import ServoTuning


@dataclass(frozen=True)
class StreamTuning:
    """How a streamed target moves this arm, past the joint speed cap that every stream has.

    ``max_joint_accel_rad_s2`` caps the joint acceleration of a followed Cartesian target and of a turn to another
    posture. A joint target keeps the speed cap alone, until a target that the driver refuses or the guard cuts, or a
    step that the guard holds: from there the cap holds until a step lands on its target at a speed that can stop in
    one control tick. A followed target that the posture misses for
    ``turn_after_s`` turns the arm to the IK answer in another posture where that answer costs less, at
    ``turn_speed_rad_s``. The turn, and a followed target that the search of the postures found out of reach, hold
    after ``turn_after_s`` with no command. A joint that moves faster as the turn starts slows to that speed within the
    acceleration cap, and never moves faster than the joint speed cap. The cost of a posture is its miss, a turn of 1
    rad weighing as 0.1 m, plus ``travel_cost_m_per_rad`` for each radian of the joint that travels farthest to it.
    ``search_steps_per_tick`` caps the LM steps of a search of the postures in a tick; it holds one follow
    (``mjcf_kinematics.FOLLOW_STEPS``) at least, the largest piece of a search.
    ``follow_iterations`` sets the damped least squares steps that follow the target in each tick; the follows of a
    search keep ``mjcf_kinematics.FOLLOW_ITERATIONS``.

    ``servo`` tunes the shared servo (``positronic.drivers.roboarm.servo``). A Cartesian stream that starts while the
    ``servo_on`` input of the driver is on runs on the servo in place of the follow, the ramp and the turn. Its output
    keeps the speed cap, ``max_joint_accel_rad_s2`` and ``max_joint_jerk_rad_s3``.
    """

    max_joint_accel_rad_s2: float = 12.0
    turn_speed_rad_s: float = 1.5
    turn_after_s: float = 0.3
    travel_cost_m_per_rad: float = 0.02
    search_steps_per_tick: int = 10
    follow_iterations: int = FOLLOW_ITERATIONS
    # TODO(Positronic-Robotics/internal#4326): turn the servo on by default after a rig A/B, and remove the follow
    servo: ServoTuning = ServoTuning()
    max_joint_jerk_rad_s3: float = 1000.0

    def __post_init__(self):
        rates = (
            self.max_joint_accel_rad_s2,
            self.max_joint_jerk_rad_s3,
            self.turn_speed_rad_s,
            self.turn_after_s,
            self.travel_cost_m_per_rad,
        )
        for value in rates:
            if isinstance(value, bool) or not (np.isfinite(value) and value > 0):
                raise ValueError(f'a stream setting needs a finite positive value, not {value!r}')
        for count, least in ((self.search_steps_per_tick, FOLLOW_STEPS), (self.follow_iterations, 1)):
            if isinstance(count, bool) or not isinstance(count, int) or count < least:
                raise ValueError(f'a count of steps needs an int of {least} or more, not {count!r}')


# The stream defaults
DEFAULT_STREAM = StreamTuning()
