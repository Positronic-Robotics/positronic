"""The motion limits of the joints of an arm, and the steps of the joint setpoints of a driver that keep them.

Each driver takes the limits of its arm as configuration. The step functions keep one scale for every joint, so a
capped step stays on the line of joint space that the uncapped step takes.
"""

import dataclasses
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JointMotionLimits:
    """The speed, acceleration and jerk limit of each joint, in rad/s, rad/s^2 and rad/s^3, one value per joint."""

    speed: np.ndarray
    accel: np.ndarray
    jerk: np.ndarray

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            values = np.array(getattr(self, field.name), dtype=np.float64)
            if values.ndim != 1 or not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError(f'a joint {field.name} limit needs one finite positive value per joint, not {values}')
            values.flags.writeable = False
            object.__setattr__(self, field.name, values)
        if not len(self.speed) == len(self.accel) == len(self.jerk):
            raise ValueError(f'the joint motion limits need the same count of joints: {self}')


def speed_share(step: np.ndarray, seconds: float, speed: np.ndarray) -> float:
    """The largest share of the joint ``step``, 1 at most, that turns no joint faster than its ``speed`` over
    ``seconds``. Zero for no time."""
    turns = np.abs(step)
    if not np.any(moving := turns > 0):
        return 1.0
    return min(1.0, float(np.min(speed[moving] * max(seconds, 0.0) / turns[moving])))


def stop_speed(distance: np.ndarray | float, dt: float, accel: np.ndarray | float) -> np.ndarray:
    """The highest speed of a step of ``dt`` s after which a joint can still stop within the rest of ``distance`` at
    ``accel``. Zero for a distance that is not positive.

    The speed ``v`` solves ``v**2 + 2 accel dt v = 2 accel distance``: the step leaves ``v**2 / (2 accel)`` to stop in,
    and the speed of the next step is then ``accel * dt`` lower at most, for any ``dt``."""
    brake = accel * dt
    return np.sqrt(brake**2 + 2.0 * accel * np.maximum(distance, 0.0)) - brake


def accel_capped_turns(speed: np.ndarray, elapsed: float, accel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The least and the most turn of each joint in a step of ``elapsed`` s whose mean speed changes from ``speed``
    within ``accel``."""
    coast, change = speed * elapsed, accel * elapsed**2
    return coast - change, coast + change


def ramped_speeds(
    sent: np.ndarray,
    speeds: np.ndarray,
    target: np.ndarray,
    dt: float,
    top: np.ndarray,
    accel: np.ndarray,
    joint_range: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """The joint speeds of a step of ``dt`` s from ``sent`` at ``speeds`` toward ``target``: no joint faster than its
    ``top``, and each speed changed within ``accel``. The joints keep the line to ``target`` from rest, and brake to
    stop on it and inside ``joint_range``."""
    step = target - sent
    turns = np.abs(step)
    wanted = np.zeros_like(step)
    if np.any(moving := turns > 0):
        # The share brakes for the farthest joint, which also stops each nearer joint in time
        farthest = float(np.max(turns))
        stop = float(np.min(stop_speed(farthest, dt, accel))) / farthest
        wanted = step * min(float(np.min(top[moving] / turns[moving])), stop)
    # One scale for the change of every joint keeps the direction of the change
    change = wanted - speeds
    if np.any(changing := change != 0):
        change *= min(1.0, float(np.min(accel[changing] * dt / np.abs(change[changing]))))
    lower, upper = joint_range
    return np.clip(speeds + change, -stop_speed(sent - lower, dt, accel), stop_speed(upper - sent, dt, accel))
