"""The joint turns that a step of a joint stream can take under an acceleration cap."""

from typing import NamedTuple

import numpy as np


class Turns(NamedTuple):
    """The least and the most turn of each joint in a step."""

    least: np.ndarray
    most: np.ndarray


def stop_speed(distance: np.ndarray | float, dt: float, accel: float) -> np.ndarray:
    """The highest speed of a step of ``dt`` s after which a joint can still stop within the rest of ``distance`` at
    the acceleration cap ``accel``. Zero for a distance that is not positive.

    The speed ``v`` solves ``v**2 + 2 accel dt v = 2 accel distance``: the step leaves ``v**2 / (2 accel)`` to stop
    in, and the speed of the next step is then ``accel * dt`` lower at most, for any ``dt``."""
    brake = accel * dt
    return np.sqrt(brake**2 + 2.0 * accel * np.maximum(distance, 0.0)) - brake


def capped_turns(speed: np.ndarray, elapsed: float, accel: float) -> Turns:
    """The turns of a step of ``elapsed`` s whose mean speed changes from ``speed`` within the acceleration cap
    ``accel``."""
    coast, change = speed * elapsed, accel * elapsed**2
    return Turns(coast - change, coast + change)


def capped_turns_in_range(
    sent: np.ndarray, joint_range: tuple[np.ndarray, np.ndarray], speed: np.ndarray, elapsed: float, accel: float
) -> Turns:
    """The turns of a step of ``elapsed`` s from ``sent`` at ``speed``: within the acceleration cap ``accel``, and short
    enough that the joint can stop inside ``joint_range``. Where both cannot hold, the joint stops sharper."""
    lower, upper = joint_range
    down = -stop_speed(sent - lower, elapsed, accel) * elapsed
    up = stop_speed(upper - sent, elapsed, accel) * elapsed
    least, most = capped_turns(speed, elapsed, accel)
    return Turns(np.clip(least, down, up), np.clip(most, down, up))
