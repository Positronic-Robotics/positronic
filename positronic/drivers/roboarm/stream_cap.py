"""The joint turns that a step of a joint stream can take under an acceleration cap."""

import numpy as np


def stop_turns(distance: np.ndarray, elapsed: float, accel: float) -> np.ndarray:
    """The farthest turn of each joint in a step of ``elapsed`` s after which it can still stop within the rest of
    ``distance`` at the acceleration cap ``accel``: the stop speed of ``shared_kinematics`` times ``elapsed``. Zero in a
    step of no time."""
    if elapsed <= 0:
        return np.zeros_like(distance)
    from shared_kinematics import RateLimiter  # noqa: PLC0415

    return RateLimiter.stop_speed(distance, elapsed, accel) * elapsed


def capped_turns(speed: np.ndarray, elapsed: float, accel: float) -> tuple[np.ndarray, np.ndarray]:
    """The least and the most turn of each joint in a step of ``elapsed`` s whose mean speed changes from ``speed``
    within the acceleration cap ``accel``."""
    coast, change = speed * elapsed, accel * elapsed**2
    return coast - change, coast + change


def capped_turns_in_range(
    sent: np.ndarray, joint_range: tuple[np.ndarray, np.ndarray], speed: np.ndarray, elapsed: float, accel: float
) -> tuple[np.ndarray, np.ndarray]:
    """The least and the most turn of each joint in a step of ``elapsed`` s from ``sent`` at ``speed``: within the
    acceleration cap ``accel``, and short enough that the joint can stop inside ``joint_range``. Where both cannot
    hold, the joint stops sharper."""
    lower, upper = joint_range
    down, up = -stop_turns(sent - lower, elapsed, accel), stop_turns(upper - sent, elapsed, accel)
    least, most = capped_turns(speed, elapsed, accel)
    return np.clip(least, down, up), np.clip(most, down, up)
