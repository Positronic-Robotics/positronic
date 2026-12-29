"""The range that a driver keeps each joint target in: the lowest and the highest angle of each joint, in radians."""

import numpy as np

JointRange = tuple[np.ndarray, np.ndarray]


def narrowed(limits: JointRange, joint: int, to: tuple[float, float]) -> JointRange:
    """``limits`` with ``joint`` also inside ``to``."""
    lower, upper = limits[0].copy(), limits[1].copy()
    lower[joint], upper[joint] = max(lower[joint], to[0]), min(upper[joint], to[1])
    return lower, upper


def reaching(limits: JointRange, sent: np.ndarray, widest: JointRange) -> JointRange:
    """``limits``, reaching to the joints ``sent`` where these are past them, but not past ``widest``.

    An arm can stand past the range of its targets, for example where a person turned a joint with the motors off. A
    guard that checks a step back in this range checks it from where the arm is, and not from the limit."""
    return np.clip(sent, widest[0], limits[0]), np.clip(sent, limits[1], widest[1])
