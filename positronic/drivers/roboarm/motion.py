"""The motion limits of the joints of an arm, the time of a quintic move or of a travel within them, and the range of a
step that a check turns."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import shared_kinematics as sk  # pyright: ignore[reportMissingImports]

# The least and the most turn of each joint in one step, in rad
StepRange = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Motion:
    """The speed, acceleration and jerk limit of each joint, in rad/s, rad/s^2 and rad/s^3."""

    speed: np.ndarray
    accel: np.ndarray
    jerk: np.ndarray

    def __post_init__(self):
        joints = np.shape(self.speed)
        if len(joints) != 1:
            raise ValueError(f'Motion speed has the shape {joints}, not one value per joint')
        for name, values in {'speed': self.speed, 'accel': self.accel, 'jerk': self.jerk}.items():
            if np.shape(values) != joints:
                raise ValueError(f'Motion {name} has the shape {np.shape(values)}, and speed has {joints}')
            if not np.all(np.asarray(values) > 0):
                raise ValueError(f'Motion {name} has a limit that is not above 0: {values}')


# The peak speed of a quintic from rest to rest, over its distance / time, and its peak acceleration, over its
# distance / time^2
QUINTIC_PEAK_SPEED = 15 / 8
QUINTIC_PEAK_ACCEL = 10 / math.sqrt(3)


def quintic_time(distance: float, peak_speed: float, peak_accel: float) -> float:
    """The least time, in s, of a quintic move from rest to rest over ``distance`` whose speed and acceleration peak
    at no more than ``peak_speed`` and ``peak_accel``."""
    return max(QUINTIC_PEAK_SPEED * distance / peak_speed, math.sqrt(QUINTIC_PEAK_ACCEL * distance / peak_accel))


def travel_s(start: np.ndarray, goal: np.ndarray, speed: float, least_s: float) -> float:
    """The time of a travel from the joints ``start`` to ``goal`` with the joint that travels farthest at ``speed``, in
    rad/s, and ``least_s`` at least."""
    return max(least_s, float(np.max(np.abs(goal - start))) / speed)


def travel_has_arrived(q: np.ndarray, read_at: float, goal: np.ndarray, ends_at: float, tolerance_rad: float) -> bool:
    """Whether the joints ``q``, read at ``read_at``, are at the ``goal`` of a travel that ends at ``ends_at``: the
    travel is over, and each joint is within ``tolerance_rad`` of ``goal``. Both times are in s, on one clock."""
    return read_at >= ends_at and bool(np.all(np.abs(q - goal) <= tolerance_rad))


def turned_step_range(
    asked: np.ndarray, sent: np.ndarray, joint_range: tuple[np.ndarray, np.ndarray], bounds: 'sk.StepBounds | None'
) -> StepRange:
    """How far each joint may turn from ``sent`` in a step that a check turns in place of the step ``asked``: inside the
    joint range, and inside ``bounds`` where the step has them. Rest and ``asked`` itself are always inside."""
    lower, upper = joint_range
    least, most = lower - sent, upper - sent
    if bounds is not None:
        least, most = np.maximum(least, bounds.least), np.minimum(most, bounds.most)
    return np.minimum(least, np.minimum(asked, 0.0)), np.maximum(most, np.maximum(asked, 0.0))
