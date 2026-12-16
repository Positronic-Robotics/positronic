"""The motion limits of the joints of an arm."""

from dataclasses import dataclass

import numpy as np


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
