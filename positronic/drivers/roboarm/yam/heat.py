import math
from dataclasses import dataclass

import numpy as np

from ..models import YAM_JOINT_NAMES

# The motors of a YAM chain, in the order of its temperature readings
_MOTORS = (*YAM_JOINT_NAMES, 'gripper')


@dataclass(frozen=True)
class HeatLimits:
    """The motor temperatures in C at which the driver parks the arm and powers it off, and opens it again.

    Each DM motor reads a MOS temperature, of its MOSFETs, and a rotor temperature, of its coil. At a cutoff the motor
    leaves enable mode, so its torque goes to zero and the arm falls: a YAM arm has no brakes. The MOS cutoff is 120 C.
    The rotor cutoff is the ``OT_Value`` register of the motor, and the vendor advises 100 C at most. Each stop level is
    below its cutoff, so that the arm parks before a motor cuts out.

    After the arm stops hot, the driver keeps each ready call for ``recheck_s`` with the chain closed, so that the
    motors stay off while they cool. Then it opens the chain and reads them again.
    """

    rotor_stop_c: float = 90.0
    mos_stop_c: float = 110.0
    resume_c: float = 60.0  # the arm opens only while each motor reads below this
    recheck_s: float = 60.0

    def __post_init__(self) -> None:
        levels = (self.resume_c, self.rotor_stop_c, self.mos_stop_c)
        if not all(math.isfinite(level) for level in levels) or self.resume_c > min(levels[1:]):
            raise ValueError(f'{self} needs finite levels, with resume_c at or below each stop level')
        if not math.isfinite(self.recheck_s) or self.recheck_s < 0:
            raise ValueError(f'{self} needs a finite recheck_s of zero or more')

    def _first_at(self, mos: np.ndarray, rotor: np.ndarray, mos_c: float, rotor_c: float, level: str) -> str | None:
        for motor, mos_reading, rotor_reading in zip(_MOTORS, mos, rotor, strict=True):
            for sensor, reading, limit_c in (('rotor', rotor_reading, rotor_c), ('MOS', mos_reading, mos_c)):
                if reading >= limit_c:
                    return (
                        f'the {motor} motor reads {sensor} {reading:.0f} C, at or above {level} {limit_c:g} C; a ready '
                        f'call reads the motors again after {self.recheck_s:g} s, and opens the arm once each motor '
                        f'reads below {self.resume_c:g} C'
                    )
        return None

    def stop_reason(self, mos: np.ndarray, rotor: np.ndarray) -> str | None:
        """Why the arm stops: the first motor at a stop level, with its reading. None where no motor is at one."""
        return self._first_at(mos, rotor, self.mos_stop_c, self.rotor_stop_c, 'its stop level')

    def open_refusal(self, mos: np.ndarray, rotor: np.ndarray) -> str | None:
        """Why the arm does not open: the first motor at or above ``resume_c``, with its reading. None where each motor
        reads below it."""
        return self._first_at(mos, rotor, self.resume_c, self.resume_c, 'the resume level')


DEFAULT_HEAT_LIMITS = HeatLimits()
