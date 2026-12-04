import logging
from dataclasses import dataclass

import numpy as np

from ..models import YAM_JOINT_NAMES

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HeatLimits:
    """The motor temperatures in C at which the driver warns, parks the arm and powers it off, and opens it again.

    Each DM motor reads a MOS temperature, of its MOSFETs, and a rotor temperature, of its coil. At a cutoff the motor
    leaves enable mode, so its torque goes to zero and the arm falls: a YAM arm has no brakes. The MOS cutoff is 120 C.
    The rotor cutoff is the ``OT_Value`` register of the motor, and the vendor advises 100 C at most. Each stop level is
    below its cutoff, so that the arm parks before a motor cuts out.
    """

    rotor_warn_c: float = 80.0
    rotor_stop_c: float = 90.0
    mos_warn_c: float = 100.0
    mos_stop_c: float = 110.0
    resume_c: float = 60.0  # the arm opens only while each motor reads below this

    def __post_init__(self) -> None:
        for warn_c, stop_c in ((self.rotor_warn_c, self.rotor_stop_c), (self.mos_warn_c, self.mos_stop_c)):
            if not self.resume_c <= warn_c <= stop_c:
                raise ValueError(f'{self} needs resume_c <= each warn level <= its stop level')


DEFAULT_HEAT_LIMITS = HeatLimits()


class HeatGuard:
    """The temperature readings of one open chain against ``limits``. A motor that reaches a warn level logs one
    warning, and logs the next one only after it reads below ``resume_c``."""

    _MOTORS = (*YAM_JOINT_NAMES, 'gripper')  # the motors of the chain, in the order of its temperature readings

    def __init__(self, limits: HeatLimits):
        self.limits = limits
        self._warned: set[tuple[str, str]] = set()  # (motor, sensor) that logged a warning

    def warn(self, mos: np.ndarray, rotor: np.ndarray) -> None:
        """Log a warning for each motor that reaches a warn level from below ``resume_c``."""
        limits = self.limits
        for sensor, readings, warn_c in (('rotor', rotor, limits.rotor_warn_c), ('MOS', mos, limits.mos_warn_c)):
            for motor, reading in zip(self._MOTORS, readings, strict=True):
                if reading < limits.resume_c:
                    self._warned.discard((motor, sensor))
                elif reading >= warn_c and (motor, sensor) not in self._warned:
                    self._warned.add((motor, sensor))
                    logger.warning(
                        f'The YAM {motor} motor reads {sensor} {reading:.0f} C, at or above its warn level {warn_c:g} C'
                    )

    def _first_at(self, mos: np.ndarray, rotor: np.ndarray, mos_c: float, rotor_c: float, level: str) -> str | None:
        for motor, mos_reading, rotor_reading in zip(self._MOTORS, mos, rotor, strict=True):
            for sensor, reading, limit_c in (('rotor', rotor_reading, rotor_c), ('MOS', mos_reading, mos_c)):
                if reading >= limit_c:
                    return (
                        f'the {motor} motor reads {sensor} {reading:.0f} C, at or above {level} {limit_c:g} C; a ready '
                        f'call opens the arm once each motor reads below {self.limits.resume_c:g} C'
                    )
        return None

    def stop_reason(self, mos: np.ndarray, rotor: np.ndarray) -> str | None:
        """Why the arm stops: the first motor at a stop level, with its reading. None where no motor is at one."""
        return self._first_at(mos, rotor, self.limits.mos_stop_c, self.limits.rotor_stop_c, 'its stop level')

    def open_refusal(self, mos: np.ndarray, rotor: np.ndarray) -> str | None:
        """Why the arm does not open: the first motor at or above ``resume_c``, with its reading. None where each motor
        reads below it."""
        return self._first_at(mos, rotor, self.limits.resume_c, self.limits.resume_c, 'the resume level')
