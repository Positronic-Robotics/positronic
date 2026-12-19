"""The heat guard that the arm drivers share: the motor temperatures at which a driver stops an arm, and opens it
again. Each driver gives the temperatures of its motors."""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum
from typing import ClassVar, NamedTuple

import numpy as np

from . import MotorTemperatures


class Sensor(IntEnum):
    """The temperature sensor of a motor that a reading comes from."""

    INVALID = 0
    ROTOR = 1
    MOS = 2

    @property
    def label(self) -> str:
        """The name of the sensor in a message."""
        match self:
            case Sensor.ROTOR:
                return 'rotor'
            case Sensor.MOS:
                return 'MOS'
        raise ValueError(f'{self!r} names no sensor')


class Heat(IntEnum):
    """How a reading stands against the ``HeatLimits``, from the coolest."""

    INVALID = 0
    COOL = 1  # below resume_c
    WARM = 2  # at or above resume_c: the arm does not open
    HOT = 3  # at or above the stop level of its sensor: the arm stops


class MotorReading(NamedTuple):
    """One temperature of one motor, the stop level of its sensor, and its heat against the ``HeatLimits``."""

    motor: str
    sensor: Sensor
    celsius: float
    stop_c: float
    heat: Heat


@dataclass(frozen=True)
class HeatLimits:
    """The motor temperatures in C at which a driver stops an arm, and opens it again, for the motors ``MOTORS``.

    Each motor reads the temperature of its driver stage, its MOSFETs (``mos``), and of its rotor coil (``rotor``). The
    arm stops when a reading reaches the stop level of its sensor, and opens only while each reading is below
    ``resume_c``. After the arm stops hot, the driver waits ``recheck_s`` before it reads the motors again. Each
    embodiment names its motors, and gives its levels, in a subclass.
    """

    MOTORS: ClassVar[tuple[str, ...]]  # in the order of the readings: the joints, then the gripper
    rotor_stop_c: float
    mos_stop_c: float
    resume_c: float  # the arm opens only while each motor reads below this
    recheck_s: float = 60.0

    def __post_init__(self) -> None:
        levels = (self.resume_c, self.rotor_stop_c, self.mos_stop_c)
        if not all(math.isfinite(level) for level in levels) or self.resume_c > min(levels[1:]):
            raise ValueError(f'{self} needs finite levels, with resume_c at or below each stop level')
        if not math.isfinite(self.recheck_s) or self.recheck_s < 0:
            raise ValueError(f'{self} needs a finite recheck_s of zero or more')

    def _reading(self, motor: str, sensor: Sensor, celsius: float, stop_c: float) -> MotorReading:
        if celsius >= stop_c:
            heat = Heat.HOT
        elif celsius >= self.resume_c:
            heat = Heat.WARM
        else:
            heat = Heat.COOL
        return MotorReading(motor, sensor, celsius, stop_c, heat)

    def readings(self, temperatures: MotorTemperatures) -> Iterator[MotorReading]:
        """Each reading of ``temperatures``: the motors in the order of ``MOTORS``, the rotor before the MOS of each."""
        for motor, mos, rotor in zip(self.MOTORS, temperatures.mos, temperatures.rotor, strict=True):
            yield self._reading(motor, Sensor.ROTOR, float(rotor), self.rotor_stop_c)
            yield self._reading(motor, Sensor.MOS, float(mos), self.mos_stop_c)

    def _first_at(self, mos: np.ndarray, rotor: np.ndarray, heat: Heat) -> str | None:
        readings = self.readings(MotorTemperatures(mos=mos, rotor=rotor))
        if (reading := next((one for one in readings if one.heat >= heat), None)) is None:
            return None
        limit = f'its stop level {reading.stop_c:g}' if heat is Heat.HOT else f'the resume level {self.resume_c:g}'
        return (
            f'the {reading.motor} motor reads {reading.sensor.label} {reading.celsius:.0f} C, at or above {limit} C; '
            f'a ready call reads the motors again after {self.recheck_s:g} s, and opens the arm once each motor reads '
            f'below {self.resume_c:g} C'
        )

    def stop_reason(self, mos: np.ndarray, rotor: np.ndarray) -> str | None:
        """Why the arm stops: the first motor at a stop level, with its reading. None where no motor is at one."""
        return self._first_at(mos, rotor, Heat.HOT)

    def open_refusal(self, mos: np.ndarray, rotor: np.ndarray) -> str | None:
        """Why the arm does not open: the first motor at or above ``resume_c``, with its reading. None where each motor
        reads below it."""
        return self._first_at(mos, rotor, Heat.WARM)
