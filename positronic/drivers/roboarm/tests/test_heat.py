from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest

from positronic.drivers.roboarm import MotorTemperatures, heat


@dataclass(frozen=True)
class _TwoMotors(heat.HeatLimits):
    MOTORS: ClassVar[tuple[str, ...]] = ('shoulder', 'gripper')


_LIMITS = _TwoMotors(rotor_stop_c=80.0, mos_stop_c=70.0, resume_c=50.0, recheck_s=5.0)


def test_an_embodiment_reads_its_own_motors_against_its_own_levels():
    temperatures = MotorTemperatures(mos=np.array([70.0, 40.0]), rotor=np.array([60.0, 40.0]))

    assert list(_LIMITS.readings(temperatures)) == [
        heat.MotorReading('shoulder', heat.Sensor.ROTOR, 60.0, 80.0, heat.Heat.WARM),
        heat.MotorReading('shoulder', heat.Sensor.MOS, 70.0, 70.0, heat.Heat.HOT),
        heat.MotorReading('gripper', heat.Sensor.ROTOR, 40.0, 80.0, heat.Heat.COOL),
        heat.MotorReading('gripper', heat.Sensor.MOS, 40.0, 70.0, heat.Heat.COOL),
    ]
    assert _LIMITS.stop_reason(temperatures.mos, temperatures.rotor) == (
        'the shoulder motor reads MOS 70 C, at or above its stop level 70 C; a ready call reads the motors again '
        'after 5 s, and opens the arm once each motor reads below 50 C'
    )


def test_temperatures_of_more_motors_than_the_embodiment_has_are_refused():
    with pytest.raises(ValueError):
        list(_LIMITS.readings(MotorTemperatures(mos=np.full(3, 20.0), rotor=np.full(3, 20.0))))
