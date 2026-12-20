from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pytest

import pimm
from pimm.tests.testing import MockClock
from positronic.drivers.faults import DeviceFault, FaultKind
from positronic.drivers.roboarm import MotorTemperatures, heat
from positronic.drivers.roboarm.tests.fakes import StopFlag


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


class _Runs:
    """The opens and holds of an arm as the shared run asks for them; each open ends as ``ends`` says, in order."""

    def __init__(self, ends: list[DeviceFault | None], stop: StopFlag) -> None:
        self.ends, self.stop = ends, stop
        self.steps: list[tuple[str, Any, list[Any], float | None]] = []

    def open(self, asked: list[Any]) -> Generator[pimm.Command, None, DeviceFault | None]:
        self.steps.append(('open', None, asked, None))
        end = self.ends.pop(0)
        self.stop.stopped = not self.ends
        yield pimm.Yield()
        return end

    def hold(
        self, lost: DeviceFault | None, asked: list[Any], cool_until: float | None
    ) -> Generator[pimm.Command, None, list[Any]]:
        self.steps.append(('hold', lost, asked, cool_until))
        yield pimm.Yield()
        return ['a ready call']


def _run(ends: list[DeviceFault | None], *, power_off: bool = False) -> list[tuple[str, Any, list[Any], float | None]]:
    stop, switch = StopFlag(), StopFlag()
    switch.stopped = power_off
    runs, clock = _Runs(ends, stop), MockClock(100.0)

    def hold(
        lost: DeviceFault | None, asked: list[Any], cool_until: float | None
    ) -> Generator[pimm.Command, None, list[Any]]:
        switch.stopped = False
        return (yield from runs.hold(lost, asked, cool_until))

    for _ in heat.open_between_holds(
        runs.open, hold, lambda lost: lost, recheck_s=5.0, power_off=switch, should_stop=stop, clock=clock
    ):
        pass
    return runs.steps


def test_an_arm_that_stops_hot_cools_for_the_recheck_time_and_opens_again_with_the_calls_that_waited():
    hot = DeviceFault('a motor is hot', FaultKind.OVERHEAT)

    assert _run([hot, None]) == [
        ('open', None, [], None),
        ('hold', hot, [], 105.0),
        ('open', None, ['a ready call'], None),
    ]


def test_an_arm_that_stops_on_another_fault_waits_for_a_call_with_no_time_to_cool():
    lost = DeviceFault('the link dropped', FaultKind.ARM)

    assert _run([lost, None])[1] == ('hold', lost, [], None)


def test_an_arm_whose_power_off_is_on_holds_off_with_no_fault_before_it_opens():
    assert _run([None], power_off=True) == [('hold', None, [], None), ('open', None, ['a ready call'], None)]
