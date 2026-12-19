from collections.abc import Iterator

import pytest

import pimm
from positronic.drivers.roboarm.idle_park import ParkingArm
from positronic.tests.testing_coutils import ManualCommandReceiver

IDLE_S = 60.0


class _Arm(ParkingArm):
    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Command]:
        yield pimm.Sleep(0.0)


def test_a_parking_arm_runs_its_park_on_shutdown_to_the_end():
    assert _Arm(IDLE_S).shutdown_policy is pimm.ShutdownPolicy.WAIT_FOR_COMPLETION


@pytest.mark.parametrize('seconds', [0.0, -1.0, float('nan'), float('inf')])
def test_a_parking_arm_refuses_an_idle_time_that_is_not_finite_and_positive(seconds: float):
    with pytest.raises(ValueError, match='park_after_idle_s'):
        _Arm(seconds)


def test_the_idle_park_is_on_until_a_message_turns_it_off():
    arm = _Arm(IDLE_S)
    assert arm.idle_park_on.value
    switch = ManualCommandReceiver()
    arm.idle_park_on._bind(switch)
    switch.push(False)
    assert not arm.idle_park_on.value
