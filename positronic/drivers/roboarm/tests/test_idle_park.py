from collections.abc import Callable, Generator, Iterator

import pytest

import pimm
from positronic.drivers.roboarm.idle_park import ParkingArm, RunEnd, serve_then_park, stops_idle_park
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


class _Failed(Exception):
    pass


def _ended(run: Generator[pimm.Command, None, RunEnd[str]]) -> tuple[list[pimm.Command], RunEnd[str]]:
    commands: list[pimm.Command] = []
    while True:
        try:
            commands.append(next(run))
        except StopIteration as end:
            return commands, end.value


def _serving(fault: BaseException | None = None) -> Generator[pimm.Command, None, None]:
    yield pimm.Sleep(1.0)
    if fault is not None:
        raise fault


def _parking(parked: list[str | None]) -> Callable[[str | None], Generator[pimm.Command, None, None]]:
    def park(kept: str | None) -> Generator[pimm.Command, None, None]:
        parked.append(kept)
        yield pimm.Sleep(2.0)

    return park


@pytest.mark.parametrize(
    ('park_on', 'grip', 'asked', 'stops'),
    [(True, None, None, False), (False, None, None, True), (True, 0.5, None, True), (True, None, 'home', True)],
)
def test_a_tick_stops_an_idle_park_with_the_park_off_a_grip_or_a_request(
    park_on: bool, grip: float | None, asked: str | None, stops: bool
):
    assert stops_idle_park(park_on, grip, asked) is stops


def test_a_run_that_ends_parks_the_arm_and_raises_nothing():
    parked: list[str | None] = []
    commands, end = _ended(serve_then_park(_serving(), _parking(parked), arm='The arm'))
    end.raise_fault()
    assert commands == [pimm.Sleep(1.0), pimm.Sleep(2.0)]
    assert parked == [None]
    assert end.kept is None


def test_a_run_that_fails_parks_the_arm_and_then_raises_its_fault(caplog: pytest.LogCaptureFixture):
    parked: list[str | None] = []
    fault = _Failed('lost')
    commands, end = _ended(serve_then_park(_serving(fault), _parking(parked), arm='The arm'))
    assert parked == [None]
    assert commands == [pimm.Sleep(1.0), pimm.Sleep(2.0)]
    with pytest.raises(_Failed) as raised:
        end.raise_fault()
    assert raised.value is fault
    assert 'The arm failed during the run; parking the arm before it lets go' in caplog.text


def test_a_fault_that_the_driver_keeps_goes_to_the_park_and_is_not_raised(caplog: pytest.LogCaptureFixture):
    parked: list[str | None] = []
    run = serve_then_park(_serving(_Failed('hot')), _parking(parked), keep=lambda exc: f'kept {exc}', arm='The arm')
    _, end = _ended(run)
    end.raise_fault()
    assert parked == ['kept hot']
    assert end.kept == 'kept hot'
    assert 'failed during the run' not in caplog.text


def test_an_interrupt_is_not_a_fault_and_parks_nothing():
    parked: list[str | None] = []
    with pytest.raises(KeyboardInterrupt):
        _ended(serve_then_park(_serving(KeyboardInterrupt()), _parking(parked), arm='The arm'))
    assert parked == []
