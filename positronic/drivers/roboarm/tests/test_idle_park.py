from collections.abc import Callable, Generator, Iterator

import pytest

import pimm
from positronic.drivers.roboarm.idle_park import (
    IdlePark,
    IdleTimer,
    ParkingArm,
    ParkTick,
    RunEnd,
    serve_then_park,
    stops_idle_park,
)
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


def _travel(ticks: int, closed: list[bool]) -> Generator[pimm.Command, None, str]:
    try:
        for _ in range(ticks):
            yield pimm.Sleep(0.1)
    finally:
        closed.append(True)
    return 'arrived'


def test_an_idle_park_runs_one_step_a_tick_and_hands_its_answer_on_at_its_end():
    park, ended, closed, idle = IdlePark[str](), [], [], IdleTimer(0.0)
    park.start(_travel(2, closed), ended.append, idle)
    assert park.running
    assert not idle.due(IDLE_S, IDLE_S), 'a park stops the idle count'

    steps = [park.step(), park.step(), park.step()]
    assert steps[:2] == [pimm.Sleep(0.1)] * 2
    assert steps[2] is None
    assert ended == ['arrived']
    assert not park.running
    assert park.step() is None


def test_a_tick_that_stops_an_idle_park_closes_it_and_its_answer_goes_nowhere():
    park, ended, closed = IdlePark[str](), [], []
    park.start(_travel(5, closed), ended.append, IdleTimer(0.0))
    park.step()

    idle = IdleTimer(None)
    assert park.stop_on_request(True, None, None, idle, 1.0) is ParkTick.GOES_ON
    assert park.stop_on_request(True, 0.5, None, idle, 2.0) is ParkTick.STOPPED
    assert closed == [True]
    assert not park.running
    assert park.step() is None
    assert ended == []
    assert idle.due(2.0 + IDLE_S, IDLE_S) and not idle.due(1.0 + IDLE_S, IDLE_S), 'the stop counts from its tick'


def test_no_tick_stops_an_idle_park_that_does_not_run():
    idle = IdleTimer(None)
    assert IdlePark[str]().stop_on_request(True, 0.5, 'home', idle, 1.0) is ParkTick.GOES_ON
    assert not idle.due(1.0 + IDLE_S, IDLE_S), 'a request with no park counts nothing here'


def test_a_tick_with_the_idle_park_off_counts_the_idle_time_from_that_tick():
    idle = IdleTimer(0.0)
    assert IdlePark[str]().stop_on_request(False, None, None, idle, 5.0) is ParkTick.GOES_ON
    assert not idle.due(IDLE_S, IDLE_S)
    assert idle.due(5.0 + IDLE_S, IDLE_S)


def test_a_closed_idle_park_closes_its_travel():
    park, closed = IdlePark[str](), []
    park.start(_travel(5, closed), lambda answer: None, IdleTimer(0.0))
    park.step()
    park.close()
    park.close()
    assert closed == [True]
    assert not park.running


def test_the_end_of_a_with_block_closes_the_idle_park():
    closed: list[bool] = []
    with IdlePark[str]() as park:
        park.start(_travel(5, closed), lambda answer: None, IdleTimer(0.0))
        park.step()
    assert closed == [True]
    assert not park.running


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
