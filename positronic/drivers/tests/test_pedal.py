import contextlib
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

import pimm
from pimm.tests.testing import MockClock
from positronic.drivers import pedal
from positronic.drivers.pedal import KeysDown, Pedal, PedalKey, PedalPosition
from positronic.drivers.roboarm.tests.fakes import StopFlag
from positronic.teleop.controls import Control, ControlSample
from positronic.teleop.service import ControlMap, Event
from positronic.tests.testing_coutils import RecordingEmitter

PATH = Path('/dev/input/teleop-pedal')
PEDALS = (
    PedalKey('KEY_A', Control.CANCEL, PedalPosition.LEFT),
    PedalKey('KEY_B', Control.CLUTCH, PedalPosition.CENTRE),
    PedalKey('KEY_C', Control.CONFIRM, PedalPosition.RIGHT),
)
CLUTCH, CONFIRM, CANCEL = Control.CLUTCH, Control.CONFIRM, Control.CANCEL


def _sample(*down: Control, clutch: int = 0, confirm: int = 0, elapsed_ms: int = 0) -> ControlSample:
    return ControlSample(
        frozenset(down), {CANCEL: 0, CLUTCH: clutch, CONFIRM: confirm}, held_ms=dict.fromkeys(down, elapsed_ms)
    )


class FakePedal:
    """A pedal whose keys the test puts down and lifts, and that the test can unplug."""

    def __init__(self):
        self.down: set[str] = set()
        self.plugged = True
        self.opens = 0

    def _keys_down(self) -> set[str]:
        if not self.plugged:
            raise OSError(19, 'No such device')
        return set(self.down)

    @contextlib.contextmanager
    def open(self, path: Path) -> Iterator[KeysDown]:
        assert path == PATH
        if not self.plugged:
            raise FileNotFoundError(2, 'No such file or directory')
        self.opens += 1
        yield self._keys_down


class Reader:
    """The pedal reader on a mock clock, with the samples that it sends."""

    def __init__(self, fake: FakePedal):
        self.clock = MockClock()
        self.samples = RecordingEmitter()
        reader = Pedal(PATH, PEDALS, hz=100.0, open_pedal=fake.open)
        assert isinstance(reader.controls, pimm.ControlSystemEmitter)
        reader.controls._bind(self.samples, clock=self.clock)
        self._loop = reader.run(StopFlag(), self.clock)

    def step(self) -> None:
        command = next(self._loop)
        if isinstance(command, pimm.Sleep):
            self.clock.advance(command.seconds)

    def last(self) -> ControlSample:
        return self.samples.emitted[-1][1]


def test_a_key_gives_one_press_of_its_control_and_holds_it_down_while_it_is_down():
    fake = FakePedal()
    reader = Reader(fake)
    reader.step()
    fake.down = {'KEY_B'}
    reader.step()
    reader.step()
    assert reader.last() == _sample(CLUTCH, clutch=1, elapsed_ms=10)
    fake.down = set()
    reader.step()
    fake.down = {'KEY_B', 'KEY_C', 'KEY_Z'}
    reader.step()
    assert reader.last() == _sample(CLUTCH, CONFIRM, clutch=2, confirm=1)


def test_a_key_that_is_down_when_the_pedal_opens_is_up_until_it_goes_up_and_down_again():
    fake = FakePedal()
    fake.down = {'KEY_B'}
    reader = Reader(fake)
    reader.step()
    reader.step()
    assert reader.last() == _sample()
    fake.down = set()
    reader.step()
    fake.down = {'KEY_B'}
    reader.step()
    assert reader.last() == _sample(CLUTCH, clutch=1)


def test_an_unplugged_pedal_sends_nothing_until_it_opens_again_and_keeps_its_press_counts(
    caplog: pytest.LogCaptureFixture,
):
    fake = FakePedal()
    reader = Reader(fake)
    reader.step()
    fake.down = {'KEY_C'}
    reader.step()
    sent = len(reader.samples.emitted)
    fake.plugged = False
    with caplog.at_level(logging.ERROR, logger=pedal.__name__):
        for _ in range(3):
            reader.step()
    assert len(reader.samples.emitted) == sent
    assert len([record for record in caplog.records if record.levelno >= logging.ERROR]) == 1
    # The pedal comes back with its key still down. The key is up in every sample, so no sample carries the hold from
    # before the gap, and the key is no new press.
    fake.plugged = True
    sent = len(reader.samples.emitted)
    for _ in range(3):
        reader.step()
    assert fake.opens == 2
    assert [sample for _, sample in reader.samples.emitted[sent + 1 :]] == [_sample(confirm=1)] * 2


def test_the_first_sample_after_each_open_of_the_pedal_is_a_restart():
    """So a pedal that comes back with a key down does not hold its control from before the gap."""
    fake = FakePedal()
    reader = Reader(fake)
    reader.step()
    reader.step()
    fake.plugged = False
    reader.step()
    fake.plugged = True
    reader.step()
    reader.step()
    assert [sample.restarted for _, sample in reader.samples.emitted] == [True, False, True, False]


def test_a_pedal_needs_a_key():
    with pytest.raises(ValueError, match='at least one key'):
        Pedal(PATH, ())


def test_each_control_has_the_position_of_its_pedal():
    assert Pedal(PATH, PEDALS).positions() == {
        CANCEL: PedalPosition.LEFT,
        CLUTCH: PedalPosition.CENTRE,
        CONFIRM: PedalPosition.RIGHT,
    }


@pytest.mark.parametrize(('last_up', 'first_down', 'hand_back'), [(0, 10, False), (0, 350, False), (340, 350, True)])
def test_only_a_short_pedal_tap_hands_back_when_the_bridge_misses_samples(
    last_up: int, first_down: int, hand_back: bool
):
    fake = FakePedal()
    reader = Reader(fake)
    controls = ControlMap(0.4)
    events = []
    for ms, down, deliver in [
        (0, False, True),
        (last_up, False, False),
        (first_down, True, False),
        (350, True, True),
        (450, False, False),
        (460, False, True),
    ]:
        reader.clock.set(ms / 1000)
        fake.down = {'KEY_C'} if down else set()
        reader.step()
        if deliver:
            events.extend(controls.events(reader.last(), ms * 1_000_000, hand_back=True))
    assert events == ([Event.HAND_BACK] if hand_back else [])
