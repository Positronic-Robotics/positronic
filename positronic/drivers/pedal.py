"""A USB foot pedal that presents as a keyboard, read as the controls of the operator."""

import contextlib
import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import pimm
from positronic.drivers import vendor_import
from positronic.teleop.controls import Control, ControlSample

with vendor_import('linuxpy', 'Linux input devices', platforms=('linux',)):
    # `linuxpy` is in the `hardware` extra, which the type check venv does not install.
    from linuxpy.input.device import Device  # pyright: ignore[reportMissingImports]

logger = logging.getLogger(__name__)

# The names of the keys that are down, as the Linux input layer names them, such as `KEY_A`
KeysDown = Callable[[], set[str]]


class PedalPosition(StrEnum):
    """Where a pedal stands among the pedals of its unit, as the operator names it."""

    LEFT = 'the left pedal'
    CENTRE = 'the centre pedal'
    RIGHT = 'the right pedal'


@dataclass(frozen=True)
class PedalKey:
    """One pedal: the key that it sends, as the Linux input layer names it, the control that it gives, and where it
    stands."""

    key: str
    control: Control
    position: PedalPosition


@contextlib.contextmanager
def _grabbed(path: Path) -> Iterator[KeysDown]:
    """The keys that are down on the pedal at ``path``. The grab keeps its keys from all other programs."""
    with Device(path, read_write=False) as device:
        device.grab()
        yield lambda: {key.name for key in device.active_keys}


class Pedal(pimm.ControlSystem):
    """Each ``1 / hz`` s, send the state of the pedal at ``path`` as a ``ControlSample`` on ``controls``.

    ``pedals`` gives the control of each key. A press is a key that goes down between two reads of one open. While
    the pedal cannot be read, the reader sends nothing.
    """

    # How long the reader waits before it opens again a pedal that it cannot read
    REOPEN_SEC = 1.0

    def __init__(
        self,
        path: Path,
        pedals: Sequence[PedalKey],
        hz: float = 100.0,
        open_pedal: Callable[[Path], contextlib.AbstractContextManager[KeysDown]] = _grabbed,
    ):
        if not pedals:
            raise ValueError('a pedal needs at least one key')
        self._path = path
        self._pedals = tuple(pedals)
        self._controls = {pedal.key: pedal.control for pedal in pedals}
        self._hz = hz
        self._open = open_pedal
        self.controls = pimm.ControlSystemEmitter(self)

    def positions(self) -> dict[Control, PedalPosition]:
        """The pedal that gives each control."""
        return {pedal.control: pedal.position for pedal in self._pedals}

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Command]:
        presses = dict.fromkeys(self._controls.values(), 0)
        limiter = pimm.RateLimiter(clock, hz=self._hz)
        reported = False
        while not should_stop.value:
            try:
                with self._open(self._path) as keys_down:
                    logger.info('The pedal at %s is open', self._path)
                    reported = False
                    yield from self._send(keys_down, presses, limiter, should_stop, clock)
            # rules-allow: swallowed-error — the samples stop while the pedal is out of reach
            except OSError as exc:
                if not reported:
                    logger.error(
                        'The pedal at %s is not read. The reader opens it again each %g s: %s',
                        self._path,
                        self.REOPEN_SEC,
                        exc,
                    )
                    reported = True
                yield pimm.Sleep(self.REOPEN_SEC)

    def _send(
        self,
        keys_down: KeysDown,
        presses: dict[Control, int],
        limiter: pimm.RateLimiter,
        should_stop: pimm.SignalReceiver,
        clock: pimm.Clock,
    ) -> Iterator[pimm.Command]:
        """Send a sample each tick of ``limiter`` while the pedal is open, and count the presses into ``presses``. A
        control that is down at the open is up in each sample until it goes up, so no sample holds it across a gap."""
        was_down = None
        last_read = clock.now_ns()
        started: dict[Control, tuple[int, int]] = {}
        held_ms: dict[Control, int] = {}
        held_at_open: frozenset[Control] | None = None
        while not should_stop.value:
            before = clock.now_ns()
            pressed = frozenset(self._controls[key] for key in keys_down() if key in self._controls)
            now = clock.now_ns()
            held_at_open = pressed if held_at_open is None else held_at_open & pressed
            down = pressed - held_at_open
            if was_down is not None:
                for control in down - was_down:
                    presses[control] += 1
                    started[control] = last_read, now
                for control in was_down - down:
                    last_up, _ = started.pop(control)
                    held_ms[control] = (now - last_up + 999_999) // 1_000_000
                for control, (_, first_down) in started.items():
                    held_ms[control] = max(0, before - first_down) // 1_000_000
            # The first sample after an open is a restart
            self.controls.emit(ControlSample(down, dict(presses), restarted=was_down is None, held_ms=dict(held_ms)))
            was_down, last_read = down, before
            yield limiter.wait()
