"""The heat guard that the arm drivers share: the motor temperatures at which a driver stops an arm, and opens it
again, the stop of an arm in a move and its fault, the hold of an arm while its motors cool, and the run that opens an
arm between holds. Each driver gives the temperatures of its motors, its words, and how it opens, parks and lets go of
its arm."""

import logging
import math
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum, auto
from typing import Any, ClassVar, NamedTuple, TypeVar

import numpy as np

import pimm
from positronic.drivers.faults import DeviceFault, FaultKind, device_fault
from positronic.drivers.utils import Moves

from . import MotorTemperatures

logger = logging.getLogger(__name__)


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


class Stop(RuntimeError):
    """A reason to stop an arm in a move. A move must not catch it."""


class Overheat(Stop):
    """A motor at a stop level of the ``HeatLimits``, or at the resume level as the arm opens."""


class PoweredOff(Stop):
    """The ``power_off`` input is on: the arm parks as for an overheat, with no fault."""


class MissedPark(Enum):
    """What a driver does after it holds an arm whose park stopped short of rest."""

    BLOCK = auto()  # the hold ends only with the control loop of the arm, and the arm is let go where it holds
    HOLD_THEN_PARK_AGAIN = auto()  # the hold ends with the run, and the arm parks once more before it is let go


Hold = Callable[[], Iterator[pimm.Command]]  # keeps an arm where its park stopped short of rest


@dataclass(frozen=True)
class StopWords:
    """How the faults and the refusals of an embodiment name its arm."""

    arm: str  # the subject of a fault, as 'The YAM arm'
    let_go: str  # what the arm does at rest to cool, as 'powers off'
    powered_off: str  # the refusal of a move while ``power_off`` is on


@dataclass(frozen=True)
class StopRule:
    """The stop conditions of an arm: a motor at a stop level of ``limits``, and ``power_off``.

    A driver must call ``check`` on each step of each move, except in the park that answers a stop. A driver whose
    error paths carry their own type of overheat names it as ``overheat``.
    """

    words: StopWords
    limits: HeatLimits
    power_off: pimm.SignalReceiver[bool]
    overheat: type[Overheat]
    missed_park: MissedPark

    def check(self, temperatures: MotorTemperatures | None) -> None:
        """Raise ``overheat`` for a motor at a stop level. ``temperatures`` is None for an arm that reads none."""
        if temperatures is not None and (reason := self.limits.stop_reason(temperatures.mos, temperatures.rotor)):
            raise self.overheat(reason)

    def check_open(self, temperatures: MotorTemperatures | None) -> None:
        """Raise ``overheat`` for a motor at or above the resume level: the arm opens only once each motor cools."""
        if temperatures is not None and (reason := self.limits.open_refusal(temperatures.mos, temperatures.rotor)):
            raise self.overheat(reason)

    def check_power_off(self) -> None:
        """Raise the ``power_off`` refusal while ``power_off`` is on."""
        if self.power_off.value:
            raise self.refusal()

    def fault(self, exc: Exception) -> DeviceFault | None:
        """The ``OVERHEAT`` fault of an ``Overheat``; None for any other error."""
        return overheat_fault(self.words, exc) if isinstance(exc, Overheat) else None

    def refusal(self) -> PoweredOff:
        """The refusal of a move while ``power_off`` is on."""
        return PoweredOff(self.words.powered_off)

    def park_then_let_go(
        self, park: Callable[[], Generator[pimm.Command, None, Hold | None]]
    ) -> Iterator[pimm.Command]:
        """Park the arm at rest before the driver lets it go: let go away from rest, the arm falls. Where ``park``
        answers a ``Hold``, the hold keeps the arm where it stopped, and then the arm parks again as ``missed_park``
        says."""
        if (hold := (yield from park())) is None:
            return
        yield from hold()
        if self.missed_park is MissedPark.HOLD_THEN_PARK_AGAIN:
            yield from park()


def overheat_fault(words: StopWords, hot: Overheat) -> DeviceFault:
    """The ``OVERHEAT`` fault of ``hot``, in the words of its embodiment."""
    return device_fault(hot, FaultKind.OVERHEAT, f'{words.arm} parks and {words.let_go} to cool: {hot}')


def hold_off(
    refusal: BaseException,
    asked: list[pimm.calls.Call[None, None]],
    *,
    moves: Sequence[Moves[Any]],
    set_bounds: pimm.calls.ControlSystemHandler[Any, Any],
    calls: Callable[[], list[pimm.calls.Call[None, None]]],
    power_off: pimm.SignalReceiver[bool],
    should_stop: pimm.SignalReceiver,
    clock: pimm.Clock,
    limiter: pimm.RateLimiter,
    cool_until: float | None,
    wait_for_call: bool,
    tick: Callable[[], BaseException | None] = lambda: None,
) -> Generator[pimm.Command, None, list[pimm.calls.Call[None, None]]]:
    """Hold an arm off while its motors cool or ``power_off`` is on: answer each move of ``moves`` and each
    ``set_bounds`` call with ``refusal``, and keep ``asked`` and each ready or recover call that ``calls`` returns.

    ``tick`` runs first on each tick, and a refusal that it returns takes the place of ``refusal``. Return the calls
    once ``power_off`` is off and ``cool_until`` has passed; with ``wait_for_call``, once a call waits too. Where the
    world stops first, answer them with the refusal and return none.
    """
    while not should_stop.value:
        if (changed := tick()) is not None:
            refusal = changed
        for each in moves:
            while isinstance(move := each.next_request(), pimm.calls.Call):
                move.set_exception(refusal)
        for call in set_bounds.incoming():
            call.set_exception(refusal)
        if taken := calls():
            asked = [*asked, *taken]
            if cool_until is not None and clock.now() < cool_until:
                logger.warning(
                    f'A ready call waits {cool_until - clock.now():.0f} s with the motors off, then the driver '
                    'reads their temperatures'
                )
        cooled = cool_until is None or clock.now() >= cool_until
        if not power_off.value and cooled and (asked or not wait_for_call):
            return asked
        yield limiter.wait()
    for call in asked:
        call.set_exception(refusal)
    return []


L = TypeVar('L')  # what a driver keeps of the fault that ends an open


def open_between_holds(
    open_arm: Callable[[list[pimm.calls.Call[None, None]]], Generator[pimm.Command, None, L | None]],
    hold: Callable[
        [L | None, list[pimm.calls.Call[None, None]], float | None],
        Generator[pimm.Command, None, list[pimm.calls.Call[None, None]]],
    ],
    fault: Callable[[L], DeviceFault],
    *,
    recheck_s: float,
    power_off: pimm.SignalReceiver[bool],
    should_stop: pimm.SignalReceiver,
    clock: pimm.Clock,
) -> Generator[pimm.Command, None, None]:
    """Run an arm one open at a time until the world stops, and hold it off between opens.

    ``open_arm`` takes the ready and recover calls that wait, opens the arm, serves it, and parks it. It returns None,
    or what the driver kept of the ``fault`` that ended the open. ``hold`` holds the arm off as ``hold_off`` does,
    with no fault while ``power_off`` is on, and returns the calls that wait. After a fault it holds until a call, and
    after an ``OVERHEAT`` also until ``recheck_s`` has passed, so that the motors cool.
    """
    asked: list[pimm.calls.Call[None, None]] = []
    while not should_stop.value:
        if power_off.value:
            asked = yield from hold(None, asked, None)
            continue
        lost = yield from open_arm(asked)
        asked = []
        if lost is not None:
            hot = fault(lost).kind is FaultKind.OVERHEAT
            asked = yield from hold(lost, asked, clock.now() + recheck_s if hot else None)
