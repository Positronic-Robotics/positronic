"""The log of the CAN chain of a YAM arm: the status of each motor at each open of the chain, a snapshot of the chain at
its first motor timeout and at its fault, the CAN error frames that it receives, the temperatures of its motors at a
low rate, and each motor reply with a heat or load fault. It also logs the rate of the commands of the driver, and gives
the kind of a stop of the chain, from its CAN link after the stop.

HACK: i2rt logs none of these, so the hooks wrap private members of i2rt's CAN chain, ``DMChainCanInterface``, and of
its CAN interface, ``DMSingleMotorCanInterface``. A hook reads and logs. It sends no frame, changes no command, no reply
and no error of the chain, and raises nothing into the control loop. The control loop only copies values: into a ring
that is allocated once, and into the calls that it submits. One thread of this module formats and writes each line.
"""

import enum
import functools
import heapq
import itertools
import logging
import math
import os
import queue
import socket
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

_RING_S = 2.0  # the time that a snapshot covers
_RING_TICKS = 512  # the ticks that the ring keeps: _RING_S at up to 256 ticks per second
_DENSE_TICKS = 20  # a snapshot logs each of the newest ticks, and every _SPARSE_EVERY-th tick before them
_SPARSE_EVERY = 10
_TX_RECHECK_S = 0.1  # the second read of the TX packet count follows the event by this
_ERROR_FRAME_PERIOD_S = 1.0  # at most one error frame line per CAN interface in this time
_DRAIN_S = 2.0  # longer than the latest time a call can wait for: the end of an error frame period
_NET_DEVICES = Path('/sys/class/net')  # the network devices of Linux, a SocketCAN channel among them
_OPEN_LOG = '_logs_motor_status'  # marks the wrapper of `_motor_on`, so that a second install wraps nothing


class MotorStatus(enum.IntEnum):
    """The status in the high 4 bits of the first byte of a DM motor reply (i2rt ``MotorErrorCode``)."""

    DISABLED = 0x0
    NORMAL = 0x1
    OVER_VOLTAGE = 0x8
    UNDER_VOLTAGE = 0x9
    OVER_CURRENT = 0xA
    MOS_OVER_TEMPERATURE = 0xB
    ROTOR_OVER_TEMPERATURE = 0xC
    LOST_COMMUNICATION = 0xD
    OVERLOAD = 0xE


class CanErrorClass(enum.IntFlag):
    """The error class in the CAN ID of a SocketCAN error frame (``linux/can/error.h``)."""

    TX_TIMEOUT = 0x001
    LOST_ARBITRATION = 0x002
    CONTROLLER = 0x004
    PROTOCOL = 0x008
    TRANSCEIVER = 0x010
    NO_ACK = 0x020
    BUS_OFF = 0x040
    BUS_ERROR = 0x080
    RESTARTED = 0x100
    ERROR_COUNTERS = 0x200


class ControllerState(enum.IntFlag):
    """The controller state in byte 1 of a ``CONTROLLER`` error frame (``linux/can/error.h``)."""

    RX_OVERFLOW = 0x01
    TX_OVERFLOW = 0x02
    RX_WARNING = 0x04
    TX_WARNING = 0x08
    RX_PASSIVE = 0x10
    TX_PASSIVE = 0x20
    ERROR_ACTIVE = 0x40


class _Frame(Protocol):
    """A ``can.Message`` that the chain receives."""

    arbitration_id: int
    is_error_frame: bool
    data: bytearray


class _Command(Protocol):
    """i2rt's ``MotorCmd``: the command of one motor, in the joint frame."""

    pos: float
    vel: float
    torque: float
    kp: float
    kd: float


class _Reply(Protocol):
    """i2rt's ``FeedbackFrameInfo``: the reply of one motor, in the motor frame."""

    position: float
    velocity: float
    torque: float
    temperature_mos: float
    temperature_rotor: float


class _ReceiveMode(Protocol):
    def get_receive_id(self, motor_id: int) -> int: ...


@runtime_checkable
class _CanInterface(Protocol):
    """i2rt's ``DMSingleMotorCanInterface``: each frame that it receives passes ``_receive_message``, which returns
    None when no frame comes within ``timeout``. A None that the caller does not ``supress_warning`` is a motor
    timeout."""

    receive_mode: _ReceiveMode
    _receive_message: Callable[..., _Frame | None]


@runtime_checkable
class _CanLoop(Protocol):
    """i2rt's ``DMChainCanInterface``: each tick of its control loop sends ``commands`` with ``_set_commands`` and gets
    the replies, one motor after the other. A tick that raises ends the loop. ``close`` turns ``running`` off."""

    channel: str
    running: bool
    motor_list: list[Any]  # (motor id, motor type) per motor
    motor_offset: np.ndarray
    motor_direction: np.ndarray
    motor_interface: _CanInterface
    _set_commands: Callable[[list[_Command]], list[_Reply]]


class DrainOutcome(enum.Enum):
    """How a drain of the chain log ended."""

    WRITTEN = 'written'  # each call submitted before the drain ran
    TIMED_OUT = 'timed_out'  # the timeout passed first


class _Reporter:
    """One thread that runs the log calls of every chain, so that no control loop formats or writes a line. The calls
    run in the order of their monotonic times."""

    def _run(self) -> None:
        due: list[tuple[float, int, Callable[[], None]]] = []  # a heap; the count keeps the submit order of one time
        order = itertools.count()
        while True:
            try:
                at, call = self._calls.get(timeout=max(0.0, due[0][0] - time.monotonic()) if due else None)
                heapq.heappush(due, (at, next(order), call))
            except queue.Empty:
                pass  # the first due call is due
            while True:
                # A call submitted while a slow line ran can be due before the first call of the heap
                while not self._calls.empty():
                    at, call = self._calls.get_nowait()
                    heapq.heappush(due, (at, next(order), call))
                if not due or due[0][0] > time.monotonic():
                    break
                _, _, call = heapq.heappop(due)
                # rules-allow: swallowed-error — one failed line must not stop the lines of every chain after it
                try:
                    call()
                except Exception:
                    logger.exception('A line of the YAM CAN chain log failed')

    def __init__(self) -> None:
        self._calls: queue.SimpleQueue[tuple[float, Callable[[], None]]] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._latest = -math.inf  # the latest time of a call submitted so far
        threading.Thread(target=self._run, name='yam-chain-log', daemon=True).start()

    def submit(self, call: Callable[[], None], at: float | None = None) -> None:
        """Run ``call`` at the monotonic time ``at``, or now."""
        at = time.monotonic() if at is None else at
        with self._lock:  # a drain must see the time of each call before it; one max and one put that never blocks
            self._latest = max(self._latest, at)
            self._calls.put((at, call))

    def drain(self, timeout: float) -> DrainOutcome:
        """Wait until each call submitted before this one has run, for at most ``timeout`` seconds. The thread is a
        daemon, so a process that exits first loses the calls that are not due yet."""
        drained = threading.Event()
        with self._lock:  # no call may come between the read of the latest time and the put; one put that never blocks
            self._calls.put((self._latest, drained.set))  # the submit order puts it after the calls of the same time
        return DrainOutcome.WRITTEN if drained.wait(timeout) else DrainOutcome.TIMED_OUT


@functools.cache
def _reporter() -> _Reporter:
    return _Reporter()


def drain() -> None:
    """Write each line of the chain log that waits for its time, or wait ``_DRAIN_S`` at most. Call it before the
    process exits."""
    if _reporter().drain(_DRAIN_S) is DrainOutcome.TIMED_OUT:
        logger.warning(f'The YAM CAN chain log wrote not all of its lines in {_DRAIN_S:g} s')


def _log_past_mute(threshold: int, level: int, message: str) -> None:
    """Log ``message`` where ``threshold``, the level of this logger before i2rt set the root logger to ERROR, admits
    ``level``. A call such as ``logger.warning`` drops the record while the root logger reads ERROR."""
    if level >= threshold:
        path, line, function, _ = logger.findCaller()
        logger.handle(logger.makeRecord(logger.name, level, path, line, message, (), None, function))


_KNOWN_STATUSES = frozenset(MotorStatus)


def _status_text(status: int) -> str:
    return f'{status:#x} {MotorStatus(status).name}' if status in _KNOWN_STATUSES else f'{status:#x}'


def _answers_text(statuses: list[int | None]) -> str:
    """The answers of one motor in order, with a run of one status as one entry: '0xd LOST_COMMUNICATION x2, ...'."""
    runs = []
    for status, run in itertools.groupby(statuses):
        text = 'no answer' if status is None else _status_text(status)
        count = len(list(run))
        runs.append(text if count == 1 else f'{text} x{count}')
    return ', '.join(runs)


def _log_open(channel: str, answers: dict[int, list[int | None]], opened: bool) -> None:
    motors = '; '.join(f'{motor_id} {_answers_text(statuses)}' for motor_id, statuses in answers.items())
    if opened:
        logger.info(f'CAN chain {channel} opened. Each motor answered its enable with: {motors}')
    else:
        logger.warning(f'CAN chain {channel} did not open. Each motor answered its enable with: {motors}')


def log_status_at_open(chain_type: type) -> None:
    """Log the status that each motor answers its enable with, at each open of a chain of i2rt's ``chain_type``.

    i2rt clears an error status and enables the motor again until it answers NORMAL, so the first error answer of each
    motor is logged at once. One line for the chain follows the open, and also an open that fails. The root logger
    gets back the level that i2rt sets to ERROR while it enables a motor, also where the open raises.
    """
    motor_on = getattr(chain_type, '_motor_on', None)
    if motor_on is None:
        logger.warning(f'{chain_type.__name__} has no _motor_on, so an open of its chain logs no motor status')
        return
    if getattr(motor_on, _OPEN_LOG, False):
        return

    def logged_motor_on(chain: Any) -> None:
        root = logging.getLogger()
        root_level, threshold = root.level, logger.getEffectiveLevel()
        answers: dict[int, list[int | None]] = {}  # per motor id, the status of each enable answer; None for none
        interface = chain.motor_interface
        send = interface._send_message_get_response

        def logged_send(frame_id: int, motor_id: int, data: Any, *args: Any, **kwargs: Any) -> Any:
            statuses = answers.setdefault(motor_id, [])
            try:
                reply = send(frame_id, motor_id, data, *args, **kwargs)
            except Exception:
                statuses.append(None)
                raise
            status = reply.data[0] >> 4
            if status != MotorStatus.NORMAL and not statuses:
                _log_past_mute(
                    threshold,
                    logging.WARNING,
                    f'Motor {motor_id} of CAN chain {chain.channel} answers its enable with {_status_text(status)}; '
                    f'i2rt clears the error and enables it again until it answers {_status_text(MotorStatus.NORMAL)}',
                )
            statuses.append(status)
            return reply

        interface._send_message_get_response = logged_send
        opened = False
        try:
            motor_on(chain)
            opened = True
        finally:
            interface._send_message_get_response = send
            root.setLevel(root_level)
            _log_open(chain.channel, answers, opened)

    setattr(logged_motor_on, _OPEN_LOG, True)
    chain_type._motor_on = logged_motor_on


def _flag_text(flag: enum.IntFlag) -> str:
    return flag.name or f'{int(flag):#x}'


def _log_error_frame(channel: str, classes: int, data: bytes) -> None:
    error = CanErrorClass(classes)
    parts = [f'CAN error frame on {channel}: {_flag_text(error)}']
    if CanErrorClass.CONTROLLER in error and len(data) > 1:
        parts.append(f'controller {_flag_text(ControllerState(data[1]))}')
    if CanErrorClass.ERROR_COUNTERS in error and len(data) > 7:
        parts.append(f'TX errors {data[6]}, RX errors {data[7]}')
    parts.append(f'data {data.hex(" ")}')
    logger.warning('; '.join(parts))


class _ErrorFrames:
    """The log of the error frames that one CAN interface receives. The first frame of each ``_ERROR_FRAME_PERIOD_S``
    gets a line of its own. At the end of the period one line counts the frames that came after it."""

    def __init__(self, channel: str, reporter: _Reporter):
        self._channel = channel
        self._reporter = reporter
        self._quiet_until = -math.inf
        self._held: queue.SimpleQueue[int] = queue.SimpleQueue()  # the error classes of the frames with no line
        self.count = 0  # the frames taken

    def _log_held(self) -> None:
        held, classes = 0, 0
        while not self._held.empty():
            classes |= self._held.get()
            held += 1
        if held:
            logger.warning(
                f'CAN error frames on {self._channel}: {held} more since the line before: '
                f'{_flag_text(CanErrorClass(classes))}'
            )

    def take(self, frame: _Frame, now: float) -> None:
        self.count += 1
        if now < self._quiet_until:
            self._held.put(frame.arbitration_id)
            return
        self._quiet_until = now + _ERROR_FRAME_PERIOD_S
        self._reporter.submit(
            functools.partial(_log_error_frame, self._channel, frame.arbitration_id, bytes(frame.data)), at=now
        )
        self._reporter.submit(self._log_held, at=self._quiet_until)


def log_error_frames(interface: object, channel: str) -> None:
    """Log the error frames that i2rt's CAN ``interface`` on ``channel`` receives."""
    if not isinstance(interface, _CanInterface):
        logger.warning(f'{type(interface).__name__} lacks a member of _CanInterface, so {channel} logs no error frame')
        return
    # rules-allow: swallowed-error — the log must not stop the power-off of the motors
    try:
        error_frames = _ErrorFrames(channel, _reporter())
    except Exception:
        logger.exception(f'{channel} logs no error frame')
        return
    receive = interface._receive_message

    def logged_receive(motor_id: int | None, timeout: float, supress_warning: bool = False) -> _Frame | None:
        frame = receive(motor_id, timeout, supress_warning)
        if frame is not None and frame.is_error_frame:
            # rules-allow: swallowed-error — the log must not stop the power-off of the motors
            try:
                error_frames.take(frame, time.monotonic())
            except Exception:
                logger.exception(f'The error frame log of {channel} failed')
        return frame

    interface._receive_message = logged_receive


# A ring row holds per motor the command of the tick in the joint frame, then the reply in the motor frame
_COMMAND_COLUMNS = ('q_cmd', 'dq_cmd', 'tau_cmd', 'kp', 'kd')
_TEMP_MOS, _TEMP_ROTOR = 'temp_mos', 'temp_rotor'
_REPLY_COLUMNS = ('q', 'dq', 'tau', _TEMP_MOS, _TEMP_ROTOR)
_COLUMNS = len(_COMMAND_COLUMNS) + len(_REPLY_COLUMNS)


@dataclass(frozen=True)
class _Snapshot:
    """What the control loop copies at an event, for the reporter to log."""

    event: str
    at: float  # the monotonic time of the event
    tx_packets: int | None
    error_frames: int  # the error frames that the chain received since it opened
    ticks: list[tuple[float, list[float]]]  # (seconds before the event, ring row) per logged tick, oldest first
    ages: list[float]  # per motor, the seconds since its last reply; inf for none
    statuses: list[int | None]  # per motor, the status of its last reply


def _motor_values(row: list[float], motor: int) -> dict[str, float]:
    """The columns of ``motor`` in the ring row ``row``, by name."""
    return dict(zip(_COMMAND_COLUMNS + _REPLY_COLUMNS, row[motor * _COLUMNS : (motor + 1) * _COLUMNS], strict=True))


def _motor_text(snapshot: _Snapshot, motor: int, newest: list[float] | None) -> str:
    age = snapshot.ages[motor]
    status = snapshot.statuses[motor]
    text = 'no reply' if math.isinf(age) else f'last reply {age * 1000:.1f} ms ago'
    text += ', status ' + ('none' if status is None else _status_text(status))
    if newest is not None:
        values = _motor_values(newest, motor)
        text += (
            f'; newest tick: MOS {values[_TEMP_MOS]:.0f} C, rotor {values[_TEMP_ROTOR]:.0f} C, kp {values["kp"]:g}, '
            f'kd {values["kd"]:g}, dq_cmd {values["dq_cmd"]:+.3f}'
        )
    return text


def _tick_text(before: float, row: list[float], offset: list[float], direction: list[float]) -> str:
    motors = []
    for i, (off, sign) in enumerate(zip(offset, direction, strict=True)):
        q_cmd, _, tau_cmd, _, _, q, dq, tau, _, _ = row[i * _COLUMNS : (i + 1) * _COLUMNS]
        joint = ((q - off) * sign, q_cmd, dq * sign, tau * sign, tau_cmd)
        motors.append(' '.join(f'{value:+.3f}' for value in joint))
    return f'  {before * 1000:+8.1f} | ' + ' | '.join(motors)


def _log_snapshot(loop: _CanLoop, snapshot: _Snapshot) -> None:
    ticks = [(before, row) for before, row in snapshot.ticks if before >= -_RING_S]
    lines = [
        f'CAN chain {loop.channel}, snapshot at {snapshot.event}: tx_packets {snapshot.tx_packets}, '
        f'{snapshot.error_frames} error frames since the open, {len(ticks)} logged ticks of the last {_RING_S:g} s'
    ]
    newest = ticks[-1][1] if ticks else None
    for i, (motor_id, motor_type) in enumerate(loop.motor_list):
        lines.append(f'  motor {motor_id} {motor_type}: {_motor_text(snapshot, i, newest)}')
    offset = [float(value) for value in loop.motor_offset]
    direction = [float(value) for value in loop.motor_direction]
    if ticks:
        lines.append('  t_ms | per motor: q q_cmd dq tau tau_cmd, in rad, rad/s and Nm, in the joint frame')
    else:
        lines.append('  no tick since the snapshot before')
    lines.extend(_tick_text(before, row, offset, direction) for before, row in ticks)
    logger.warning('\n'.join(lines))


def _tx_packets_path(channel: str) -> Path:
    return _NET_DEVICES / channel / 'statistics' / 'tx_packets'


def _tx_packets(path: Path) -> int | None:
    """The TX packet count in ``path``, or None where the system has none."""
    # rules-allow: swallowed-error — a channel with no network device, such as a PCAN one, has no count to log
    try:
        return int(path.read_text())
    except OSError:
        return None


def _log_tx_packets_after(loop: _CanLoop, snapshot: _Snapshot) -> None:
    """Log the TX packet count of ``loop`` now, beside its count at the event of ``snapshot``. The line gives the time
    of the read after the event, because a line written before this one can delay the read."""
    read_at = time.monotonic()
    later = _tx_packets(_tx_packets_path(loop.channel))
    change = '' if snapshot.tx_packets is None or later is None else f' ({later - snapshot.tx_packets:+d})'
    logger.warning(
        f'CAN chain {loop.channel}: tx_packets {snapshot.tx_packets} at {snapshot.event}, {later} '
        f'{(read_at - snapshot.at) * 1000:.0f} ms later{change}'
    )


def _log_temperatures(loop: _CanLoop, newest: list[float], peak_mos: list[float], peak_rotor: list[float]) -> None:
    motors = []
    for i, (motor_id, _) in enumerate(loop.motor_list):
        values = _motor_values(newest, i)
        motors.append(
            f'motor {motor_id} MOS {values[_TEMP_MOS]:.0f} ({peak_mos[i]:.0f}), '
            f'rotor {values[_TEMP_ROTOR]:.0f} ({peak_rotor[i]:.0f})'
        )
    logger.info(
        f'CAN chain {loop.channel}, motor temperatures in C at the newest tick (peak since the line before): '
        + '; '.join(motors)
    )


def _log_command_rate(channel: str, count: int, seconds: float, longest_s: float) -> None:
    logger.info(
        f'CAN chain {channel}: the driver sent {count / seconds:.1f} commands/s in the last {seconds:.1f} s, '
        f'longest tick {longest_s * 1000:.0f} ms'
    )


class CommandRate:
    """The rate of the commands that the driver sends to the chain ``channel``. Every ``_LINE_S``, one line gives the
    rate and the longest time between two commands since the line before."""

    _LINE_S = 10.0

    def __init__(self, channel: str):
        self._channel = channel
        self._begun_at: float | None = None  # the command that the period starts from; None before the first
        self._sent_at = 0.0
        self._count = 0  # the commands since ``_begun_at``
        self._longest_s = 0.0

    def sent(self, now: float) -> None:
        """Count a command that the driver sent at ``now``."""
        if self._begun_at is None:
            self._begun_at = self._sent_at = now
            return
        self._count += 1
        self._longest_s = max(self._longest_s, now - self._sent_at)
        self._sent_at = now
        if (seconds := now - self._begun_at) < self._LINE_S:
            return
        _reporter().submit(functools.partial(_log_command_rate, self._channel, self._count, seconds, self._longest_s))
        self._begun_at, self._count, self._longest_s = now, 0, 0.0


def _log_motor_fault(loop: _CanLoop, motor: int, status: int, newest: list[float] | None) -> None:
    """Log the fault ``status`` of ``motor`` with its temperatures at the tick ``newest``: i2rt raises at the reply with
    the fault before it reads the temperatures of that reply."""
    motor_id, motor_type = loop.motor_list[motor]
    text = f'CAN chain {loop.channel}: motor {motor_id} {motor_type} replies {_status_text(status)}'
    if newest is None:
        text += '; no reading before the fault'
    else:
        values = _motor_values(newest, motor)
        text += f'; last reading before the fault: MOS {values[_TEMP_MOS]:.0f} C, rotor {values[_TEMP_ROTOR]:.0f} C'
    logger.error(text)


class _Snapshots:
    """The last ``_RING_TICKS`` ticks of one chain, logged once at its first motor timeout and once at its fault.

    ``send`` and ``receive`` take the place of the ``_set_commands`` of the chain and the ``_receive_message`` of its
    interface. A snapshot logs the ticks of the last ``_RING_S`` that no snapshot logged before it. Each
    ``_TEMPERATURE_LINE_S`` from the first tick, one line gives the temperatures of each motor at the newest tick and
    their peaks since the line before. Each motor reply with a heat or load fault gets a line of its own, with the
    temperatures of the tick before it: i2rt raises at that reply and returns no tick for it.
    """

    _TEMPERATURE_LINE_S = 10.0  # one line of the motor temperatures of a chain in this time
    _HEAT_AND_LOAD_FAULTS = frozenset({
        MotorStatus.MOS_OVER_TEMPERATURE,
        MotorStatus.ROTOR_OVER_TEMPERATURE,
        MotorStatus.OVERLOAD,
    })

    def __init__(self, loop: _CanLoop, reporter: _Reporter):
        self._loop = loop
        self._reporter = reporter
        motors = len(loop.motor_list)
        self._times = [0.0] * _RING_TICKS
        self._rows = [[0.0] * (motors * _COLUMNS) for _ in range(_RING_TICKS)]
        self._ticks = 0  # the ticks recorded
        self._logged_ticks = 0  # the ticks that a snapshot logged
        self._answered_at = [-math.inf] * motors  # the monotonic time of the last reply of each motor
        self._statuses: list[int | None] = [None] * motors  # the status of the last reply of each motor
        self._peak_mos = [-math.inf] * motors  # the peak temperatures of each motor since the temperature line before
        self._peak_rotor = [-math.inf] * motors
        self._temperature_line_at: float | None = None  # the time of the next temperature line; None before a tick
        receive_mode = loop.motor_interface.receive_mode
        self._slots = {receive_mode.get_receive_id(motor_id): i for i, (motor_id, _) in enumerate(loop.motor_list)}
        self._tx_path = _tx_packets_path(loop.channel)
        self._timed_out = False
        self._faulted = False
        self._failed = False  # a hook raised once, and the hooks record nothing since
        self._error_frames = _ErrorFrames(loop.channel, reporter)
        self._set_commands = loop._set_commands
        self._receive_message = loop.motor_interface._receive_message

    def _fail(self) -> None:
        self._failed = True
        logger.exception(f'The log of CAN chain {self._loop.channel} failed, and it records nothing more')

    def _take_snapshot(self, event: str) -> None:
        """Copy what the snapshot of ``event`` logs, and leave the format and the lines to the reporter."""
        # rules-allow: swallowed-error — the chain fault that is raised must stay the error that i2rt sees
        try:
            at = time.monotonic()
            tx_packets = _tx_packets(self._tx_path)
            first = max(self._logged_ticks, self._ticks - _RING_TICKS)
            dense = max(first, self._ticks - _DENSE_TICKS)
            ticks = [
                (self._times[tick % _RING_TICKS] - at, self._rows[tick % _RING_TICKS][:])
                for tick in (*range(first, dense, _SPARSE_EVERY), *range(dense, self._ticks))
            ]
            ages = [at - answered_at for answered_at in self._answered_at]
            error_frames = self._error_frames.count
            snapshot = _Snapshot(event, at, tx_packets, error_frames, ticks, ages, list(self._statuses))
            self._logged_ticks = self._ticks
            self._reporter.submit(functools.partial(_log_snapshot, self._loop, snapshot), at=at)
            self._reporter.submit(functools.partial(_log_tx_packets_after, self._loop, snapshot), at=at + _TX_RECHECK_S)
        except Exception:
            self._fail()

    def _take_temperature_line(self, row: list[float], now: float) -> None:
        """Submit the temperature line of the tick ``row`` where its time came, and start the peaks again."""
        if self._temperature_line_at is None:
            self._temperature_line_at = now + self._TEMPERATURE_LINE_S
        if now < self._temperature_line_at:
            return
        peaks = self._peak_mos, self._peak_rotor
        motors = len(self._peak_mos)
        self._peak_mos, self._peak_rotor = [-math.inf] * motors, [-math.inf] * motors
        self._temperature_line_at = now + self._TEMPERATURE_LINE_S
        self._reporter.submit(functools.partial(_log_temperatures, self._loop, row[:], *peaks), at=now)

    def send(self, commands: list[_Command]) -> list[_Reply]:
        try:
            replies = self._set_commands(commands)
        except Exception:
            # A close turns `running` off and can fail the tick that runs
            if not self._faulted and not self._failed and self._loop.running:
                self._faulted = True
                self._take_snapshot('the chain fault')
            raise
        if self._failed:
            return replies
        # rules-allow: swallowed-error — the log must not stop the control loop of the arm
        try:
            slot = self._ticks % _RING_TICKS
            now = self._times[slot] = time.monotonic()
            row = self._rows[slot]
            for i, (command, reply) in enumerate(zip(commands, replies, strict=False)):
                k = i * _COLUMNS
                row[k] = command.pos
                row[k + 1] = command.vel
                row[k + 2] = command.torque
                row[k + 3] = command.kp
                row[k + 4] = command.kd
                row[k + 5] = reply.position
                row[k + 6] = reply.velocity
                row[k + 7] = reply.torque
                row[k + 8] = reply.temperature_mos
                row[k + 9] = reply.temperature_rotor
                self._peak_mos[i] = max(self._peak_mos[i], reply.temperature_mos)
                self._peak_rotor[i] = max(self._peak_rotor[i], reply.temperature_rotor)
            self._ticks += 1
            self._take_temperature_line(row, now)
        except Exception:
            self._fail()
        return replies

    def receive(self, motor_id: int | None, timeout: float, supress_warning: bool = False) -> _Frame | None:
        frame = self._receive_message(motor_id, timeout, supress_warning)
        if self._failed:
            return frame
        # rules-allow: swallowed-error — the log must not stop the control loop of the arm
        try:
            if frame is None:
                if not supress_warning and not self._timed_out and self._loop.running:
                    self._timed_out = True
                    self._take_snapshot(f'the first motor timeout (motor {motor_id})')
            elif frame.is_error_frame:
                self._error_frames.take(frame, time.monotonic())
            elif (slot := self._slots.get(frame.arbitration_id)) is not None:
                self._answered_at[slot] = time.monotonic()
                status = frame.data[0] >> 4
                if status in self._HEAT_AND_LOAD_FAULTS and status != self._statuses[slot]:
                    newest = self._rows[(self._ticks - 1) % _RING_TICKS][:] if self._ticks else None
                    self._reporter.submit(functools.partial(_log_motor_fault, self._loop, slot, status, newest))
                self._statuses[slot] = status
        except Exception:
            self._fail()
        return frame


def record_faults(loop: object) -> None:
    """Keep a ring of the last ticks of i2rt's CAN chain ``loop``, log a snapshot of it at its first motor timeout and
    at its fault, and log the error frames that it receives, the temperatures of its motors at a low rate and each
    motor reply with a heat or load fault.

    A chain that lacks a member of ``_CanLoop`` logs a warning and runs with no hook: the log must not stop an arm.
    """
    if not isinstance(loop, _CanLoop) or not isinstance(loop.motor_interface, _CanInterface):
        logger.warning(f'{type(loop).__name__} lacks a member of _CanLoop, so its faults log no snapshot')
        return
    # rules-allow: swallowed-error — the chain is open and its motors are on, so the log must not fail the connect
    try:
        snapshots = _Snapshots(loop, _reporter())
    except Exception:
        logger.exception(f'The faults of CAN chain {loop.channel} log no snapshot')
        return
    loop._set_commands = snapshots.send
    loop.motor_interface._receive_message = snapshots.receive


@enum.unique
class CanState(enum.IntEnum):
    """The state of a CAN controller (``linux/can/netlink.h``, ``enum can_state``)."""

    INVALID = 0  # a number that the kernel does not define
    ERROR_ACTIVE = 1
    ERROR_WARNING = 2
    ERROR_PASSIVE = 3
    BUS_OFF = 4
    STOPPED = 5
    SLEEPING = 6


@dataclass(frozen=True)
class LinkReading:
    """One reading of a CAN link."""

    state: CanState | None  # None for a link that reports no controller state, such as a virtual one
    tx_packets: int
    queued: int  # the frames in its root queue
    has_device: bool  # a device, such as a USB board, backs the link


def _attributes(data: bytes) -> dict[int, bytes]:
    """The netlink attributes in ``data``, by type."""
    found, offset = {}, 0
    while offset + 4 <= len(data):
        length, kind = struct.unpack_from('=HH', data, offset)
        found[kind & 0x3FFF] = data[offset + 4 : offset + length]
        offset += max((length + 3) & ~3, 4)
    return found


# The numbers of linux/rtnetlink.h, pkt_sched.h and gen_stats.h for the root queues
_TCMSG = struct.Struct('=BxxxiIII')
_TC_H_ROOT, _TCA_STATS2, _TCA_STATS_QUEUE = 0xFFFFFFFF, 7, 3


def _queued(queues: list[bytes], ifindex: int) -> int:
    """The frames in the root queue of link ``ifindex``, from the payloads of an ``RTM_GETQDISC`` dump."""
    for payload in queues:
        _, index, _, parent, _ = _TCMSG.unpack_from(payload)
        stats = _attributes(_attributes(payload[_TCMSG.size :]).get(_TCA_STATS2, b''))
        if index == ifindex and parent == _TC_H_ROOT and _TCA_STATS_QUEUE in stats:
            return struct.unpack_from('=I', stats[_TCA_STATS_QUEUE])[0]
    return 0


# The numbers of linux/rtnetlink.h, if_arp.h, if_link.h and can/netlink.h for the links
_IFINFOMSG = struct.Struct('=BxHiII')
_ARPHRD_CAN = 280
_IFLA_IFNAME, _IFLA_LINKINFO, _IFLA_STATS64, _IFLA_INFO_DATA, _IFLA_CAN_STATE = 3, 18, 23, 2, 4
_CAN_STATE_OF_KERNEL_NUMBER = {
    0: CanState.ERROR_ACTIVE,
    1: CanState.ERROR_WARNING,
    2: CanState.ERROR_PASSIVE,
    3: CanState.BUS_OFF,
    4: CanState.STOPPED,
    5: CanState.SLEEPING,
}


def parse_link(links: list[bytes], queues: list[bytes], channel: str) -> LinkReading | None:
    """The reading of CAN link ``channel`` from the payloads of an ``RTM_GETLINK`` and an ``RTM_GETQDISC`` dump, or
    None where no CAN link has that name."""
    for payload in links:
        _, link_type, ifindex, _, _ = _IFINFOMSG.unpack_from(payload)
        attributes = _attributes(payload[_IFINFOMSG.size :])
        if link_type != _ARPHRD_CAN or attributes[_IFLA_IFNAME].rstrip(b'\0').decode() != channel:
            continue
        data = _attributes(_attributes(attributes.get(_IFLA_LINKINFO, b'')).get(_IFLA_INFO_DATA, b''))
        state = None
        if _IFLA_CAN_STATE in data:
            number = struct.unpack_from('=I', data[_IFLA_CAN_STATE])[0]
            state = _CAN_STATE_OF_KERNEL_NUMBER.get(number, CanState.INVALID)
        tx_packets = struct.unpack_from('=8Q', attributes[_IFLA_STATS64])[1]
        return LinkReading(state, tx_packets, _queued(queues, ifindex), (_NET_DEVICES / channel / 'device').exists())
    return None


# The numbers of linux/netlink.h and rtnetlink.h for a dump
_NLMSG_HEADER = struct.Struct('=IHHII')
_NLM_F_DUMP_REQUEST, _NLM_F_DUMP_INTR, _NLMSG_ERROR, _NLMSG_DONE = 0x301, 0x10, 2, 3
_RTM_GETLINK, _RTM_GETQDISC = 18, 38


def _dump(route: socket.socket, message_type: int, header: bytes) -> list[bytes]:
    """The payload of each message of one rtnetlink dump. A dump that a change of the links interrupts runs again."""
    route.send(_NLMSG_HEADER.pack(_NLMSG_HEADER.size + len(header), message_type, _NLM_F_DUMP_REQUEST, 0, 0) + header)
    payloads, interrupted = [], False
    while True:
        data, offset = route.recv(1 << 16), 0
        while offset < len(data):
            length, kind, flags, _, _ = _NLMSG_HEADER.unpack_from(data, offset)
            interrupted |= bool(flags & _NLM_F_DUMP_INTR)
            if kind == _NLMSG_DONE:
                return _dump(route, message_type, header) if interrupted else payloads
            if kind == _NLMSG_ERROR:
                error = -struct.unpack_from('=i', data, offset + _NLMSG_HEADER.size)[0]
                raise OSError(error, os.strerror(error))
            payloads.append(data[offset + _NLMSG_HEADER.size : offset + length])
            offset += (length + 3) & ~3


def read_link(channel: str) -> LinkReading | None:
    """Read CAN link ``channel`` over rtnetlink, which needs no privilege; None where no CAN link has that name or the
    read fails."""
    # rules-allow: swallowed-error — a link that does not read gives the stop the kind UNEXPLAINED
    try:
        with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW | socket.SOCK_CLOEXEC, socket.NETLINK_ROUTE) as route:
            links = _dump(route, _RTM_GETLINK, _IFINFOMSG.pack(0, 0, 0, 0, 0))
            queues = _dump(route, _RTM_GETQDISC, _TCMSG.pack(0, 0, 0, 0, 0))
        return parse_link(links, queues, channel)
    except Exception:
        logger.exception(f'The CAN link {channel} did not read')
        return None


@enum.unique
class ChainStopKind(enum.IntEnum):
    """Why the motors of a chain stopped answering, from its CAN link ``StopDiagnosis.CLASSIFY_S`` after the stop."""

    INVALID = 0  # no classification gives it
    NO_ACK = 1  # the link is error-active again and sent frames since the stop: the motors answer on the bus again
    # The link is error-passive, holds frames in its queue and sent none in the last ``StopDiagnosis.STILL_S``: the
    # board hangs, or the motors have no power. A reset of the board tells the two apart.
    SILENT_BOARD = 2
    UNEXPLAINED = 3  # the link reads as neither kind above, or does not read


def classify(at_stop: LinkReading | None, before: LinkReading | None, last: LinkReading | None) -> ChainStopKind:
    """The kind of a stop from its link at the stop, ``StopDiagnosis.STILL_S`` before ``last`` and at ``last``."""
    if at_stop is None or before is None or last is None:
        return ChainStopKind.UNEXPLAINED
    if last.state is CanState.ERROR_ACTIVE and last.tx_packets > at_stop.tx_packets:
        return ChainStopKind.NO_ACK
    still = last.tx_packets == before.tx_packets
    if last.state is CanState.ERROR_PASSIVE and last.queued > 0 and still and last.has_device:
        return ChainStopKind.SILENT_BOARD
    return ChainStopKind.UNEXPLAINED


class StopDiagnosis:
    """The kind of a stop of a chain, from its CAN link: read at the stop, and ``STILL_S`` before and at
    ``CLASSIFY_S`` after it, or later where the first poll comes later. Poll it: it never blocks."""

    CLASSIFY_S = 3.0  # a stop gets its kind this long after it
    STILL_S = 1.0  # a silent board sent no frame in this time

    def __init__(self, channel: str, stopped_at: float, at_stop: LinkReading | None):
        self._channel = channel
        self._stopped_at = stopped_at
        self._at_stop = at_stop
        self._before: LinkReading | None = None
        self._before_at: float | None = None
        self._kind: ChainStopKind | None = None

    @classmethod
    def begin(cls, channel: str, stopped_at: float) -> 'StopDiagnosis':
        """Read the link of ``channel`` at the stop, at ``stopped_at`` on the clock that ``poll`` gets."""
        return cls(channel, stopped_at, read_link(channel))

    def poll(self, now: float) -> ChainStopKind | None:
        """None while the diagnosis runs; the kind once the link was read late enough, the same on each later poll.
        Read the link where a read is due, and log the kind once."""
        if self._kind is None:
            self._kind = self._kind_after_due_reads(now)
        return self._kind

    def _kind_after_due_reads(self, now: float) -> ChainStopKind | None:
        if self._before_at is None:
            if now < self._stopped_at + self.CLASSIFY_S - self.STILL_S:
                return None
            self._before, self._before_at = read_link(self._channel), now
        if now < max(self._stopped_at + self.CLASSIFY_S, self._before_at + self.STILL_S):
            return None
        last = read_link(self._channel)
        kind = classify(self._at_stop, self._before, last)
        logger.warning(
            f'CAN chain {self._channel} stopped: {kind.name}, {now - self._stopped_at:.1f} s after the stop. The link '
            f'at the stop: {self._reading_text(self._at_stop)}; {now - self._before_at:.1f} s before: '
            f'{self._reading_text(self._before)}; now: {self._reading_text(last)}'
        )
        return kind

    @staticmethod
    def _reading_text(reading: LinkReading | None) -> str:
        if reading is None:
            return 'no reading'
        state = 'no state' if reading.state is None else reading.state.name
        device = '' if reading.has_device else ', no device'
        return f'{state}, tx_packets {reading.tx_packets}, {reading.queued} queued{device}'
