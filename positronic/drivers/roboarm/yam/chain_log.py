"""The log of the CAN chain of a YAM arm: the status of each motor at each open of the chain, a snapshot of the chain at
its first motor timeout and at its fault, the CAN error frames that it receives, the temperatures of its motors at a
low rate, each motor reply with a heat or load fault, and one line for each close of the gripper (``CloseLog``).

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
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .grasp import GraspTuning, ModeGrasp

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


@dataclass
class _Close:
    """What the control loop of a gripper keeps of one close, for the reporter to log. Times are from its start."""

    started_at: float  # the monotonic time of the start
    wall_time: float  # the time of the start in seconds since the epoch
    mode: str
    cap_n: float | None
    rest_rms_rad_s: float | None  # the RMS of the speed at rest since the close before; None for no reading
    rest_readings: int
    readings: int = 0
    seconds: float = 0.0  # the time of the last reading
    touch_s: float | None = None
    stood_s: float | None = None
    moved: bool = False
    peak_effort_nm: float = -math.inf
    peak_effort_s: float = 0.0
    peak_speed_rad_s: float = -math.inf
    peak_drop_rad_s: float = 0.0


def _value_text(value: float | None, digits: int) -> str:
    return 'none' if value is None else f'{value:.{digits}f}'


def _log_close(channel: str, close: _Close) -> None:
    start = datetime.fromtimestamp(close.wall_time, UTC).isoformat(timespec='milliseconds')
    logger.info(
        f'Gripper close of CAN chain {channel}: mode={close.mode} cap_n={_value_text(close.cap_n, 1)} start={start} '
        f'readings={close.readings} seconds={close.seconds:.3f} touch_s={_value_text(close.touch_s, 3)} '
        f'stood_s={_value_text(close.stood_s, 3)} peak_effort_nm={close.peak_effort_nm:.3f} '
        f'peak_effort_s={close.peak_effort_s:.3f} peak_speed_rad_s={close.peak_speed_rad_s:.3f} '
        f'peak_drop_rad_s={close.peak_drop_rad_s:.3f} rest_rms_rad_s={_value_text(close.rest_rms_rad_s, 4)} '
        f'rest_readings={close.rest_readings}'
    )


_CLOSE_WINDOW_S = 3.0  # the time from its start that the line of a close covers at most
_CLOSE_LEAD_RAD = 0.1  # a close starts where the request leads the motor by this, about 1.5 mm of jaw


class CloseLog:
    """One line for each close of a gripper motor, in motor radians, closing effort and closing speed positive.

    A close starts where the request leads the motor by ``_CLOSE_LEAD_RAD``, and its line covers it until its grasp
    stops closing or ``_CLOSE_WINDOW_S`` passes. The line gives the mode and the force cap of the close, the time to the
    touch that the grasp reads, and the time to the first stand after the motor moved. The grasp reads a touch by the
    rules of its mode, and a ``CAPPED`` close by the rules of ``FAST_TO_TOUCH``. It gives the peak speed, and the peak
    effort from the peak speed on: a motor that speeds up spends its effort on its own inertia. It gives the peak of
    ``ModeGrasp.speed_drop`` up to the touch. It also gives the RMS of the speed at rest since the close before: the
    readings where the grasp does not close, the request stays put, and the motor is within ``open_margin_rad`` of it.

    ``take`` only does arithmetic, and the reporter writes the line. A ``take`` that fails stops the log and raises
    nothing.
    """

    def __init__(self, channel: str, closing_sign: float, tuning: GraspTuning):
        self._channel = channel
        self._closing_sign = closing_sign
        self._stand_speed = tuning.stand_speed_rad_s
        self._rest_margin = tuning.open_margin_rad
        self._close: _Close | None = None
        self._spent = False  # the window of a close passed, and its grasp still closes
        self._last_request: float | None = None
        self._rest_sum_sq = 0.0
        self._rest_readings = 0
        self._failed = False

    def take(self, grasp: ModeGrasp, cap_n: float | None, q: float, dq: float, effort: float, request: float) -> None:
        """Take the update with the motor at ``q``, speed ``dq`` and ``effort``, and ``request`` sent to ``grasp``."""
        if self._failed:
            return
        # rules-allow: swallowed-error — the log must not stop the control loop of the arm
        try:
            self._take(grasp, cap_n, q, dq, effort, request)
        except Exception:
            self._failed = True
            logger.exception(f'The close log of CAN chain {self._channel} failed, and it records nothing more')

    def _take(self, grasp: ModeGrasp, cap_n: float | None, q: float, dq: float, effort: float, request: float) -> None:
        now = time.monotonic()
        closing_sign = self._closing_sign
        close = self._close
        if close is not None and (not grasp.closing or now - close.started_at >= _CLOSE_WINDOW_S):
            _reporter().submit(functools.partial(_log_close, self._channel, close))
            self._close = close = None
            self._spent = grasp.closing
        elif not grasp.closing:
            self._spent = False
        if close is None and not self._spent:
            if grasp.closing and closing_sign * (request - q) >= _CLOSE_LEAD_RAD:
                close = self._close = self._begin(now, grasp, cap_n)
            elif not grasp.closing and request == self._last_request and abs(request - q) <= self._rest_margin:
                self._rest_sum_sq += dq * dq
                self._rest_readings += 1
        if close is not None:
            self._take_close(close, now - close.started_at, grasp, closing_sign * dq, closing_sign * effort)
        self._last_request = request

    def _begin(self, now: float, grasp: ModeGrasp, cap_n: float | None) -> _Close:
        rest_rms = math.sqrt(self._rest_sum_sq / self._rest_readings) if self._rest_readings else None
        close = _Close(now, time.time(), grasp.mode.value, cap_n, rest_rms, self._rest_readings)
        self._rest_sum_sq, self._rest_readings = 0.0, 0
        return close

    def _take_close(self, close: _Close, seconds: float, grasp: ModeGrasp, speed: float, effort: float) -> None:
        """Take a reading of ``close`` at ``seconds`` from its start, with the closing ``speed`` and ``effort``."""
        close.readings += 1
        close.seconds = seconds
        if close.touch_s is None:
            close.peak_drop_rad_s = max(close.peak_drop_rad_s, grasp.speed_drop)
            if grasp.touched:
                close.touch_s = seconds
        stand = self._stand_speed
        if close.moved and close.stood_s is None and abs(speed) < stand:
            close.stood_s = seconds
        close.moved = close.moved or speed >= stand
        if speed > close.peak_speed_rad_s:
            close.peak_speed_rad_s = speed
            close.peak_effort_nm, close.peak_effort_s = effort, seconds
        elif effort > close.peak_effort_nm:
            close.peak_effort_nm, close.peak_effort_s = effort, seconds
