import enum
from dataclasses import dataclass
from enum import StrEnum

from positronic.utils import check_finite_nonnegative, check_finite_positive


class GripperCloseMode(StrEnum):
    """How the gripper closes. A close keeps the mode that is in force when it starts."""

    CAPPED = 'capped'  # the force cap acts at each update
    FAST_TO_TOUCH = 'fast_to_touch'  # the commands of i2rt until a touch, then the force cap
    FAST_TO_SPEED_DROP = 'fast_to_speed_drop'  # as FAST_TO_TOUCH, and a drop of the speed also shows a touch


@dataclass(frozen=True)
class GraspTuning:
    """How the gripper of one arm reads a touch. A closing motor effort above ``touch_effort_nm`` in two new readings,
    with no rise of the closing speed between them, shows a touch. A motor that closed at ``stand_speed_rad_s`` or
    faster since it last rested and then stands, slower than that speed, also shows a touch when its closing torque
    would pass the force cap. A motor rests when it stands and its request stays put. A ``stand_speed_rad_s`` of 0 reads
    no such touch.

    In ``FAST_TO_SPEED_DROP``, a closing speed more than ``speed_drop_rad_s`` below its peak also shows a touch, while
    the motor runs at its torque limit. The motor runs at that limit while the P-D loop asks for more closing torque
    than its effort and ``limit_margin_nm``.

    The defaults of ``touch_effort_nm`` and ``open_margin_rad`` are measured on one arm. No rig measured
    ``touch_effort_nm`` at full speed, nor the other defaults.
    """

    touch_effort_nm: float = 0.8  # a free close at 13 rad/s peaks at 0.6 Nm; a touch passes 1.9 Nm
    open_margin_rad: float = 0.02  # about 0.3 mm of jaw; i2rt's stall limiter can send a target a little behind q
    stand_speed_rad_s: float = 0.1  # about 7 steps of the speed in a DM4310 reply
    speed_drop_rad_s: float = 0.3  # a model gives about 20 N on a soft object of 3000 N/m
    limit_margin_nm: float = 1.0

    def __post_init__(self) -> None:
        check_finite_positive(self.touch_effort_nm, 'touch_effort_nm')
        check_finite_nonnegative(self.open_margin_rad, 'open_margin_rad')
        check_finite_nonnegative(self.stand_speed_rad_s, 'stand_speed_rad_s')
        check_finite_positive(self.speed_drop_rad_s, 'speed_drop_rad_s')
        check_finite_nonnegative(self.limit_margin_nm, 'limit_margin_nm')


DEFAULT_GRASP = GraspTuning()


def capped_target(
    closing_sign: float, q: float, target: float, kp: float, feedforward_and_damping: float, cap_nm: float | None
) -> float:
    """``target``, moved back so that the P-D loop of the motor at ``q`` asks for ``cap_nm`` or less of closing torque.
    None sets no cap."""
    if cap_nm is not None and kp > 0 and closing_sign * (feedforward_and_damping + kp * (target - q)) > cap_nm:
        return q + (closing_sign * cap_nm - feedforward_and_damping) / kp
    return target


def braking_target(
    closing_sign: float,
    q: float,
    dq: float,
    target: float,
    kp: float,
    kd: float,
    feedforward: float,
    cap_nm: float | None,
) -> float:
    """``target``, moved back so that the P-D loop of the motor at ``q`` asks for ``cap_nm`` or less of closing torque
    while the motor slows from ``dq`` to rest, and at any closing speed. None sets no cap.

    The damping of a closing motor does not raise the target, so the P-D loop brakes that motor with ``kd * dq``.
    """
    opening_dq = dq if closing_sign * dq < 0 else 0.0
    return capped_target(closing_sign, q, target, kp, feedforward - kd * opening_dq, cap_nm)


class _Phase(enum.Enum):
    NOT_CLOSING = enum.auto()
    APPROACH = enum.auto()
    HELD = enum.auto()


@dataclass(frozen=True)
class _Reading:
    q: float
    dq: float
    effort: float


# The rereads of one reply in a row: i2rt's CAN loop replies at 250 Hz, faster than its update loop at about 180 Hz.
_MAX_REREADS = 2


class Grasp:
    """The close of one gripper motor, in motor radians.

    A touch holds until the request opens past ``open_margin_rad``. If the object slips out, the fingers close on
    under the hold cap. A new mode acts from the next close.
    """

    def __init__(self, tuning: GraspTuning, closing_sign: float):
        self._closing_sign = closing_sign
        self._tuning = tuning
        self._mode = GripperCloseMode.CAPPED  # ``target`` sets the mode of each close
        self._phase = _Phase.NOT_CLOSING
        self._last = _Reading(0.0, 0.0, 0.0)
        self._last_request = 0.0
        self._rereads = 0
        self._moved = False
        self._sent = 0.0  # the target of the last update
        self._run_peak: float | None = None  # the peak closing speed since the motor reached its torque limit
        self._drop = 0.0

    @property
    def mode(self) -> GripperCloseMode:
        """The mode of this close. Out of a close, the mode of the last update."""
        return self._mode

    @property
    def closing(self) -> bool:
        return self._phase is not _Phase.NOT_CLOSING

    @property
    def touched(self) -> bool:
        return self._phase is _Phase.HELD

    @property
    def speed_drop(self) -> float:
        """How far the closing speed of the last new reading of this close fell below its peak at the torque limit."""
        return self._drop

    def target(
        self,
        mode: GripperCloseMode,
        q: float,
        dq: float,
        request: float,
        effort: float,
        kp: float,
        kd: float,
        feedforward: float,
        hold_nm: float | None,
    ) -> float:
        """The target to send for ``request``, with the motor at ``q`` and speed ``dq``, and its last ``effort``.
        ``mode`` is the mode in force. ``feedforward`` is the torque that the P-D loop adds to ``kp`` and ``kd`` times
        the errors.

        In ``CAPPED``, the grasp caps the closing torque at ``hold_nm`` at each update. In the other modes, the target
        is the request before a touch. After a touch, the grasp caps the closing torque at ``hold_nm`` while the motor
        slows to rest. None sets no cap.
        """
        closing_sign = self._closing_sign
        margin = 0.0 if self._phase is _Phase.NOT_CLOSING else self._tuning.open_margin_rad
        held = braking_target(closing_sign, q, dq, request, kp, kd, feedforward, hold_nm)
        opening = closing_sign * (request - q) <= -margin
        if opening or self._phase is _Phase.NOT_CLOSING:
            self._mode = mode
        if opening:
            self._phase = _Phase.NOT_CLOSING
        else:
            self._take(_Reading(q, dq, effort), request, held != request, kp, kd, feedforward)
        if self._mode is GripperCloseMode.CAPPED:
            self._sent = capped_target(closing_sign, q, request, kp, feedforward - kd * dq, hold_nm)
        else:
            self._sent = held if self._phase is _Phase.HELD else request
        return self._sent

    def _take(
        self, reading: _Reading, request: float, past_hold: bool, kp: float, kd: float, feedforward: float
    ) -> None:
        """Read a touch from ``reading`` of a close. ``past_hold`` says that the P-D loop asks for more than the
        hold."""
        if self._phase is _Phase.NOT_CLOSING:
            # This reading is from before the close.
            self._phase, self._last, self._last_request, self._moved = _Phase.APPROACH, reading, request, False
            self._rereads, self._run_peak, self._drop = 0, None, 0.0
        if self._phase is not _Phase.APPROACH:
            return
        # An update can read the reply of the last update again. A longer run of one reading is new replies.
        reread = reading == self._last and self._rereads < _MAX_REREADS
        self._rereads = self._rereads + 1 if reread else 0
        if reread:
            return
        self._drop = self._drop_below_peak(reading, kp, kd, feedforward)
        if self._touched(reading, past_hold):
            self._phase = _Phase.HELD
        self._moved = self._moved_since_rest(reading, request == self._last_request)
        self._last, self._last_request = reading, request

    def _drop_below_peak(self, reading: _Reading, kp: float, kd: float, feedforward: float) -> float:
        """How far the closing speed of ``reading`` falls below its peak since the motor reached its torque limit. 0
        where the motor does not run at that limit."""
        closing_sign = self._closing_sign
        asked = closing_sign * (feedforward - kd * reading.dq + kp * (self._sent - reading.q))
        if asked <= closing_sign * reading.effort + self._tuning.limit_margin_nm:
            self._run_peak = None
            return 0.0
        speed = closing_sign * reading.dq
        peak = speed if self._run_peak is None else max(self._run_peak, speed)
        self._run_peak = peak
        return peak - speed

    def _touched(self, reading: _Reading, past_hold: bool) -> bool:
        """Whether ``reading`` shows a touch. ``past_hold`` says that the P-D loop asks for more than the hold."""
        closing_sign, tuning, last = self._closing_sign, self._tuning, self._last
        speed = closing_sign * reading.dq
        stalled = self._moved and abs(reading.dq) < tuning.stand_speed_rad_s and past_hold
        # A motor that does not speed up passes its effort, less its friction, to an object.
        efforts = closing_sign * last.effort, closing_sign * reading.effort
        pushed = min(efforts) > tuning.touch_effort_nm and speed <= closing_sign * last.dq
        dropped = self._mode is GripperCloseMode.FAST_TO_SPEED_DROP and self._drop > tuning.speed_drop_rad_s
        return stalled or pushed or dropped

    def _moved_since_rest(self, reading: _Reading, request_kept: bool) -> bool:
        """Whether the motor has closed at the stand speed or faster since it last rested, with ``reading`` taken.
        ``request_kept`` says that the request is the one of the last new reading."""
        stand = self._tuning.stand_speed_rad_s
        rests = abs(reading.dq) < stand and request_kept
        # A new request after a rest starts a move. Its first readings show the motor before the new command acts.
        return self._closing_sign * reading.dq >= stand or (self._moved and not rests)
