import enum
from dataclasses import dataclass

from positronic.utils import check_finite_nonnegative, check_finite_positive


@dataclass(frozen=True)
class GraspTuning:
    """How the gripper of one arm closes on an object. The gripper closes at full speed until a touch, and then holds
    with the force cap. A closing motor effort above ``touch_effort_nm`` in two new readings, with no rise of the
    closing speed between them, shows a touch. A motor that closed at ``stand_speed_rad_s`` or faster since it last
    rested and then stands, slower than that speed, also shows a touch when its closing torque would pass the force cap.
    A motor rests when it stands and its request stays put. A ``stand_speed_rad_s`` of 0 reads no such touch.

    The defaults are measured on one arm, except ``stand_speed_rad_s``. No rig measured ``touch_effort_nm`` at full
    speed.
    """

    touch_effort_nm: float = 0.8  # a free close at 13 rad/s peaks at 0.6 Nm; a touch passes 1.9 Nm
    open_margin_rad: float = 0.02  # about 0.3 mm of jaw; i2rt's stall limiter can send a target a little behind q
    stand_speed_rad_s: float = 0.1  # about 7 steps of the speed in a DM4310 reply

    def __post_init__(self) -> None:
        check_finite_positive(self.touch_effort_nm, 'touch_effort_nm')
        check_finite_nonnegative(self.open_margin_rad, 'open_margin_rad')
        check_finite_nonnegative(self.stand_speed_rad_s, 'stand_speed_rad_s')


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
    under the hold cap.
    """

    def __init__(self, tuning: GraspTuning, closing_sign: float):
        self._closing_sign = closing_sign
        self._tuning = tuning
        self._phase = _Phase.NOT_CLOSING
        self._last = _Reading(0.0, 0.0, 0.0)
        self._last_request = 0.0
        self._rereads = 0
        self._moved = False

    def target(
        self,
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
        ``feedforward`` is the torque that the P-D loop adds to ``kp`` and ``kd`` times the errors.

        Before a touch, the target is the request. After a touch, the grasp caps the closing torque at ``hold_nm`` while
        the motor slows to rest; None sets no cap.
        """
        closing_sign = self._closing_sign
        margin = 0.0 if self._phase is _Phase.NOT_CLOSING else self._tuning.open_margin_rad
        if closing_sign * (request - q) <= -margin:
            self._phase = _Phase.NOT_CLOSING
            return request
        reading = _Reading(q, dq, effort)
        if self._phase is _Phase.NOT_CLOSING:
            # This reading is from before the close.
            self._phase, self._last, self._last_request, self._moved = _Phase.APPROACH, reading, request, False
            self._rereads = 0
        held = braking_target(closing_sign, q, dq, request, kp, kd, feedforward, hold_nm)
        if self._phase is _Phase.APPROACH:
            # An update can read the reply of the last update again. A longer run of one reading is new replies.
            reread = reading == self._last and self._rereads < _MAX_REREADS
            self._rereads = self._rereads + 1 if reread else 0
            if not reread:
                if self._touched(reading, held != request):
                    self._phase = _Phase.HELD
                self._moved = self._moved_since_rest(reading, request == self._last_request)
                self._last, self._last_request = reading, request
        return held if self._phase is _Phase.HELD else request

    def _touched(self, reading: _Reading, past_hold: bool) -> bool:
        """Whether ``reading`` shows a touch. ``past_hold`` says that the P-D loop asks for more than the hold."""
        closing_sign, tuning, last = self._closing_sign, self._tuning, self._last
        speed = closing_sign * reading.dq
        stalled = self._moved and abs(reading.dq) < tuning.stand_speed_rad_s and past_hold
        # A motor that does not speed up passes its effort, less its friction, to an object.
        efforts = closing_sign * last.effort, closing_sign * reading.effort
        pushed = min(efforts) > tuning.touch_effort_nm and speed <= closing_sign * last.dq
        return stalled or pushed

    def _moved_since_rest(self, reading: _Reading, request_kept: bool) -> bool:
        """Whether the motor has closed at the stand speed or faster since it last rested, with ``reading`` taken.
        ``request_kept`` says that the request is the one of the last new reading."""
        stand = self._tuning.stand_speed_rad_s
        rests = abs(reading.dq) < stand and request_kept
        # A new request after a rest starts a move. Its first readings show the motor before the new command acts.
        return self._closing_sign * reading.dq >= stand or (self._moved and not rests)
