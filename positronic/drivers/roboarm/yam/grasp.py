import enum
import math
from dataclasses import dataclass
from statistics import fmean

from positronic.utils import check_finite_nonnegative, check_finite_positive


@dataclass(frozen=True)
class GraspTuning:
    """How the gripper of one arm closes on an object. The gripper target closes at ``close_rate_per_s`` or slower. A
    closing motor effort above ``touch_effort_nm`` in two new readings in a row shows a touch, except in the first
    ``launch_s`` of a close. A reading counts its effort less the torque of the larger of the last two steps of the
    target. In the launch, the closing torque stays at ``touch_effort_nm`` or less. After the launch, a motor that
    closed faster than ``stand_speed_rad_s`` in this close and then stands, slower than that speed, also shows a touch
    when its closing torque would pass the force cap. A ``stand_speed_rad_s`` of 0 reads no such touch. A launch can
    start after the target rested at the request. Once the motor closed faster than ``stand_speed_rad_s`` in this close,
    a mean closing effort of such a launch above ``pressing_share`` of its torque cap also shows a touch, when the
    closing torque would pass the force cap. After a touch, the force cap follows the damping torque of the motor
    through a low pass with the time constant ``damping_lag_s``.

    The defaults are measured on one arm, except ``stand_speed_rad_s``, ``pressing_share``, measured on two, and
    ``damping_lag_s``, chosen in a simulation.
    """

    close_rate_per_s: float = 2.0  # full strokes per second; the motor then meets an object at about 10 rad/s
    touch_effort_nm: float = 0.8  # a free close at that rate peaks at 0.6 Nm; a touch passes 1.9 Nm
    launch_s: float = 0.06  # a close from rest peaks at about 1 Nm in this time
    open_margin_rad: float = 0.02  # about 0.3 mm of jaw; a request this little behind q does not end a close
    stand_speed_rad_s: float = 0.1  # about 7 steps of the speed in a DM4310 reply; a stroke in 64 s is this fast
    # In the mean of a launch, a motor that presses an object reports the cap, and a free motor reports its friction:
    # about 0.1 Nm, under a cap of 0.6 Nm.
    pressing_share: float = 2 / 3
    damping_lag_s: float = 0.02  # a shake at 30 Hz passes this low pass at a quarter of its size

    def __post_init__(self) -> None:
        check_finite_positive(self.close_rate_per_s, 'close_rate_per_s')
        check_finite_positive(self.touch_effort_nm, 'touch_effort_nm')
        check_finite_nonnegative(self.launch_s, 'launch_s')
        check_finite_nonnegative(self.open_margin_rad, 'open_margin_rad')
        check_finite_nonnegative(self.stand_speed_rad_s, 'stand_speed_rad_s')
        check_finite_positive(self.pressing_share, 'pressing_share')
        check_finite_positive(self.damping_lag_s, 'damping_lag_s')


DEFAULT_GRASP = GraspTuning()


def capped_target(
    closing_sign: float, q: float, target: float, kp: float, feedforward_and_damping: float, cap_nm: float | None
) -> float:
    """``target``, moved back so that the P-D loop of the motor at ``q`` asks for ``cap_nm`` or less of closing torque.
    None sets no cap."""
    if cap_nm is not None and kp > 0 and closing_sign * (feedforward_and_damping + kp * (target - q)) > cap_nm:
        return q + (closing_sign * cap_nm - feedforward_and_damping) / kp
    return target


class _Phase(enum.Enum):
    NOT_CLOSING = enum.auto()
    APPROACH = enum.auto()
    HELD = enum.auto()


class Grasp:
    """The close of one gripper motor, in motor radians and seconds.

    A touch holds until the request opens past ``open_margin_rad``. If the object slips out, the fingers close on at
    the close rate under the hold cap, as intended.
    """

    _MAX_STEP_S = 0.01  # i2rt warns when its control loop runs below 100 Hz
    _TOUCH_READINGS = 2  # one reading can catch the motor in the jolt of a target step
    # An update can read the reply of the update before again. A longer run of one reading is new replies.
    _MAX_REREADS = 2

    def __init__(self, tuning: GraspTuning, closing_sign: float, stroke_rad: float):
        self._closing_sign = closing_sign
        self._tuning = tuning
        self._max_speed = tuning.close_rate_per_s * stroke_rad
        self._phase = _Phase.NOT_CLOSING
        self._launch_started = 0.0
        self._sent = self._sent_at = 0.0
        self._steps = (0.0, 0.0)  # the closing moves of the last two targets, each over the target before it
        self._pushes = 0  # the new readings in a row past the touch effort
        self._reading: tuple[float, float, float] | None = None
        self._rereads = 0
        self._rest_at: float | None = None
        self._moved = False
        self._launch_efforts: list[float] | None = None  # the new readings of a launch after a rest; None before one
        self._slow_damping = 0.0  # feedforward_and_damping through the low pass, since the touch

    def target(
        self,
        now: float,
        q: float,
        dq: float,
        request: float,
        effort: float,
        kp: float,
        feedforward_and_damping: float,
        hold_nm: float | None,
    ) -> float | None:
        """The target to send for ``request`` at time ``now``, with the motor at ``q`` and speed ``dq``, and its last
        ``effort``. None while the request does not close the gripper.

        After a touch, the grasp caps the closing torque at ``hold_nm``; None sets no cap. The damping of a motor that
        moves open can add to that torque for about ``damping_lag_s``. In a launch, and while the target rests before a
        touch, the grasp caps the closing torque at the touch effort and at ``hold_nm``.
        """
        closing_sign, tuning = self._closing_sign, self._tuning
        margin = 0.0 if self._phase is _Phase.NOT_CLOSING else tuning.open_margin_rad
        if closing_sign * (request - q) <= -margin:
            self._phase = _Phase.NOT_CLOSING
            return None
        if self._phase is _Phase.NOT_CLOSING:
            self._phase = _Phase.APPROACH
            self._launch_started = self._sent_at = now
            self._sent, self._steps = q, (0.0, 0.0)
            self._rest_at, self._moved, self._pushes, self._launch_efforts = None, False, 0, None
        ahead = closing_sign * (request - self._sent)
        if self._phase is _Phase.APPROACH:
            if self._rest_at is None:
                if ahead <= 0:
                    self._rest_at = request  # the rest cap moves _sent back, so the request ends the rest
            elif closing_sign * (request - self._rest_at) > 0:
                self._launch_started, self._rest_at, self._launch_efforts = now, None, []
        launching = now - self._launch_started <= tuning.launch_s
        step = self._max_speed * min(now - self._sent_at, self._MAX_STEP_S)
        target = request if ahead <= step else self._sent + closing_sign * step
        held = capped_target(closing_sign, q, target, kp, feedforward_and_damping, hold_nm)
        launch_cap_nm = tuning.touch_effort_nm if hold_nm is None else min(tuning.touch_effort_nm, hold_nm)
        if self._phase is _Phase.APPROACH:
            stand_speed = tuning.stand_speed_rad_s
            self._moved = self._moved or closing_sign * dq > stand_speed
            stands = abs(dq) < stand_speed
            # A reply shows the jolt of the target step of its command, which is one of the last two.
            pressing = closing_sign * effort - kp * max(self._steps) > tuning.touch_effort_nm
            reread = (q, dq, effort) == self._reading and self._rereads < self._MAX_REREADS
            self._reading, self._rereads = (q, dq, effort), (self._rereads + 1 if reread else 0)
            if not reread:
                self._pushes = self._pushes + 1 if pressing and not launching else 0
                if launching and self._launch_efforts is not None:
                    self._launch_efforts.append(closing_sign * effort)
            pressed = bool(self._launch_efforts) and (
                fmean(self._launch_efforts) > tuning.pressing_share * launch_cap_nm
            )
            # Before the motor moved in this close, its friction under the launch cap can hold it.
            stalled = held != target and self._moved and (stands or pressed)
            if not launching and (stalled or self._pushes >= self._TOUCH_READINGS):
                self._phase, self._slow_damping = _Phase.HELD, feedforward_and_damping
        if self._phase is _Phase.HELD:
            target = capped_target(
                closing_sign, q, target, kp, self._follow_damping(now, feedforward_and_damping), hold_nm
            )
        elif launching or self._rest_at is not None:
            target = capped_target(closing_sign, q, target, kp, feedforward_and_damping, launch_cap_nm)
        self._steps = (self._steps[1], closing_sign * (target - self._sent))
        self._sent, self._sent_at = target, now
        return target

    def _follow_damping(self, now: float, feedforward_and_damping: float) -> float:
        """Move the slow damping to the reading ``feedforward_and_damping``, and return the damping for the hold cap."""
        passed = 1 - math.exp((self._sent_at - now) / self._tuning.damping_lag_s)
        self._slow_damping += passed * (feedforward_and_damping - self._slow_damping)
        # The motor acts on a target late, so a cap at the last speed reading feeds a shake. That reading still limits
        # a motor that closes or stands: the slow damping alone lets a motor that stops press past the cap.
        slow, last = self._closing_sign * self._slow_damping, self._closing_sign * feedforward_and_damping
        return self._closing_sign * max(slow, min(last, 0.0))
