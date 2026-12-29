"""The speed limits of the Trossen WidowX AI arm, from the velocity limits that its controller reports: the step of a
streamed setpoint in a tick, the time of a planned move, and the joint speed at which the driver stands down."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from positronic.drivers import vendor_import

from ..guard import ArmGuard, JointSpring
from ..motion import travel_s

if TYPE_CHECKING:
    import shared_kinematics as sk

# The share of a joint's own velocity limit at which the driver stops driving. Past its limit the controller
# faults and drops the arm to idle, so the driver stands down before it gets there.
VELOCITY_HEADROOM = 0.8
MIN_MOVE_TIME_S = 1.0  # the least goal time of a planned move
# How long a planned move at the default move speed may take: the whole range of a joint, and time to settle after it
MOVE_TIMEOUT_S = 15.0


@dataclass(frozen=True)
class PaceLimits:
    """The speed limits of a Trossen arm that a rig sets.

    ``commanded_share`` is the share of a joint's velocity limit that a streamed setpoint may ask for. Teleoperation is
    paced by the hand it follows, so this only bounds what one wild target can ask for. It stays below
    ``VELOCITY_HEADROOM``, where the driver stops driving.

    A move somebody waits on travels at ``move_speed``, in rad/s. Above 0.2 s of goal time the firmware plans the whole
    move as a quintic, which starts and stops the arm gently, so a move hands it the time and lets it do that.

    The fingers overshoot a setpoint that stops at speed, and the controller faults on a reading past the upper limit
    of their joint by more than its position tolerance. So the finger setpoint brakes toward that limit, as the range
    brake of the shared rate limiter: at ``grip_brake``, in m/s^2, and with ``grip_brake_offset`` of its speed curve,
    in m/s. An open lands short of the limit by offset^2 / (2 grip_brake) + offset / hz, which is 1 mm at 100 Hz.

    A streamed setpoint changes the speed of each joint by at most ``stream_accel``, in rad/s^2; no cap by default. A
    streamed step more than ``stream_rest_s`` after the last one, or after a hold, starts from rest.
    """

    commanded_share: float = 0.1
    move_speed: float = 0.6
    grip_brake: float = 2.5
    grip_brake_offset: float = 0.05
    stream_accel: float = math.inf
    stream_rest_s: float = 0.04

    def __post_init__(self) -> None:
        values = (self.commanded_share, self.move_speed, self.grip_brake, self.grip_brake_offset, self.stream_rest_s)
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError(f'{self} needs finite limits above zero')
        if not self.stream_accel > 0:
            raise ValueError(f'{self} needs a stream_accel above zero')
        if self.commanded_share >= VELOCITY_HEADROOM:
            raise ValueError(f'{self} needs commanded_share below the stand-down share {VELOCITY_HEADROOM}')


DEFAULT_PACE_LIMITS = PaceLimits()


class Pace:
    """The speed limits of one arm that ticks at ``hz``: ``velocity_max`` of its joints inside the joint range
    ``[lower, upper]``, in rad/s and rad, and ``grip_velocity_max`` of its fingers below the upper limit ``grip_upper``
    of their joint, in m/s and m, held to ``limits``."""

    def _stream_limits(self, top: float | None) -> 'sk.RateLimits':
        """The caps of a streamed step: the share of the velocity limit of each joint, and the speed ``top`` where it is
        given, and the acceleration cap of each joint."""
        import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        speed = self._speed if top is None else np.minimum(self._speed, top)
        joints = len(self._speed)
        return sk.RateLimits(
            max_speed=speed,
            max_accel=np.full(joints, self._limits.stream_accel),
            lower=self._range[0],
            upper=self._range[1],
            max_dt=1.0 / self._hz,
        )

    def __init__(
        self,
        velocity_max: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        grip_velocity_max: float,
        grip_upper: float,
        hz: float,
        limits: PaceLimits = DEFAULT_PACE_LIMITS,
    ):
        with vendor_import(
            'shared_kinematics',
            'the Trossen arm',
            hint='Re-run with the trossen extra:\n  uv run --locked --extra trossen ...\n',
        ):
            import shared_kinematics as sk  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        self._hz = hz
        self._limits = limits
        self._trip = velocity_max * VELOCITY_HEADROOM
        self._speed = velocity_max * limits.commanded_share
        self._range = (lower, upper)
        self._top: float | None = None
        rest_after = max(limits.stream_rest_s, 1.0 / hz)
        self._stream: sk.JointStream = sk.JointStream(self._stream_limits(None), rest_after=rest_after)
        self._stream_at = -math.inf  # the time of the last step or hold of the stream, in s
        # The whole finger travel asked for at once is metres a second past the limit, and that faults a joint
        fingers = sk.RateLimits(
            max_speed=[grip_velocity_max * VELOCITY_HEADROOM],
            max_accel=[np.inf],
            lower=[-np.inf],
            upper=[grip_upper],
            max_dt=1.0 / hz,
            brake=sk.RangeBrake(accel=[limits.grip_brake], offset=[limits.grip_brake_offset]),
        )
        self._fingers: sk.RateLimiter = sk.RateLimiter(fingers)
        # Where an open lands, which the travel of the fingers ends at; from the fingers a metre inside the limit
        self.grip_open = float(self._fingers.goal_within_range([grip_upper - 1.0], [grip_upper])[0])

    def hold_stream(self, q: np.ndarray, now: float) -> None:
        """A send outside the stream, a move, a hold or a new session: the arm holds the joints ``q`` from ``now``, in
        s, so the next streamed step starts there from rest."""
        self._stream.reset(q, now)
        self._stream_at = now

    def stream_step(
        self,
        read: np.ndarray,
        wanted: np.ndarray,
        guard: ArmGuard | None,
        now: float,
        top: float | None = None,
        opening: 'sk.Opening | None' = None,
        *,
        spring: JointSpring | None,
        measured: 'sk.Opening | None' = None,
    ) -> np.ndarray:
        """The joints a streamed setpoint sends at ``now``, in s, toward ``wanted``, from the joints the stream sent
        last and read at ``read``: a step of the shared joint stream on the line to ``wanted``, also to the speed
        ``top`` in rad/s where it is given, which ``guard`` stops or slows at the gripper ``opening`` of
        ``ArmGuard.clip``. ``guard`` keeps the direction of the step, but for the part that it cuts at the press cap
        with ``spring`` at the gripper opening ``measured`` of ``ArmGuard.step``."""
        if top != self._top:
            self._stream.set_limits(self._stream_limits(top))
            self._top = top
        # The firmware takes the goal time of one tick for each step, so a step covers that time at least
        at = max(now, self._stream_at + 1.0 / self._hz)
        sent = np.asarray(self._stream.sent)
        target = np.asarray(self._stream.step(wanted, at).q)
        self._stream_at = at
        if np.any(target - sent) and guard is not None:
            target = guard.step(sent, read, target, 1.0 / self._hz, opening, spring=spring, measured=measured)
            self._stream.commit(target)
        return target

    def finger_step(self, sent: float, wanted: float) -> float:
        """The finger joint position, in m, that a streamed setpoint sends this tick toward ``wanted``, from the one
        ``sent`` last: a capped step, which brakes toward the upper limit and stops at ``grip_open``."""
        return float(self._fingers.step([sent], [0.0], [wanted], 1.0 / self._hz).q[0])

    def move_time(self, read: np.ndarray, target: np.ndarray) -> float:
        """The goal time of a planned move from the joints ``read`` to ``target``, in s."""
        return travel_s(read, target, self._limits.move_speed, MIN_MOVE_TIME_S)

    @property
    def move_timeout_s(self) -> float:
        """How long a planned move may take before it gives up: longer for a move speed below the default."""
        return MOVE_TIMEOUT_S * max(1.0, DEFAULT_PACE_LIMITS.move_speed / self._limits.move_speed)

    def tripped(self, dq: np.ndarray) -> list[int]:
        """The joints that run at ``dq`` past the speed at which the driver stands down, the fastest share first."""
        dq = np.abs(dq)
        share = dq / self._trip
        return [int(i) for i in np.argsort(-share, kind='stable') if dq[i] > self._trip[i]]
