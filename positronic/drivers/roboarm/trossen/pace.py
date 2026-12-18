"""The speed limits of the Trossen WidowX AI arm, from the velocity limits that its controller reports: the step of a
streamed setpoint in a tick, the time of a planned move, and the joint speed at which the driver stands down."""

import numpy as np

from ..guard import ArmGuard

# The share of a joint's own velocity limit at which the driver stops driving. Past its limit the controller
# faults and drops the arm to idle, so the driver stands down before it gets there.
VELOCITY_HEADROOM = 0.8
# The share of a joint's velocity limit a streamed setpoint may ask for. Teleoperation is paced by the hand
# it follows, so this only bounds what one wild target can ask for.
COMMANDED_SHARE = 0.1
# What a move somebody waits on travels at. Above 0.2 s of goal time the firmware plans the whole move as a
# quintic, which starts and stops the arm gently — so a move hands it the time and lets it do that.
MOVE_SPEED = 0.6  # rad/s
MIN_MOVE_TIME_S = 1.0


# TODO(Positronic-Robotics/internal#1012): the shared joint stream helper takes over these limits, with these
# shares as its config, and the guard step of a tick with them.
class Pace:
    """The speed limits of one arm that ticks at ``hz``: ``velocity_max`` of its joints, in rad/s, and
    ``grip_velocity_max`` of its fingers over their ``grip_travel``, in m/s and m."""

    def __init__(self, velocity_max: np.ndarray, grip_velocity_max: float, grip_travel: float, hz: float):
        self._hz = hz
        self._trip = velocity_max * VELOCITY_HEADROOM
        self._step_max = velocity_max * COMMANDED_SHARE / hz
        # A grip is a share of the finger travel. The whole range asked for at once is metres a second past the
        # limit, which is what faults a joint.
        self._grip_step_max = grip_velocity_max * VELOCITY_HEADROOM / hz / grip_travel

    def stream_step(self, sent: np.ndarray, read: np.ndarray, wanted: np.ndarray, guard: ArmGuard | None) -> np.ndarray:
        """The joints a streamed setpoint sends this tick toward ``wanted``, from the joints ``sent`` last and read at
        ``read``: a capped step, which ``guard`` stops or slows and keeps the direction of."""
        step = np.clip(wanted - sent, -self._step_max, self._step_max)
        if not np.any(step) or guard is None:
            return sent + step
        return guard.step(sent, read, sent + step, 1.0 / self._hz)

    def grip_step(self, sent: float, wanted: float) -> float:
        """The grip a streamed setpoint sends this tick toward ``wanted``, from the grip ``sent`` last."""
        return sent + float(np.clip(wanted - sent, -self._grip_step_max, self._grip_step_max))

    @staticmethod
    def move_time(read: np.ndarray, target: np.ndarray) -> float:
        """The goal time of a planned move from the joints ``read`` to ``target``, in s."""
        return max(MIN_MOVE_TIME_S, float(np.max(np.abs(target - read))) / MOVE_SPEED)

    def tripped(self, dq: np.ndarray) -> list[int]:
        """The joints that run at ``dq`` past the speed at which the driver stands down, the fastest share first."""
        dq = np.abs(dq)
        share = dq / self._trip
        return [int(i) for i in np.argsort(-share, kind='stable') if dq[i] > self._trip[i]]
