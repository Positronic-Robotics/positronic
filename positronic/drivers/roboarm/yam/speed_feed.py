"""The joint speed that the motors of a YAM arm get with the joints of the servo.

i2rt sends each motor the speed 0 with its target position, so the damping of the motor brakes each move, and a moving
joint trails its target by kd / kp seconds. With the speed of the servo, the damping acts on the speed error alone.
"""

from collections.abc import Callable
from typing import Any, NamedTuple, Protocol, runtime_checkable

import numpy as np


def checked_speed_share(share: float) -> float:
    """``share`` where it is from 0 to 1; raise ``ValueError`` where it is not."""
    if not 0.0 <= share <= 1.0:
        raise ValueError(f'the speed share of the servo must be from 0 to 1, got {share}')
    return float(share)


@runtime_checkable
class _MotorLoop(Protocol):
    """What the speed feed wraps on i2rt's hardware chain, ``MotorChainRobot``: each ``update`` of its control thread
    ends in ``_update_joint_state(motor_torques, joint_commands)``, which sends each motor its P-D command.

    HACK: this member is private to i2rt. Its public ``command_joint_state`` takes a speed, but it puts a command with
    no gains in force for a moment, and it keeps the speed when the driver stalls.
    """

    _update_joint_state: Callable[..., None]


class _Fed(NamedTuple):
    speeds: np.ndarray
    until: float


class SpeedFeed:
    """Sends the arm motors of ``chain`` the joint speeds of the last ``feed``, for ``hold_s`` on the clock ``now``.

    The control thread of the chain ends the speeds by itself, so a driver that stalls leaves no joint with a speed that
    pushes it past its target. That thread calls ``now``. A chain with no motor loop, such as i2rt's sim chain, takes no
    speed: ``attached`` is False.
    """

    def __init__(self, chain: Any, hold_s: float, now: Callable[[], float]):
        self.attached = isinstance(chain, _MotorLoop)
        self._hold_s = hold_s
        self._now = now
        # One reference write puts new speeds in force, so the control thread reads whole speeds
        self._fed: _Fed | None = None
        if self.attached:
            self._wrap(chain)

    def _wrap(self, chain: _MotorLoop) -> None:
        send = chain._update_joint_state

        def send_with_speeds(motor_torques: np.ndarray, joint_commands: Any, *args: Any) -> None:
            fed = self._fed
            if fed is not None and self._now() < fed.until:
                joint_commands.vel[: len(fed.speeds)] = fed.speeds  # the gripper motor comes after the arm motors
            send(motor_torques, joint_commands, *args)

        chain._update_joint_state = send_with_speeds

    def feed(self, speeds: np.ndarray) -> None:
        """Send ``speeds``, in rad/s for each arm joint, from now on."""
        self._fed = _Fed(np.array(speeds, dtype=np.float64), self._now() + self._hold_s)

    def stop(self) -> None:
        """Send the speed 0 from now on."""
        self._fed = None
