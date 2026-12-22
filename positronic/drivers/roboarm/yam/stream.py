"""How a streamed target moves a YAM arm."""

from dataclasses import dataclass

from ..pose_follow import FollowTuning
from ..servo import ServoTuning


@dataclass(frozen=True)
class StreamTuning(FollowTuning):
    """How a streamed target moves this arm, within the joint motion limits of the arm (``Robot.motion``).

    Each streamed step of a joint target, a followed Cartesian target and a turn to another posture keeps the speed and
    the acceleration limit of each joint, over one control tick at most. With no acceleration limit, the default of
    ``Robot.motion``, a step keeps the speed limit alone. A joint that moves faster as a turn starts slows to the turn
    speed within the acceleration limit, and never moves faster than its speed limit. ``FollowTuning`` sets how the
    arm follows a Cartesian target and turns to another posture. It turns only while the ``posture_turns_on`` input of
    the driver is on.

    ``servo`` tunes the shared servo (``positronic.drivers.roboarm.servo``). A Cartesian stream that starts while the
    ``servo_on`` input of the driver is on runs on the servo in place of the follow and the turn. Its output
    keeps the speed, the acceleration and the jerk limit of each joint.
    """

    # TODO(Positronic-Robotics/internal#4326): turn the servo on by default after a rig A/B, and remove the follow
    servo: ServoTuning = ServoTuning()


# The stream defaults
DEFAULT_STREAM = StreamTuning()
