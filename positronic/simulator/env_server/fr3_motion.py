"""The arm motion after which the operator of the real FR3 rig stops an episode, for a sim of that rig to stop it too.

This module must work in an isolated interpreter without Positronic installed, so it uses only Python, numpy and the
modules of ``drivers/roboarm/standalone``.

The values come from the 1179 real competition episodes of December 2026 that command joint targets. 46 of them end
in a safety stop. The operator ended 42 of those, most for abrupt or reckless motion. A guard with ``FR3_LIMITS``
stops 11 of the 46. It stops 4 of the 605 successes. Of the 37 labeled episodes that it stops, 33 did not succeed. A
lower jump or speed bound stops more successes. The contact wrench does not separate the stops: a force above 40 N
occurs in 9 of the 46 stops and in 15 of the successes. A reflex of the real arm does not end its episode: the
ERROR state occurs in 16 successes.
"""

import numpy as np

if __package__:
    from positronic.drivers.roboarm.standalone.motion_guard import (
        JointSpeedCurve,
        MotionGuard,
        MotionLimits,
        MotionStop,
    )
    from positronic.simulator.env_server import protocol
else:
    import protocol
    from motion_guard import (  # pyright: ignore[reportMissingImports] -- on PYTHONPATH
        JointSpeedCurve,
        MotionGuard,
        MotionLimits,
        MotionStop,
    )

FR3_LIMITS = MotionLimits(
    jump_rad=0.4,
    jumps_to_stop=2,
    # From Franka's "Limits for Franka Research 3" (libfranka 0.15 ``rate_limiting.h``, without its tolerance term).
    speed=JointSpeedCurve(
        cap=np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26]),
        offset=np.array([0.30, 0.20, 0.20, 0.30, 0.35, 0.35, 0.35]),
        gain=np.array([12.0, 5.17, 7.00, 8.00, 34.0, 11.0, 34.0]),
        lower_stop=np.array([-2.750100, -1.791800, -2.906500, -3.048100, -2.810100, 0.54092, -3.019600]),
        upper_stop=np.array([2.75010, 1.79180, 2.90650, -0.1458, 2.81010, 4.52050, 3.01960]),
    ),
    speed_fraction=0.9,
    # A joint that rests at a position where its speed limit is zero jitters in the physics of a sim.
    still_rad_s=0.05,
)

_FAULTS = {MotionStop.TARGET_JUMPS: protocol.FAULT_TARGET_JUMPS, MotionStop.JOINT_SPEED: protocol.FAULT_JOINT_SPEED}


def motion_faults(guard: MotionGuard, joint_pos: np.ndarray, joint_vel: np.ndarray) -> list[str | None]:
    """Per slot, the wire fault of its motion at the measured ``(slots, joints)`` arm state, or ``None``."""
    return [None if stop is None else _FAULTS[stop] for stop in guard.stops(joint_pos, joint_vel)]
