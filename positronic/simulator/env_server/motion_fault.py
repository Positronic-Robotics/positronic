"""The wire fault of the arm motion at which the shared ``MotionGuard`` stops an episode, for any arm.

This module must work in an isolated interpreter without Positronic installed, so it uses only Python, numpy,
``protocol`` and the modules of ``drivers/roboarm/standalone``.
"""

import numpy as np

if __package__:
    from positronic.drivers.roboarm.standalone.motion_guard import MotionGuard, MotionStop
    from positronic.simulator.env_server import protocol
else:
    import protocol
    from motion_guard import MotionGuard, MotionStop  # pyright: ignore[reportMissingImports] -- on PYTHONPATH

_FAULTS = {MotionStop.TARGET_JUMPS: protocol.FAULT_TARGET_JUMPS, MotionStop.JOINT_SPEED: protocol.FAULT_JOINT_SPEED}


def motion_faults(guard: MotionGuard, joint_pos: np.ndarray, joint_vel: np.ndarray) -> list[str | None]:
    """Per slot, the wire fault of its motion at the measured ``(slots, joints)`` arm state, or ``None``."""
    return [None if stop is None else _FAULTS[stop] for stop in guard.stops(joint_pos, joint_vel)]
