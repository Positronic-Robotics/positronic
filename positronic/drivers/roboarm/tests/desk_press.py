"""Where an arm rests on a rigid desk with no friction, and how hard it presses there."""

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import shared_kinematics as sk  # pyright: ignore[reportMissingImports]

DESK_Z = -0.001  # the desk top, just under its side of the box, so a pad on the desk is past the side
OVER_RELAXATION = 1.7  # of the solve for the pad forces: the two pads of a gripper press nearly as one


def rest_on_the_desk(
    guard: 'sk.Guard', free: np.ndarray, stiffness: np.ndarray, opening: float | None = None
) -> tuple[np.ndarray, float]:
    """The joints where an arm that would hang at ``free`` rests with its pads on the desk under the one side of
    ``guard``, and the force of the pads on the desk, in N. ``stiffness`` of the joints is in Nm/rad, and the gripper is
    at ``opening``, or at each opening for None."""
    at = {} if opening is None else {'opening': opening}
    q, force = free, np.zeros(0)
    for _ in range(8):  # the desk holds the pads where the forces, each 0 or more, take them out of it
        rows = [row for row in guard.distances(q, **at).planes if row.floor < 0.0]
        gradient = np.array([row.gradient for row in rows])
        give = gradient / stiffness
        compliance = give @ gradient.T
        above = np.array([row.distance for row in rows]) - DESK_Z + gradient @ (free - q)
        force = np.zeros(len(rows))
        for _ in range(200):
            before = force.copy()
            for i in range(len(rows)):
                rise = above[i] + compliance[i] @ force
                force[i] = max(0.0, force[i] - OVER_RELAXATION * rise / compliance[i, i])
            if np.abs(force - before).max(initial=0.0) < 1e-4:
                break
        last, q = q, free + force @ give
        if np.abs(q - last).max() < 1e-7:
            break
    return q, float(force.sum())
