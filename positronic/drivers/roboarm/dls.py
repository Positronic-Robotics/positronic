"""The damped least squares step of an arm toward a Cartesian target."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from scipy.optimize import nnls


class Room(NamedTuple):
    """How far an arm may still go toward some of its limits: a row for each limit."""

    distances: np.ndarray  # to the limit, m or rad; below zero past it
    gradients: np.ndarray  # of each distance in the joints

    def with_joint_range(self, below: np.ndarray, above: np.ndarray) -> 'Room':
        """This room and the two ends of each joint range: ``below`` and ``above`` the joints, in rad."""
        turns = np.eye(len(below))
        return Room(np.concatenate([self.distances, below, above]), np.vstack([self.gradients, turns, -turns]))


_ROOM_ROUNDING = 1e-9
# A step to a limit ends this far before it: a limit gives way a little to a push that stays
_ROOM_END = 1e-8
# A distance below zero comes back by at most this in a step, so that the rounding of many steps does not add up
_ROOM_BACK = 1e-6
# A limit weighs this much more than the error of the tool, so the step keeps the limit and gives up the tool
_LIMIT_WEIGHT = 1e4


def damped_step(
    jacobian: np.ndarray,
    error: np.ndarray,
    damping: float,
    singular: float,
    max_step: float,
    locked: Callable[[np.ndarray], np.ndarray] | None = None,
    room: Room | None = None,
) -> np.ndarray:
    """The joint step that moves the tool by ``error`` in damped least squares, no joint farther than ``max_step``.

    The damping is ``damping**2`` at a singular pose, and falls to zero as the smallest singular value of ``jacobian``
    comes up to ``singular``. ``locked`` gives, from the free step, the joints that must stay: the other joints take
    their share of the step. With ``room``, the step takes no distance of it below zero, to first order, and brings the
    tool as near to ``error`` as these limits allow. A limit that the step can leave does not hold it.
    """
    smallest = float(np.linalg.svd(jacobian, compute_uv=False)[-1])
    factor = damping**2 * max(0.0, 1.0 - (smallest / singular) ** 2)
    step = _solve(jacobian, error, factor)
    stay = None if locked is None else locked(step)
    if stay is not None and stay.any():
        step = _solve(jacobian * ~stay, error, max(factor, 1e-6))
        step[stay] = 0.0
    if room is not None:
        step = _kept_in_room(step, jacobian, error, max(factor, 1e-6), room)
    return step * min(1.0, max_step / max(float(np.max(np.abs(step))), 1e-12))


def _solve(jacobian: np.ndarray, error: np.ndarray, factor: float) -> np.ndarray:
    return jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + factor * np.eye(len(error)), error)


def _kept_in_room(step: np.ndarray, jacobian: np.ndarray, error: np.ndarray, factor: float, room: Room) -> np.ndarray:
    """``step``, or the damped step nearest to ``error`` that takes no distance in ``room`` below zero, where ``step``
    takes one there. A distance below zero does not fall further."""
    least = np.minimum(_ROOM_END - room.distances, _ROOM_BACK)
    if np.all(room.gradients @ step >= least - _ROOM_ROUNDING):
        return step
    # The dual of the step: one push away from each limit, never toward it, found by non-negative least squares
    root = np.linalg.inv(np.linalg.cholesky(jacobian.T @ jacobian + factor * np.eye(len(step))))
    free = root.T @ (root @ (jacobian.T @ error))
    pushed = root @ room.gradients.T
    short = least - room.gradients @ free
    pushes, _ = nnls(
        np.vstack([pushed, np.eye(len(short)) / _LIMIT_WEIGHT]),
        np.concatenate([np.zeros(len(step)), _LIMIT_WEIGHT * short]),
    )
    return free + root.T @ (pushed @ pushes)
