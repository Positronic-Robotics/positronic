"""The damped least squares step of an arm toward a Cartesian target."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np


class Room(NamedTuple):
    """How far some parts of an arm may still come toward each other: a row for each pair."""

    distances: np.ndarray  # to the limit of the pair, m; below zero past the limit
    gradients: np.ndarray  # of each distance in the joints, m/rad


_ROOM_ROUNDING_M = 1e-9
# A distance below zero comes back by at most this in a step, so that the rounding of many steps does not add up
_ROOM_BACK_M = 1e-6
# A held distance weighs this much more than the error of the tool, so the step keeps it and gives up the tool
_HELD_WEIGHT = 1e3


def _kept_in_room(
    step: np.ndarray, jacobian: np.ndarray, error: np.ndarray, factor: float, gradients: np.ndarray, room: np.ndarray
) -> np.ndarray:
    """``step``, or the damped step that takes each distance in ``room`` that ``step`` takes below zero just to zero.
    A distance below zero does not fall further."""
    least = np.minimum(-room, _ROOM_BACK_M)
    held = np.zeros(len(room), dtype=bool)
    while np.any(short := ~held & (gradients @ step < least - _ROOM_ROUNDING_M)):
        held |= short
        rows, ends = _HELD_WEIGHT * gradients[held], _HELD_WEIGHT * least[held]
        step = _solve(np.vstack([jacobian, rows]), np.concatenate([error, ends]), factor)
    return step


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
    comes up to ``singular``. ``locked`` gives, from a step, the joints that must stay: the other joints take their
    share of the step. With ``room``, the step takes no distance of it below zero, to first order, and the rest
    of the step again moves the tool by ``error`` as near as it can.
    """
    smallest = float(np.linalg.svd(jacobian, compute_uv=False)[-1])
    factor = damping**2 * max(0.0, 1.0 - (smallest / singular) ** 2)
    step = _solve(jacobian, error, factor)
    stay = np.zeros(len(step), dtype=bool) if locked is None else locked(step)
    if stay.any():
        step = _solve(jacobian * ~stay, error, max(factor, 1e-6))
        step[stay] = 0.0
    while room is not None:
        step = _kept_in_room(step, jacobian * ~stay, error, max(factor, 1e-6), room.gradients * ~stay, room.distances)
        # The room can turn a joint around, into a limit that the free step moved away from
        turned = np.zeros(len(step), dtype=bool) if locked is None else locked(step) & ~stay
        if not turned.any():
            break
        stay |= turned
        step = _solve(jacobian * ~stay, error, max(factor, 1e-6))
    return step * min(1.0, max_step / max(float(np.max(np.abs(step))), 1e-12))


def _solve(jacobian: np.ndarray, error: np.ndarray, factor: float) -> np.ndarray:
    return jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + factor * np.eye(len(error)), error)
