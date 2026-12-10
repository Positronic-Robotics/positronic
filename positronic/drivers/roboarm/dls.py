"""The damped least squares step of an arm toward a Cartesian target."""

from collections.abc import Callable

import numpy as np


def damped_step(
    jacobian: np.ndarray,
    error: np.ndarray,
    damping: float,
    singular: float,
    max_step: float,
    locked: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """The joint step that moves the tool by ``error`` in damped least squares, no joint farther than ``max_step``.

    The damping is ``damping**2`` at a singular pose, and falls to zero as the smallest singular value of ``jacobian``
    comes up to ``singular``. ``locked`` gives, from the free step, the joints that must stay: the other joints take
    their share of the step.
    """
    smallest = float(np.linalg.svd(jacobian, compute_uv=False)[-1])
    factor = damping**2 * max(0.0, 1.0 - (smallest / singular) ** 2)
    step = _solve(jacobian, error, factor)
    stay = None if locked is None else locked(step)
    if stay is not None and stay.any():
        step = _solve(jacobian * ~stay, error, max(factor, 1e-6))
        step[stay] = 0.0
    return step * min(1.0, max_step / max(float(np.max(np.abs(step))), 1e-12))


def _solve(jacobian: np.ndarray, error: np.ndarray, factor: float) -> np.ndarray:
    return jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + factor * np.eye(len(error)), error)
