"""The wire command of one arm as absolute joint targets, for an environment server to apply.

This module must work in an isolated interpreter without Positronic installed.
"""

import math
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

if __package__:
    from positronic.simulator.env_server import protocol
else:
    import protocol


def unpack_wire_pose(vector: Any) -> tuple[np.ndarray, np.ndarray]:
    """Translation and rotation matrix from a wire pose ``[t(3), R(9) row-major]``."""
    vec = np.asarray(vector, dtype=np.float64).reshape(-1)
    if vec.shape[0] != 12:
        raise ValueError(f'wire pose must be [t(3), R(9)], got {vec.shape[0]} values')
    return vec[:3].copy(), vec[3:].reshape(3, 3).copy()


def compose_reference_delta(
    cur_pos: Any, cur_rot: Any, delta_pos: Any, delta_rot: Any
) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(cur_pos, dtype=np.float64).reshape(3) + np.asarray(delta_pos, dtype=np.float64).reshape(3),
        np.asarray(delta_rot, dtype=np.float64).reshape(3, 3) @ np.asarray(cur_rot, dtype=np.float64).reshape(3, 3),
    )


def applied_grip(grip: Any, last: float) -> float:
    """The grip an env applies for the wire ``grip``: the wire grip if it is finite, else ``last``."""
    grip = float(grip)
    return grip if math.isfinite(grip) else float(last)


class ArmTargets(NamedTuple):
    """The absolute joint targets of one arm, and why the env refused its command; ``refusal`` is None for an applied
    command."""

    q: np.ndarray
    refusal: str | None


class Refused(Exception):
    """A command that the env does not apply; the message is the reason."""


def _joint_values(values: Any, joints: int) -> np.ndarray:
    q = np.asarray(values, dtype=np.float32).reshape(-1)
    if q.size != joints:
        raise Refused(f'width {q.size} for {joints} joints')
    if not np.isfinite(q).all():
        raise Refused('a value is not finite')
    return q


def _wire_pose(vector: Any) -> tuple[np.ndarray, np.ndarray]:
    pos, rot = unpack_wire_pose(vector)
    if not (np.isfinite(pos).all() and np.isfinite(rot).all()):
        raise Refused('a value is not finite')
    return pos, rot


def pose_target(command: dict[str, Any], read_eef: Callable[[], tuple[Any, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """The absolute target pose of one arm's Cartesian or Cartesian-delta wire command, as a position and a rotation
    matrix in the frame the env measures.

    Raises ``Refused`` for a value that is not finite, and ``ValueError`` for a pose that is not 12 values. Only a
    Cartesian delta calls ``read_eef``.
    """
    match command[protocol.COMMAND_TYPE]:
        case protocol.CARTESIAN:
            return _wire_pose(command[protocol.COMMAND_POSE])
        case protocol.CARTESIAN_DELTA:
            delta_pos, delta_rot = _wire_pose(command[protocol.COMMAND_DELTA])
            return compose_reference_delta(*read_eef(), delta_pos, delta_rot)
        case other:
            raise ValueError(f'{other!r} is not a Cartesian command type')


def _solved(q: Any, joints: int) -> np.ndarray:
    if q is None:
        raise Refused('no IK solution')
    return _joint_values(q, joints)


def refusal(command: dict[str, Any], joints: int) -> str | None:
    """Why an env does not apply the wire ``command`` to an arm of ``joints`` joints; None for a command it can apply.

    The env refuses a target or a joint delta of the wrong width, and a value that is not finite, also in a pose. A
    command type that is not canonical and a pose that is not 12 values raise ``ValueError``.
    """
    try:
        match command[protocol.COMMAND_TYPE]:
            case protocol.JOINT_POS:
                _joint_values(command[protocol.COMMAND_JOINT_POS], joints)
            case protocol.JOINT_DELTA:
                _joint_values(command[protocol.COMMAND_JOINT_DELTA], joints)
            case protocol.HOLD:
                pass
            case protocol.CARTESIAN:
                _wire_pose(command[protocol.COMMAND_POSE])
            case protocol.CARTESIAN_DELTA:
                _wire_pose(command[protocol.COMMAND_DELTA])
            case other:
                raise ValueError(
                    f'{other!r} is not a canonical command type; the contract is '
                    f'{list(protocol.CANONICAL_COMMAND_TYPES)}'
                )
    except Refused as refused:
        return str(refused)
    return None


def arm_targets(
    command: dict[str, Any],
    measured_q: Any,
    *,
    ik: Callable[[np.ndarray, np.ndarray], Any],
    read_eef: Callable[[], tuple[Any, Any]],
) -> ArmTargets:
    """The absolute joint targets of one arm's wire command, or the measured joints for a command that the env refuses.

    The env refuses what ``refusal`` names, and a pose that ``ik`` cannot solve. ``ik`` and ``read_eef`` use poses in
    the frame the env measures; only a Cartesian delta calls ``read_eef``.
    """
    measured = np.asarray(measured_q, dtype=np.float32).reshape(-1)
    if (reason := refusal(command, measured.size)) is not None:
        return ArmTargets(measured, reason)
    kind = command[protocol.COMMAND_TYPE]
    try:
        match kind:
            case protocol.JOINT_POS:
                q = _joint_values(command[protocol.COMMAND_JOINT_POS], measured.size)
            case protocol.JOINT_DELTA:
                q = measured + _joint_values(command[protocol.COMMAND_JOINT_DELTA], measured.size)
            case protocol.CARTESIAN | protocol.CARTESIAN_DELTA:
                q = _solved(ik(*pose_target(command, read_eef)), measured.size)
            case _:  # a hold: `refusal` raises on a type that is not canonical
                q = measured
    except Refused as unsolved:
        return ArmTargets(measured, str(unsolved))
    return ArmTargets(q, None)
