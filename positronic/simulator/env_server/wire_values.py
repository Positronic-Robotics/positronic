"""The values that every env server makes by one rule from a robot spec: the channels of an action, the arm fields of
an observation, the cameras, and the arm mounts of ``robot_meta``. It also holds the check of the layout of
``gt_state``.

This module must work in an isolated interpreter without positronic, so it imports only numpy and the flat modules
``protocol`` and ``spec`` of the env server.
"""

from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

if __package__:
    from positronic.simulator.env_server import protocol
    from positronic.simulator.robot_spec import spec as robot_spec
else:
    import protocol
    import spec as robot_spec


def check_channels(spec: robot_spec.DataSpec, action: Mapping[str, Any]) -> None:
    """Raise when ``action`` has a channel that no arm of ``spec`` has, or an arm command of a type that the kind of its
    channel does not take."""
    arms = list(robot_spec.arm_channels(spec))
    channels = {channel for arm in arms for channel in (arm.command, arm.grip)}
    if unknown := sorted(set(action) - channels):
        raise ValueError(f'this robot has no channels {unknown}; its channels are {sorted(channels)}')
    for arm in arms:
        if (command := action.get(arm.command)) is None:
            continue
        kind = spec.commands[arm.command].kind
        if (refusal := robot_spec.command_type_refusal(kind, command[protocol.COMMAND_TYPE])) is not None:
            raise ValueError(f'{arm.command}: {refusal}')


class ArmReading(NamedTuple):
    """What a server reads of one arm: the joints and their velocities, the pose of the ``site`` in the rig's world
    frame (position in metres, quaternion wxyz), and the grip. The grip is None for an arm with no grip command."""

    q: ArrayLike
    dq: ArrayLike
    pos: ArrayLike
    quat: ArrayLike
    grip: float | None


def arm_fields(spec: robot_spec.DataSpec, readings: Mapping[str, ArmReading]) -> dict[str, Any]:
    """The arm fields of one observation, from the reading of each arm of ``spec`` by its name in ``arms``. Only an arm
    with a grip command has a grip field."""
    fields: dict[str, Any] = {}
    grips = robot_spec.grip_arms(spec)
    for arm in robot_spec.arm_channels(spec):
        reading = readings[arm.name]
        fields.update({
            protocol.arm_channel(protocol.OBS_JOINT_POS, arm.channel_arm): np.asarray(reading.q, dtype=np.float32),
            protocol.arm_channel(protocol.OBS_JOINT_VEL, arm.channel_arm): np.asarray(reading.dq, dtype=np.float32),
            protocol.arm_channel(protocol.OBS_EEF_POS, arm.channel_arm): np.asarray(reading.pos, dtype=np.float32),
            protocol.arm_channel(protocol.OBS_EEF_QUAT, arm.channel_arm): np.asarray(reading.quat, dtype=np.float32),
        })
        if arm.channel_arm in grips:
            if reading.grip is None:
                raise ValueError(f'the arm {arm.name!r} has a grip command, but its reading has no grip')
            fields[protocol.arm_channel(protocol.OBS_GRIP, arm.channel_arm)] = float(reading.grip)
    return fields


def cameras(spec: robot_spec.DataSpec, camera_set: str | None) -> dict[str, robot_spec.Camera]:
    """The cameras of ``camera_set``, an entry of the spec's ``camera_sets``, by key. None gives every camera."""
    if camera_set is None:
        return dict(spec.cameras)
    if camera_set not in spec.camera_sets:
        raise ValueError(f'the spec has the camera sets {sorted(spec.camera_sets)}, not {camera_set!r}')
    return {key: spec.cameras[key] for key in spec.camera_sets[camera_set]}


def robot_meta(spec: robot_spec.DataSpec) -> dict[str, Any]:
    """The ``robot_meta`` of a reset: the mount of each arm in the rig's world frame."""
    mounts = {}
    for arm in robot_spec.arm_channels(spec):
        signal = protocol.arm_channel(protocol.ROBOT_STATE, arm.channel_arm)
        mount = np.add(spec.root_in_rig_world, spec.arms[arm.name].mount)
        mounts[signal + protocol.JOINTS_SUFFIX] = [float(value) for value in mount]
    return {protocol.MOUNTS: mounts}


def gt_state_problems(state: dict[str, Any], objects: Iterable[str], *, reset: bool) -> list[str]:
    """What is wrong with the ``protocol.GT_STATE`` entry ``state`` of a scene that has ``objects``.

    Each object has a float32 pose of shape (7,) with a unit quaternion, and a bool contact. Each other key is a bool
    progress. On the frame of a reset, no object touches the gripper and no progress is done.
    """
    state, problems = dict(state), []
    for name in objects:
        pose = state.pop(protocol.object_key(name, protocol.GT_STATE_POSE), None)
        if pose is None:
            problems.append(f'{name}: no pose')
        elif not (isinstance(pose, np.ndarray) and pose.dtype == np.float32 and pose.shape == (7,)):
            problems.append(f'{name}: the pose is {pose!r}, not a float32 array of shape (7,)')
        elif abs(float(np.linalg.norm(pose[3:])) - 1.0) > 1e-3:
            problems.append(f'{name}: the quaternion {pose[3:]} is not a unit quaternion')
        contact = state.pop(protocol.object_key(name, protocol.GT_STATE_GRIPPER_CONTACT), None)
        if contact is None:
            problems.append(f'{name}: no gripper contact')
        elif not isinstance(contact, bool):
            problems.append(f'{name}: the gripper contact is {contact!r}, not a bool')
        elif reset and contact:
            problems.append(f'{name} touches the gripper on the frame of a reset')
    for key, done in state.items():
        if not key.startswith(f'.{protocol.GT_STATE_PROGRESS}.'):
            problems.append(f'{key} is not the key of an object or of a progress')
        elif not isinstance(done, bool):
            problems.append(f'{key}: the progress is {done!r}, not a bool')
        elif reset and done:
            problems.append(f'{key} is done on the frame of a reset')
    return problems
