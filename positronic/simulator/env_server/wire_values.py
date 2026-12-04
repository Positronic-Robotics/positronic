"""The values that every env server makes by one rule from a robot spec: the channels of an action, the arm fields of
an observation, the cameras, the fixed cameras and the extras that the cameras send each step, the camera pose, a depth
in millimetres, and the arm mounts and camera intrinsics of ``robot_meta``. It also holds the check of the layout of
``gt_state``.

This module must work in an isolated interpreter without positronic, so it imports only numpy and the flat modules
``protocol`` and ``spec`` of the env server.
"""

from collections.abc import Collection, Iterable, Mapping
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
    """Raise when ``action`` has a channel that ``spec`` gives no command for, such as the grip of an arm with no grip,
    or an arm command of a type that the kind of its channel does not take."""
    if unknown := sorted(set(action) - set(spec.commands)):
        raise ValueError(f'this robot has no channels {unknown}; its channels are {sorted(spec.commands)}')
    for arm in robot_spec.arm_channels(spec):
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


def camera_set_name(camera_set: str | None) -> str:
    """How a message names ``camera_set``. None is every camera."""
    return 'every camera' if camera_set is None else f'the camera set {camera_set!r}'


def fixed_cameras(
    spec: robot_spec.DataSpec, engine: robot_spec.Engine, camera_set: str | None, fixed_links: Collection[str]
) -> list[str]:
    """The image keys of the cameras of ``camera_set`` whose ``parent`` for ``engine`` is in ``fixed_links``, the bodies
    that do not move in the scene. The pose of such a camera is constant in the rig's world frame."""
    served = cameras(spec, camera_set).values()
    return [camera.wire for camera in served if robot_spec.engine_value(camera.parent, engine) in fixed_links]


def camera_extras(
    spec: robot_spec.DataSpec, engine: robot_spec.Engine, camera_set: str | None, fixed_links: Collection[str]
) -> list[str]:
    """The keys that the cameras of ``camera_set`` can send each step: the depth of each camera, and the pose of each
    camera that is not fixed."""
    fixed = fixed_cameras(spec, engine, camera_set, fixed_links)
    wires = [camera.wire for camera in cameras(spec, camera_set).values()]
    depths = [wire + protocol.DEPTH_SUFFIX for wire in wires]
    return sorted([*depths, *(wire + protocol.POSE_SUFFIX for wire in wires if wire not in fixed)])


def check_extras(
    spec: robot_spec.DataSpec,
    engine: robot_spec.Engine,
    camera_set: str | None,
    fixed_links: Collection[str],
    extras: Iterable[str],
) -> None:
    """Raise when a key of ``extras`` is not in ``camera_extras``. The message names the descriptor of ``engine``."""
    sent = camera_extras(spec, engine, camera_set, fixed_links)
    if unknown := sorted(set(extras) - set(sent)):
        descriptor = robot_spec.engine_value(spec.descriptor, engine)
        raise ValueError(
            f'{camera_set_name(camera_set)} of {descriptor} sends no {unknown} each step; its cameras send {sent} each '
            'step, and robot_meta holds the intrinsics of each camera and the pose of each fixed camera'
        )


def camera_pose(quat_wxyz: ArrayLike, position: ArrayLike) -> np.ndarray:
    """The pose of a camera on the wire, from the rotation of its spec axes and its position in the rig's world frame:
    float64 [tx, ty, tz, qw, qx, qy, qz] from the camera frame (x right, y down, z forward) to the rig's world frame."""
    # A camera in the spec, in MuJoCo and in Isaac's ``opengl`` convention looks along -z with y up. So the wire axes
    # are the spec axes turned 180 degrees about their own x axis: (w, x, y, z) * (0, 1, 0, 0) = (-x, w, z, -y).
    w, x, y, z = np.asarray(quat_wxyz, dtype=np.float64)
    return np.concatenate([np.asarray(position, dtype=np.float64), [-x, w, z, -y]])


_MAX_DEPTH_MM = np.iinfo(np.uint16).max


def depth_mm(depth_m: Any, far_m: float) -> np.ndarray:
    """A depth image in metres as millimetres in uint16, ``(height, width)``.

    A pixel with no surface is 0, as on a real depth camera: its depth is not finite, not above 0, or at or past the far
    plane ``far_m``. A pixel past the range of uint16 is 0 too.
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    with np.errstate(invalid='ignore'):
        mm = np.round(depth * 1000.0)
        mm[~np.isfinite(mm) | (mm <= 0) | (depth >= far_m) | (mm > _MAX_DEPTH_MM)] = 0
    return mm.astype(np.uint16)


def robot_meta(spec: robot_spec.DataSpec, camera_set: str | None) -> dict[str, Any]:
    """The ``robot_meta`` of a reset that a spec gives: the mount of each arm in the rig's world frame, and the
    intrinsics of each camera of ``camera_set``. The server adds the pose of each fixed camera."""
    mounts = {}
    for arm in robot_spec.arm_channels(spec):
        signal = protocol.arm_channel(protocol.ROBOT_STATE, arm.channel_arm)
        mount = np.add(spec.root_in_rig_world, spec.arms[arm.name].mount)
        mounts[signal + protocol.JOINTS_SUFFIX] = [float(value) for value in mount]
    served = cameras(spec, camera_set).values()
    return {
        protocol.MOUNTS: mounts,
        **{camera.wire + protocol.INTRINSICS_SUFFIX: camera.intrinsics.model_dump() for camera in served},
    }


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
