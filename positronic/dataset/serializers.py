from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

import pimm
from positronic import geom, keys
from positronic.drivers.camera import RIGHT_SIZE, CameraFrame
from positronic.drivers.roboarm import BoxSide, RobotStatus, Setpoint, State
from positronic.drivers.roboarm.command import (
    CartesianDelta,
    CartesianPosition,
    CommandType,
    ControlModeType,
    Impedance,
    JointDelta,
    JointPosition,
    PositionControl,
)

# Serializer contract for values:
# - Serializers are stateless: the output depends only on the input value.
# - Used by `DsWriterAgent.add_signal(name, serializer=None)` (recording) and the
#   Harness observation channels (policy input). In both cases `serializer=None`
#   passes the value through unchanged; a callable is invoked as serializer(value)
#   and can return:
#     * a transformed value -> recorded/keyed under the same name
#     * a dict mapping suffix -> value -> expands into multiple entries named name+suffix
#         - use "" (empty string) to keep the base name as-is
#         - any dict entry with value None is skipped
#     * None -> the sample is dropped
Serializer = Callable[[Any], Any | dict[str, Any]]


class Serializers:
    """Namespace of built-in, type-keyed serializers.

    Shared by the dataset writer (``agent.add_signal("ee_pose", Serializers.transform_3d)``)
    and the Harness observation assembly. Each method owns a domain type's split into the
    canonical ``name + suffix`` entries.
    """

    # TODO(#638): Expose native signals instead of declaring the possible serializer entries.
    ARM_STATE = (keys.STATUS_SUFFIX, keys.JOINTS_SUFFIX, keys.JOINT_VEL_SUFFIX, keys.EE_POSE_SUFFIX)
    GUARD = (
        keys.GUARD_BINDINGS_SUFFIX,
        keys.GUARD_SELF_BINDINGS_SUFFIX,
        keys.GUARD_DEEPEST_SUFFIX,
        keys.GUARD_COMMITTED_TARGET_SUFFIX,
    )
    SETPOINT = (keys.JOINTS_SUFFIX, keys.GRIP_SUFFIX, keys.FROM_SERVO_SUFFIX, keys.SPEED_SHARE_SUFFIX)

    @staticmethod
    def transform_3d(x: geom.Transform3D) -> np.ndarray:
        """Serialize a Transform3D into a 7D vector [tx, ty, tz, qw, qx, qy, qz]."""
        return x.as_vector(geom.Rotation.Representation.QUAT)

    @staticmethod
    def robot_state(state: State) -> dict[str, np.ndarray | RobotStatus | int | float | None]:
        entries: dict[str, np.ndarray | RobotStatus | int | float | None] = {
            keys.STATUS_SUFFIX: state.status,
            keys.JOINTS_SUFFIX: state.q,
            keys.JOINT_VEL_SUFFIX: state.dq,
            keys.EE_POSE_SUFFIX: Serializers.transform_3d(state.ee_pose),
            keys.EE_WRENCH_SUFFIX: state.ee_wrench,
        }
        if (guard := state.guard) is not None:
            entries |= {
                keys.GUARD_BINDINGS_SUFFIX: np.array([guard.bindings[side] for side in BoxSide], dtype=np.int64),
                keys.GUARD_SELF_BINDINGS_SUFFIX: guard.self_bindings,
                keys.GUARD_DEEPEST_SUFFIX: np.array([guard.deepest[side] for side in BoxSide]),
                keys.GUARD_COMMITTED_TARGET_SUFFIX: guard.committed_target,
            }
        if (brake := state.joint_brake) is not None:
            entries |= {
                keys.JOINT_BRAKE_TICKS_SUFFIX: brake.braked_ticks,
                keys.JOINT_BRAKE_CLAMPS_SUFFIX: brake.clamps,
                keys.JOINT_BRAKE_MARGIN_SUFFIX: brake.margin,
            }
        if (counts := state.fault_counts) is not None:
            entries[keys.FAULT_COUNTS_SUFFIX] = counts
        if (temperatures := state.motor_temperatures) is not None:
            entries |= {keys.MOTOR_TEMP_MOS_SUFFIX: temperatures.mos, keys.MOTOR_TEMP_ROTOR_SUFFIX: temperatures.rotor}
        if (effort := state.gripper_effort) is not None:
            entries[keys.GRIPPER_EFFORT_SUFFIX] = effort
        return entries

    @staticmethod
    def setpoint(setpoint: Setpoint) -> dict[str, np.ndarray | float | bool]:
        return {
            keys.JOINTS_SUFFIX: setpoint.q,
            keys.GRIP_SUFFIX: setpoint.grip,
            keys.FROM_SERVO_SUFFIX: setpoint.from_servo,
            keys.SPEED_SHARE_SUFFIX: setpoint.speed_share,
        }

    @staticmethod
    def _mode_entries(mode: ControlModeType) -> dict[str, np.ndarray | int]:
        match mode:
            case PositionControl(stiffness=None):
                return {f'{keys.CONTROL_MODE_SUFFIX}.position_control': 1}
            case PositionControl(stiffness=stiffness):
                return {f'{keys.CONTROL_MODE_SUFFIX}.position_control.stiffness': np.asarray(stiffness)}
            case Impedance(kq=kq, kqd=kqd, kx=kx, kxd=kxd, frame=frame):
                return {
                    f'{keys.CONTROL_MODE_SUFFIX}.impedance.kq': np.asarray(kq),
                    f'{keys.CONTROL_MODE_SUFFIX}.impedance.kqd': np.asarray(kqd),
                    f'{keys.CONTROL_MODE_SUFFIX}.impedance.kx': np.asarray(kx),
                    f'{keys.CONTROL_MODE_SUFFIX}.impedance.kxd': np.asarray(kxd),
                    keys.IMPEDANCE_FRAME_SUFFIX: Serializers.transform_3d(frame),
                }

    # TODO: a command writes only the entries its own form has, so a signal here is sparse — `.mode.*` has
    # samples at some commands and none at others. Which command a sample belongs to is then a timestamp
    # alignment against a signal every command writes, and a reader taking the last value as still standing
    # ascribes a pinned mode to commands that pinned none. A serializer cannot say which of its entries are
    # sparse, and nothing downstream asks.
    @staticmethod
    def robot_command(command: CommandType) -> dict[str, np.ndarray | int]:
        entries: dict[str, np.ndarray | int]
        match command:
            case CartesianPosition(pose):
                entries = {keys.POSE_SUFFIX: Serializers.transform_3d(pose)}
            case CartesianDelta(delta, frame):
                entries = {
                    keys.POSE_DELTA_SUFFIX: Serializers.transform_3d(delta),
                    keys.POSE_DELTA_FRAME_SUFFIX: Serializers.transform_3d(frame),
                }
            case JointPosition(positions):
                entries = {keys.JOINT_TARGETS_SUFFIX: positions}
            case JointDelta(delta):
                entries = {keys.JOINT_DELTAS_SUFFIX: delta}
        if command.mode is not None:
            entries.update(Serializers._mode_entries(command.mode))
        return entries

    @staticmethod
    def command(value: Any) -> Any:
        """Serialize the value of any command channel: a ``CommandType`` through ``robot_command``, else as is."""
        return Serializers.robot_command(value) if isinstance(value, CommandType) else value

    @staticmethod
    def camera_suffixes(meta: dict[str, Any]) -> tuple[str, ...]:
        """The primary image and any right view delivered in the same frame. Depth has its own port."""
        return ('', keys.output_suffix(keys.RIGHT_VIEW)) if meta.get(RIGHT_SIZE) is not None else ('',)

    @staticmethod
    def camera_images(data: pimm.shared_memory.NumpySMAdapter) -> np.ndarray | dict[str, np.ndarray]:
        """The image of a camera. A ``CameraFrame`` gives its primary output under the signal name, and each other
        output under the key of that output."""
        if isinstance(data, CameraFrame):
            return {'': data.array, **{keys.output_suffix(name): output for name, output in data.outputs.items()}}
        return data.array


def expand_suffixed(name: str, value: Any) -> Iterator[tuple[str, Any]]:
    """Unfold a value into ``(full_name, value)`` pairs: a dict expands into ``name + suffix``
    entries (``""`` keeps the base name), anything else yields ``(name, value)``."""
    if isinstance(value, dict):
        for suffix, v in value.items():
            yield name + suffix, v
    else:
        yield name, value
