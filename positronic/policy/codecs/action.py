from collections.abc import Mapping
from dataclasses import replace
from typing import Any, TypeVar

import numpy as np
from eval_vocabulary.timeline import recording_timeline
from positronic_model_server.spec import ARGS, NAME, VERSION

from positronic import geom, keys
from positronic.dataset import transforms
from positronic.dataset.episode import Episode
from positronic.dataset.signal import Signal
from positronic.dataset.transforms.episode import Derive, Group, Identity
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm.ik import ik_joints_from_episode
from positronic.policy.base import FieldUse

from .base import Codec, CommandsPathCodec
from .metadata import ACTION, LEROBOT_FEATURES, lerobot_action

RotRep = geom.Rotation.Representation
_Command = TypeVar('_Command')


class SplitActionChunk(Codec):
    """Split prediction arrays along their first, shared time axis into action records.

    Every field must be an array with at least one dimension and the same number of timesteps.
    A zero-length time axis produces no records. Trailing dimensions and dtypes are preserved.
    Observations and training columns pass through unchanged.
    """

    WIRE_NAME = 'split_action_chunk'

    def encode(self, data: dict) -> dict:
        return data

    def field_use(self, field: str) -> FieldUse:
        return FieldUse.FORWARDED

    def decode(self, data: Any) -> list[dict[str, Any]]:
        if not isinstance(data, Mapping) or not data:
            raise ValueError('An action chunk must be a non-empty mapping of prediction arrays')
        for name, value in data.items():
            if not isinstance(name, str) or not isinstance(value, np.ndarray) or value.ndim < 1:
                raise ValueError('Action chunk fields must have string names and arrays with a time axis')
        horizons = {len(value) for value in data.values()}
        if len(horizons) != 1:
            raise ValueError('Prediction fields must share one horizon')
        return [{name: value[index] for name, value in data.items()} for index in range(horizons.pop())]

    @property
    def training_encoder(self):
        return Identity()

    def to_spec(self):
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION}


def _command(values: Mapping[str, Any], channel: str, kind: type[_Command], description: str) -> _Command:
    target = values[channel]
    if not isinstance(target, kind):
        raise ValueError(f'{channel} must hold {description}')
    return target


def _joint_targets(values: Mapping[str, Any], channel: str, num_joints: int) -> np.ndarray:
    target = _command(values, channel, command.JointPosition, 'absolute joint targets')
    return np.asarray(target.positions, dtype=np.float32).reshape(num_joints)


def _with_grip(vector: np.ndarray, values: Mapping[str, Any]) -> np.ndarray:
    return np.concatenate([
        np.asarray(vector, dtype=np.float32),
        np.asarray([values[keys.TARGET_GRIP]], dtype=np.float32),
    ])


class JointPositionAction(CommandsPathCodec):
    """Convert named joint and grip predictions to and from absolute robot commands."""

    WIRE_NAME = 'joint_position_action'

    def __init__(
        self, joints_key: str, grip_key: str, num_joints: int = 7, *, commands_path: tuple[str | int, ...] | None = None
    ):
        super().__init__(commands_path)
        self._joints_key = joints_key
        self._grip_key = grip_key
        self._num_joints = num_joints

    def _encode_command(self, values: Mapping[str, Any]) -> dict[str, np.ndarray]:
        return {
            self._joints_key: _joint_targets(values, keys.ROBOT_COMMAND, self._num_joints),
            self._grip_key: np.asarray([values[keys.TARGET_GRIP]], dtype=np.float32),
        }

    def _decode_single(self, data: dict) -> dict:
        if not data:
            return {}
        return {
            keys.ROBOT_COMMAND: command.JointPosition(
                positions=np.asarray(data[self._joints_key]).reshape(self._num_joints)
            ),
            keys.TARGET_GRIP: np.asarray(data[self._grip_key]).item(),
        }

    def to_spec(self):
        args = {
            'joints_key': self._joints_key,
            'grip_key': self._grip_key,
            'num_joints': self._num_joints,
            **self._commands_path_args(),
        }
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: args}


class CartesianDeltaAction(CommandsPathCodec):
    """Decode ``[translation(3), rotation, grip(1)]`` into a Cartesian delta and absolute grip.

    ``rotation_rep`` selects the rotation format; the default is a rotation vector.
    Translation is in metres, angles in radians, and grip in ``[0, 1]`` closure units.
    The driver applies each delta to its live pose; decoding does not integrate a chunk.
    """

    WIRE_NAME = 'cartesian_delta_action'

    def __init__(
        self,
        *,
        action_key: str = ACTION,
        rotation_rep: str = RotRep.ROTVEC.value,
        commands_path: tuple[str | int, ...] | None = None,
    ):
        super().__init__(commands_path)
        self._action_key = action_key
        self._rotation_rep = RotRep(rotation_rep)

    def _encode_command(self, values: Mapping[str, Any]) -> dict[str, np.ndarray]:
        target = _command(values, keys.ROBOT_COMMAND, command.CartesianDelta, 'Cartesian deltas')
        return {self._action_key: _with_grip(target.delta.as_vector(self._rotation_rep), values)}

    def _decode_single(self, data: dict) -> dict:
        if not data:
            return {}
        action = np.asarray(data[self._action_key])
        expected = 4 + self._rotation_rep.size
        if action.shape != (expected,):
            raise ValueError(f'Cartesian delta action must have shape ({expected},), got {action.shape}')
        delta = geom.Transform3D.from_vector(action[:-1], self._rotation_rep)
        return {keys.ROBOT_COMMAND: command.CartesianDelta(delta=delta), keys.TARGET_GRIP: float(action[-1])}

    def to_spec(self):
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {
                'action_key': self._action_key,
                'rotation_rep': self._rotation_rep.value,
                **self._commands_path_args(),
            },
        }


class AbsolutePositionAction(CommandsPathCodec):
    WIRE_NAME = 'absolute_position_action'

    def __init__(
        self,
        tgt_ee_pose_key: str,
        tgt_grip_key: str,
        rotation_rep: RotRep | str = RotRep.QUAT,
        *,
        commands_path: tuple[str | int, ...] | None = None,
    ):
        super().__init__(commands_path)
        self.rot_rep = RotRep(rotation_rep)
        self.tgt_ee_pose_key = tgt_ee_pose_key
        self.tgt_grip_key = tgt_grip_key

        ee_dim = self.rot_rep.size + 3
        self._training_meta = {LEROBOT_FEATURES: {ACTION: lerobot_action(ee_dim + 1)}}

    def _encode_command(self, values: Mapping[str, Any]) -> dict[str, np.ndarray]:
        target = _command(values, keys.ROBOT_COMMAND, command.CartesianPosition, 'absolute Cartesian targets')
        return {ACTION: _with_grip(target.pose.as_vector(self.rot_rep), values)}

    def _decode_single(self, data: dict) -> dict:
        if not data:
            return {}
        action_vector = data[ACTION]
        target_pose = geom.Transform3D.from_vector(action_vector[:-1], self.rot_rep)
        target_grip = action_vector[-1].item()
        return {keys.ROBOT_COMMAND: command.CartesianPosition(pose=target_pose), keys.TARGET_GRIP: target_grip}

    def _encode_episode(self, episode: Episode) -> Signal[np.ndarray]:
        pose = episode[self.tgt_ee_pose_key]
        pose = transforms.recode_transform(RotRep.QUAT, self.rot_rep, pose)
        grip = episode[self.tgt_grip_key]
        timeline = recording_timeline(pose.timelines + grip.timelines)
        return transforms.concat(pose, grip, dtype=np.float32, timelines=(timeline,))

    @property
    def training_encoder(self):
        return Derive(meta=self._training_meta, **{ACTION: self._encode_episode})

    def to_spec(self):
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {
                'tgt_ee_pose_key': self.tgt_ee_pose_key,
                'tgt_grip_key': self.tgt_grip_key,
                'rotation_rep': self.rot_rep.value,
                **self._commands_path_args(),
            },
        }


class AbsoluteJointsAction(CommandsPathCodec):
    WIRE_NAME = 'absolute_joints_action'

    def __init__(
        self,
        tgt_joints_key: str,
        tgt_grip_key: str,
        num_joints: int = 7,
        *,
        commands_path: tuple[str | int, ...] | None = None,
    ):
        super().__init__(commands_path)
        self.tgt_joints_key = tgt_joints_key
        self.tgt_grip_key = tgt_grip_key
        self.num_joints = num_joints

        self._training_meta = {LEROBOT_FEATURES: {ACTION: lerobot_action(num_joints + 1)}}

    def _encode_command(self, values: Mapping[str, Any]) -> dict[str, np.ndarray]:
        return {ACTION: _with_grip(_joint_targets(values, keys.ROBOT_COMMAND, self.num_joints), values)}

    def _decode_single(self, data: dict) -> dict:
        if not data:
            return {}
        action_vector = data[ACTION]
        if action_vector.shape[-1] != self.num_joints + 1:
            raise ValueError(f'Expected action vector of size {self.num_joints + 1}, got {action_vector.shape[-1]}')

        joint_positions = action_vector[: self.num_joints]
        target_grip = action_vector[-1].item()
        return {keys.ROBOT_COMMAND: command.JointPosition(positions=joint_positions), keys.TARGET_GRIP: target_grip}

    def _encode_episode(self, episode: Episode) -> Signal[np.ndarray]:
        joints, grip = episode[self.tgt_joints_key], episode[self.tgt_grip_key]
        timeline = recording_timeline(joints.timelines + grip.timelines)
        return transforms.concat(joints, grip, dtype=np.float32, timelines=(timeline,))

    @property
    def training_encoder(self):
        return Derive(meta=self._training_meta, **{ACTION: self._encode_episode})

    def to_spec(self):
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {
                'tgt_joints_key': self.tgt_joints_key,
                'tgt_grip_key': self.tgt_grip_key,
                'num_joints': self.num_joints,
                **self._commands_path_args(),
            },
        }


class BimanualJointsAction(CommandsPathCodec):
    """Converts a two-arm action to and from one ``JointPosition`` and one grip target per arm.

    Per arm, the action holds ``num_joints`` joints and then the grip, left arm first. The grip passes through, so a
    model that predicts a gripper width composes ``FlipGrip(arms=...)``.
    """

    WIRE_NAME = 'bimanual_joints_action'

    def __init__(self, num_joints: int = 6, *, commands_path: tuple[str | int, ...] | None = None):
        super().__init__(commands_path)
        self.num_joints = num_joints

    def _encode_command(self, values: Mapping[str, Any]) -> dict[str, np.ndarray]:
        parts = []
        for arm in keys.BIMANUAL_ARMS:
            parts.append(_joint_targets(values, keys.arm_channel(keys.ROBOT_COMMAND, arm), self.num_joints))
            parts.append(np.asarray([values[keys.arm_channel(keys.TARGET_GRIP, arm)]], dtype=np.float32))
        return {ACTION: np.concatenate(parts)}

    def _decode_single(self, data: dict) -> dict:
        if not data:
            return {}
        vector = np.asarray(data[ACTION], dtype=np.float64)
        width = self.num_joints + 1
        if vector.shape[-1] != width * len(keys.BIMANUAL_ARMS):
            raise ValueError(f'Expected a {width * len(keys.BIMANUAL_ARMS)}-D action, got {vector.shape[-1]}')
        out: dict[str, Any] = {}
        for i, arm in enumerate(keys.BIMANUAL_ARMS):
            arm_vector = vector[i * width : (i + 1) * width]
            out[keys.arm_channel(keys.ROBOT_COMMAND, arm)] = command.JointPosition(positions=arm_vector[:-1])
            out[keys.arm_channel(keys.TARGET_GRIP, arm)] = float(arm_vector[-1])
        return out

    def to_spec(self):
        args = {'num_joints': self.num_joints, **self._commands_path_args()}
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: args}


class BimanualCartesianAction(CommandsPathCodec):
    """Converts a two-arm action to and from one ``CartesianPosition`` and one grip target per arm.

    Per arm, the action holds the pose as xyz and a wxyz quaternion, and then the grip, left arm first. For training,
    it makes the action from the commanded pose and the target grip of each arm.
    """

    WIRE_NAME = 'bimanual_cartesian_action'
    # The values of each arm: the translation, the quaternion and the grip.
    ARM_WIDTH = 3 + RotRep.QUAT.size + 1

    def __init__(self, *, commands_path: tuple[str | int, ...] | None = None):
        super().__init__(commands_path)
        self._training_meta = {LEROBOT_FEATURES: {ACTION: lerobot_action(self.ARM_WIDTH * len(keys.BIMANUAL_ARMS))}}

    def _encode_command(self, values: Mapping[str, Any]) -> dict[str, np.ndarray]:
        parts = []
        for arm in keys.BIMANUAL_ARMS:
            channel = keys.arm_channel(keys.ROBOT_COMMAND, arm)
            target = _command(values, channel, command.CartesianPosition, 'absolute Cartesian targets')
            parts.append(np.asarray(target.pose.as_vector(RotRep.QUAT), dtype=np.float32))
            parts.append(np.asarray([values[keys.arm_channel(keys.TARGET_GRIP, arm)]], dtype=np.float32))
        return {ACTION: np.concatenate(parts)}

    def _decode_single(self, data: dict) -> dict:
        if not data:
            return {}
        vector = np.asarray(data[ACTION], dtype=np.float64)
        width = self.ARM_WIDTH
        if vector.shape != (width * len(keys.BIMANUAL_ARMS),):
            raise ValueError(f'Expected a {width * len(keys.BIMANUAL_ARMS)}-D action, got shape {vector.shape}')
        out: dict[str, Any] = {}
        for i, arm in enumerate(keys.BIMANUAL_ARMS):
            arm_vector = vector[i * width : (i + 1) * width]
            pose = geom.Transform3D.from_vector(arm_vector[:-1], RotRep.QUAT)
            out[keys.arm_channel(keys.ROBOT_COMMAND, arm)] = command.CartesianPosition(pose=pose)
            out[keys.arm_channel(keys.TARGET_GRIP, arm)] = float(arm_vector[-1])
        return out

    def _encode_episode(self, episode: Episode) -> Signal[np.ndarray]:
        parts = []
        for arm in keys.BIMANUAL_ARMS:
            parts.append(episode[f'{keys.arm_channel(keys.ROBOT_COMMAND, arm)}{keys.POSE_SUFFIX}'])
            parts.append(episode[keys.arm_channel(keys.TARGET_GRIP, arm)])
        timeline = recording_timeline(tuple(name for part in parts for name in part.timelines))
        return transforms.concat(*parts, dtype=np.float32, timelines=(timeline,))

    @property
    def training_encoder(self):
        return Derive(meta=self._training_meta, **{ACTION: self._encode_episode})

    def to_spec(self):
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: self._commands_path_args()}


class IKJointsAction(Codec):
    """Signal-level codec that replaces EE pose targets with joint targets via IK.

    Training: replaces ``tgt_ee_pose_key`` with ``tgt_joints_key`` in the episode.
    Inference: pass-through.
    Compose with AbsoluteJointsAction for inference decoding.
    """

    def __init__(
        self,
        solver_cls,
        *,
        tgt_ee_pose_key=keys.TARGET_EE_POSE,
        current_q_key=keys.JOINTS,
        tgt_joints_key=keys.TARGET_JOINTS,
    ):
        self.solver_cls = solver_cls
        self.tgt_ee_pose_key = tgt_ee_pose_key
        self.current_q_key = current_q_key
        self.tgt_joints_key = tgt_joints_key

    def encode(self, data):
        return data

    def _decode_single(self, data: dict) -> dict:
        return data

    def _derive_joints(self, episode: Episode):
        return ik_joints_from_episode(episode, self.solver_cls, self.tgt_ee_pose_key, self.current_q_key)

    @property
    def training_encoder(self):
        return Group(
            Derive(meta=None, **{self.tgt_joints_key: self._derive_joints}), Identity(remove=[self.tgt_ee_pose_key])
        )


class JointDeltaAction(CommandsPathCodec):
    """DROID-style joint-delta action decoder (inference only).

    Scales the model's per-step joint velocities (clipped to ``[-1, 1]``) by ``MAX_JOINT_DELTA``
    into a ``JointDelta`` command; the driver integrates each delta onto the live measured joints.
    """

    WIRE_NAME = 'joint_delta_action'

    # General DROID form scales each normalized velocity by its own per-joint delta limit, then
    # renorms the velocity vector so no joint exceeds its limit:
    #     RELATIVE_MAX_JOIN_DELTA = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    #     MAX_JOINT_DELTA = RELATIVE_MAX_JOIN_DELTA.max()
    #     MAX_JOINT_VEL = RELATIVE_MAX_JOIN_DELTA / MAX_JOINT_DELTA
    #     max_vel_norm = (np.abs(velocities) / MAX_JOINT_VEL).max()
    #     if max_vel_norm > 1.0:
    #         velocities = velocities / max_vel_norm
    # All seven limits are equal, so MAX_JOINT_VEL is all ones and, on the [-1, 1]-clipped
    # velocities, max_vel_norm <= 1 — the renorm never fires and the scaling collapses to one
    # multiply by the scalar below.
    MAX_JOINT_DELTA = 0.2

    def __init__(self, num_joints: int = 7, *, commands_path: tuple[str | int, ...] | None = None):
        super().__init__(commands_path)
        self.num_joints = num_joints

    def _encode_command(self, values: Mapping[str, Any]) -> dict[str, np.ndarray]:
        target = _command(values, keys.ROBOT_COMMAND, command.JointDelta, 'joint deltas')
        velocities = np.asarray(target.velocities, dtype=np.float32).reshape(self.num_joints)
        return {ACTION: _with_grip(velocities / self.MAX_JOINT_DELTA, values)}

    def _decode_single(self, data: dict) -> dict:
        if not data:
            return {}
        action_vector = data[ACTION]
        if action_vector.shape[-1] != self.num_joints + 1:
            raise ValueError(f'Expected action vector of size {self.num_joints + 1}, got {action_vector.shape[-1]}')

        action_vector = action_vector.clip(-1.0, 1.0)
        velocities = action_vector[: self.num_joints] * self.MAX_JOINT_DELTA
        grip = 1.0 if action_vector[self.num_joints].item() > 0.5 else 0.0
        return {keys.ROBOT_COMMAND: command.JointDelta(velocities=velocities), keys.TARGET_GRIP: grip}

    def to_spec(self):
        args = {'num_joints': self.num_joints, **self._commands_path_args()}
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: args}


class SetControlMode(Codec):
    """Sets the control mode a chunk executes under on every robot command it carries (inference only).

    Composes left of an action decoder (``SetControlMode(mode) | action``).
    """

    WIRE_NAME = 'set_control_mode'

    def __init__(self, mode: command.ControlModeType | dict[str, Any]):
        parsed = command.from_wire(mode) if isinstance(mode, dict) else mode
        if not isinstance(parsed, command.ControlModeType):
            raise ValueError('Expected an arm control mode')
        self._mode = parsed

    def encode(self, data):
        return data

    def field_use(self, field: str) -> FieldUse:
        return FieldUse.FORWARDED

    def _decode_single(self, data: dict) -> dict:
        # The command family also holds the pose/joint vectors a recording unfolds into, so what carries a
        # mode is decided by type rather than by name.
        stamped = {
            key: replace(cmd, mode=self._mode)
            for key, cmd in data.items()
            if keys.is_robot_command(key) and isinstance(cmd, command.CommandType)
        }
        return {**data, **stamped} if stamped else data

    def to_spec(self):
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: {'mode': command.to_wire(self._mode)}}
