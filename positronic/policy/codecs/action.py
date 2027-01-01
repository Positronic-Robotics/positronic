from collections.abc import Mapping
from dataclasses import replace
from typing import Any, TypeVar, overload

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
from positronic.policy.base import Capabilities, Obs, Signature
from positronic.policy.keys import RESERVED_FIELDS

from .base import Codec, CommandsPathCodec
from .metadata import ACTION, LEROBOT_FEATURES, lerobot_action

RotRep = geom.Rotation.Representation
_Command = TypeVar('_Command')


class SplitActionChunk(Codec):
    """Split prediction arrays along their first, shared time axis into action records.

    Every field must be an array with at least one dimension and the same number of timesteps.
    A missing prediction stays ``None``. A zero-length time axis produces an empty list.
    Trailing dimensions and dtypes are preserved.
    Observations and training columns pass through unchanged.
    """

    WIRE_NAME = 'split_action_chunk'

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return parent

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        return child

    def encode(self, data: Obs) -> Obs:
        return data

    @overload
    def decode(self, data: None) -> None: ...

    @overload
    def decode(self, data: Mapping[str, Any]) -> list[dict[str, Any]]: ...

    def decode(self, data: Any) -> list[dict[str, Any]] | None:
        if data is None:
            return None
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


def _command_channels(suffix: str | None) -> tuple[str, str]:
    return keys.arm_channel(keys.ROBOT_COMMAND, suffix), keys.arm_channel(keys.TARGET_GRIP, suffix)


def _channel_absent(values: Mapping[str, Any], suffix: str | None, *fields: str) -> bool:
    return suffix is not None and all(field not in values for field in fields)


def _suffix_args(suffix: str | None) -> dict[str, str]:
    return {} if suffix is None else {'channel_suffix': suffix}


def _with_grip(vector: np.ndarray, values: Mapping[str, Any], grip_key: str) -> np.ndarray:
    return np.concatenate([np.asarray(vector, dtype=np.float32), np.asarray([values[grip_key]], dtype=np.float32)])


def _finite(values: np.ndarray, what: str) -> np.ndarray:
    if not np.isfinite(values).all():
        raise ValueError(f'{what} must be finite, got {values}')
    return values


class JointPositionAction(CommandsPathCodec):
    """Convert named joint and grip predictions to and from absolute robot commands."""

    WIRE_NAME = 'joint_position_action'

    def __init__(
        self,
        joints_key: str,
        grip_key: str,
        num_joints: int = 7,
        *,
        channel_suffix: str | None = None,
        commands_path: tuple[str | int, ...] | None = None,
    ):
        super().__init__(commands_path)
        self._channel_suffix = channel_suffix
        self._command, self._grip = _command_channels(channel_suffix)
        self._joints_key = joints_key
        self._grip_key = grip_key
        self._num_joints = num_joints

    def _encode_command(self, values: Mapping[str, Any]) -> dict[str, np.ndarray]:
        if _channel_absent(values, self._channel_suffix, self._command, self._grip):
            return {}
        return {
            self._joints_key: _joint_targets(values, self._command, self._num_joints),
            self._grip_key: np.asarray([values[self._grip]], dtype=np.float32),
        }

    def _decode_single(self, data: dict) -> dict:
        if not data or _channel_absent(data, self._channel_suffix, self._joints_key, self._grip_key):
            return {}
        positions = _finite(np.asarray(data[self._joints_key]).reshape(self._num_joints), self._joints_key)
        grip = _finite(np.asarray(data[self._grip_key]).reshape(1), self._grip_key)
        return {self._command: command.JointPosition(positions=positions), self._grip: grip.item()}

    def to_spec(self):
        args = {
            'joints_key': self._joints_key,
            'grip_key': self._grip_key,
            'num_joints': self._num_joints,
            **_suffix_args(self._channel_suffix),
            **self._commands_path_args(),
        }
        return {NAME: self.WIRE_NAME, VERSION: self.WIRE_VERSION, ARGS: args}


class CartesianDeltaAction(CommandsPathCodec):
    """Decode ``[translation(3), rotation, grip(1)]`` into a Cartesian delta and absolute grip.

    ``rotation_rep`` selects the rotation format; the default is a rotation vector.
    Translation is in metres, angles in radians, and grip in ``[0, 1]`` closure units.
    The driver applies each delta to the pose that ``CartesianDelta`` names; decoding does not integrate a chunk.
    """

    WIRE_NAME = 'cartesian_delta_action'

    def __init__(
        self,
        *,
        action_key: str | None = None,
        channel_suffix: str | None = None,
        rotation_rep: str = RotRep.ROTVEC.value,
        commands_path: tuple[str | int, ...] | None = None,
    ):
        super().__init__(commands_path)
        self._channel_suffix = channel_suffix
        self._command, self._grip = _command_channels(channel_suffix)
        self._action_key = keys.arm_channel(ACTION, channel_suffix) if action_key is None else action_key
        self._rotation_rep = RotRep(rotation_rep)

    def _encode_command(self, values: Mapping[str, Any]) -> dict[str, np.ndarray]:
        if _channel_absent(values, self._channel_suffix, self._command, self._grip):
            return {}
        target = _command(values, self._command, command.CartesianDelta, 'Cartesian deltas')
        return {self._action_key: _with_grip(target.delta.as_vector(self._rotation_rep), values, self._grip)}

    def _decode_single(self, data: dict) -> dict:
        if not data or _channel_absent(data, self._channel_suffix, self._action_key):
            return {}
        action = np.asarray(data[self._action_key])
        expected = 4 + self._rotation_rep.size
        if action.shape != (expected,):
            raise ValueError(f'Cartesian delta action must have shape ({expected},), got {action.shape}')
        delta = geom.Transform3D.from_vector(action[:-1], self._rotation_rep)
        return {self._command: command.CartesianDelta(delta=delta), self._grip: float(action[-1])}

    def to_spec(self):
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {
                'action_key': self._action_key,
                'rotation_rep': self._rotation_rep.value,
                **_suffix_args(self._channel_suffix),
                **self._commands_path_args(),
            },
        }


class AbsolutePositionAction(CommandsPathCodec):
    WIRE_NAME = 'absolute_position_action'

    def __init__(
        self,
        tgt_ee_pose_key: str | None = None,
        tgt_grip_key: str | None = None,
        rotation_rep: RotRep | str = RotRep.QUAT,
        *,
        channel_suffix: str | None = None,
        commands_path: tuple[str | int, ...] | None = None,
    ):
        super().__init__(commands_path)
        self._channel_suffix = channel_suffix
        self._action = keys.arm_channel(ACTION, channel_suffix)
        self._command, self._grip = _command_channels(channel_suffix)
        self.rot_rep = RotRep(rotation_rep)
        self.tgt_ee_pose_key = tgt_ee_pose_key if tgt_ee_pose_key is not None else self._command + keys.POSE_SUFFIX
        self.tgt_grip_key = tgt_grip_key if tgt_grip_key is not None else self._grip

        ee_dim = self.rot_rep.size + 3
        self._training_meta = {LEROBOT_FEATURES: {self._action: lerobot_action(ee_dim + 1)}}

    def _encode_command(self, values: Mapping[str, Any]) -> dict[str, np.ndarray]:
        if _channel_absent(values, self._channel_suffix, self._command, self._grip):
            return {}
        target = _command(values, self._command, command.CartesianPosition, 'absolute Cartesian targets')
        return {self._action: _with_grip(target.pose.as_vector(self.rot_rep), values, self._grip)}

    def _decode_single(self, data: dict) -> dict:
        if data.keys() <= RESERVED_FIELDS or _channel_absent(data, self._channel_suffix, self._action):
            return {}
        action_vector = np.asarray(data[self._action])
        if action_vector.shape != (self.rot_rep.size + 4,):
            raise ValueError(f'Expected a {self.rot_rep.size + 4}-D action, got shape {action_vector.shape}')
        target_pose = geom.Transform3D.from_vector(action_vector[:-1], self.rot_rep)
        target_grip = action_vector[-1].item()
        return {self._command: command.CartesianPosition(pose=target_pose), self._grip: target_grip}

    def _encode_episode(self, episode: Episode) -> Signal[np.ndarray]:
        pose = episode[self.tgt_ee_pose_key]
        pose = transforms.recode_transform(RotRep.QUAT, self.rot_rep, pose)
        grip = episode[self.tgt_grip_key]
        timeline = recording_timeline(pose.timelines + grip.timelines)
        return transforms.concat(pose, grip, dtype=np.float32, timelines=(timeline,))

    @property
    def training_encoder(self):
        return Derive(meta=self._training_meta, **{self._action: self._encode_episode})

    def to_spec(self):
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {
                'tgt_ee_pose_key': self.tgt_ee_pose_key,
                'tgt_grip_key': self.tgt_grip_key,
                'rotation_rep': self.rot_rep.value,
                **_suffix_args(self._channel_suffix),
                **self._commands_path_args(),
            },
        }


class AbsoluteJointsAction(CommandsPathCodec):
    WIRE_NAME = 'absolute_joints_action'

    def __init__(
        self,
        tgt_joints_key: str | None = None,
        tgt_grip_key: str | None = None,
        num_joints: int = 7,
        *,
        channel_suffix: str | None = None,
        commands_path: tuple[str | int, ...] | None = None,
    ):
        super().__init__(commands_path)
        self._channel_suffix = channel_suffix
        self._action = keys.arm_channel(ACTION, channel_suffix)
        self._command, self._grip = _command_channels(channel_suffix)
        self.tgt_joints_key = (
            tgt_joints_key if tgt_joints_key is not None else self._command + keys.JOINT_TARGETS_SUFFIX
        )
        self.tgt_grip_key = tgt_grip_key if tgt_grip_key is not None else self._grip
        self.num_joints = num_joints

        self._training_meta = {LEROBOT_FEATURES: {self._action: lerobot_action(num_joints + 1)}}

    def _encode_command(self, values: Mapping[str, Any]) -> dict[str, np.ndarray]:
        if _channel_absent(values, self._channel_suffix, self._command, self._grip):
            return {}
        return {self._action: _with_grip(_joint_targets(values, self._command, self.num_joints), values, self._grip)}

    def _decode_single(self, data: dict) -> dict:
        if data.keys() <= RESERVED_FIELDS or _channel_absent(data, self._channel_suffix, self._action):
            return {}
        action_vector = np.asarray(data[self._action])
        if action_vector.shape != (self.num_joints + 1,):
            raise ValueError(f'Expected action vector of size {self.num_joints + 1}, got shape {action_vector.shape}')
        _finite(action_vector, self._action)

        joint_positions = action_vector[: self.num_joints]
        target_grip = action_vector[-1].item()
        return {self._command: command.JointPosition(positions=joint_positions), self._grip: target_grip}

    def _encode_episode(self, episode: Episode) -> Signal[np.ndarray]:
        joints, grip = episode[self.tgt_joints_key], episode[self.tgt_grip_key]
        timeline = recording_timeline(joints.timelines + grip.timelines)
        return transforms.concat(joints, grip, dtype=np.float32, timelines=(timeline,))

    @property
    def training_encoder(self):
        return Derive(meta=self._training_meta, **{self._action: self._encode_episode})

    def to_spec(self):
        return {
            NAME: self.WIRE_NAME,
            VERSION: self.WIRE_VERSION,
            ARGS: {
                'tgt_joints_key': self.tgt_joints_key,
                'tgt_grip_key': self.tgt_grip_key,
                'num_joints': self.num_joints,
                **_suffix_args(self._channel_suffix),
                **self._commands_path_args(),
            },
        }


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

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return parent

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        return child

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
    into a ``JointDelta`` command; the driver adds each delta to the joints that ``JointDelta`` names.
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

    def __init__(
        self,
        num_joints: int = 7,
        *,
        channel_suffix: str | None = None,
        commands_path: tuple[str | int, ...] | None = None,
    ):
        super().__init__(commands_path)
        self._channel_suffix = channel_suffix
        self._action = keys.arm_channel(ACTION, channel_suffix)
        self._command, self._grip = _command_channels(channel_suffix)
        self.num_joints = num_joints

    def _encode_command(self, values: Mapping[str, Any]) -> dict[str, np.ndarray]:
        if _channel_absent(values, self._channel_suffix, self._command, self._grip):
            return {}
        target = _command(values, self._command, command.JointDelta, 'joint deltas')
        velocities = np.asarray(target.velocities, dtype=np.float32).reshape(self.num_joints)
        return {self._action: _with_grip(velocities / self.MAX_JOINT_DELTA, values, self._grip)}

    def _decode_single(self, data: dict) -> dict:
        if not data or _channel_absent(data, self._channel_suffix, self._action):
            return {}
        action_vector = data[self._action]
        if action_vector.shape[-1] != self.num_joints + 1:
            raise ValueError(f'Expected action vector of size {self.num_joints + 1}, got {action_vector.shape[-1]}')

        action_vector = action_vector.clip(-1.0, 1.0)
        velocities = action_vector[: self.num_joints] * self.MAX_JOINT_DELTA
        grip = 1.0 if action_vector[self.num_joints].item() > 0.5 else 0.0
        return {self._command: command.JointDelta(velocities=velocities), self._grip: grip}

    def to_spec(self):
        args = {'num_joints': self.num_joints, **_suffix_args(self._channel_suffix), **self._commands_path_args()}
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

    def capabilities(self, parent: Capabilities) -> Capabilities:
        return parent

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature | None:
        return child

    def encode(self, data):
        return data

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
