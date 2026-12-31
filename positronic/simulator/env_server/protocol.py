"""Env-server wire names and msgpack encoding for numpy arrays and plain data.

This module must work in an isolated interpreter without Positronic installed.
Arrays use raw bytes, ``dtype.str``, and shape for compatibility between numpy versions.
"""

import functools
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast

import msgpack
import numpy as np

# How long either end waits for a pong, in seconds. A native scene load can block the server's heartbeat for minutes.
HEARTBEAT_TIMEOUT_S = 600.0

CMD = 'cmd'
OK = 'ok'
TASKS = 'tasks'
SPEC = 'spec'
# In a reset: the scene, a function of the eval's config and its arguments. Every slot of a batch sends the same one.
TOKEN = 'token'
# In a reset: what this slot alone draws in the scene, such as its seed. Absent for an env with no draw.
DRAW = 'draw'
ACTION = 'action'
ERROR = 'error'
# How many slots the batch has, in the reset that starts a batch.
BATCH_SIZE = 'batch_size'
# In a reset: reset this slot alone into the batch that runs, with the batch's own token.
REFILL = 'refill'
# The text the policy gets for a task, in each record an env answers ``tasks`` with.
TASK_INSTRUCTION = 'instruction'


class Command(Enum):
    TASKS = 'tasks'
    RESET = 'reset'
    STEP = 'step'
    CLOSE = 'close'


# Arm command tags shared by clients and environment servers.
CARTESIAN = 'cartesian'
CARTESIAN_DELTA = 'cartesian_delta'
JOINT_POS = 'joint_pos'
JOINT_DELTA = 'joint_vel'  # Wire spelling used by existing environment servers.
HOLD = 'hold'
CANONICAL_COMMAND_TYPES = (CARTESIAN, CARTESIAN_DELTA, JOINT_POS, JOINT_DELTA, HOLD)

# The command channels of one arm. The wire cannot import positronic's ``keys``; a test pins them equal.
ROBOT_COMMAND = 'robot_command'
TARGET_GRIP = 'target_grip'
# The joint signal an arm's mount is keyed by in the recorded static meta.
ROBOT_STATE = 'robot_state'
JOINTS_SUFFIX = '.q'
MOUNTS = 'mounts'


def arm_channel(channel: str, arm: str | None) -> str:
    """``channel`` for ``arm``: the bare channel when the arm is unnamed, ``channel.{arm}`` otherwise."""
    return channel if arm is None else f'{channel}.{arm}'


def mount(position: Iterable[float], rotation_wxyz: Iterable[float]) -> list[float]:
    """An arm base pose as a ``MOUNTS`` value: ``position``, then ``rotation_wxyz``."""
    return [float(v) for v in (*position, *rotation_wxyz)]


COMMAND_TYPE = 'type'
COMMAND_POSE = 'pose'  # CARTESIAN — an absolute pose, [t(3), R(9)]
COMMAND_DELTA = 'delta'  # CARTESIAN_DELTA — a relative pose, same encoding
COMMAND_JOINT_POS = 'q'  # JOINT_POS — absolute joint targets
COMMAND_JOINT_DELTA = 'dq'  # JOINT_DELTA — per-step joint deltas
COMMAND_MODE = 'mode'  # Optional control law.

# Response fields; required fields for reset and step are defined by EnvProtocol.
FRAME_OBS = 'obs'
FRAME_META = 'meta'
FRAME_ROBOT_META = 'robot_meta'
FRAME_CONTROL_DT = 'control_dt'
FRAME_DONE = 'done'
FRAME_SUCCESS = 'success'
# Optional native step signals from the underlying simulator, kept separate from ``FRAME_DONE`` and
# ``FRAME_SUCCESS`` so training can distinguish a terminal state from a time-limit cutoff.
FRAME_REWARD = 'reward'
FRAME_TERMINATED = 'terminated'
FRAME_TRUNCATED = 'truncated'
# A simulator that supplies the instruction sets this on reset and on each subsequent change.
FRAME_GOAL = 'goal'
# Whether the environment reports an arm error in this observation.
OBS_ARM_ERROR = 'arm_error'
# The raw observation fields of one arm. A bimanual env names them per arm with ``arm_channel``. Each env states
# the frame of its end-effector pose and the order of its quaternion.
OBS_JOINT_POS = 'joint_pos'
OBS_JOINT_VEL = 'joint_vel'
OBS_EEF_POS = 'eef_pos'  # Metres.
OBS_EEF_QUAT = 'eef_quat'
OBS_GRIP = 'grip'  # Closure in [0, 1].


@dataclass(frozen=True)
class ArmObs:
    """The raw observation of one arm: the codec of the ``OBS_*`` fields."""

    joint_pos: np.ndarray
    joint_vel: np.ndarray
    eef_pos: np.ndarray
    eef_quat: np.ndarray
    grip: float
    arm_error: bool = False

    def encode(self, arm: str | None = None) -> dict[str, Any]:
        """The fields of the observation, named for ``arm``; an arm of None writes the bare fields."""
        fields = {
            OBS_JOINT_POS: self.joint_pos,
            OBS_JOINT_VEL: self.joint_vel,
            OBS_EEF_POS: self.eef_pos,
            OBS_EEF_QUAT: self.eef_quat,
            OBS_GRIP: self.grip,
            OBS_ARM_ERROR: self.arm_error,
        }
        return {arm_channel(name, arm): value for name, value in fields.items()}

    @classmethod
    def decode(cls, raw_obs: Mapping[str, Any], arm: str | None = None) -> 'ArmObs':
        """The observation of ``arm`` in an env's raw observation; KeyError names a field that it lacks. An env that
        reports no arm errors sends no ``OBS_ARM_ERROR``."""

        def array(name: str) -> np.ndarray:
            return np.asarray(raw_obs[arm_channel(name, arm)])

        return cls(
            joint_pos=array(OBS_JOINT_POS),
            joint_vel=array(OBS_JOINT_VEL),
            eef_pos=array(OBS_EEF_POS),
            eef_quat=array(OBS_EEF_QUAT),
            grip=float(raw_obs[arm_channel(OBS_GRIP, arm)]),
            arm_error=bool(raw_obs.get(arm_channel(OBS_ARM_ERROR, arm), False)),
        )


# A step frame's field when the env ended a slot's episode because the slot cannot go on. Its value is the fault.
FRAME_FAULT = 'fault'
# The fault of a slot whose arm joints or joint velocities hold a value that is not finite.
FAULT_NONFINITE_ARM = 'nonfinite_arm_state'
# The fault of a slot whose finite arm state is far outside what the arm can have (``arm_fault.arm_faults``).
FAULT_ARM_OUT_OF_RANGE = 'arm_state_out_of_range'
# The faults of a slot whose arm motion is abrupt (``motion_fault.motion_faults``): too many jumps of the joint
# target, and a joint speed near the limit of the arm.
FAULT_TARGET_JUMPS = 'arm_target_jumps'
FAULT_JOINT_SPEED = 'arm_joint_speed'
# An env answers the server one entry per slot under this field; the wire to a client carries one slot's frame.
SLOTS = 'slots'


def single_arm_action(command: dict[str, Any], grip: float) -> dict[str, Any]:
    """The action of a single-arm embodiment."""
    return {ROBOT_COMMAND: command, TARGET_GRIP: grip}


def single_arm(action: dict[str, Any]) -> dict[str, Any]:
    """``action`` as a single-arm env reads it; raises on a channel such an env cannot drive."""
    extra = set(action) - {ROBOT_COMMAND, TARGET_GRIP}
    if extra:
        raise ValueError(f'a single-arm env cannot act on channels {sorted(extra)}')
    return action


def numeric_signals(metrics: dict[str, Any]) -> dict[str, Any]:
    """The entries of an env's task metrics that record as signals: numeric, non-empty, keyed ``.name``."""
    signals = {}
    for name, value in metrics.items():
        array = np.asarray(value)
        if array.size and array.dtype.kind in 'biuf':
            # A recorded signal holds a scalar or a 1-D vector per sample.
            signals[f'.{name}'] = array.ravel() if array.ndim else array[()]
    return signals


def slot_frame(answer: dict[str, Any], slot: int) -> dict[str, Any]:
    """The frame of one slot of an env's answer: that slot's own fields beside the fields of the whole batch."""
    return {**{key: value for key, value in answer.items() if key != SLOTS}, **answer[SLOTS][slot]}


def _pack(obj):
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ('V', 'O', 'c'):
            raise ValueError(f'Unsupported dtype: {obj.dtype}')
        return {b'__ndarray__': True, b'data': obj.tobytes(), b'dtype': obj.dtype.str, b'shape': obj.shape}
    if isinstance(obj, np.generic):
        return {b'__npgeneric__': True, b'data': obj.item(), b'dtype': obj.dtype.str}
    return obj


def _unpack(obj):
    if b'__ndarray__' in obj:
        # A bytearray keeps the decoded array writable.
        return np.ndarray(buffer=bytearray(obj[b'data']), dtype=np.dtype(obj[b'dtype']), shape=obj[b'shape'])
    if b'__npgeneric__' in obj:
        return np.dtype(obj[b'dtype']).type(obj[b'data'])
    return obj


# msgpack's default autoreset=True makes packb return bytes.
encode = cast(Callable[[Any], bytes], functools.partial(msgpack.packb, default=_pack))
decode = functools.partial(msgpack.unpackb, object_hook=_unpack)
