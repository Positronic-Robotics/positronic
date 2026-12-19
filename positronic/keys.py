"""Canonical names on the positronic embodiment/inference wire.

Every sim adapter and embodiment produces them and every vendor codec consumes them. They are defined
here once, in a leaf module with no positronic imports, so a rename is a single-site change the type
checker propagates instead of a string literal duplicated across codecs, configs, adapters and datasets.
A key one package owns lives in that package's own ``keys`` module instead: a trial's in ``eval.keys``,
the robot model's in ``drivers.roboarm.keys``, and so on. A key that a labeler also reads lives in the
dependency-free ``eval_vocabulary``, and a keys module imports from that package only.
"""

from eval_vocabulary.episode import TASK as TASK

JOINTS_SUFFIX = '.q'
JOINT_VEL_SUFFIX = '.dq'
EE_POSE_SUFFIX = '.ee_pose'
EE_WRENCH_SUFFIX = '.ee_wrench'
# The report of an arm's guard: the bindings and the deepest pass per side, in the order of ``BoxSide``, the
# bindings of the self-collision check, and the committed joint target.
GUARD_BINDINGS_SUFFIX = '.guard.bindings'
GUARD_SELF_BINDINGS_SUFFIX = '.guard.self_bindings'
GUARD_DEEPEST_SUFFIX = '.guard.deepest'
GUARD_COMMITTED_TARGET_SUFFIX = '.guard.committed_target'
# The MOS and the rotor temperature in C of each motor of an arm, as ``MotorTemperatures`` gives them.
MOTOR_TEMP_MOS_SUFFIX = '.motor_temp.mos'
MOTOR_TEMP_ROTOR_SUFFIX = '.motor_temp.rotor'
# The torque in Nm that the gripper motor of an arm reads, as ``State.gripper_effort`` gives it.
GRIPPER_EFFORT_SUFFIX = '.gripper_effort'
POSE_SUFFIX = '.pose'
STATUS_SUFFIX = '.status'

# The arm's command channel, and the signals a recorded command unfolds into. The suffixes are the
# serializer's (see ``Serializers.robot_command`` and ``expand_suffixed``), so the names derive from the
# channel rather than restating it.
ROBOT_COMMAND = 'robot_command'
JOINT_TARGETS_SUFFIX = '.joints'
JOINT_DELTAS_SUFFIX = '.joint_deltas'
POSE_DELTA_SUFFIX = '.pose_delta'
POSE_DELTA_FRAME_SUFFIX = '.pose_delta_frame'
# A command's control mode unfolds into signals under this suffix, for example ``robot_command.mode.impedance.kq``.
CONTROL_MODE_SUFFIX = '.mode'
# The point an impedance mode's Cartesian stiffness acts at, as a pose vector.
IMPEDANCE_FRAME_SUFFIX = f'{CONTROL_MODE_SUFFIX}.impedance.frame'
TARGET_EE_POSE = f'{ROBOT_COMMAND}{POSE_SUFFIX}'
TARGET_JOINTS = f'{ROBOT_COMMAND}{JOINT_TARGETS_SUFFIX}'
TARGET_JOINT_DELTAS = f'{ROBOT_COMMAND}{JOINT_DELTAS_SUFFIX}'
TARGET_EE_POSE_DELTA = f'{ROBOT_COMMAND}{POSE_DELTA_SUFFIX}'
TARGET_EE_POSE_DELTA_FRAME = f'{ROBOT_COMMAND}{POSE_DELTA_FRAME_SUFFIX}'
# The suffixes that a command on the arm's channel unfolds into, besides its control mode.
COMMAND_SUFFIXES = (JOINT_TARGETS_SUFFIX, JOINT_DELTAS_SUFFIX, POSE_SUFFIX, POSE_DELTA_SUFFIX, POSE_DELTA_FRAME_SUFFIX)

# The gripper's command channel: a scalar target beside the arm's ``ROBOT_COMMAND``.
TARGET_GRIP = 'target_grip'

# The arm's setpoint channel: the joints and the grip that its driver sent to the arm last, after it converted a
# command. The suffixes are ``Serializers.setpoint``'s: ``JOINTS_SUFFIX``, ``GRIP_SUFFIX`` and ``FROM_SERVO_SUFFIX``.
ROBOT_SETPOINT = 'robot_setpoint'
GRIP_SUFFIX = '.grip'
FROM_SERVO_SUFFIX = '.from_servo'


def is_robot_command(name: str) -> bool:
    """Whether ``name`` is in the robot-command family: ``robot_command``, or an arm's ``robot_command.{side}``.

    The ``TARGET_*`` signals are in the family by name while carrying a vector.
    """
    return name == ROBOT_COMMAND or name.startswith(f'{ROBOT_COMMAND}.')


def is_control_mode(name: str) -> bool:
    """Whether ``name`` records a command's control mode: ``robot_command.mode.…``, or an arm's
    ``robot_command.{arm}.mode.…``."""
    channel, _, rest = name.partition('.')
    return channel == ROBOT_COMMAND and CONTROL_MODE_SUFFIX.removeprefix('.') in rest.split('.')[:2]


def is_robot_status(name: str) -> bool:
    """Whether ``name`` holds an arm's status: ``robot_state.status``, or an arm's ``robot_state.{arm}.status``."""
    return name.startswith(f'{ROBOT_STATE}.') and name.endswith(STATUS_SUFFIX)


def command_channel(signal: str) -> str | None:
    """The channel whose command a recorded ``signal`` unfolds from, or ``None`` for a signal that records no command.

    ``robot_command.left.joints`` unfolds from ``robot_command.left``, and ``target_grip`` from ``target_grip``.
    """
    if signal.partition('.')[0] == TARGET_GRIP:
        return signal
    if not is_robot_command(signal):
        return None
    if is_control_mode(signal):
        return signal[: signal.index(CONTROL_MODE_SUFFIX)]
    for suffix in COMMAND_SUFFIXES:
        if signal.endswith(suffix):
            return signal.removesuffix(suffix)
    return None


def is_observation(name: str) -> bool:
    """Whether ``name`` is a signal an embodiment sends a policy: an arm state, an arm setpoint, a grip, a camera or the
    depth or the right view of a camera."""
    return (
        name.startswith((f'{ROBOT_STATE}.', f'{ROBOT_SETPOINT}.', IMAGE_PREFIX, DEPTH_PREFIX, RIGHT_PREFIX))
        or name.partition('.')[0] == GRIP
    )


def arm_channel(channel: str, arm: str | None) -> str:
    """``channel`` for ``arm``: the bare channel when the arm is unnamed, ``channel.{arm}`` otherwise."""
    return channel if arm is None else f'{channel}.{arm}'


def arm_signal(signal: str, arm: str | None) -> str:
    """``signal``, a signal of a one-arm robot, as the signal of ``arm``: the arm follows the channel.

    ``arm_signal(JOINTS, 'left')`` is ``robot_state.left.q``.
    """
    channel, dot, rest = signal.partition('.')
    return f'{arm_channel(channel, arm)}{dot}{rest}'


# The arms of a one-arm embodiment: its channels carry no arm name. MULTI_ARM.md gives the rule for more arms.
ONE_ARM: tuple[str | None, ...] = (None,)
# The arms of a two-arm embodiment, left first.
LEFT_ARM, RIGHT_ARM = 'left', 'right'
BIMANUAL_ARMS = (LEFT_ARM, RIGHT_ARM)


# The arm's state channel, and the signals a recorded state unfolds into. As on the command side, the
# suffixes are ``Serializers.robot_state``'s, so the names derive from the channel rather than restating it.
ROBOT_STATE = 'robot_state'
JOINTS = f'{ROBOT_STATE}{JOINTS_SUFFIX}'
JOINT_VEL = f'{ROBOT_STATE}{JOINT_VEL_SUFFIX}'
EE_POSE = f'{ROBOT_STATE}{EE_POSE_SUFFIX}'
EE_WRENCH = f'{ROBOT_STATE}{EE_WRENCH_SUFFIX}'
ROBOT_STATUS = f'{ROBOT_STATE}{STATUS_SUFFIX}'
GRIP = 'grip'
# The embodiment an observation came from, so a multi-embodiment policy can tell which robot it is driving.
DESCRIPTOR = 'descriptor'
# The prefix that identifies a camera on the wire: an embodiment declares its cameras by naming
# them this way, and every consumer picks them out of the observations by it.
IMAGE_PREFIX = 'image.'
WRIST_IMAGE = f'{IMAGE_PREFIX}wrist'
WRIST_LEFT_IMAGE = f'{IMAGE_PREFIX}wrist_left'
WRIST_RIGHT_IMAGE = f'{IMAGE_PREFIX}wrist_right'
EXTERIOR_IMAGE = f'{IMAGE_PREFIX}exterior'
EXTERIOR_IMAGE_2 = f'{IMAGE_PREFIX}exterior_2'
# An upright view from the wrist, and a view from the right side of the hand.
WRIST_UPRIGHT_IMAGE = f'{IMAGE_PREFIX}wrist_upright'
HANDCAM_RIGHT_IMAGE = f'{IMAGE_PREFIX}handcam_right'
DEPTH_PREFIX = 'depth.'
# The prefix of the rectified right view of a stereo camera, whose image key names its left view.
RIGHT_PREFIX = 'right.'
EXTERIOR_RIGHT = f'{RIGHT_PREFIX}exterior'
EXTERIOR_RIGHT_2 = f'{RIGHT_PREFIX}exterior_2'
# The prefix of the meta of a camera, which the harness gives a policy under the name of the camera's image key.
CAMERA_META_PREFIX = 'camera_meta.'
# The prefixes of the observations that travel on ask: a remote server gets one only where its needs name its key.
ON_ASK_PREFIXES = (DEPTH_PREFIX, RIGHT_PREFIX, CAMERA_META_PREFIX)
EXTERIOR_DEPTH = f'{DEPTH_PREFIX}exterior'
EXTERIOR_DEPTH_2 = f'{DEPTH_PREFIX}exterior_2'


def depth_of(image: str) -> str:
    """The depth key of the camera whose image key is ``image``: ``image.exterior`` gives ``depth.exterior``."""
    return DEPTH_PREFIX + image.removeprefix(IMAGE_PREFIX)


def right_of(image: str) -> str:
    """The key of the right view of the stereo camera whose image key is ``image``: ``image.exterior`` gives
    ``right.exterior``."""
    return RIGHT_PREFIX + image.removeprefix(IMAGE_PREFIX)


def camera_meta_of(image: str) -> str:
    """The key of the meta of the camera whose image key is ``image``: ``image.exterior`` gives
    ``camera_meta.exterior``."""
    return CAMERA_META_PREFIX + image.removeprefix(IMAGE_PREFIX)
