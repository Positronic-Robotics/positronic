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
# The report of an arm's joint range brake, per joint: the control ticks that it slowed the reference, the targets
# that it clamped, and the distance to the nearer limit of the range.
JOINT_BRAKE_TICKS_SUFFIX = '.joint_brake.braked_ticks'
JOINT_BRAKE_CLAMPS_SUFFIX = '.joint_brake.clamps'
JOINT_BRAKE_MARGIN_SUFFIX = '.joint_brake.margin'
# Per fault that an arm names, how many readings raised it since the connection to the arm.
FAULT_COUNTS_SUFFIX = '.fault_counts'
# The MOS and the rotor temperature in C of each motor of an arm, as ``MotorTemperatures`` gives them.
MOTOR_TEMP_MOS_SUFFIX = '.motor_temp.mos'
MOTOR_TEMP_ROTOR_SUFFIX = '.motor_temp.rotor'
# The effort that the gripper motor of an arm reads, as ``State.gripper_effort`` gives it: in Nm on a YAM, and in N
# along the finger joint on a Trossen.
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
# The share of the joint speed of its servo that the motors of an arm got with the setpoint. The arm sends it beside its
# setpoint.
SENT_SPEED_SHARE = f'{ROBOT_SETPOINT}.speed_share'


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
    """Whether ``name`` is a signal an embodiment sends a policy: an arm state, an arm setpoint, a grip, a camera or an
    output of a camera."""
    return name.startswith((f'{ROBOT_STATE}.', f'{ROBOT_SETPOINT}.', IMAGE_PREFIX)) or name.partition('.')[0] == GRIP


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
# How many commands the other arm of a shared work space held an arm short of. The arm sends it beside its state.
GUARD_OTHER_ARM_BINDINGS = f'{ROBOT_STATE}.guard.other_arm_bindings'
GRIP = 'grip'
# The embodiment an observation came from, so a multi-embodiment policy can tell which robot it is driving.
DESCRIPTOR = 'descriptor'
# The prefix of the key of a camera and of the key of each output of a camera. ``is_camera`` picks the cameras out of
# a set of keys.
IMAGE_PREFIX = 'image.'
WRIST_IMAGE = f'{IMAGE_PREFIX}wrist'
WRIST_LEFT_IMAGE = f'{IMAGE_PREFIX}wrist_left'
WRIST_RIGHT_IMAGE = f'{IMAGE_PREFIX}wrist_right'
EXTERIOR_IMAGE = f'{IMAGE_PREFIX}exterior'
EXTERIOR_IMAGE_2 = f'{IMAGE_PREFIX}exterior_2'
# An upright view from the wrist, and a view from the right side of the hand.
WRIST_UPRIGHT_IMAGE = f'{IMAGE_PREFIX}wrist_upright'
HANDCAM_RIGHT_IMAGE = f'{IMAGE_PREFIX}handcam_right'
# The outputs of a camera that hold its depth image and its rectified right stereo view. CAMERA_OUTPUTS.md gives the
# keys of the outputs of a camera.
DEPTH = 'depth'
RIGHT_VIEW = 'right'
# The harness numbers camera deliveries before any image transform or encoding.
DELIVERY = 'delivery'
# The dataset stores the frame index of a video signal ``<name>`` as ``<name>.frames``, so no output takes this name.
FRAMES_INDEX_SUFFIX = '.frames'
# The prefix of the meta of a camera, which the episode statics hold under the key of the camera.
CAMERA_META_PREFIX = 'camera_meta.'


def is_camera(name: str) -> bool:
    """Whether ``name`` is the key of a camera: ``image.<camera>``, with one segment after the prefix."""
    camera = name.removeprefix(IMAGE_PREFIX)
    return camera != name and camera != '' and '.' not in camera


def _is_output_name(output: str) -> bool:
    return output != '' and '.' not in output and f'.{output}' != FRAMES_INDEX_SUFFIX


def output_suffix(output: str) -> str:
    """The suffix that the key of ``output`` puts after the camera key: ``output_suffix(DEPTH)`` is ``.depth``."""
    if not _is_output_name(output):
        raise ValueError(
            f'{output!r} is not the name of an output: an output name is not empty, holds no dot and is not '
            f'{FRAMES_INDEX_SUFFIX.removeprefix(".")!r}'
        )
    return f'.{output}'


def _check_camera(camera: str) -> None:
    if not is_camera(camera):
        raise ValueError(f'{camera!r} is not the key of a camera: {IMAGE_PREFIX}<camera>, with no dot in <camera>')


def camera_output(camera: str, output: str) -> str:
    """The key of ``output`` of ``camera``: ``camera_output(EXTERIOR_IMAGE, DEPTH)`` is ``image.exterior.depth``."""
    _check_camera(camera)
    return camera + output_suffix(output)


def camera_meta_of(camera: str) -> str:
    """The key of the meta of ``camera``: ``camera_meta_of(EXTERIOR_IMAGE)`` is ``camera_meta.exterior``."""
    _check_camera(camera)
    return CAMERA_META_PREFIX + camera.removeprefix(IMAGE_PREFIX)


def camera_of(name: str) -> str | None:
    """The camera key of ``name``, a camera key or the key of an output of a camera, else ``None``."""
    if is_camera(name):
        return name
    camera, _, output = name.rpartition('.')
    return camera if is_camera(camera) and _is_output_name(output) else None


def camera_delivery(image: str) -> str:
    """The delivery number of the message that supplied this image, including an independently read output."""
    camera = camera_of(image)
    if camera is None:
        raise ValueError(f'Touch needs a camera or a camera output, got {image!r}')
    output = DELIVERY if camera == image else f'{DELIVERY}_{image.rpartition(".")[2]}'
    return camera_output(camera, output)


def travels_on_ask(name: str) -> bool:
    """Whether a remote server gets the observation ``name`` only where its needs name it: an output or the meta of a
    camera."""
    return camera_of(name) not in (None, name) or name.startswith(CAMERA_META_PREFIX)
