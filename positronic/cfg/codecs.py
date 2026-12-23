"""Configuration for policy codecs (observation encoders and action decoders)."""

from functools import reduce
from operator import and_

import configuronic as cfn

from positronic import geom, keys
from positronic.cfg.hardware.roboarm import DROID_IMPEDANCE
from positronic.drivers.roboarm import command as roboarm_command
from positronic.drivers.roboarm.models import (
    DROID_EE_FRAME,
    FRANKA_HAND_FRAME,
    GRIPPER_SITE,
    PANDA_HAND_FRAME,
    TROSSEN_FINGER_TRAVEL,
    TROSSEN_JOINT_NAMES,
    YAM_GRASP_SITE_FRAME,
    EEFrame,
)
from positronic.policy import training
from positronic.policy.codecs import (
    BinarizeGripInference,
    BinarizeGripTraining,
    ChangeEEFrame,
    FlipGrip,
    GripOpening,
    Metadata,
    Resample,
    SetControlMode,
)
from positronic.policy.codecs.action import AbsoluteJointsAction
from positronic.policy.codecs.image import image_observation as image_inference
from positronic.policy.codecs.observation import TASK_FIELD, StateObservationCodec
from positronic.policy.compatibility import WithTraining
from positronic.policy.keys import ACTION_FPS

RotRep = geom.Rotation.Representation


@cfn.config(resample=Resample.BILINEAR)
def image_observation(images: dict[str, tuple[str, tuple[int, int]]], resample: Resample):
    """Connect image inference and training recipes for codec-based exporters."""
    return WithTraining(image_inference(images, resample), training.image_observation(images, resample))


@cfn.config(task_field=TASK_FIELD)
def observation(state: dict[str, dict[str, int]], images: dict[str, tuple[str, tuple[int, int]]], task_field: str):
    """Prepare state, prompt and images independently from the same observation."""
    return StateObservationCodec(state, task_field) & image_observation(images=images)


@cfn.config()
def general_obs(
    state_name: str, state_features: dict[str, int], image_mappings: dict[str, str], image_size: tuple[int, int]
):
    """General observation encoder for non-GR00T policies (OpenPI, ACT, etc.)."""
    state_dict = {state_name: state_features}
    images = {k: (v, image_size) for k, v in image_mappings.items()}
    return observation(state=state_dict, images=images)


eepose_grip_obs = general_obs.override(
    state_name='observation.state', state_features={keys.EE_POSE: 7, keys.GRIP: 1}, image_size=(224, 224)
)

joints_grip_obs = general_obs.override(
    state_name='observation.state', state_features={keys.JOINTS: 7, keys.GRIP: 1}, image_size=(224, 224)
)

eepose_grip_joints_obs = general_obs.override(
    state_name='observation.state',
    state_features={keys.EE_POSE: 7, keys.GRIP: 1, keys.JOINTS: 7},
    image_size=(224, 224),
)

eepose_obs = eepose_grip_obs.override(
    image_mappings={'observation.images.left': keys.WRIST_IMAGE, 'observation.images.side': keys.EXTERIOR_IMAGE}
)
joints_obs = joints_grip_obs.override(
    image_mappings={'observation.images.left': keys.WRIST_IMAGE, 'observation.images.side': keys.EXTERIOR_IMAGE}
)
eepose_joints_obs = eepose_grip_joints_obs.override(
    image_mappings={'observation.images.left': keys.WRIST_IMAGE, 'observation.images.side': keys.EXTERIOR_IMAGE}
)


# The grip point, where every rig reports its poses.
gripper_frame = cfn.Config(EEFrame, site=GRIPPER_SITE)
# The FR3's Franka Hand point, where the real FR3 and the FR3 sims reported before ``GRIPPER_SITE``.
franka_hand_frame = gripper_frame.override(offset=FRANKA_HAND_FRAME)
# The hand point of the MuJoCo panda, where the MuJoCo sim reported before ``GRIPPER_SITE``.
panda_hand_frame = gripper_frame.override(offset=PANDA_HAND_FRAME)
# The YAM's i2rt grasp site, where the YAM reported before ``GRIPPER_SITE``.
yam_grasp_site_frame = gripper_frame.override(offset=YAM_GRASP_SITE_FRAME)
# The FR3 flange, where DROID records its poses.
droid_frame = gripper_frame.override(offset=DROID_EE_FRAME)


@cfn.config(binarize_grip=None, flip_grip=False, ee_frame=None)
def compose_data(obs, action, binarize_grip: tuple[str, ...] | None, flip_grip: bool, ee_frame: EEFrame | None):
    """Compose observation and action conversions, with optional grip and frame conversions.

    ``flip_grip`` serves checkpoints that speak the inverted grip convention (see ``FlipGrip``). ``ee_frame`` is the
    frame the checkpoint speaks its poses in: a ``ChangeEEFrame`` declares it and re-expresses a dataset in it for
    training. A codec that reads or writes poses states one; ``None`` speaks joints only.
    """
    result = obs & action
    if ee_frame is not None:
        result = ChangeEEFrame(ee_frame) | result
    if flip_grip:
        result = FlipGrip() | result
    if binarize_grip:
        result = BinarizeGripTraining(binarize_grip) | BinarizeGripInference() | result
    return result


@cfn.config(training_fps=15.0, binarize_grip=None, flip_grip=False, ee_frame=None)
def compose(
    obs, action, training_fps: float, binarize_grip: tuple[str, ...] | None, flip_grip: bool, ee_frame: EEFrame | None
):
    """Data conversions with the sampling cadence recorded in training metadata."""
    result = compose_data(obs=obs, action=action, binarize_grip=binarize_grip, flip_grip=flip_grip, ee_frame=ee_frame)
    return Metadata({ACTION_FPS: training_fps}) | result


@cfn.config(rotation_rep=None, tgt_ee_pose_key=keys.TARGET_EE_POSE, tgt_grip_key=keys.TARGET_GRIP)
def absolute_pos_action(rotation_rep: str | None, tgt_ee_pose_key: str, tgt_grip_key: str):
    """Absolute position action codec for ACT/OpenPI."""
    from positronic.policy.codecs.action import AbsolutePositionAction

    rot_rep = RotRep(rotation_rep) if rotation_rep else RotRep.QUAT
    return AbsolutePositionAction(tgt_ee_pose_key, tgt_grip_key, rotation_rep=rot_rep)


def joint_actions_for_arms(arms, num_joints):
    """Decode each named arm's joint targets and grip independently."""
    return reduce(and_, (AbsoluteJointsAction(channel_suffix=arm, num_joints=num_joints) for arm in arms))


def trossen_bimanual(views: dict[str, str], image_size: tuple[int, int]):
    """The codec of a two-arm Trossen checkpoint in the LeRobot format. Its state and its action hold, per arm, 6 joints
    and the finger opening in metres, left arm first. ``views`` maps each image feature to a camera of the rig."""
    state = {}
    for arm in keys.BIMANUAL_ARMS:
        state[keys.arm_signal(keys.JOINTS, arm)] = len(TROSSEN_JOINT_NAMES)
        state[keys.arm_channel(keys.GRIP, arm)] = 1
    obs = general_obs(state_name='observation.state', state_features=state, image_mappings=views, image_size=image_size)
    action = joint_actions_for_arms(keys.BIMANUAL_ARMS, len(TROSSEN_JOINT_NAMES))
    return GripOpening(TROSSEN_FINGER_TRAVEL, keys.BIMANUAL_ARMS) | (obs & action)


@cfn.config(num_joints=7)
def absolute_joints_action(tgt_joints_key: str, tgt_grip_key: str, num_joints: int):
    """Absolute joint position action codec."""

    return AbsoluteJointsAction(tgt_joints_key, tgt_grip_key, num_joints=num_joints)


@cfn.config(num_joints=7, channel_suffix=None)
def joint_delta_action(num_joints: int, channel_suffix: str | None):
    from positronic.policy.codecs.action import JointDeltaAction

    return JointDeltaAction(num_joints=num_joints, channel_suffix=channel_suffix)


@cfn.config()
def droid_execution(action):
    """Wrap an action codec so its chunks execute under impedance, as DROID-pretrained checkpoints expect."""
    return SetControlMode(DROID_IMPEDANCE) | action


@cfn.config()
def phail_v1_execution(action):
    """Wrap an action codec so its chunks execute under the position control PhAIL v1 was trained on."""
    return SetControlMode(roboarm_command.PositionControl()) | action


traj_ee_action = absolute_pos_action.override(tgt_ee_pose_key=keys.EE_POSE, tgt_grip_key=keys.GRIP)
# A DROID jointpos checkpoint returns seven absolute joint positions and the gripper's closed fraction, as DROID
# records them.
droid_jointpos_action = droid_execution.override(
    action=absolute_joints_action.override(tgt_joints_key=keys.JOINTS, tgt_grip_key=keys.GRIP)
)


@cfn.config(
    solver='dls_limits',
    tgt_ee_pose_key=keys.TARGET_EE_POSE,
    tgt_grip_key=keys.TARGET_GRIP,
    current_q_key=keys.JOINTS,
    num_joints=7,
)
def ik_joints_action(solver, tgt_ee_pose_key, tgt_grip_key, current_q_key, num_joints):
    """Joint-space action codec that reconstructs target joints from EE targets via IK."""
    from positronic.drivers.roboarm.ik import SOLVERS
    from positronic.policy.codecs.action import AbsoluteJointsAction, IKJointsAction

    tgt_joints_key = keys.TARGET_JOINTS
    ik = IKJointsAction(
        solver_cls=SOLVERS[solver],
        tgt_ee_pose_key=tgt_ee_pose_key,
        current_q_key=current_q_key,
        tgt_joints_key=tgt_joints_key,
    )
    return ik | AbsoluteJointsAction(tgt_joints_key=tgt_joints_key, tgt_grip_key=tgt_grip_key, num_joints=num_joints)
