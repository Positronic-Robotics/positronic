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
    YAM_GRASP_SITE_FRAME,
    EEFrame,
)
from positronic.policy import training
from positronic.policy.codecs import (
    BimanualCartesianAction,
    BinarizeGripInference,
    BinarizeGripTraining,
    ChangeEEFrame,
    FlipGrip,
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
# A two-arm embodiment: the pose and the grip of each arm, left arm first, as ``BimanualCartesianAction`` orders the
# action, and the exterior camera and the wrist camera of each arm.
bimanual_eepose_obs = eepose_grip_obs.override(
    state_features={
        name: width
        for arm in keys.BIMANUAL_ARMS
        for name, width in (
            (f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}', 7),
            (keys.arm_channel(keys.GRIP, arm), 1),
        )
    },
    image_mappings={
        'observation.images.exterior': keys.EXTERIOR_IMAGE,
        'observation.images.wrist_left': keys.WRIST_LEFT_IMAGE,
        'observation.images.wrist_right': keys.WRIST_RIGHT_IMAGE,
    },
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


@cfn.config(binarize_grip=None, flip_grip=False, ee_frame=None, arms=keys.ONE_ARM)
def compose_data(
    obs,
    action,
    binarize_grip: tuple[str, ...] | None,
    flip_grip: bool,
    ee_frame: EEFrame | None,
    arms: tuple[str | None, ...],
):
    """Compose observation and action conversions, with optional grip and frame conversions.

    ``flip_grip`` serves checkpoints that speak the inverted grip convention (see ``FlipGrip``). ``ee_frame`` is the
    frame the checkpoint speaks its poses in: a ``ChangeEEFrame`` declares it for the poses of each arm of ``arms``
    and re-expresses a dataset in it for training. A codec that reads or writes poses states one; ``None`` speaks
    joints only. The grip conversions also act on each arm of ``arms``.
    """
    result = obs & action
    if ee_frame is not None:
        moved = tuple(
            name
            for arm in arms
            for name in (
                f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}',
                f'{keys.arm_channel(keys.ROBOT_COMMAND, arm)}{keys.POSE_SUFFIX}',
                keys.arm_channel(keys.ROBOT_COMMAND, arm),
            )
        )
        result = ChangeEEFrame(ee_frame, moved) | result
    if flip_grip:
        # ``FlipGrip()`` publishes wire version 1, which one-arm clients read.
        named = tuple(arm for arm in arms if arm is not None)
        result = FlipGrip(named or None) | result
    if binarize_grip:
        for arm in arms:
            result = BinarizeGripInference(key=keys.arm_channel(keys.TARGET_GRIP, arm)) | result
        result = BinarizeGripTraining(binarize_grip) | result
    return result


@cfn.config(training_fps=15.0, binarize_grip=None, flip_grip=False, ee_frame=None, arms=keys.ONE_ARM)
def compose(
    obs,
    action,
    training_fps: float,
    binarize_grip: tuple[str, ...] | None,
    flip_grip: bool,
    ee_frame: EEFrame | None,
    arms: tuple[str | None, ...],
):
    """Data conversions with the sampling cadence recorded in training metadata."""
    result = compose_data(
        obs=obs, action=action, binarize_grip=binarize_grip, flip_grip=flip_grip, ee_frame=ee_frame, arms=arms
    )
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
bimanual_pos_action = cfn.Config(BimanualCartesianAction)


@cfn.config(
    solver='dls_limits',
    tgt_ee_pose_key=keys.TARGET_EE_POSE,
    tgt_grip_key=keys.TARGET_GRIP,
    current_q_key=keys.JOINTS,
    num_joints=7,
)
def ik_joints_action(solver, tgt_ee_pose_key, tgt_grip_key, current_q_key, num_joints):
    """Joint-space action codec that reconstructs target joints from EE targets via IK."""
    from positronic.drivers.roboarm.ik import DLSIKSolver, DLSIKSolverWithLimits, LMIKSolver
    from positronic.policy.codecs.action import AbsoluteJointsAction, IKJointsAction

    tgt_joints_key = keys.TARGET_JOINTS
    solver_map = {'lm': LMIKSolver, 'dls': DLSIKSolver, 'dls_limits': DLSIKSolverWithLimits}
    ik = IKJointsAction(
        solver_cls=solver_map[solver],
        tgt_ee_pose_key=tgt_ee_pose_key,
        current_q_key=current_q_key,
        tgt_joints_key=tgt_joints_key,
    )
    return ik | AbsoluteJointsAction(tgt_joints_key=tgt_joints_key, tgt_grip_key=tgt_grip_key, num_joints=num_joints)
