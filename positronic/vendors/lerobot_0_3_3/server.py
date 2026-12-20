import logging
from collections.abc import Sequence

import configuronic as cfn
import pos3
from lerobot.constants import CHECKPOINTS_DIR, PRETRAINED_MODEL_DIR
from lerobot.policies.act.modeling_act import ACTPolicy

from pimm.logging import init_logging
from positronic import keys
from positronic.cfg import codecs
from positronic.drivers.roboarm.models import TROSSEN_FINGER_TRAVEL, TROSSEN_JOINT_NAMES, EEFrame
from positronic.offboard.server import serve
from positronic.offboard.server_utils import run_with_progress, warmup
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy import Codec, Sequential
from positronic.policy import keys as policy_keys
from positronic.policy.codecs import GripOpening, ResizeMode, TransformImages
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
from positronic.utils.checkpoints import resolve_checkpoint
from positronic.vendors.lerobot_0_3_3.backbone import register_all
from positronic.vendors.lerobot_0_3_3.policy import LerobotModel, _detect_device, warm_observation

register_all()

logger = logging.getLogger(__name__)


@cfn.config(checkpoint=None, device=None, arms=())
def act_model(checkpoints_dir: str, checkpoint: str | None, device: str | None, arms: Sequence[str]) -> Model:
    """One in-process ACT checkpoint from an experiment directory (its ``checkpoints/`` subdirectory):
    ``checkpoint``, else the latest one. ``arms`` splits each action among those arms (see ``LerobotModel``)."""
    experiment_dir = checkpoints_dir.rstrip('/')
    checkpoint_id = resolve_checkpoint(f'{experiment_dir}/{CHECKPOINTS_DIR}', checkpoint)
    checkpoint_path = f'{experiment_dir}/{CHECKPOINTS_DIR}/{checkpoint_id}/{PRETRAINED_MODEL_DIR}'
    device = device or _detect_device()
    logger.info(f'Loading checkpoint from {checkpoint_path}')
    local = run_with_progress(lambda: pos3.download(checkpoint_path), f'Downloading checkpoint {checkpoint_id}')
    backbone = ACTPolicy.from_pretrained(str(local), strict=True)
    meta = {
        policy_keys.CHECKPOINT_ID: checkpoint_id,
        policy_keys.TYPE: 'act',
        policy_keys.CHECKPOINT_PATH: checkpoint_path,
        policy_keys.EXPERIMENT_NAME: experiment_dir.split('/')[-1],
        'device': device,
    }
    model = LerobotModel(backbone, device, extra_meta=meta, arms=arms)
    warmup(model, warm_observation(backbone.config))
    return model


# ``ee_frame`` has no default. A wrong frame raises no error and sends the arm to a different place, so each
# deployment states the frame of its checkpoint. ``ee_frame=None`` serves a checkpoint that speaks joints only.
@cfn.config(**{
    'obs': codecs.general_obs,
    'obs.state_name': 'observation.state',
    'obs.state_features': {keys.EE_POSE: 7, keys.GRIP: 1},
    'obs.image_mappings': {'observation.images.left': keys.WRIST_IMAGE, 'observation.images.side': keys.EXTERIOR_IMAGE},
    'obs.image_size': (224, 224),
    'action': codecs.absolute_pos_action,
})
def pipeline(
    obs: Codec,
    action: Codec,
    ee_frame: EEFrame | None,
    fps: float = 15.0,
    horizon_sec: float | None = 1.0,
    binarize_grip: tuple[str, ...] | None = None,
    flip_grip: bool = False,
) -> PolicyDeployment:
    return PolicyDeployment(
        local=Sequential(
            TrajectoryPlayer(replan_on_error=True),
            ChunkedSchedule(fps=fps, horizon_sec=horizon_sec),
            TransformImages(224, 224, mode=ResizeMode.BOUND),
        ),
        codec=codecs.compose_data(
            obs=obs, action=action, binarize_grip=binarize_grip, flip_grip=flip_grip, ee_frame=ee_frame
        ),
    )


ee = pipeline
# Joint observations, absolute EE actions: a pose pipeline.
joints = pipeline.override(**{'obs.state_features': {keys.JOINTS: 7, keys.GRIP: 1}})
ee_traj = pipeline.override(**{
    'action.tgt_ee_pose_key': keys.EE_POSE,
    'action.tgt_grip_key': keys.GRIP,
    'binarize_grip': (keys.GRIP,),
})
joints_traj = pipeline.override(**{
    'obs.state_features': {keys.JOINTS: 7, keys.GRIP: 1},
    'ee_frame': None,
    'action': codecs.absolute_joints_action,
    'action.tgt_joints_key': keys.JOINTS,
    'action.tgt_grip_key': keys.GRIP,
    'binarize_grip': (keys.GRIP,),
})
joints_ik = pipeline.override(**{
    'obs.state_features': {keys.JOINTS: 7, keys.GRIP: 1},
    'ee_frame': None,
    'action': codecs.ik_joints_action,
    'action.solver': 'dls_limits',
})
joints_ik_sim = pipeline.override(**{
    'obs.state_features': {keys.JOINTS: 7, keys.GRIP: 1},
    'ee_frame': None,
    'action': codecs.ik_joints_action,
    'action.solver': 'lm',
})
# For checkpoints trained on inverted-grip (1 = open) sim data, which speak the flipped convention.
ee_flip = pipeline.override(flip_grip=True)


# The phail checkpoints speak the real Franka's ``F_T_EE``, the sim_stack and demo ones the sim panda's ``EE_LINK``.
phail = pipeline.override(**{
    'action': codecs.phail_v1_execution,
    'action.action': codecs.absolute_pos_action,
    'ee_frame': codecs.franka_hand_frame,
})
demo = pipeline.override(**{
    'obs': codecs.general_obs,
    'obs.state_name': 'observation.state',
    'obs.state_features': {keys.EE_POSE: 7, keys.GRIP: 1},
    'obs.image_mappings': {'observation.images.left': keys.WRIST_IMAGE, 'observation.images.side': keys.EXTERIOR_IMAGE},
    'obs.image_size': (224, 224),
    'action': codecs.absolute_pos_action,
    'flip_grip': True,
    'fps': 15.0,
    'horizon_sec': 1.0,
    'ee_frame': codecs.panda_hand_frame,
})


# The format of the two-arm Trossen AI Stationary checkpoints and datasets: per arm 6 joints and the finger opening in
# metres, left arm first, four views at 640x480 and 30 Hz. Its arms face each other, as the `trossen` embodiment's do.
TROSSEN_STATIONARY_VIEWS = {
    'observation.images.top': keys.EXTERIOR_IMAGE,
    'observation.images.bottom': keys.EXTERIOR_IMAGE_2,
    'observation.images.left': keys.WRIST_LEFT_IMAGE,
    'observation.images.right': keys.WRIST_RIGHT_IMAGE,
}


@cfn.config(views=TROSSEN_STATIONARY_VIEWS, fps=30.0, horizon_sec=1.0)
def trossen_stationary(views: dict[str, str], fps: float, horizon_sec: float | None) -> PolicyDeployment:
    """The two-arm Trossen pipeline. ``views`` maps each image feature of the checkpoint to a camera of the rig."""
    state = {}
    for arm in keys.BIMANUAL_ARMS:
        state[keys.arm_signal(keys.JOINTS, arm)] = len(TROSSEN_JOINT_NAMES)
        state[keys.arm_channel(keys.GRIP, arm)] = 1
    obs = codecs.general_obs(
        state_name='observation.state', state_features=state, image_mappings=views, image_size=(640, 480)
    )
    action = codecs.joint_actions_for_arms(keys.BIMANUAL_ARMS, len(TROSSEN_JOINT_NAMES))
    return PolicyDeployment(
        local=Sequential(
            TrajectoryPlayer(replan_on_error=True),
            ChunkedSchedule(fps=fps, horizon_sec=horizon_sec),
            TransformImages(640, 480, mode=ResizeMode.BOUND),
        ),
        codec=GripOpening(TROSSEN_FINGER_TRAVEL, keys.BIMANUAL_ARMS) | (obs & action),
    )


# Every pipeline is a subcommand, and so is every deployment — a pipeline and the checkpoints it pairs with.
# The sim_stack and demo checkpoints were trained on inverted-grip (1 = open) sim data, hence the flipped pipeline.
COMMANDS = {
    'serve': serve.override(model=act_model, pipeline=ee),
    'ee': serve.override(model=act_model, pipeline=ee),
    'joints': serve.override(model=act_model, pipeline=joints),
    'ee_traj': serve.override(model=act_model, pipeline=ee_traj),
    'joints_traj': serve.override(model=act_model, pipeline=joints_traj),
    'joints_ik': serve.override(model=act_model, pipeline=joints_ik),
    'joints_ik_sim': serve.override(model=act_model, pipeline=joints_ik_sim),
    'ee_flip': serve.override(model=act_model, pipeline=ee_flip),
    'trossen_stationary': serve.override(
        model=act_model.override(arms=keys.BIMANUAL_ARMS), pipeline=trossen_stationary
    ),
    'phail': serve.override(
        model=act_model.override(checkpoints_dir='s3://store@checkpoints/phail_unified/lerobot/270226-ee/'),
        pipeline=phail,
    ),
    'sim_stack': serve.override(
        model=act_model.override(checkpoints_dir='s3://store@checkpoints/sim_stack/lerobot/230226-ee/'),
        pipeline=ee_flip.override(ee_frame=codecs.panda_hand_frame),
    ),
    'demo': serve.override(
        model=act_model.override(checkpoints_dir='s3://PUBLIC@positronic-public/checkpoints/sim_stack_cubes/act/'),
        pipeline=demo,
    ),
}


if __name__ == '__main__':
    init_logging()
    with pos3.mirror():
        cfn.cli(COMMANDS)
