import logging

import configuronic as cfn
import pos3
from lerobot.constants import CHECKPOINTS_DIR, PRETRAINED_MODEL_DIR
from lerobot.policies.act.modeling_act import ACTPolicy

from pimm.logging import init_logging
from positronic import keys
from positronic.cfg import codecs
from positronic.drivers.roboarm.models import EEFrame
from positronic.offboard.server import serve
from positronic.offboard.server_utils import run_with_progress, warmup
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy import Codec, Sequential
from positronic.policy import keys as policy_keys
from positronic.policy.codecs import ResizeMode, TransformImages
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
from positronic.utils.checkpoints import resolve_checkpoint
from positronic.vendors.lerobot_0_3_3 import codecs as lerobot_codecs
from positronic.vendors.lerobot_0_3_3.backbone import register_all
from positronic.vendors.lerobot_0_3_3.policy import LerobotModel, _detect_device, warm_observation

register_all()

logger = logging.getLogger(__name__)


@cfn.config(checkpoint=None, device=None, license=None)
def act_model(checkpoints_dir: str, checkpoint: str | None, device: str | None, license: str | None) -> Model:
    """One in-process ACT checkpoint from an experiment directory (its ``checkpoints/`` subdirectory):
    ``checkpoint``, else the latest one. Its metadata states ``license``, the license of the checkpoint, when given."""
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
    if license is not None:
        meta[policy_keys.LICENSE] = license
    model = LerobotModel(backbone, device, extra_meta=meta)
    warmup(model, warm_observation(backbone.config))
    return model


def _deployment(codec: Codec, fps: float, horizon_sec: float | None) -> PolicyDeployment:
    return PolicyDeployment(
        local=Sequential(
            TrajectoryPlayer(replan_on_error=True),
            ChunkedSchedule(fps=fps, horizon_sec=horizon_sec),
            TransformImages(224, 224, mode=ResizeMode.BOUND),
        ),
        codec=codec,
    )


# ``ee_frame`` has no default. A wrong frame raises no error and sends the arm to a different place, so each
# deployment states the frame of its checkpoint. ``ee_frame=None`` serves a checkpoint that speaks joints only.
@cfn.config(**{
    'obs': codecs.general_obs,
    'obs.state_name': 'observation.state',
    'obs.state_features': {keys.EE_POSE: 7, keys.GRIP: 1},
    'obs.image_mappings': {'observation.images.left': keys.WRIST_IMAGE, 'observation.images.side': keys.EXTERIOR_IMAGE},
    'obs.image_size': (224, 224),
    'action': codecs.absolute_pos_action,
    'fps': 15.0,
    'horizon_sec': 1.0,
    'binarize_grip': None,
    'flip_grip': False,
})
def pipeline(
    obs: Codec,
    action: Codec,
    ee_frame: EEFrame | None,
    fps: float,
    horizon_sec: float | None,
    binarize_grip: tuple[str, ...] | None,
    flip_grip: bool,
) -> PolicyDeployment:
    codec = codecs.compose_data(
        obs=obs, action=action, binarize_grip=binarize_grip, flip_grip=flip_grip, ee_frame=ee_frame
    )
    return _deployment(codec, fps, horizon_sec)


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


# The two-arm YAM: a pose command and a grip for each arm, left arm first.
@cfn.config(
    obs=lerobot_codecs.bimanual_eepose_obs,
    action=lerobot_codecs.bimanual_pos_action,
    **{name: pipeline.kwargs[name] for name in ('fps', 'horizon_sec', 'binarize_grip', 'flip_grip')},
)
def ee_bimanual(
    obs: Codec,
    action: Codec,
    ee_frame: EEFrame | None,
    fps: float,
    horizon_sec: float | None,
    binarize_grip: tuple[str, ...] | None,
    flip_grip: bool,
) -> PolicyDeployment:
    codec = lerobot_codecs.compose_bimanual_data(
        obs=obs, action=action, binarize_grip=binarize_grip, flip_grip=flip_grip, ee_frame=ee_frame
    )
    return _deployment(codec, fps, horizon_sec)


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
    'ee_bimanual': serve.override(model=act_model, pipeline=ee_bimanual),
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
