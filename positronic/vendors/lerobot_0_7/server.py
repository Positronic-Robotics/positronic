import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import configuronic as cfn
import torch
from huggingface_hub import snapshot_download

from pimm.logging import init_logging
from positronic import keys
from positronic.cfg import codecs
from positronic.offboard.server import serve
from positronic.offboard.server_utils import run_with_progress, warmup
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy import Sequential
from positronic.policy import keys as policy_keys
from positronic.policy.codecs import ResizeMode, TransformImages
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
from positronic.vendors.lerobot_0_7.policy import LerobotModel

logger = logging.getLogger(__name__)


@cfn.config(device=None, arms=(), subtask_interval=None, trust_remote_code=False, processor_overrides=None)
def hub_model(
    repo_id: str,
    revision: str,
    device: str | None,
    arms: Sequence[str],
    subtask_interval: float | None,
    trust_remote_code: bool,
    processor_overrides: Mapping[str, Mapping[str, Any]] | None,
) -> Model:
    """A LeRobot 0.7 checkpoint of the Hugging Face Hub at ``revision``. See ``LerobotModel`` for the other
    arguments. Set ``trust_remote_code`` only with a ``revision`` whose code you have read, and with
    ``processor_overrides`` that pin each other Hub repository that the processors load."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Loading {repo_id} at {revision}')
    local = run_with_progress(lambda: snapshot_download(repo_id, revision=revision), f'Downloading {repo_id}')
    meta = {policy_keys.CHECKPOINT_PATH: repo_id, policy_keys.CHECKPOINT_ID: revision, 'device': device}
    model = LerobotModel(
        Path(local),
        device,
        arms=arms,
        subtask_interval=subtask_interval,
        trust_remote_code=trust_remote_code,
        processor_overrides=processor_overrides,
        extra_meta=meta,
    )
    warmup(model, model.warm_observation())
    return model


# The views of a FineART checkpoint. Left is the arm on the left of `cam_high`, as on the `trossen` embodiment.
FINEART_VIEWS = {
    'observation.images.cam_high': keys.EXTERIOR_IMAGE,
    'observation.images.cam_left_wrist': keys.WRIST_LEFT_IMAGE,
    'observation.images.cam_right_wrist': keys.WRIST_RIGHT_IMAGE,
}


@cfn.config(views=FINEART_VIEWS, fps=30.0, horizon_sec=None)
def fineart(views: dict[str, str], fps: float, horizon_sec: float | None) -> PolicyDeployment:
    """The two-arm Trossen pipeline of a FineART checkpoint: views at 640x360, actions at 30 Hz.
    ``views`` maps each image feature of the checkpoint to a camera of the rig."""
    return PolicyDeployment(
        local=Sequential(
            TrajectoryPlayer(replan_on_error=True),
            ChunkedSchedule(fps=fps, horizon_sec=horizon_sec),
            TransformImages(640, 360, mode=ResizeMode.BOUND),
        ),
        codec=codecs.trossen_bimanual(views, (640, 360)),
    )


# FineART-VLA mid-trained on FineART. Its policy names the next subtask every 10 s, as LeRobot's own rollout does.
# Its action tokenizer is Python code in the checkpoint, trusted at this revision only. Its processors also load
# the PaliGemma tokenizer with that trust, so the PaliGemma revision is fixed too.
PALIGEMMA_TOKENIZER = 'google/paligemma-3b-pt-224@35e4f46485b4d07967e7e9935bc3786aad50687c'
fineart_vla = hub_model.override(
    repo_id='lerobot/FineART-VLA-subtask-midtrained',
    revision='b6cf4faf2630f971dd390bc32365e9d9c330da8e',
    trust_remote_code=True,
    processor_overrides={
        'fineart_vla_text_tokenizer': {'tokenizer_name': PALIGEMMA_TOKENIZER},
        'action_tokenizer_processor': {'paligemma_tokenizer_name': PALIGEMMA_TOKENIZER},
    },
    arms=keys.BIMANUAL_ARMS,
    subtask_interval=10.0,
)

# Each subcommand serves a pipeline: `fineart` takes any checkpoint, `fineart_vla` binds FineART-VLA.
COMMANDS = {
    'fineart': serve.override(model=hub_model.override(arms=keys.BIMANUAL_ARMS), pipeline=fineart),
    'fineart_vla': serve.override(model=fineart_vla, pipeline=fineart),
}


if __name__ == '__main__':
    init_logging()
    cfn.cli(COMMANDS)
