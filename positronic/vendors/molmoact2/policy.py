from typing import Any

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from positronic import keys
from positronic.offboard.spec import Model
from positronic.policy import keys as policy_keys
from positronic.policy.base import Obs
from positronic.policy.codecs import ACTION, SplitActionChunk
from positronic.vendors import molmoact2

# Both checkpoints take three views, at the 378x378 the model tiles every image to.
_NUM_VIEWS = 3
_IMAGE_SIZE = (378, 378)
DROID_STATE_DIM = 8  # [joint_positions(7), grip(1)]
BIMANUAL_YAM_STATE_DIM = 14  # per arm, left first: [joint_positions(6), gripper_width(1)]


def warm_observation(state_dim: int = DROID_STATE_DIM) -> dict[str, Any]:
    """Zero-filled inputs one inference can run on, so the model's first-call cost is paid before it serves."""
    return {
        molmoact2.IMAGES: [np.zeros((*_IMAGE_SIZE, 3), dtype=np.uint8) for _ in range(_NUM_VIEWS)],
        molmoact2.STATE: np.zeros(state_dim, dtype=np.float32),
        molmoact2.TASK: '',
    }


class MolmoAct2Model(Model):
    def __init__(
        self,
        model_id: str,
        *,
        device_map: str = 'auto',
        norm_tag: str = 'franka_droid',
        num_steps: int = 10,
        arms: tuple[str | None, ...] = keys.ONE_ARM,
    ):
        # `auto` places the whole model on the CPU when CUDA is missing, and the policy then serves too slowly to act.
        if device_map != 'cpu' and not torch.cuda.is_available():
            raise RuntimeError('MolmoAct2 found no CUDA GPU. Pass --model.device_map=cpu to run it on the CPU.')
        self._processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self._model = AutoModelForImageTextToText.from_pretrained(
            model_id, trust_remote_code=True, dtype=torch.bfloat16, device_map=device_map
        ).eval()
        self._norm_tag = norm_tag
        self._num_steps = num_steps
        self._arms = arms
        self._meta = {
            policy_keys.TYPE: 'molmoact2',
            'norm_tag': norm_tag,
            'hf_repo': model_id,
            'model_id': model_id.split('/')[-1],
            policy_keys.CHECKPOINT_ID: model_id.split('/')[-1],
        }

    def __call__(self, obs: Obs, *, session_id: str) -> list[dict[str, Any]]:
        # predict_action is decorated @torch.no_grad() and manages its own precision: the model loads
        # in bfloat16 and runs bf16 throughout (its autocast path only guards fp32 inputs), so an
        # external torch.inference_mode() / torch.autocast wrap or a detach() would all be redundant.
        out = self._model.predict_action(
            processor=self._processor,
            images=obs[molmoact2.IMAGES],
            task=obs.get(molmoact2.TASK, ''),
            state=np.asarray(obs[molmoact2.STATE], dtype=np.float32),
            norm_tag=self._norm_tag,
            inference_action_mode='continuous',
            enable_depth_reasoning=False,
            num_steps=self._num_steps,
            normalize_language=True,
            enable_cuda_graph=False,
        )
        actions = out.actions[0].float().cpu().numpy()
        if actions.ndim != 2 or not self._arms:
            raise ValueError('Expected a time-by-action matrix and at least one arm')
        fields = [keys.arm_channel(ACTION, arm) for arm in self._arms]
        arm_chunks = np.split(actions, len(fields), axis=1)
        return SplitActionChunk().decode(dict(zip(fields, arm_chunks, strict=True)))

    def meta(self) -> dict[str, Any]:
        return self._meta

    def close(self):
        if self._model is not None:
            del self._model
            self._model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
