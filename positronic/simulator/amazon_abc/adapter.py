"""``AbcAdapter``: the client side, between the canonical embodiment contract and ABC's raw per-arm payloads."""

from typing import Any

import numpy as np

import pimm
from positronic import keys
from positronic.drivers.roboarm.models import YAM_GRASP_SITE_FRAME
from positronic.eval import keys as eval_keys
from positronic.simulator.amazon_abc import keys as abc_keys
from positronic.simulator.amazon_abc import mapping
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.adapter import WireCommandAdapter
from positronic.simulator.env_server.arm_observations import arm_observations

_LEFT, _RIGHT = mapping.ARMS
CAMERAS = {
    keys.EXTERIOR_IMAGE: mapping.TOP_CAMERA,
    keys.WRIST_LEFT_IMAGE: mapping.WRIST_CAMERA.format(arm=_LEFT),
    keys.WRIST_RIGHT_IMAGE: mapping.WRIST_CAMERA.format(arm=_RIGHT),
}


class AbcAdapter(WireCommandAdapter):
    def __init__(self, camera_dict: dict[str, str]):
        super().__init__(dict.fromkeys(mapping.ARMS, YAM_GRASP_SITE_FRAME))
        self._camera_dict = camera_dict  # logical observation name -> the ABC camera name

    def task_params(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{eval_keys.TASK: r[mapping.TASK_NAME]} for r in records]

    def _reset_token(self, params: dict[str, Any]) -> Any:
        return {
            mapping.TOKEN_TASK: params[eval_keys.TASK],
            mapping.TOKEN_SEED: params.get(eval_keys.SEED),
            mapping.TOKEN_CAMERA_HEIGHT: params[abc_keys.CAMERA_HEIGHT],
            mapping.TOKEN_CAMERA_WIDTH: params[abc_keys.CAMERA_WIDTH],
            mapping.TOKEN_CAMERA_VIEW: params[abc_keys.CAMERA_VIEW],
            mapping.TOKEN_EPISODE_STEPS: params[abc_keys.EPISODE_STEPS],
        }

    def reset_draw(self, params: dict[str, Any]) -> Any:
        return None

    def observations(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        obs = arm_observations(raw_obs, self.arms, self.grip_arms, self._measure)
        for logical, camera in self._camera_dict.items():
            # ABC renders channels-first; the wire carries images as height, width, channels.
            frame = np.ascontiguousarray(raw_obs[camera].transpose(1, 2, 0))
            obs[logical] = pimm.shared_memory.NumpySMAdapter.lazy_init(frame, None)
        return obs

    def privileged(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        return {name: raw_obs[name] for name in (mapping.OBS_SIM_STATE, mapping.OBS_TASK_EVAL)}

    def terminal(self, result: dict[str, Any]) -> dict[str, Any] | None:
        return {eval_keys.SUCCESS: bool(result[protocol.FRAME_SUCCESS])} if result[protocol.FRAME_DONE] else None
