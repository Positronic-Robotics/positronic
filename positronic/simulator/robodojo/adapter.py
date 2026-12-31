"""``RobodojoAdapter``: the client side, between the canonical embodiment contract and RoboDojo's raw per-arm payloads.

The env measures and drives each arm at link 6 of the ARX X5, so the control frame of each arm is
``ARX_X5_FLANGE_FRAME``.
"""

from typing import Any

from eval_vocabulary.episode import (
    ROBODOJO_LAYOUT,
    ROBODOJO_LAYOUT_ATTEMPT,
    ROBODOJO_LAYOUT_ATTEMPTS,
    ROBODOJO_LAYOUT_SET,
    ROBODOJO_MAX_LAYOUT_ATTEMPTS,
)

import pimm
from positronic import keys
from positronic.drivers.roboarm.models import ARX_X5_FLANGE_FRAME
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.adapter import WireCommandAdapter
from positronic.simulator.env_server.arm_observations import arm_observations
from positronic.simulator.robodojo import keys as robodojo_keys

# The camera of each logical observation: the head camera on its stand, and the camera on each wrist.
CAMERAS = {
    keys.EXTERIOR_IMAGE: robodojo_keys.HEAD_CAMERA,
    keys.WRIST_LEFT_IMAGE: robodojo_keys.LEFT_WRIST_CAMERA,
    keys.WRIST_RIGHT_IMAGE: robodojo_keys.RIGHT_WRIST_CAMERA,
}


class RobodojoAdapter(WireCommandAdapter):
    def __init__(self, camera_dict: dict[str, str]):
        super().__init__(dict.fromkeys(robodojo_keys.ARMS, ARX_X5_FLANGE_FRAME))
        self._camera_dict = camera_dict  # logical observation name -> the RoboDojo camera name
        # The attempts of the layout, when the episode of the last reset ended unstable.
        self.unstable_attempts: int | None = None

    def task_params(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                eval_keys.TASK: record[robodojo_keys.RECORD_NAME],
                robodojo_keys.STEP_LIMIT: record[robodojo_keys.RECORD_STEP_LIMIT],
                robodojo_keys.EVAL_NUMS: record[robodojo_keys.RECORD_EVAL_NUMS],
                robodojo_keys.CONTROL_DT: record[robodojo_keys.RECORD_CONTROL_DT],
            }
            for record in records
        ]

    def _reset_token(self, params: dict[str, Any]) -> Any:
        return {
            robodojo_keys.TOKEN_TASK: params[eval_keys.TASK],
            robodojo_keys.TOKEN_LAYOUT_SET: params[ROBODOJO_LAYOUT_SET],
        }

    def reset_draw(self, params: dict[str, Any]) -> Any:
        self.unstable_attempts = None
        return {
            robodojo_keys.DRAW_LAYOUT: params[ROBODOJO_LAYOUT],
            robodojo_keys.DRAW_SEED: params[eval_keys.SEED],
            robodojo_keys.DRAW_ATTEMPT: params[ROBODOJO_LAYOUT_ATTEMPT],
            robodojo_keys.DRAW_MAX_ATTEMPTS: ROBODOJO_MAX_LAYOUT_ATTEMPTS,
        }

    def observations(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        obs = arm_observations(raw_obs, self.arms, self.grip_arms, self._measure)
        obs[robodojo_keys.COMMANDED_GRIP] = raw_obs[robodojo_keys.COMMANDED_GRIP]
        for logical, camera in self._camera_dict.items():
            obs[logical] = pimm.shared_memory.NumpySMAdapter.lazy_init(raw_obs[camera], None)
        return obs

    def privileged(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        names = (robodojo_keys.OBJECT_POSE, robodojo_keys.CHECKS, robodojo_keys.PROCESS_SCORE)
        return {name: raw_obs[name] for name in names}

    def terminal(self, result: dict[str, Any]) -> dict[str, Any] | None:
        # ``success`` is RoboDojo's verdict. A fault adds its value beside the verdict.
        if not result[protocol.FRAME_DONE]:
            return None
        payload = {
            eval_keys.SUCCESS: bool(result[protocol.FRAME_SUCCESS]),
            ROBODOJO_LAYOUT_ATTEMPTS: result[robodojo_keys.LAYOUT_ATTEMPTS],
        }
        if protocol.FRAME_FAULT in result:
            payload[eval_keys.FAULT] = result[protocol.FRAME_FAULT]
            if result[protocol.FRAME_FAULT] == robodojo_keys.FAULT_UNSTABLE_LAYOUT:
                self.unstable_attempts = result[robodojo_keys.LAYOUT_ATTEMPTS]
        return payload
