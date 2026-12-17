"""``MujocoAdapter``: the client side of the MuJoCo env server, for the robot of any robot spec."""

from collections.abc import Iterable
from typing import Any

from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.adapter import SpecAdapter
from positronic.simulator.mujoco_env import env, mujoco_spec
from positronic.simulator.robot_spec import DataSpec


class MujocoAdapter(SpecAdapter):
    """The mappings between the canonical embodiment and the MuJoCo env server that runs ``spec``. The server renders
    every camera of the spec, and renders a depth only when a reset token asks for it."""

    def __init__(self, spec: DataSpec, camera_extras: Iterable[str] = ()):
        super().__init__(spec, mujoco_spec.ENGINE, None, camera_extras, env.FIXED_LINKS)

    def task_params(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{eval_keys.TASK: record[env.TASK_NAME]} for record in records]

    def _reset_token(self, params: dict[str, Any]) -> Any:
        return {
            protocol.TOKEN_TASK: params[eval_keys.TASK],
            env.TOKEN_SEED: params.get(eval_keys.SEED),
            protocol.TOKEN_EXTRAS: list(self.camera_extras),
        }

    def privileged(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        return {**super().privileged(raw_obs), env.OBS_SIM_STATE: raw_obs[env.OBS_SIM_STATE]}

    def terminal(self, result: dict[str, Any]) -> dict[str, Any] | None:
        return {eval_keys.SUCCESS: bool(result[protocol.FRAME_SUCCESS])} if result[protocol.FRAME_DONE] else None
