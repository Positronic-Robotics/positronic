"""Client-side mapping between MolmoSpaces observations and the canonical embodiment contract."""

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

import pimm
from positronic import geom, keys
from positronic.drivers.roboarm import RobotStatus
from positronic.drivers.roboarm.models import bundled_franka_model
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.adapter import WireCommandAdapter
from positronic.simulator.molmo_spaces import keys as molmo_keys
from positronic.simulator.molmo_spaces import mapping
from positronic.simulator.mujoco.sim import MujocoFrankaState


class ShoulderSide(StrEnum):
    LEFT = 'left'
    RIGHT = 'right'


# Camera aliases in MolmoSpaces Pi-policy preference order, and the shoulder cameras by robot side.
WRIST_CAMERAS = ('wrist_camera_zed_mini', 'wrist_camera')
SHOULDER_CAMERAS = {
    ShoulderSide.LEFT: mapping.LEFT_SHOULDER_CAMERAS,
    ShoulderSide.RIGHT: (mapping.RIGHT_SHOULDER_CAMERA,),
}


_EXTERIOR_SLOTS = (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2)


def camera_dict(exterior_sides: Sequence[ShoulderSide]) -> dict[str, tuple[str, ...]]:
    """The aliases of each camera the embodiment declares; ``exterior_sides`` names the shoulder of each exterior."""
    slots = zip(_EXTERIOR_SLOTS[: len(exterior_sides)], exterior_sides, strict=True)
    return {keys.WRIST_IMAGE: WRIST_CAMERAS, **{slot: SHOULDER_CAMERAS[side] for slot, side in slots}}


def benchmark_params(bench: mapping.BenchmarkPath) -> dict[str, str]:
    """The trial params that name a benchmark."""
    return {
        molmo_keys.SUITE: bench.suite,
        molmo_keys.SCENE_DATASET: bench.scene_dataset,
        molmo_keys.TASK_CONFIG: bench.task_config,
        molmo_keys.BENCHMARK: bench.benchmark,
    }


def trial_benchmark(params: Mapping[str, Any]) -> mapping.BenchmarkPath:
    """The benchmark that the params of a trial name."""
    return mapping.BenchmarkPath(
        suite=params[molmo_keys.SUITE],
        scene_dataset=params[molmo_keys.SCENE_DATASET],
        task_config=params[molmo_keys.TASK_CONFIG],
        benchmark=params[molmo_keys.BENCHMARK],
    )


def trial_cameras(params: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """The camera aliases of each image key of a trial: the shoulder of each exterior side, then its episode cameras."""
    if params[molmo_keys.WITH_RIGHT_SHOULDER]:
        sides = [ShoulderSide(side) for side in params[molmo_keys.EXTERIOR_SIDES]]
    else:
        sides = [ShoulderSide.LEFT]
    episode_cameras = {key: (camera,) for key, camera in params[molmo_keys.EPISODE_CAMERAS].items()}
    return {**camera_dict(sides), **episode_cameras}


class MolmoAdapter(WireCommandAdapter):
    """The adapter of a MolmoSpaces eval, whose trial params give the cameras and the settings of each reset.

    ``hook_files`` are the hook files that the trials of the eval name, each by its ``HookFile.record``.
    """

    def __init__(self, hook_files: Sequence[mapping.HookFile] = ()):
        # The env measures and drives at the 2F-85 grip point of this model, ``GRIPPER_SITE``, as the rig does.
        self.robot_model = bundled_franka_model()
        super().__init__()
        self._hook_files = {hook_file.record: hook_file for hook_file in hook_files}
        self._cameras: dict[str, tuple[str, ...]] | None = None  # The camera aliases of the trial that runs.

    def task_params(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                **benchmark_params(
                    mapping.BenchmarkPath(**{field: record[field] for field in mapping.BenchmarkPath._fields})
                ),
                eval_keys.TASK: record[mapping.TASK_NAME],
                molmo_keys.EPISODE_INDEX: record[mapping.DRAW_EPISODE_INDEX],
                molmo_keys.TASK_HORIZON: record[mapping.TASK_HORIZON_SEC],
                **(
                    {molmo_keys.TASK_HORIZON_OVERRIDE: record[mapping.TASK_HORIZON_OVERRIDE_SEC]}
                    if record.get(mapping.TASK_HORIZON_OVERRIDE_SEC) is not None
                    else {}
                ),
            }
            for record in records
        ]

    def _reset_token(self, params: dict[str, Any]) -> Any:
        self._cameras = trial_cameras(params)
        hook = params[molmo_keys.ENV_HOOK]
        return {
            **trial_benchmark(params)._asdict(),
            **(
                {mapping.TOKEN_HORIZON_SEC: params[molmo_keys.TASK_HORIZON_OVERRIDE]}
                if molmo_keys.TASK_HORIZON_OVERRIDE in params
                else {}
            ),
            mapping.WITH_RIGHT_SHOULDER: params[molmo_keys.WITH_RIGHT_SHOULDER],
            mapping.WITH_OBJECT_IMAGE_POINTS: params[molmo_keys.WITH_OBJECT_IMAGE_POINTS],
            mapping.TOKEN_SUCCESS_PROFILE: params[molmo_keys.SUCCESS_PROFILE],
            **(self._hook_files[hook].request() if hook is not None else {}),
        }

    def reset_draw(self, params: dict[str, Any]) -> Any:
        return {
            mapping.DRAW_EPISODE_INDEX: params[molmo_keys.EPISODE_INDEX],
            mapping.DRAW_SEED: params.get(eval_keys.SEED),
        }

    def check_reset(self, params: dict[str, Any], frame: dict[str, Any]) -> None:
        meta = frame[protocol.FRAME_META]
        asked = params[molmo_keys.SUCCESS_PROFILE]
        stated = meta.get(mapping.META_SUCCESS_PROFILE)
        if stated != asked:
            raise RuntimeError(
                f'The trial asks for success profile {asked!r}, but the env server judges by {stated!r}. '
                'A server that predates success profiles states none.'
            )
        asked_hook = params[molmo_keys.ENV_HOOK]
        ran_hook = meta.get(mapping.META_ENV_HOOK)
        if ran_hook != asked_hook:
            raise RuntimeError(
                f'The trial asks for env hook {asked_hook!r}, but the env server ran {ran_hook!r}. '
                'A server that takes no hook from the reset token states none.'
            )

    def observations(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        observed = protocol.ArmObs.decode(raw_obs)
        grasp_pose = geom.Transform3D(observed.eef_pos, geom.Rotation.from_quat(observed.eef_quat))
        ee_pose = self._measure(grasp_pose, observed.joint_pos)
        state = MujocoFrankaState()
        state.encode(observed.joint_pos, observed.joint_vel, ee_pose)
        if observed.arm_error:
            state.set_status(RobotStatus.ERROR)
        obs: dict[str, Any] = {keys.ROBOT_STATE: state, keys.GRIP: observed.grip}
        if self._cameras is None:
            raise RuntimeError('a MolmoSpaces adapter maps observations only after a reset token')
        for logical, candidates in self._cameras.items():
            key = next((c for c in candidates if c in raw_obs), candidates[-1])
            obs[logical] = pimm.shared_memory.NumpySMAdapter.lazy_init(raw_obs[key], None)
        return obs

    def privileged(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        return {name: raw_obs[name] for name in (mapping.OBS_SIM_STATE, mapping.OBS_TASK_METRICS)}

    def terminal(self, result: dict[str, Any]) -> dict[str, Any] | None:
        if not result[protocol.FRAME_DONE]:
            return None
        payload = {eval_keys.SUCCESS: bool(result[protocol.FRAME_SUCCESS])}
        if protocol.FRAME_FAULT in result:
            payload[eval_keys.FAULT] = result[protocol.FRAME_FAULT]
        return payload
