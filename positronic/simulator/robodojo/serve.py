"""Serves RoboDojo's tasks over the env-server protocol, as ``launcher.py`` spawns it.

It runs in RoboDojo's own interpreter, in the RoboDojo checkout, with the checkout on ``PYTHONPATH``. An import of it
starts the Isaac app as RoboDojo's own eval does. It builds RoboDojo's ``EvalEnv`` with no policy client, no video and
no result files.
"""

import argparse
import os
import sys
import traceback
import types
from pathlib import Path
from typing import Any

import isaac_compat
import keys
import memory_fault
import telemetry
from env.camera_manager.capture.render_sync import add_zero_delay_kit_args  # pyright: ignore[reportMissingImports]
from isaaclab.app import AppLauncher  # pyright: ignore[reportMissingImports]
from physx_errors import PhysxErrors
from renderer import wait_for_renderer
from robodojo_env import RobodojoEnv
from server import DEFAULT_JOIN_DEADLINE, EnvLost, EnvServer

parser = argparse.ArgumentParser(description='Serve RoboDojo over the env-server protocol.')
parser.add_argument('--host', default='localhost')
parser.add_argument('--port', type=int)
parser.add_argument('--max-envs', type=int, default=1, help='the most episodes this server steps at once')
parser.add_argument(
    '--join-deadline',
    type=float,
    default=DEFAULT_JOIN_DEADLINE,
    help='seconds the first reset of a batch waits for the slots that have not asked for it',
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
# The Kit extensions that RoboDojo's eval script enables.
_KIT_EXTENSIONS = ('isaacsim.replicator.behavior', 'isaacsim.sensors.camera')
args.kit_args = ' '.join([*(f'--enable {extension}' for extension in _KIT_EXTENSIONS), args.kit_args or ''])
args.enable_cameras = True
# RoboDojo's eval turns this on for a headless app.
args.video = args.headless
# Camera frames must not lag physics, as in RoboDojo's own eval.
add_zero_delay_kit_args(args)
isaac_compat.alias_tensor_api()
simulation_app = AppLauncher(args).app
memory_fault.exit_on_memory_fault()
isaac_compat.restore_app_names()


# HACK: RoboDojo's ``eval_env`` imports XPolicyLab's policy client, and its ``EvalEnv`` connects to a policy server at
# construction. The server needs neither, so a stand-in module takes the client's place before the import.
# The module of XPolicyLab's policy client, which RoboDojo's ``eval_env`` imports.
_POLICY_CLIENT_MODULE = 'client_server.ws.model_client'


class _NoPolicyClient:
    """Stands in for XPolicyLab's ``WsModelClient``, and calls no policy."""

    def __init__(self, **_kwargs: Any):
        pass

    def call(self, **_kwargs: Any) -> None:
        return None

    def close(self) -> None:
        return None


_policy_client = types.ModuleType(_POLICY_CLIENT_MODULE)
_policy_client.WsModelClient = _NoPolicyClient  # pyright: ignore[reportAttributeAccessIssue]
sys.modules[_POLICY_CLIENT_MODULE] = _policy_client

# RoboDojo's modules need the running app.
import omni.physx  # noqa: E402  # pyright: ignore[reportMissingImports]
import omni.usd  # noqa: E402  # pyright: ignore[reportMissingImports]
from env.global_configs import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    BENCHMARK,
    ENV_CONFIG_PATH,
    ROOT_DIR,
)
from omegaconf import OmegaConf  # noqa: E402  # pyright: ignore[reportMissingImports]
from omni.physx.bindings._physx import ErrorEvent  # noqa: E402  # pyright: ignore[reportMissingImports]
from src.eval_client.eval_env import create_eval_env  # noqa: E402  # pyright: ignore[reportMissingImports]
from task.RoboDojo import task_registry  # noqa: E402  # pyright: ignore[reportMissingImports]
from utils.cluttered_generator import UnStableError  # noqa: E402  # pyright: ignore[reportMissingImports]
from utils.load_file import load_yaml  # noqa: E402  # pyright: ignore[reportMissingImports]
from utils.pipeline_utils import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    process_config,
    process_randomization,
    resolve_random_task_num_envs,
)

# The renderer's defaults must not replace the render settings of the first env.
wait_for_renderer(simulation_app, omni.usd.get_context())


def _config_file(*parts: str) -> Any:
    return load_yaml(os.path.join(ENV_CONFIG_PATH, *parts))


def _eval_env(task: str, layout_set: int, num_envs: int) -> Any:
    """RoboDojo's ``EvalEnv`` for ``num_envs`` episodes at a time of ``task`` on ``layout_set``, with the config that
    RoboDojo's eval assembles."""
    # The policy name in RoboDojo's eval config, which names its result directory. The env server writes no results.
    policy_name = 'positronic'
    eval_cfg = _config_file(f'{keys.EVAL_CONFIG}.yml')
    eval_cfg.update({
        'task_name': task,
        'num_envs': num_envs,
        'eval_batch': num_envs > 1,
        'policy_name': policy_name,
        'additional_info': '',
        'seed': layout_set,
        'physx_monitor_enabled': False,
    })
    parts = eval_cfg['config']
    config = OmegaConf.create({
        'sim': _config_file('sim', f'{parts["sim"]}.yml'),
        'scene': _config_file('scene', f'{parts["scene"]}.yml'),
        'camera': _config_file('camera', f'{parts["camera"]}.yml'),
        'robot': _config_file('robot', f'{parts["robot"]}.yml'),
        'task_env': load_yaml(task_registry.task_config_path(Path(ROOT_DIR, 'task', BENCHMARK, 'config'), task)),
        'eval_cfg': eval_cfg,
        # ``EvalEnv`` asks for a policy server's port, and the stand-in client ignores it.
        'deploy_cfg': {'policy_name': policy_name, 'port': 0, 'host': 'localhost'},
    })
    # RoboDojo limits the envs of a cluttered task, and its own eval lowers its count to that limit.
    if (limit := resolve_random_task_num_envs(task, num_envs, config.sim)) < num_envs:
        raise ValueError(f'RoboDojo steps at most {limit} episodes of {task} at once, not {num_envs}')
    OmegaConf.update(config, 'sim.scene.num_envs', num_envs, force_add=True)
    config = process_randomization(config)
    config, _eval_num = process_config(config, task_name=task)
    collect_freq = eval_cfg[keys.EVAL_CONFIG_OBSERVATION].get(keys.EVAL_CONFIG_COLLECT_FREQ, 0)
    OmegaConf.update(config, 'camera.default_frequency', collect_freq, force_add=True)
    config.sim.seed = [0] * num_envs
    env = create_eval_env(config, simulation_app)
    # The env streams no video and writes no resume file.
    env._stream_vision = lambda env_idx, frame: None
    env.persist_resume_manifest = lambda *args, **kwargs: None
    return env


def robodojo_env() -> RobodojoEnv:
    errors = PhysxErrors(
        omni.physx.get_physx_interface().get_error_event_stream(),
        fatal_events={int(ErrorEvent.PHYSX_CUDA_ERROR), int(ErrorEvent.PHYSX_TOO_MANY_ERRORS)},
    )
    return RobodojoEnv(Path(ROOT_DIR).resolve(), _eval_env, UnStableError, errors.failure, args.max_envs)


def main() -> None:
    env = robodojo_env()
    # Under --timing the parent forwards the telemetry dir and run id through the environment. Inert otherwise.
    try:
        with telemetry.bind_from_env():
            EnvServer(env, args.host, args.port, join_deadline=args.join_deadline).serve_forever()
    except EnvLost:
        # A normal exit closes the Isaac app, which does not end after PhysX lost the GPU.
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    simulation_app.close()


if __name__ == '__main__':
    main()
