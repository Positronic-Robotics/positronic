"""Serves RoboDojo's tasks over the env-server protocol, as ``launcher.py`` spawns it.

It runs in RoboDojo's own interpreter, in the RoboDojo checkout, with the checkout on ``PYTHONPATH``. It starts the
Isaac app as RoboDojo's own eval does, and builds RoboDojo's ``EvalEnv`` with no policy client, no video and no
result files: the env server is the policy's side, and the client records the episode.
"""

import argparse
import os
import sys
import types
from pathlib import Path
from typing import Any

import telemetry
from env.camera_manager.capture.render_sync import add_zero_delay_kit_args  # pyright: ignore[reportMissingImports]
from isaaclab.app import AppLauncher  # pyright: ignore[reportMissingImports]
from robodojo_env import RobodojoEnv
from server import EnvServer

# The Kit extensions that RoboDojo's eval script enables.
_KIT_EXTENSIONS = ('isaacsim.replicator.behavior', 'isaacsim.sensors.camera')
# RoboDojo's eval config of the dual ARX X5 robot, in its ``env_cfg`` directory.
_EVAL_CONFIG = 'arx_x5'
# The policy name in RoboDojo's eval config, which names its result directory. The env server writes no results.
_POLICY_NAME = 'positronic'
# The module of XPolicyLab's policy client, which RoboDojo's ``eval_env`` imports.
_POLICY_CLIENT_MODULE = 'client_server.ws.model_client'

parser = argparse.ArgumentParser(description='Serve RoboDojo over the env-server protocol.')
parser.add_argument('--host', default='localhost')
parser.add_argument('--port', type=int, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.kit_args = ' '.join([*(f'--enable {extension}' for extension in _KIT_EXTENSIONS), args.kit_args or ''])
args.enable_cameras = True
# RoboDojo's eval turns this on for a headless app.
args.video = args.headless
# Camera frames must not lag physics, as in RoboDojo's own eval.
add_zero_delay_kit_args(args)
simulation_app = AppLauncher(args).app


class _NoPolicyClient:
    """Stands in for XPolicyLab's ``WsModelClient``: the env server's client sends the actions."""

    def __init__(self, **_kwargs: Any):
        pass

    def call(self, **_kwargs: Any) -> None:
        return None

    def close(self) -> None:
        return None


# HACK: RoboDojo's ``eval_env`` imports XPolicyLab's policy client, and its ``EvalEnv`` connects to a policy server at
# construction. The server needs neither, so a stand-in module takes the client's place before the import.
_policy_client = types.ModuleType(_POLICY_CLIENT_MODULE)
_policy_client.WsModelClient = _NoPolicyClient  # pyright: ignore[reportAttributeAccessIssue]
sys.modules[_POLICY_CLIENT_MODULE] = _policy_client

# RoboDojo's modules need the running app.
from env.global_configs import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    BENCHMARK,
    ENV_CONFIG_PATH,
    ROOT_DIR,
)
from omegaconf import OmegaConf  # noqa: E402  # pyright: ignore[reportMissingImports]
from src.eval_client.eval_env import create_eval_env  # noqa: E402  # pyright: ignore[reportMissingImports]
from task.RoboDojo import task_registry  # noqa: E402  # pyright: ignore[reportMissingImports]
from utils.cluttered_generator import UnStableError  # noqa: E402  # pyright: ignore[reportMissingImports]
from utils.load_file import load_yaml  # noqa: E402  # pyright: ignore[reportMissingImports]
from utils.pipeline_utils import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    process_config,
    process_randomization,
)


def _config_file(*parts: str) -> Any:
    return load_yaml(os.path.join(ENV_CONFIG_PATH, *parts))


def _eval_env(task: str, layout_set: int) -> Any:
    """RoboDojo's ``EvalEnv`` for one episode at a time of ``task`` on ``layout_set``, with the config that RoboDojo's
    eval assembles."""
    eval_cfg = _config_file(f'{_EVAL_CONFIG}.yml')
    eval_cfg.update({
        'task_name': task,
        'num_envs': 1,
        'eval_batch': False,
        'policy_name': _POLICY_NAME,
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
        'deploy_cfg': {'policy_name': _POLICY_NAME, 'port': 0, 'host': 'localhost'},
    })
    OmegaConf.update(config, 'sim.scene.num_envs', 1, force_add=True)
    config = process_randomization(config)
    config, _eval_num = process_config(config, task_name=task)
    collect_freq = eval_cfg['observation'].get('collect_freq', 0)
    OmegaConf.update(config, 'camera.default_frequency', collect_freq, force_add=True)
    config.sim.seed = [0]
    env = create_eval_env(config, simulation_app)
    # The client records the episode, so the env streams no video and keeps no resume file.
    env._stream_vision = lambda env_idx, frame: None
    env.persist_resume_manifest = lambda *args, **kwargs: None
    return env


def main() -> None:
    env = RobodojoEnv(Path(ROOT_DIR).resolve(), _eval_env, UnStableError)
    # Under --timing the parent forwards the telemetry dir and run id through the environment. Inert otherwise.
    with telemetry.bind_from_env():
        EnvServer(env, args.host, args.port).serve_forever()
    simulation_app.close()


if __name__ == '__main__':
    main()
