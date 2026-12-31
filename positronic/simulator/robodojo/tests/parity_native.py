"""Runs RoboDojo's own eval script, ``src/eval_client/main.py``, and records each of its episodes for ``parity.py``.

It runs in RoboDojo's interpreter, in the RoboDojo checkout, with the arguments of the eval script. The record only
reads RoboDojo's state: after each episode, it appends one line to the file that ``parity_record.RECORD_ENV`` names.
"""

import json
import os
import runpy
from pathlib import Path
from typing import Any

import isaac_compat
import isaaclab.app  # pyright: ignore[reportMissingImports]
import parity_record
from env.global_configs import ROOT_DIR  # pyright: ignore[reportMissingImports]
from robodojo_env import object_poses

# The slot of the one episode that RoboDojo's eval runs for a policy that takes no batch.
_ENV = 0


def _append(line: dict[str, Any]) -> None:
    with open(os.environ[parity_record.RECORD_ENV], 'a') as record:
        record.write(json.dumps(line) + '\n')


def _record_episodes(env: Any, unstable_layout: type[Exception]) -> None:
    """Make each reset that RoboDojo finds unstable, and each episode, of RoboDojo's ``EvalEnv`` append its line."""
    reset, run_eval = env.reset, env.run_eval

    def recorded_reset(seed: Any = None, options: Any = None) -> Any:
        try:
            return reset(seed=seed, options=options)
        except unstable_layout:
            _append({parity_record.LAYOUT: int(seed[_ENV]), parity_record.UNSTABLE: True})
            raise

    def recorded_run_eval() -> None:
        run_eval()
        poses = object_poses(env, _ENV)
        _append({
            parity_record.LAYOUT: int(env.env_seeds[_ENV]),
            parity_record.UNSTABLE: _ENV in env.unstable_envs,
            parity_record.ACTIONS: int(env.take_action_cnt[_ENV]),
            parity_record.SUCCESS: bool(env.success[_ENV]),
            parity_record.OBJECT_POSE: {name: pose.tolist() for name, pose in poses.items()},
        })

    env.reset, env.run_eval = recorded_reset, recorded_run_eval


class _RecordingAppLauncher(isaaclab.app.AppLauncher):
    """Isaac Lab's ``AppLauncher``, which also makes RoboDojo's eval env builder record each env it builds.

    The eval script imports the builder after it starts the app, and the builder's module needs the running app.
    """

    def __init__(self, *args: Any, **kwargs: Any):
        isaac_compat.alias_tensor_api()
        super().__init__(*args, **kwargs)
        isaac_compat.restore_app_names()
        from src.eval_client import eval_env  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
        from utils.cluttered_generator import UnStableError  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

        build = eval_env.create_eval_env

        def recorded_build(*build_args: Any, **build_kwargs: Any) -> Any:
            env = build(*build_args, **build_kwargs)
            _record_episodes(env, UnStableError)
            return env

        eval_env.create_eval_env = recorded_build


isaaclab.app.AppLauncher = _RecordingAppLauncher
runpy.run_path(str(Path(ROOT_DIR, 'src', 'eval_client', 'main.py')), run_name='__main__')
