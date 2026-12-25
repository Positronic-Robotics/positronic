"""Launch MolmoSpaces in an isolated Python environment.

``MLSPACES_ASSETS_DIR`` must point to the asset packs. ``MUJOCO_GL`` defaults to EGL on Linux and CGL on macOS;
CPU rendering on Linux requires OSMesa or software EGL.
"""

import argparse
import functools
import os
import signal
import subprocess
import sys
import types
from collections.abc import Mapping
from contextlib import AbstractContextManager
from enum import StrEnum
from pathlib import Path

from positronic_evals.molmo_spaces import RIGHT_VIEW_BLOCKED_PATH

from positronic.simulator.env_server.launcher import (
    PYTHONPATH_ENV,
    SERVER_DEPS,
    ensure_pinned_checkout,
    ensure_venv,
    mujoco_server_env,
    serve_subprocess,
    setup_lock,
    uv_pip_install,
)
from positronic.simulator.molmo_spaces import mapping
from positronic.simulator.molmo_spaces.env_hook import under_root
from positronic.simulator.molmo_spaces.hook_router import HookRouter
from positronic.simulator.robolab import keys as robolab_keys


class Robot(StrEnum):
    DROID = robolab_keys.DROID
    YAM = robolab_keys.YAM

    @property
    def script(self) -> Path:
        return Path(__file__).with_name('yam_env.py' if self is Robot.YAM else 'env.py')


_ENV_SERVER_DIR = Path(__file__).parents[1] / 'env_server'
_ARM_MODULES_DIR = Path(__file__).parents[2] / 'drivers' / 'roboarm' / 'standalone'
_MAPPING_DIR = Path(__file__).parent
_LAUNCHER_MODULE = 'positronic.simulator.molmo_spaces.launcher'

_MOLMO_REPO = 'https://github.com/allenai/molmospaces.git'
_MOLMO_COMMIT = '67acef9a17bb8212a18aadfc8f62ff6171d84891'
_MOLMO_SRC = Path.home() / '.cache' / 'positronic' / 'molmospaces' / 'src'

# Version constraints compensate for MolmoSpaces' missing lockfile; the file documents how to regenerate them.
_MOLMO_CONSTRAINTS = Path(__file__).parent / 'molmo_constraints.txt'
# Packages that upstream requires and the eval never imports, removed so that the install needs no C compiler.
_MOLMO_OVERRIDES = Path(__file__).parent / 'molmo_overrides.txt'

# MolmoSpaces requires Python 3.11. Filament benchmarks need the alternative mujoco-filament extra.
# The robot configs import the G1 robot at module level, so every install needs the g1_humanoid extra.
_MOLMO_PYTHON = '3.11'
_MOLMO_EXTRAS = 'mujoco,g1_humanoid'


def ensure_molmo_venv() -> Path:
    """Return the Python executable after preparing the pinned MolmoSpaces environment."""
    with setup_lock(_MOLMO_SRC.parent):
        src = ensure_pinned_checkout(_MOLMO_REPO, _MOLMO_COMMIT, _MOLMO_SRC)
        venv = _MOLMO_SRC / '.venv'
        python = ensure_venv(venv, _MOLMO_PYTHON)
        # uv sync also resolves upstream's unused curobo extra, which requires CUDA to build.
        pins = ['-c', str(_MOLMO_CONSTRAINTS), '--override', str(_MOLMO_OVERRIDES)]
        uv_pip_install(venv, [*pins, '-e', f'.[{_MOLMO_EXTRAS}]', *SERVER_DEPS], cwd=src)
    return python


def molmo_subprocess_env() -> dict[str, str]:
    """Subprocess environment with the server's Python paths and GL backend."""
    return mujoco_server_env([_ENV_SERVER_DIR, _MAPPING_DIR, _ARM_MODULES_DIR])


# The environment variables of the env server of each hook file under a directory.
HookEnv = Mapping[Path, Mapping[str, str]]


def _check_config(hook_root: Path | None, hook_env: HookEnv) -> None:
    if not os.environ.get(mapping.ASSETS_DIR_ENV):
        raise ValueError(f'{mapping.ASSETS_DIR_ENV} must point at the MolmoSpaces asset packs')
    for directory, variables in hook_env.items():
        under_root(hook_root, directory)
        if PYTHONPATH_ENV in variables:
            raise ValueError(f'{PYTHONPATH_ENV} holds the env server modules; a hook file extends its own sys.path')


def _spawn(
    robot: Robot, hook_root: Path | None, hook_env: HookEnv, hook_file: mapping.HookFile | None, host: str, port: int
) -> subprocess.Popen:
    """Start the ``robot`` env server process of ``hook_file`` under ``hook_root``, or of the default hook for None.

    The process gets the variables of each directory of ``hook_env`` that holds the hook file, the innermost last.
    """
    python = ensure_molmo_venv()
    command = [str(python), str(robot.script), '--host', host, '--port', str(port)]
    command += ['--right-view-blocked', str(RIGHT_VIEW_BLOCKED_PATH)]
    if hook_root is not None:
        command += ['--hook-root', str(hook_root)]
    env = molmo_subprocess_env()
    if hook_file is not None:
        hook_path = hook_file.env_hook.resolve()
        for directory in sorted(hook_env, key=lambda directory: len(directory.resolve().parts)):
            if hook_path.is_relative_to(directory.resolve()):
                env.update(hook_env[directory])
    return subprocess.Popen(command, env=env)


def _spawn_router(robot: Robot, hook_root: Path | None, hook_env: HookEnv, host: str, port: int) -> subprocess.Popen:
    _check_config(hook_root, hook_env)
    command = [sys.executable, '-m', _LAUNCHER_MODULE, '--host', host, '--port', str(port), '--robot', robot.value]
    if hook_root is not None:
        command += ['--hook-root', str(hook_root)]
    for directory, variables in hook_env.items():
        for name, value in variables.items():
            command += ['--hook-env', str(directory), f'{name}={value}']
    return subprocess.Popen(command)


def serve_molmo_spaces(
    host: str = 'localhost',
    hook_root: Path | None = None,
    robot: Robot = Robot.DROID,
    hook_env: HookEnv = types.MappingProxyType({}),
) -> AbstractContextManager[tuple[str, int]]:
    """Run a MolmoSpaces server for the context's lifetime and yield its address.

    The server puts ``robot``, a member of ``Robot``, in the episodes. It loads only the hook files under
    ``hook_root``, and none without it. It runs the episodes of each hook file in an env server process of its own
    (``hook_router``). That process gets the variables of each directory of ``hook_env`` that holds its hook file.
    """
    return serve_subprocess(functools.partial(_spawn_router, robot, hook_root, hook_env), host)


def _stop(signum: int, frame: types.FrameType | None) -> None:
    raise SystemExit(128 + signum)


def _hook_env(parser: argparse.ArgumentParser, entries: list[list[str]]) -> dict[Path, dict[str, str]]:
    """The ``HookEnv`` of the ``--hook-env DIR NAME=VALUE`` arguments."""
    hook_env: dict[Path, dict[str, str]] = {}
    for directory, assignment in entries:
        name, sep, value = assignment.partition('=')
        if not sep or not name:
            parser.error(f'--hook-env takes a directory and NAME=VALUE, not {assignment!r}')
        hook_env.setdefault(Path(directory), {})[name] = value
    return hook_env


def main() -> None:
    """Run a MolmoSpaces server that evals dial with ``--eval.env_server``, one run after another, until Ctrl-C."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--hook-root', type=Path, help='the directory of the hook files that an eval can name')
    parser.add_argument('--robot', type=Robot, default=Robot.DROID, choices=list(Robot))
    parser.add_argument(
        '--hook-env',
        nargs=2,
        action='append',
        default=[],
        metavar=('DIR', 'NAME=VALUE'),
        help='a variable of the env server of each hook file under DIR, a directory under the hook root',
    )
    args = parser.parse_args()
    hook_env = _hook_env(parser, args.hook_env)
    _check_config(args.hook_root, hook_env)
    # A terminated server stops the env server process of each hook file too.
    signal.signal(signal.SIGTERM, _stop)
    spawn = functools.partial(_spawn, args.robot, args.hook_root, hook_env)
    HookRouter(spawn, args.hook_root, args.host, args.port).serve_forever()


if __name__ == '__main__':
    main()
