"""Launches the RoboLab env server as a subprocess and owns its lifetime.

The server runs ``serve.py`` in the interpreter of the pinned RoboLab checkout, through ``uv run --project``. The
positronic-free ``env_server`` package, the directory of the robot module and the shared arm modules of
``drivers/roboarm/standalone`` are on its ``PYTHONPATH``; positronic is not importable there.
"""

import argparse
import os
import re
import subprocess
import sys
from contextlib import AbstractContextManager
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

import configuronic as cfn
from positronic_model_server import termination

from positronic.simulator.env_server.launcher import ensure_pinned_checkout, serve_subprocess, setup_lock, terminate
from positronic.simulator.env_server.server import DEFAULT_JOIN_DEADLINE
from positronic.simulator.robolab import keys
from positronic.simulator.robolab.task_catalog import METADATA as TASK_LIB_METADATA

if TYPE_CHECKING:
    from positronic.simulator.robolab.adapter import RobolabRobot

_ENV_SCRIPT = Path(__file__).parent / 'serve.py'
# The directory of the robot modules that positronic holds, and the ``RobolabEnv`` subclass of each of its robots.
ROBOT_DIR = Path(__file__).parent
ROBOT_ENVS = {keys.DROID: 'droid_env:DroidEnv', keys.YAM: 'yam_env:YamEnv', keys.YAM_ABC: 'yam_env:YamAbcEnv'}
_ENV_SERVER_DIR = Path(__file__).parents[1] / 'env_server'
_ARM_MODULES_DIR = Path(__file__).parents[2] / 'drivers' / 'roboarm' / 'standalone'

_ROBOLAB_REPO = 'https://github.com/NVLabs/RoboLab.git'
_ROBOLAB_COMMIT = 'dc3383888b7279b4256312268a35a5f9046c44d3'  # v0.3.3
_ROBOLAB_SRC = Path.home() / '.cache' / 'positronic' / 'robolab' / 'src'


class IsaacStack(StrEnum):
    """An Isaac stack that RoboLab installs through the extra of the same name."""

    ISAAC50 = 'isaac50'  # Isaac Sim 5.0 and Isaac Lab 2.2
    ISAAC60 = 'isaac60'  # Isaac Sim 6.0.1 and Isaac Lab 3.0, which also run on a MIG partition of a GPU

    @property
    def python(self) -> str:
        """The interpreter of the stack. RoboLab's lock holds each stack for one CPython version only."""
        return {IsaacStack.ISAAC50: '3.11', IsaacStack.ISAAC60: '3.12'}[self]

    @property
    def server_requirements(self) -> tuple[str, ...]:
        """What the env server imports and the RoboLab lock of the stack does not install, at the version of the
        isaac50 stack. On Python 3.12, no locked package of RoboLab pulls in ``websockets``."""
        return {IsaacStack.ISAAC50: (), IsaacStack.ISAAC60: ('websockets==17.1',)}[self]

    @property
    def kit_args(self) -> tuple[str, ...]:
        """The settings that Isaac Sim starts with, as arguments of the env server. Isaac Lab 3 turns on geometry
        streaming, which leaves every mesh out of the image when the GPU memory runs low. ``/UJITSO/enabled`` stays on:
        UJITSO also holds the cache of the collision meshes, and a scene builds about four times slower without it."""
        no_streaming = '--kit_args=--/UJITSO/geometry=false --/persistent/UJITSO/geometry=false'
        return {IsaacStack.ISAAC50: (), IsaacStack.ISAAC60: (no_streaming,)}[self]

    @property
    def venv(self) -> str:
        """The venv of the stack in the RoboLab checkout. Each stack has its own, so a sync of one stack leaves a
        running server of the other as it is. Isaac Sim 5 keeps uv's default, which hosts set up before hold."""
        return {IsaacStack.ISAAC50: '.venv', IsaacStack.ISAAC60: '.venv-isaac60'}[self]


# The variable that names the stack of the env server. A host without it runs the default stack.
ISAAC_STACK_ENV = 'POSITRONIC_ROBOLAB_ISAAC'
DEFAULT_ISAAC_STACK = IsaacStack.ISAAC50


def isaac_stack() -> IsaacStack:
    """The Isaac stack that ``ISAAC_STACK_ENV`` names on this host."""
    name = os.environ.get(ISAAC_STACK_ENV, DEFAULT_ISAAC_STACK.value)
    try:
        return IsaacStack(name)
    except ValueError:
        stacks = ', '.join(stack.value for stack in IsaacStack)
        raise ValueError(f'{ISAAC_STACK_ENV} names one of {stacks}, not {name!r}') from None


def uv_env(src: Path, stack: IsaacStack) -> dict[str, str]:
    """The environment of a ``uv`` run in the RoboLab checkout ``src`` that uses the venv of ``stack``."""
    return {**os.environ, 'UV_PROJECT_ENVIRONMENT': str(src / stack.venv)}


def sync_args(stack: IsaacStack) -> list[str]:
    """The arguments of ``uv sync`` that install ``stack`` in the RoboLab checkout."""
    return ['--python', stack.python, '--extra', stack.value]


# RoboLab builds ``flatdict`` with ``[tool.uv.extra-build-dependencies]``, which uv makes stable in 0.10.0 (changelog).
_UV_MIN_VERSION = (0, 10, 0)


def _require_uv_version() -> None:
    found = subprocess.run(['uv', '--version'], check=True, capture_output=True, text=True).stdout.strip()
    match = re.match(r'uv (\d+)\.(\d+)\.(\d+)', found)
    if match is None or tuple(int(part) for part in match.groups()) < _UV_MIN_VERSION:
        minimum = '.'.join(str(part) for part in _UV_MIN_VERSION)
        raise RuntimeError(f'the RoboLab setup needs uv {minimum} or newer, and found {found!r}')


def _spawn(
    host: str,
    port: int,
    env: str,
    env_dir: Path,
    max_envs: int,
    join_deadline: float = DEFAULT_JOIN_DEADLINE,
    task_libs: tuple[Path, ...] = (),
) -> subprocess.Popen:
    # A malformed robot or a missing library fails here, before the Isaac boot, rather than in the server after it.
    module, _, cls = env.partition(':')
    if not module or not cls:
        raise ValueError(f'a robot env is named as module:Class, not {env!r}')
    if not env_dir.is_dir():
        raise FileNotFoundError(f'the directory {env_dir} of the robot env {env} does not exist')
    for lib in task_libs:
        if not (lib / TASK_LIB_METADATA).is_file():
            raise FileNotFoundError(f'{lib} is no task library: it has no {TASK_LIB_METADATA}')
    stack = isaac_stack()
    _require_uv_version()
    # One setup at a time, so no checkout resets files under ``uv sync``; the hold is one install, which a waiter needs.
    with setup_lock(_ROBOLAB_SRC.parent):
        # With its LFS assets: Isaac Lab cannot load a USD from a pointer stub.
        src = ensure_pinned_checkout(_ROBOLAB_REPO, _ROBOLAB_COMMIT, _ROBOLAB_SRC, lfs=True)
        # Before the spawn: a cold install (~15 GB) far exceeds the connect deadline. ``--frozen`` installs the
        # shipped uv.lock and resolves nothing; the spawn passes ``--no-sync``, so no install runs outside the lock.
        subprocess.run(
            ['uv', 'sync', '--frozen', '--project', str(src), *sync_args(stack)], check=True, env=uv_env(src, stack)
        )
    command = [
        'uv',
        'run',
        '--no-sync',
        '--project',
        str(src),
        '--python',
        stack.python,
        *(arg for requirement in stack.server_requirements for arg in ('--with', requirement)),
        str(_ENV_SCRIPT),
        '--host',
        host,
        '--port',
        str(port),
        '--robot',
        env,
        '--max-envs',
        str(max_envs),
        '--join-deadline',
        str(join_deadline),
        *(arg for lib in task_libs for arg in ('--task-lib', str(lib))),
        *stack.kit_args,
        '--headless',
    ]
    # Isaac Sim prompts for its EULA on stdin at first launch; the server is headless, so accept it here.
    python_path = os.pathsep.join((str(_ENV_SERVER_DIR), str(env_dir), str(_ARM_MODULES_DIR)))
    return subprocess.Popen(command, env={**uv_env(src, stack), 'PYTHONPATH': python_path, 'OMNI_KIT_ACCEPT_EULA': 'Y'})


def _env_and_dir(robot: 'str | RobolabRobot | cfn.Config') -> tuple[str, Path]:
    """The ``module:Class`` of the robot's ``RobolabEnv`` subclass, and the directory of that module."""
    if isinstance(robot, str):
        if robot not in ROBOT_ENVS:
            raise ValueError(f'a robot name is one of {keys.ROBOTS}, not {robot!r}')
        return ROBOT_ENVS[robot], ROBOT_DIR
    if isinstance(robot, cfn.Config):
        robot = cast('RobolabRobot', robot.instantiate())
    return robot.env, robot.env_dir


def serve_robolab(
    *,
    host: str = 'localhost',
    # rules-allow: primitive-type — a platform passes the robot of an eval config's kwargs, and it converts here
    robot: 'str | RobolabRobot | cfn.Config' = keys.DROID,
    max_envs: int = 1,
    task_libs: tuple[Path, ...] = (),
) -> AbstractContextManager[tuple[str, int]]:
    """The RoboLab env server as a ``serve`` context manager (the ``serve_subprocess`` contract).

    ``robot`` is the robot that the server puts in the task scenes: a name of ``keys.ROBOTS``, or a ``RobolabRobot``
    or its config, whose ``env`` module in ``env_dir`` the server imports. Each reset token names the camera set that
    the server renders, one of the robot's sets.

    ``max_envs`` is the most clones of the scene the one Isaac process steps together. Each batch of evals gets as
    many clones as the batch size its first reset carries.

    ``task_libs`` are task library directories on this host (see ``task_catalog``); their tasks run by name.
    """
    env, env_dir = _env_and_dir(robot)
    return serve_subprocess(partial(_spawn, env=env, env_dir=env_dir, max_envs=max_envs, task_libs=task_libs), host)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Serve RoboLab to several evals, one scene clone each, batch after batch until it is stopped.'
    )
    robot = parser.add_mutually_exclusive_group()
    robot.add_argument('--robot', default=keys.DROID, choices=keys.ROBOTS)
    robot.add_argument('--robot-env', help='the RobolabEnv subclass of a robot from another package, as module:Class')
    parser.add_argument('--robot-dir', type=Path, help='the directory of the --robot-env module')
    parser.add_argument('--max-envs', type=int, required=True, help='the most scene clones, one per eval of a batch')
    parser.add_argument(
        '--join-deadline',
        type=float,
        default=DEFAULT_JOIN_DEADLINE,
        help='seconds the first reset of a batch waits for the clones whose evals have not asked for it',
    )
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument(
        '--task-lib', type=Path, action='append', default=[], help='a task library directory; repeatable'
    )
    args = parser.parse_args()
    if (args.robot_env is None) != (args.robot_dir is None):
        parser.error('--robot-env and --robot-dir go together')
    env, env_dir = _env_and_dir(args.robot) if args.robot_env is None else (args.robot_env, args.robot_dir)
    proc = _spawn(args.host, args.port, env, env_dir, args.max_envs, args.join_deadline, tuple(args.task_lib))
    with termination.sigterm_calls(sys.exit):
        try:
            sys.exit(proc.wait())
        finally:
            terminate(proc)


if __name__ == '__main__':
    main()
