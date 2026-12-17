"""Launch the MuJoCo env server as a subprocess, in an interpreter without positronic, and own its lifetime."""

import subprocess
import sys
from contextlib import AbstractContextManager
from functools import partial
from importlib import metadata
from pathlib import Path

from positronic.simulator.env_server import SERVER_DIRS
from positronic.simulator.env_server.launcher import SERVER_DEPS, mujoco_server_env, serve_subprocess
from positronic.simulator.mujoco_env import mujoco_spec
from positronic.simulator.robot_spec import load

_ENV_SCRIPT = Path(__file__).with_name('env.py')
SERVER_PATH = (Path(__file__).parent, *SERVER_DIRS)
# The server runs these packages at the versions of positronic's lock.
_LOCKED = ('mujoco', 'mujoco-menagerie', 'numpy', 'pydantic', 'PyYAML')


def server_command(robot: Path, host: str, port: int) -> list[str]:
    """The command that runs the MuJoCo env server for the spec file ``robot`` in an isolated interpreter."""
    deps = [*(f'{name}=={metadata.version(name)}' for name in _LOCKED), *SERVER_DEPS]
    python = f'{sys.version_info.major}.{sys.version_info.minor}'
    uv = ['uv', 'run', '--no-project', '--no-config', '--isolated', '--python', python]
    return [*uv, *(arg for dep in deps for arg in ('--with', dep)), 'python', str(_ENV_SCRIPT)] + [
        *('--robot', str(robot.resolve()), '--host', host, '--port', str(port))
    ]


def _spawn(host: str, port: int, robot: Path) -> subprocess.Popen:
    return subprocess.Popen(server_command(robot, host, port), env=mujoco_server_env(SERVER_PATH))


def serve_mujoco(robot: Path, host: str = 'localhost') -> AbstractContextManager[tuple[str, int]]:
    """Run a MuJoCo env server for the spec file ``robot`` for the context's lifetime, and yield its address."""
    mujoco_spec.entry(load(robot), str(robot))
    return serve_subprocess(partial(_spawn, robot=robot), host)
