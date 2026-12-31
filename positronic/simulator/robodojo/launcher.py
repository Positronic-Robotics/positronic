"""Launches the RoboDojo env server as a subprocess and owns its lifetime.

The server runs ``serve.py`` in an interpreter of its own, which the launcher builds from the pinned RoboDojo checkout.
The cuRobo install builds no CUDA extension, so the host needs only the driver, not the CUDA toolkit. The
positronic-free ``env_server`` modules are on the server's ``PYTHONPATH``; positronic is not importable there.
"""

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from contextlib import AbstractContextManager
from functools import partial
from pathlib import Path

from positronic_model_server import termination

from positronic.simulator.env_server.launcher import (
    PYTHONPATH_ENV,
    ensure_pinned_checkout,
    ensure_venv,
    serve_subprocess,
    setup_lock,
    terminate,
    uv_pip_install,
)
from positronic.simulator.env_server.server import DEFAULT_JOIN_DEADLINE

_ROBODOJO_CACHE = Path.home() / '.cache' / 'positronic' / 'robodojo'
# The RoboDojo checkout. RoboDojo imports its packages from it, and its eval writes its run files under it.
ROBODOJO_SRC = _ROBODOJO_CACHE / 'src'


# The pins that every install of the RoboDojo environment runs under.
_ROBODOJO_CONSTRAINTS = Path(__file__).parent / 'robodojo_constraints.txt'
# The versions that win over a package's own requirement, where RoboDojo's pip install forces a conflict.
_ROBODOJO_OVERRIDES = Path(__file__).parent / 'robodojo_overrides.txt'
_ASSETS_REPO = 'RoboDojo-Benchmark/RoboDojo'
_ASSETS_REVISION = '7289160159f99f9a65d3dc56921b053e14676326'
# The scenes, objects, robots and layouts; the dataset's demonstrations and checkpoints stay out.
_ASSETS_FOLDER = 'Assets'
# The files of the asset folder at the revision, as the fetch counts them.
_ASSETS_FILES = 15018
_FETCH_SCRIPT = Path(__file__).parent / 'fetch_assets.py'

# Where huggingface_hub keeps its record of each file, in the directory that it downloads to. A record has the path of
# its file in the repository, and this suffix.
_HF_RECORDS_DIR = Path('.cache') / 'huggingface' / 'download'
_HF_RECORD_SUFFIX = '.metadata'


def _fetched_assets(src: Path) -> int:
    """The number of files of the asset folder at the revision that a finished download put in ``src``."""
    # huggingface_hub writes the record of a file, with the revision on its first line, after the file is in place.
    records = src / _HF_RECORDS_DIR / _ASSETS_FOLDER
    return sum(
        1
        for record in records.rglob(f'*{_HF_RECORD_SUFFIX}')
        if record.read_text().split('\n', 1)[0] == _ASSETS_REVISION
        and (src / _ASSETS_FOLDER / record.relative_to(records).with_suffix('')).is_file()
    )


def _install(src: Path) -> Path:
    """Install the RoboDojo environment in the checkout ``src``, and return its Python executable."""
    # The submodules that the server imports, at the commits that the RoboDojo pin records. XPolicyLab is the policy
    # side.
    isaaclab_dir = Path('third_party') / 'IsaacLab'
    curobo_dir = Path('third_party') / 'curobo'
    # Isaac Sim 6.0 has wheels for Python 3.12 only.
    robodojo_python = '3.12'
    torch = ('torch', 'torchvision', 'torchaudio')
    torch_index = 'https://download.pytorch.org/whl/cu128'
    isaacsim = 'isaacsim[all,extscache]'
    nvidia_index = 'https://pypi.nvidia.com'
    # Each of the two indexes also holds old versions of packages that are pinned to a version from PyPI. By default uv
    # takes a package from the first index that has it, and finds no such version there.
    any_index = ('--index-strategy', 'unsafe-best-match')
    # RoboDojo's own requirements, the packages its install script adds, and what ``server`` and ``protocol`` import.
    requirements = Path('scripts') / 'requirements.txt'
    base_deps = ('opencv-python-headless', 'pillow', 'matplotlib', 'scipy', 'scikit-learn', 'msgpack', 'websockets')
    # The cuRobo install runs without build isolation, so its build tools must be in the venv.
    build_deps = ('setuptools', 'setuptools_scm', 'wheel')
    curobo_extra = 'cu12'
    # Over Xet, each file asks the hub's API for a token, and the API limits an anonymous client to a few hundred
    # requests in 5 minutes. A plain HTTP download counts against a higher limit.
    hub_no_xet = {'HF_HUB_DISABLE_XET': '1'}
    # RoboDojo's setup step that writes each robot's cuRobo config from its template, with the checkout's absolute path.
    robot_configs = Path('utils') / 'update_embodiment_config_path.py'

    subprocess.run(
        ['git', '-C', str(src), 'submodule', 'update', '--init', '--force', str(isaaclab_dir), str(curobo_dir)],
        check=True,
    )
    # The name holds the Isaac Sim version: ``ensure_venv`` keeps a venv that exists, on whichever Python it has.
    venv = src / '.venv-isaac60'
    python = ensure_venv(venv, robodojo_python)
    # uv reads the settings of the project in its working directory, so every install runs in the checkout.
    pins = ['-c', str(_ROBODOJO_CONSTRAINTS), '--override', str(_ROBODOJO_OVERRIDES)]
    install = partial(uv_pip_install, venv, cwd=src)
    install([*pins, *torch, '--extra-index-url', torch_index, *any_index])
    install([*pins, isaacsim, '--extra-index-url', nvidia_index, *any_index])
    install([*pins, '-r', str(requirements), *base_deps, *build_deps])
    # Isaac Lab's own installer installs each package of its ``source`` directory, editable.
    isaaclab = sorted(setup.parent for setup in (src / isaaclab_dir / 'source').glob('*/setup.py'))
    install([*pins, *(arg for package in isaaclab for arg in ('-e', str(package)))])
    install([*pins, '-e', f'{src / curobo_dir}[{curobo_extra}]', '--no-build-isolation'])
    # The fetch lists the asset folder on the hub, so a start with each asset in place needs no network.
    if _fetched_assets(src) != _ASSETS_FILES:
        # RoboDojo's requirements hold ``huggingface_hub``, so its interpreter fetches the assets.
        subprocess.run(
            [str(python), str(_FETCH_SCRIPT), _ASSETS_REPO, _ASSETS_REVISION, _ASSETS_FOLDER, str(src)],
            cwd=str(src),
            env={**os.environ, **hub_no_xet},
            check=True,
        )
        fetched = _fetched_assets(src)
        if fetched != _ASSETS_FILES:
            raise RuntimeError(
                f'the fetch put {fetched} files of {_ASSETS_REPO}/{_ASSETS_FOLDER} at {_ASSETS_REVISION} in {src}, '
                f'and the launcher expects {_ASSETS_FILES}'
            )
    subprocess.run([str(python), str(robot_configs)], cwd=str(src), check=True)
    return python


def ensure_robodojo() -> Path:
    """The Python executable of the RoboDojo environment, with the pinned source, its submodules and its assets."""
    repo = 'https://github.com/RoboDojo-Benchmark/RoboDojo.git'
    commit = 'a2bf7a7e640eea2d9df9e8d8b967c809d079ad13'
    # The hold is one install, which each waiter needs; the venv holds absolute paths, so a staged copy cannot move in.
    with setup_lock(_ROBODOJO_CACHE):
        return _install(ensure_pinned_checkout(repo, commit, ROBODOJO_SRC))


def robodojo_process_env(pythonpath: Sequence[Path] = ()) -> dict[str, str]:
    """This process's environment for an Isaac app in RoboDojo's interpreter, which runs in the RoboDojo checkout.

    ``PYTHONPATH`` holds ``pythonpath``, the positronic-free ``env_server`` modules and the RoboDojo checkout.
    """
    # Without it the Isaac app renders no frames, and the first camera read hangs with no error.
    home_env = 'HOME'
    # Isaac Sim prompts for its EULA on stdin at first launch, and the app is headless.
    eula_env = 'OMNI_KIT_ACCEPT_EULA'
    env_server_dir = Path(__file__).parents[1] / 'env_server'
    if home_env not in os.environ:
        raise RuntimeError(f'the Isaac app needs {home_env} in its environment to render; set {home_env} and re-run')
    python_path = os.pathsep.join(str(path) for path in (*pythonpath, env_server_dir, ROBODOJO_SRC))
    return {**os.environ, PYTHONPATH_ENV: python_path, eula_env: 'YES'}


_ENV_SCRIPT = Path(__file__).parent / 'serve.py'


def _spawn(host: str, port: int, max_envs: int = 1, join_deadline: float = DEFAULT_JOIN_DEADLINE) -> subprocess.Popen:
    env = robodojo_process_env()
    python = ensure_robodojo()
    command = [str(python), str(_ENV_SCRIPT), '--host', host, '--port', str(port)]
    command += ['--max-envs', str(max_envs), '--join-deadline', str(join_deadline), '--headless']
    return subprocess.Popen(command, cwd=str(ROBODOJO_SRC), env=env)


def serve_robodojo(host: str = 'localhost', max_envs: int = 1) -> AbstractContextManager[tuple[str, int]]:
    """Run a RoboDojo server for the context's lifetime and yield its address (the ``serve_subprocess`` contract).

    The server steps at most ``max_envs`` episodes at a time, each in a slot of its own. The reset token, which the
    slots of a batch share, names the task and the layout set. The draw of each slot names its layout and its seed.
    RoboDojo limits the slots of a ``_random`` task, and the server refuses a larger batch.
    """
    return serve_subprocess(partial(_spawn, max_envs=max_envs), host)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Serve RoboDojo to several evals, one slot each, batch after batch until it is stopped.'
    )
    parser.add_argument('--max-envs', type=int, required=True, help='the most slots, one per eval of a batch')
    parser.add_argument(
        '--join-deadline',
        type=float,
        default=DEFAULT_JOIN_DEADLINE,
        help='seconds the first reset of a batch waits for the slots whose evals have not asked for it',
    )
    parser.add_argument('--host', default='localhost')
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    proc = _spawn(args.host, args.port, args.max_envs, args.join_deadline)
    with termination.sigterm_calls(sys.exit):
        try:
            sys.exit(proc.wait())
        finally:
            terminate(proc)


if __name__ == '__main__':
    main()
