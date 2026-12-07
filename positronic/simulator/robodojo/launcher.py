"""Launches the RoboDojo env server as a subprocess and owns its lifetime.

The server runs ``serve.py`` in an interpreter of its own, which the launcher builds from the pinned RoboDojo checkout.
The cuRobo install builds no CUDA extension, so the host needs only the driver, not the CUDA toolkit. The
positronic-free ``env_server`` modules are on the server's ``PYTHONPATH``; positronic is not importable there.
"""

import os
import subprocess
from contextlib import AbstractContextManager
from functools import partial
from pathlib import Path

from positronic.simulator.env_server.launcher import (
    PYTHONPATH_ENV,
    ensure_pinned_checkout,
    ensure_venv,
    serve_subprocess,
    setup_lock,
    uv_pip_install,
)

_ENV_SCRIPT = Path(__file__).parent / 'serve.py'
_ENV_SERVER_DIR = Path(__file__).parents[1] / 'env_server'

_ROBODOJO_REPO = 'https://github.com/RoboDojo-Benchmark/RoboDojo.git'
_ROBODOJO_COMMIT = 'a2bf7a7e640eea2d9df9e8d8b967c809d079ad13'
_ROBODOJO_CACHE = Path.home() / '.cache' / 'positronic' / 'robodojo'
_ROBODOJO_SRC = _ROBODOJO_CACHE / 'src'
# The submodules that the server imports, at the commits that the RoboDojo pin records. XPolicyLab is the policy side.
_ISAACLAB_DIR = Path('third_party') / 'IsaacLab'
_CUROBO_DIR = Path('third_party') / 'curobo'

# RoboDojo installs on Python 3.11.
_ROBODOJO_PYTHON = '3.11'
_ROBODOJO_CONSTRAINTS = Path(__file__).parent / 'robodojo_constraints.txt'
# The versions that win over a package's own requirement, where RoboDojo's pip install forces a conflict.
_ROBODOJO_OVERRIDES = Path(__file__).parent / 'robodojo_overrides.txt'
_TORCH = ('torch', 'torchvision', 'torchaudio')
_TORCH_INDEX = 'https://download.pytorch.org/whl/cu128'
_ISAACSIM = 'isaacsim[all,extscache]'
_NVIDIA_INDEX = 'https://pypi.nvidia.com'
# RoboDojo's own requirements, the packages its install script adds, and what ``server`` and ``protocol`` import.
_REQUIREMENTS = Path('scripts') / 'requirements.txt'
_BASE_DEPS = ('opencv-python-headless', 'pillow', 'matplotlib', 'scipy', 'scikit-learn', 'msgpack', 'websockets')
# The cuRobo install runs without build isolation, so its build tools must be in the venv.
_BUILD_DEPS = ('setuptools', 'setuptools_scm', 'wheel')
_CUROBO_EXTRA = 'cu12'

_ASSETS_REPO = 'RoboDojo-Benchmark/RoboDojo'
_ASSETS_REVISION = '7289160159f99f9a65d3dc56921b053e14676326'
# The scenes, objects, robots and layouts; the dataset's demonstrations and checkpoints stay out.
_ASSETS = 'Assets'
_FETCH_SCRIPT = Path(__file__).parent / 'fetch_assets.py'
# Over Xet, each file asks the hub's API for a token, and the API limits an anonymous client to a few hundred requests
# in 5 minutes. A plain HTTP download counts against a higher limit.
_HUB_NO_XET = {'HF_HUB_DISABLE_XET': '1'}
# RoboDojo's setup step that writes each robot's cuRobo config from its template, with the checkout's absolute path.
_ROBOT_CONFIGS = Path('utils') / 'update_embodiment_config_path.py'

# Isaac Sim prompts for its EULA on stdin at first launch; the server is headless.
_EULA_ENV = 'OMNI_KIT_ACCEPT_EULA'
# Without it the Isaac app renders no frames, and the first camera read hangs with no error.
_HOME_ENV = 'HOME'


def ensure_robodojo() -> Path:
    """The Python executable of the RoboDojo environment, with the pinned source, its submodules and its assets."""
    # The hold is one install, which each waiter needs; the venv holds absolute paths, so a staged copy cannot move in.
    with setup_lock(_ROBODOJO_CACHE):
        return _install(ensure_pinned_checkout(_ROBODOJO_REPO, _ROBODOJO_COMMIT, _ROBODOJO_SRC))


def _install(src: Path) -> Path:
    """Install the RoboDojo environment in the checkout ``src``, and return its Python executable."""
    subprocess.run(
        ['git', '-C', str(src), 'submodule', 'update', '--init', '--force', str(_ISAACLAB_DIR), str(_CUROBO_DIR)],
        check=True,
    )
    venv = src / '.venv'
    python = ensure_venv(venv, _ROBODOJO_PYTHON)
    # uv reads the settings of the project in its working directory, so every install runs in the checkout.
    pins = ['-c', str(_ROBODOJO_CONSTRAINTS), '--override', str(_ROBODOJO_OVERRIDES)]
    install = partial(uv_pip_install, venv, cwd=src)
    install([*pins, *_TORCH, '--index-url', _TORCH_INDEX])
    install([*pins, _ISAACSIM, '--extra-index-url', _NVIDIA_INDEX])
    install([*pins, '-r', str(_REQUIREMENTS), *_BASE_DEPS, *_BUILD_DEPS])
    # Isaac Lab's own installer installs each package of its ``source`` directory, editable.
    isaaclab = sorted(setup.parent for setup in (src / _ISAACLAB_DIR / 'source').glob('*/setup.py'))
    install([*pins, *(arg for package in isaaclab for arg in ('-e', str(package)))])
    install([*pins, '-e', f'{src / _CUROBO_DIR}[{_CUROBO_EXTRA}]', '--no-build-isolation'])
    # RoboDojo's requirements hold ``huggingface_hub``, so its interpreter fetches the assets.
    subprocess.run(
        [str(python), str(_FETCH_SCRIPT), _ASSETS_REPO, _ASSETS_REVISION, _ASSETS, str(src)],
        cwd=str(src),
        env={**os.environ, **_HUB_NO_XET},
        check=True,
    )
    subprocess.run([str(python), str(_ROBOT_CONFIGS)], cwd=str(src), check=True)
    return python


def _spawn(host: str, port: int) -> subprocess.Popen:
    if _HOME_ENV not in os.environ:
        raise RuntimeError(f'the Isaac app needs {_HOME_ENV} in its environment to render; set {_HOME_ENV} and re-run')
    python = ensure_robodojo()
    command = [str(python), str(_ENV_SCRIPT), '--host', host, '--port', str(port), '--headless']
    # RoboDojo imports its packages from its root and writes its run files under its working directory.
    python_path = os.pathsep.join((str(_ENV_SERVER_DIR), str(_ROBODOJO_SRC)))
    return subprocess.Popen(
        command, cwd=str(_ROBODOJO_SRC), env={**os.environ, PYTHONPATH_ENV: python_path, _EULA_ENV: 'YES'}
    )


def serve_robodojo(host: str = 'localhost') -> AbstractContextManager[tuple[str, int]]:
    """Run a RoboDojo server for the context's lifetime and yield its address (the ``serve_subprocess`` contract).

    The server runs one episode at a time. Each reset token names the task, the layout set and the layout.
    """
    return serve_subprocess(_spawn, host)
