"""The setup steps a benchmark launcher composes, checked without a benchmark."""

import fcntl
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from positronic.simulator.amazon_abc import e2e as abc_e2e
from positronic.simulator.amazon_abc import launcher as abc_launcher
from positronic.simulator.env_server import launcher
from positronic.simulator.libero import e2e as libero_e2e
from positronic.simulator.libero import launcher as libero_launcher
from positronic.simulator.molmo_spaces import launcher as molmo_launcher
from positronic.simulator.molmo_spaces.tests import e2e as molmo_e2e
from positronic.simulator.robolab import e2e as robolab_e2e
from positronic.simulator.robolab import launcher as robolab_launcher
from positronic.tests.testing_sigterm import SLEEP, check_sigterm_ends_the_child


# rules-allow: hardcoded-keys — these assertions spell the names the subprocess reads, so a test built from
# the launcher's own constants would check the derivation against itself.
@pytest.mark.parametrize('platform, backend', [('linux', 'egl'), ('darwin', 'cgl')])
def test_a_server_gets_the_platform_renderer_when_the_operator_sets_none(monkeypatch, platform, backend):
    monkeypatch.delenv('MUJOCO_GL', raising=False)
    monkeypatch.setattr(sys, 'platform', platform)
    assert launcher.mujoco_server_env([])['MUJOCO_GL'] == backend


def test_an_operators_renderer_is_never_overridden(monkeypatch):
    monkeypatch.setenv('MUJOCO_GL', 'osmesa')
    assert launcher.mujoco_server_env([])['MUJOCO_GL'] == 'osmesa'


def test_the_server_path_keeps_the_given_order():
    env = launcher.mujoco_server_env([Path('/a'), Path('/b')])
    assert env['PYTHONPATH'].split(':') == ['/a', '/b']


def test_a_second_setup_waits_while_the_first_holds_the_lock(tmp_path):
    cache = tmp_path / 'cache'
    with launcher.setup_lock(cache):
        with open(cache / 'setup.lock', 'w') as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with open(cache / 'setup.lock', 'w') as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_a_venv_is_made_only_where_it_is_absent(tmp_path, monkeypatch):
    runs: list[list[str]] = []
    monkeypatch.setattr(launcher, 'subprocess', SimpleNamespace(run=lambda command, **kwargs: runs.append(command)))
    venv = tmp_path / '.venv'

    assert launcher.ensure_venv(venv, '3.12') == venv / 'bin' / 'python'
    venv.mkdir()
    launcher.ensure_venv(venv, '3.12')

    assert runs == [['uv', 'venv', '--python', '3.12', str(venv)]]


def test_an_install_goes_into_the_named_venv(tmp_path, monkeypatch):
    calls: list[tuple[list[str], dict]] = []
    monkeypatch.setattr(
        launcher, 'subprocess', SimpleNamespace(run=lambda command, **kwargs: calls.append((command, kwargs)))
    )

    launcher.uv_pip_install(tmp_path, ['-c', 'pins.txt', 'numpy'], cwd=tmp_path / 'src')

    ((command, kwargs),) = calls
    assert command == ['uv', 'pip', 'install', '-c', 'pins.txt', 'numpy']
    assert kwargs['env']['VIRTUAL_ENV'] == str(tmp_path)
    assert kwargs['cwd'] == str(tmp_path / 'src')


def _run_e2e(main: Callable[[], None], benchmark_launcher: str, spawn: str, arguments: list[str]) -> None:
    """Run ``main`` of an e2e script against an env server that never binds its port."""
    setattr(sys.modules[benchmark_launcher], spawn, lambda *args, **kwargs: subprocess.Popen(SLEEP))
    sys.argv = ['e2e', *arguments]
    main()


_LIBERO_FIXTURE = str(Path(libero_e2e.__file__).parent / 'tests' / 'libero_spatial_task0.npz')
_ROBOLAB_FIXTURE = str(Path(robolab_e2e.__file__).parent / 'tests' / 'rubiks_cube_and_banana.npz')


@pytest.mark.parametrize(
    ('main', 'benchmark', 'spawn', 'arguments'),
    [
        (abc_e2e.main, abc_launcher, '_spawn', []),
        (libero_e2e.main, libero_launcher, '_spawn', ['--fixture', _LIBERO_FIXTURE]),
        (molmo_e2e.main, molmo_launcher, '_spawn_router', []),
        (robolab_e2e.main, robolab_launcher, '_spawn', ['--fixture', _ROBOLAB_FIXTURE]),
    ],
    ids=['amazon_abc', 'libero', 'molmo_spaces', 'robolab'],
)
def test_sigterm_ends_the_server_with_the_e2e_script(
    main: Callable[[], None], benchmark: ModuleType, spawn: str, arguments: list[str]
):
    check_sigterm_ends_the_child(_run_e2e, main, benchmark.__name__, spawn, arguments)
