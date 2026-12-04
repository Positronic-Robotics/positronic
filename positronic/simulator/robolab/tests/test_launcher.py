"""How a run reaches its RoboLab env server: the robot and the clone count on the server's own command line, and
an eval that shares a server some other process runs. A robot from a package outside positronic
(``outside_robot/robolab_arm``) reaches the server by the same path as the DROID rig and the YAM.

Nothing here spawns RoboLab: the spawn needs its pinned checkout and the whole Isaac Lab stack.
"""

import contextlib
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from positronic import keys
from positronic.cfg.eval.sim import robolab as robolab_cfg
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import launcher as env_launcher
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.server import EnvProtocol
from positronic.simulator.env_server.tests.conftest import serve_env
from positronic.simulator.robolab import keys as robolab_keys
from positronic.simulator.robolab import launcher


class _StubProcess:
    """Stands in for the spawned server: with the bind wait stubbed out, it is only ever terminated."""

    def terminate(self) -> None:
        pass

    def wait(self, timeout: float | None = None) -> int:
        return 0


def _stub_subprocess(monkeypatch, popen) -> None:
    """Replace the ``subprocess`` of ``launcher``: each run succeeds and prints uv 0.13.7, and ``popen`` spawns."""

    def run(command, **kwargs) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(command, 0, 'uv 0.13.7\n')

    monkeypatch.setattr(launcher, 'subprocess', SimpleNamespace(run=run, Popen=popen))


@pytest.fixture
def spawned(monkeypatch) -> list[list[str]]:
    """The command lines ``serve_robolab`` would have spawned, with the checkout and the sync stubbed out."""
    commands: list[list[str]] = []
    monkeypatch.setattr(launcher, 'ensure_pinned_checkout', lambda *args, **kwargs: launcher._ROBOLAB_SRC)
    # Nothing binds the port here, so the wait for it is stubbed out.
    monkeypatch.setattr(env_launcher, '_await_bind', lambda *args, **kwargs: None)
    _stub_subprocess(monkeypatch, lambda command, **kwargs: commands.append(command) or _StubProcess())
    return commands


def _serve_droid(**kwargs):
    droid = robolab_cfg.droid.instantiate()
    return launcher.serve_robolab(droid.env, droid.env_dir, **kwargs)


def _flag(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def test_a_run_that_names_no_clone_count_serves_one_scene(spawned):
    with _serve_droid():
        pass

    assert _flag(spawned[0], '--max-envs') == '1'


def test_the_clone_count_and_the_host_reach_the_env_server(spawned):
    with _serve_droid(host='0.0.0.0', max_envs=16):
        pass

    assert _flag(spawned[0], '--max-envs') == '16'
    assert _flag(spawned[0], '--host') == '0.0.0.0'


def test_the_join_deadline_of_a_shared_server_reaches_the_env_server(spawned, monkeypatch):
    argv = ['launcher', '--robot', 'droid_env:DroidEnv', '--max-envs', '8', '--port', '9000', '--join-deadline', '45']
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit):
        launcher.main()

    assert _flag(spawned[0], '--join-deadline') == '45.0'


_LOCKED_PROJECT = """[project]
name = "robolab"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = []

[project.optional-dependencies]
isaac50 = []

[tool.uv]
package = false
constraint-dependencies = []
"""


def test_the_setup_installs_the_shipped_lock_and_leaves_the_checkout_as_pinned(monkeypatch, tmp_path):
    src = tmp_path / 'robolab'
    src.mkdir()
    (src / 'pyproject.toml').write_text(_LOCKED_PROJECT)
    monkeypatch.setenv('UV_OFFLINE', '1')
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'uv-cache'))
    monkeypatch.delenv('UV_PROJECT_ENVIRONMENT', raising=False)
    subprocess.run(['uv', 'lock', '--quiet', '--project', str(src)], check=True)
    # The shipped lock is stale against the pyproject: a sync that resolves rewrites it.
    pyproject = _LOCKED_PROJECT.replace('version = "0.1.0"', 'version = "0.1.1"')
    (src / 'pyproject.toml').write_text(pyproject)
    shipped_lock = (src / 'uv.lock').read_text()
    monkeypatch.setattr(launcher, 'ensure_pinned_checkout', lambda *args, **kwargs: src)
    monkeypatch.setattr(launcher, '_ROBOLAB_SRC', src)
    monkeypatch.setattr(launcher, '_ROBOLAB_PYTHON', sys.executable)
    monkeypatch.setattr(env_launcher, '_await_bind', lambda *args, **kwargs: None)
    # The install runs for real; only the server spawn is stubbed out.
    stub = SimpleNamespace(run=subprocess.run, Popen=lambda command, **kwargs: _StubProcess())
    monkeypatch.setattr(launcher, 'subprocess', stub)

    with _serve_droid():
        pass

    assert (src / '.venv' / 'pyvenv.cfg').is_file()
    assert (src / 'uv.lock').read_text() == shipped_lock
    assert (src / 'pyproject.toml').read_text() == pyproject


def test_the_setup_refuses_a_uv_too_old_for_the_robolab_build_config(monkeypatch, tmp_path):
    calls = tmp_path / 'uv-calls'
    uv = tmp_path / 'bin' / 'uv'
    uv.parent.mkdir()
    uv.write_text(f'#!/bin/sh\necho "$@" >> {calls}\necho "uv 0.9.30"\n')
    uv.chmod(0o755)
    monkeypatch.setenv('PATH', f'{uv.parent}{os.pathsep}{os.environ["PATH"]}')
    monkeypatch.setattr(launcher, 'ensure_pinned_checkout', lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(launcher, '_ROBOLAB_SRC', tmp_path / 'robolab')
    monkeypatch.setattr(env_launcher, '_await_bind', lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError, match=r'uv 0\.10\.0 or newer'), _serve_droid():
        pass

    assert 'sync' not in calls.read_text()


class _OneTaskEnv(EnvProtocol):
    """Answers the task listing a RoboLab server of two clones would give for one task."""

    @property
    def num_slots(self) -> int:
        return 2

    def tasks(self, spec: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                robolab_keys.RECORD_NAME: 'BananaInBowlTask',
                robolab_keys.RECORD_EPISODE_LENGTH_S: 30.0,
                protocol.TASK_INSTRUCTION: 'Put the banana in the bowl',
                robolab_keys.RECORD_INSTRUCTION_TYPE: spec[robolab_keys.SELECT_INSTRUCTION_TYPE],
            }
        ]

    def reset(self, token: Any, slots: int | None = None) -> dict[str, Any]:
        raise AssertionError('the listing needs no reset')

    def step(self, actions: dict[int, dict[str, Any]]) -> dict[str, Any]:
        raise AssertionError('the listing needs no step')

    def close(self) -> None:
        pass


def test_an_eval_with_an_env_server_drives_that_server_and_launches_none(monkeypatch):
    def launch(*args, **kwargs):
        raise AssertionError('an eval that names an env server launched one of its own')

    monkeypatch.setattr(robolab_cfg, 'serve_robolab', launch)
    with serve_env(_OneTaskEnv()) as (host, port):
        ev = robolab_cfg.banana_in_bowl.override(env_server=f'{host}:{port}').instantiate()
        trials = ev.tasks()

    assert [trial.prepare_args[eval_keys.SCENE][eval_keys.TASK] for trial in trials] == ['BananaInBowlTask']


@pytest.fixture
def served(monkeypatch) -> list[dict[str, Any]]:
    """The arguments each eval hands ``serve_robolab``, with no server launched."""
    calls: list[dict[str, Any]] = []

    def serve(env, env_dir, **kwargs):
        calls.append({'env': env, 'env_dir': env_dir, **kwargs})
        return nullcontext(('localhost', 0))

    monkeypatch.setattr(robolab_cfg, 'serve_robolab', serve)
    return calls


def test_an_eval_that_names_no_robot_serves_the_droid_rig(served):
    robolab_cfg.banana_in_bowl.instantiate()

    assert served[0]['env'] == 'droid_env:DroidEnv'
    assert served[0]['env_dir'] == launcher.ROBOT_DIR


def test_a_yam_eval_serves_the_yam_module(served):
    robolab_cfg.yam_banana_in_bowl.instantiate()

    assert served[0]['env'] == 'yam_env:YamEnv'
    assert served[0]['env_dir'] == launcher.ROBOT_DIR


class _Spawn:
    """The command and the environment of the last spawn of ``serve_robolab``, with the checkout, the sync and the
    spawn stubbed out."""

    def __init__(self) -> None:
        self.command: list[str] = []
        self.env: dict[str, str] = {}


@pytest.fixture
def spawn(monkeypatch, tmp_path) -> _Spawn:
    seen = _Spawn()
    monkeypatch.setattr(launcher, 'setup_lock', lambda cache: contextlib.nullcontext())
    monkeypatch.setattr(launcher, 'ensure_pinned_checkout', lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(env_launcher, '_await_bind', lambda *args, **kwargs: None)

    def popen(command, **kwargs):
        seen.command, seen.env = command, kwargs['env']
        return _StubProcess()

    _stub_subprocess(monkeypatch, popen)
    return seen


def test_the_robot_and_the_directory_of_its_module_reach_the_server(spawn, tmp_path):
    with launcher.serve_robolab('arm_env:ArmEnv', tmp_path / 'server'):
        pass

    assert _flag(spawn.command, '--robot') == 'arm_env:ArmEnv'
    assert spawn.env['PYTHONPATH'].split(os.pathsep) == [str(launcher._ENV_SERVER_DIR), str(tmp_path / 'server')]


@pytest.fixture
def outside_arm(monkeypatch) -> str:
    """The config path of the robot of the package outside positronic, importable as a package of its own."""
    monkeypatch.syspath_prepend(str(Path(__file__).parent / 'outside_robot'))
    return '@robolab_arm.robot.arm'


def test_an_eval_of_a_robot_from_another_package_serves_its_module(outside_arm, served):
    robolab_cfg.banana_in_bowl.override(robot=outside_arm).instantiate()

    assert served[0]['env'] == 'one_arm_env:OneArmEnv'
    assert served[0]['env_dir'] == Path(__file__).parent / 'outside_robot' / 'robolab_arm' / 'server'


def test_an_eval_of_a_robot_from_another_package_drives_a_shared_server(outside_arm):
    with serve_env(_OneTaskEnv()) as (host, port):
        ev = robolab_cfg.banana_in_bowl.override(robot=outside_arm, env_server=f'{host}:{port}').instantiate()
        trials = ev.tasks()

    assert [trial.prepare_args[eval_keys.SCENE][robolab_keys.CAMERAS] for trial in trials] == ['wrist_and_exterior']
    assert ev.embodiment.descriptor == 'remote.robolab.one_arm'
    assert {keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE} <= ev.embodiment.observations.keys()


def test_each_task_library_reaches_the_env_server(spawned, tmp_path):
    libs = (tmp_path / 'a', tmp_path / 'b')
    for lib in libs:
        (lib / '_metadata').mkdir(parents=True)
        (lib / '_metadata' / 'task_metadata.json').write_text('[]')

    with _serve_droid(task_libs=libs):
        pass

    flags = [spawned[0][i + 1] for i, arg in enumerate(spawned[0]) if arg == '--task-lib']
    assert flags == [str(lib) for lib in libs]


def test_a_directory_without_task_metadata_fails_before_any_spawn(spawned, tmp_path):
    with pytest.raises(FileNotFoundError, match='no task library'):
        with _serve_droid(task_libs=(tmp_path,)):
            pass

    assert spawned == []


def test_a_yam_eval_hands_its_task_library_to_the_yam_server(served, tmp_path):
    robolab_cfg.yam_benchmark.override(task_libs=str(tmp_path)).instantiate()

    assert served[0]['env'] == 'yam_env:YamEnv'
    assert served[0]['task_libs'] == (tmp_path.resolve(),)


def test_one_task_library_path_is_one_library(served, tmp_path):
    robolab_cfg.benchmark.override(task_libs=str(tmp_path)).instantiate()

    assert [call['task_libs'] for call in served] == [(tmp_path.resolve(),)]


def test_each_task_library_path_is_absolute_with_the_home_expanded(served, tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.chdir(tmp_path)

    robolab_cfg.benchmark.override(task_libs=['~/a', 'b']).instantiate()

    assert [call['task_libs'] for call in served] == [(tmp_path.resolve() / 'a', tmp_path.resolve() / 'b')]
