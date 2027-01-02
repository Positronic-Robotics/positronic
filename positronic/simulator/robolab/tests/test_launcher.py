"""How a run reaches its RoboLab env server: the robot and the clone count on the server's own command line, and
an eval that shares a server some other process runs. A robot from a package outside positronic
(``outside_robot/robolab_arm``) reaches the server by the same path as the DROID rig and the YAM.

Nothing here spawns RoboLab: the spawn needs its pinned checkout and the whole Isaac Lab stack.
"""

import importlib
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

from positronic import keys
from positronic.cfg.eval.sim import robolab as robolab_cfg
from positronic.drivers.roboarm.standalone import motion_guard
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import launcher as env_launcher
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.server import EnvProtocol
from positronic.simulator.env_server.tests.conftest import serve_env
from positronic.simulator.robolab import keys as robolab_keys
from positronic.simulator.robolab import launcher
from positronic.tests.testing_sigterm import SLEEP, check_sigterm_ends_the_child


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
def spawn_envs() -> list[dict[str, str]]:
    """The environment of each spawn that ``spawned`` records."""
    return []


@pytest.fixture
def spawned(monkeypatch, spawn_envs) -> list[list[str]]:
    """The command lines ``serve_robolab`` would have spawned, with the checkout and the sync stubbed out."""
    commands: list[list[str]] = []
    monkeypatch.setattr(launcher, 'ensure_pinned_checkout', lambda *args, **kwargs: launcher._ROBOLAB_SRC)
    # Nothing binds the port here, so the wait for it is stubbed out.
    monkeypatch.setattr(env_launcher, '_await_bind', lambda *args, **kwargs: None)

    def popen(command, **kwargs):
        commands.append(command)
        spawn_envs.append(kwargs['env'])
        return _StubProcess()

    _stub_subprocess(monkeypatch, popen)
    return commands


def _flag(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def test_a_run_that_names_no_clone_count_serves_one_scene(spawned):
    with launcher.serve_robolab():
        pass

    assert _flag(spawned[0], '--max-envs') == '1'


def test_the_clone_count_and_the_host_reach_the_env_server(spawned):
    with launcher.serve_robolab(host='0.0.0.0', max_envs=16):
        pass

    assert _flag(spawned[0], '--max-envs') == '16'
    assert _flag(spawned[0], '--host') == '0.0.0.0'


def test_the_join_deadline_of_a_shared_server_reaches_the_env_server(spawned, monkeypatch):
    argv = ['launcher', '--max-envs', '8', '--port', '9000', '--join-deadline', '45']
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
    monkeypatch.setattr(launcher, 'sync_args', lambda stack: ['--python', sys.executable, '--extra', stack.value])
    monkeypatch.setattr(env_launcher, '_await_bind', lambda *args, **kwargs: None)
    # The install runs for real; only the server spawn is stubbed out.
    stub = SimpleNamespace(run=subprocess.run, Popen=lambda command, **kwargs: _StubProcess())
    monkeypatch.setattr(launcher, 'subprocess', stub)

    with launcher.serve_robolab():
        pass

    assert (src / '.venv' / 'pyvenv.cfg').is_file()
    assert (src / 'uv.lock').read_text() == shipped_lock
    assert (src / 'pyproject.toml').read_text() == pyproject


class _UvRun(NamedTuple):
    command: list[str]
    venv: str | None


@pytest.fixture
def synced(monkeypatch: pytest.MonkeyPatch) -> list[_UvRun]:
    """Each ``uv`` run of the setup and the venv it uses, with the checkout, the run and the spawn stubbed out."""
    runs: list[_UvRun] = []
    monkeypatch.setattr(launcher, 'ensure_pinned_checkout', lambda *args, **kwargs: launcher._ROBOLAB_SRC)
    monkeypatch.setattr(env_launcher, '_await_bind', lambda *args, **kwargs: None)

    def record(command: list[str], env: dict[str, str] | None) -> None:
        runs.append(_UvRun(command, (env or {}).get('UV_PROJECT_ENVIRONMENT')))

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        record(command, kwargs.get('env'))
        return subprocess.CompletedProcess(command, 0, 'uv 0.13.7\n')

    def popen(command: list[str], **kwargs: Any) -> _StubProcess:
        record(command, kwargs.get('env'))
        return _StubProcess()

    monkeypatch.setattr(launcher, 'subprocess', SimpleNamespace(run=run, Popen=popen))
    return runs


def _uv(runs: list[_UvRun], verb: str) -> _UvRun:
    """The one ``uv <verb>`` run of ``runs``."""
    (found,) = [run for run in runs if run.command[:2] == ['uv', verb]]
    return found


def _python_and_extra(command: list[str]) -> tuple[str, str | None]:
    return _flag(command, '--python'), _flag(command, '--extra') if '--extra' in command else None


def test_a_host_that_names_no_isaac_stack_installs_and_serves_isaac_sim_5(
    synced: list[_UvRun], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv(launcher.ISAAC_STACK_ENV, raising=False)

    with launcher.serve_robolab():
        pass

    sync, spawn = _uv(synced, 'sync'), _uv(synced, 'run')
    assert _python_and_extra(sync.command) == ('3.11', 'isaac50')
    assert _python_and_extra(spawn.command) == ('3.11', None)
    assert '--with' not in spawn.command
    # The venv that hosts set up before this stack choice hold.
    assert sync.venv == spawn.venv == str(launcher._ROBOLAB_SRC / '.venv')


def test_a_host_that_names_isaac_sim_6_installs_and_serves_it_on_python_3_12(
    synced: list[_UvRun], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(launcher.ISAAC_STACK_ENV, 'isaac60')

    with launcher.serve_robolab():
        pass

    sync, spawn = _uv(synced, 'sync'), _uv(synced, 'run')
    assert _python_and_extra(sync.command) == ('3.12', 'isaac60')
    assert _python_and_extra(spawn.command) == ('3.12', None)
    # The env server imports websockets, which the Python 3.12 venv of RoboLab does not hold.
    assert _flag(spawn.command, '--with') == 'websockets==17.1'


def test_each_isaac_stack_syncs_and_serves_its_own_venv(synced: list[_UvRun], monkeypatch: pytest.MonkeyPatch):
    venvs = {}
    for stack in launcher.IsaacStack:
        monkeypatch.setenv(launcher.ISAAC_STACK_ENV, stack.value)
        with launcher.serve_robolab():
            pass
        sync, spawn = _uv(synced, 'sync'), _uv(synced, 'run')
        assert sync.venv == spawn.venv
        venvs[stack] = sync.venv
        synced.clear()

    assert len(set(venvs.values())) == len(launcher.IsaacStack)


def test_isaac_sim_6_serves_with_no_geometry_streaming(synced: list[_UvRun], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(launcher.ISAAC_STACK_ENV, launcher.IsaacStack.ISAAC60)

    with launcher.serve_robolab():
        pass

    (kit_args,) = [arg for arg in _uv(synced, 'run').command if arg.startswith('--kit_args=')]
    assert '--/persistent/UJITSO/geometry=false' in kit_args.removeprefix('--kit_args=').split()


def test_an_unknown_isaac_stack_fails_before_the_setup(synced: list[_UvRun], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(launcher.ISAAC_STACK_ENV, 'isaac45')

    with pytest.raises(ValueError, match=r'POSITRONIC_ROBOLAB_ISAAC names one of isaac50, isaac60'):
        with launcher.serve_robolab():
            pass

    assert synced == []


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

    with pytest.raises(RuntimeError, match=r'uv 0\.10\.0 or newer'), launcher.serve_robolab():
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

    def reset(self, token: Any, draws: dict[int, Any], slots: int | None = None) -> dict[str, Any]:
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


def _python_path(robot_dir: Path) -> list[str]:
    return [str(launcher._ENV_SERVER_DIR), str(robot_dir), str(Path(motion_guard.__file__).parent)]


def test_a_run_that_names_no_robot_serves_the_droid_rig(spawned, spawn_envs):
    with launcher.serve_robolab():
        pass

    assert _flag(spawned[0], '--robot') == 'droid_env:DroidEnv'
    assert spawn_envs[0]['PYTHONPATH'].split(os.pathsep) == _python_path(launcher.ROBOT_DIR)


def test_a_yam_run_serves_the_yam_from_the_same_checkout(spawned):
    with launcher.serve_robolab(robot=robolab_keys.YAM):
        pass

    assert _flag(spawned[0], '--robot') == 'yam_env:YamEnv'
    assert _flag(spawned[0], '--project') == str(launcher._ROBOLAB_SRC)


@pytest.mark.parametrize(
    'robot',
    [robolab_keys.DROID, robolab_cfg.droid, robolab_cfg.droid.instantiate()],
    ids=['name', 'config', 'instance'],
)
def test_a_robot_reaches_the_server_as_a_name_a_config_or_an_instance(spawned, spawn_envs, robot):
    with launcher.serve_robolab(robot=robot):
        pass

    assert _flag(spawned[0], '--robot') == 'droid_env:DroidEnv'
    assert spawn_envs[0]['PYTHONPATH'].split(os.pathsep) == _python_path(launcher.ROBOT_DIR)


@pytest.mark.parametrize(
    ('config', 'name', 'env'),
    [
        (robolab_cfg.benchmark, robolab_keys.DROID, 'droid_env:DroidEnv'),
        (robolab_cfg.yam_benchmark, robolab_keys.YAM, 'yam_env:YamEnv'),
        (robolab_cfg.yam_abc_bottles_in_bin, robolab_keys.YAM_ABC, 'yam_env:YamAbcEnv'),
    ],
)
def test_the_robot_a_platform_reads_from_a_named_config_is_a_name_that_the_launcher_serves(spawned, config, name, env):
    robot = config.kwargs['robot']
    with launcher.serve_robolab(robot=robot, max_envs=4, task_libs=()):
        pass

    assert robot == name
    assert _flag(spawned[0], '--robot') == env


def test_an_unknown_robot_name_fails_before_any_spawn(spawned):
    with pytest.raises(ValueError, match=r"one of \('droid', 'yam', 'yam_abc'\), not 'franka'"):
        launcher.serve_robolab(robot='franka')

    assert spawned == []


def test_an_eval_of_an_unknown_robot_name_fails(served):
    with pytest.raises(ValueError, match=r"one of \('droid', 'yam', 'yam_abc'\), not 'franka'"):
        robolab_cfg.banana_in_bowl.override(robot='franka').instantiate()

    assert served == []


def test_a_shared_yam_server_serves_the_yam(spawned, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['launcher', '--robot', robolab_keys.YAM, '--max-envs', '8', '--port', '9000'])
    with pytest.raises(SystemExit):
        launcher.main()

    assert _flag(spawned[0], '--robot') == 'yam_env:YamEnv'


@pytest.fixture
def outside_arm(monkeypatch) -> str:
    """The config path of the robot of the package outside positronic, importable as a package of its own."""
    monkeypatch.syspath_prepend(str(Path(__file__).parent / 'outside_robot'))
    return '@robolab_arm.robot.arm'


_OUTSIDE_SERVER_DIR = Path(__file__).parent / 'outside_robot' / 'robolab_arm' / 'server'


def test_a_robot_from_another_package_reaches_the_server_with_its_module_directory(outside_arm, spawned, spawn_envs):
    arm = importlib.import_module('robolab_arm.robot').arm.instantiate()

    with launcher.serve_robolab(robot=arm):
        pass

    assert _flag(spawned[0], '--robot') == 'one_arm_env:OneArmEnv'
    assert spawn_envs[0]['PYTHONPATH'].split(os.pathsep) == _python_path(_OUTSIDE_SERVER_DIR)


def test_the_config_a_platform_reads_from_an_eval_of_a_robot_from_another_package_reaches_the_server(
    outside_arm, spawned, spawn_envs
):
    robot = robolab_cfg.banana_in_bowl.override(robot=outside_arm).kwargs['robot']
    with launcher.serve_robolab(robot=robot, max_envs=4, task_libs=()):
        pass

    assert _flag(spawned[0], '--robot') == 'one_arm_env:OneArmEnv'
    assert spawn_envs[0]['PYTHONPATH'].split(os.pathsep) == _python_path(_OUTSIDE_SERVER_DIR)


def test_a_shared_server_of_a_robot_from_another_package_gets_its_module_directory(spawned, spawn_envs, monkeypatch):
    argv = ['launcher', '--robot-env', 'one_arm_env:OneArmEnv', '--robot-dir', str(_OUTSIDE_SERVER_DIR)]
    monkeypatch.setattr(sys, 'argv', [*argv, '--max-envs', '8', '--port', '9000'])
    with pytest.raises(SystemExit):
        launcher.main()

    assert _flag(spawned[0], '--robot') == 'one_arm_env:OneArmEnv'
    assert spawn_envs[0]['PYTHONPATH'].split(os.pathsep) == _python_path(_OUTSIDE_SERVER_DIR)


def _run_the_shared_server() -> None:
    launcher._spawn = lambda *args: subprocess.Popen(SLEEP)
    sys.argv = ['launcher', '--max-envs', '8', '--port', '9000']
    launcher.main()


def test_sigterm_ends_the_shared_server_with_its_launcher():
    check_sigterm_ends_the_child(_run_the_shared_server)


def test_a_robot_env_without_its_directory_is_refused(spawned, monkeypatch):
    argv = ['launcher', '--robot-env', 'one_arm_env:OneArmEnv', '--max-envs', '8', '--port', '9000']
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit) as exit_info:
        launcher.main()

    assert exit_info.value.code == 2
    assert spawned == []


@pytest.mark.parametrize(
    ('env', 'env_dir', 'error'),
    [
        ('one_arm_env', _OUTSIDE_SERVER_DIR, ValueError),
        ('one_arm_env:OneArmEnv', _OUTSIDE_SERVER_DIR / 'missing', FileNotFoundError),
    ],
    ids=['no-class', 'no-directory'],
)
def test_a_malformed_robot_env_fails_before_the_setup(spawned, monkeypatch, env, env_dir, error):
    def setup(*args, **kwargs):
        raise AssertionError('the setup ran for a malformed robot env')

    monkeypatch.setattr(launcher, 'ensure_pinned_checkout', setup)
    argv = ['launcher', '--robot-env', env, '--robot-dir', str(env_dir), '--max-envs', '8', '--port', '9000']
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(error):
        launcher.main()

    assert spawned == []


@pytest.fixture
def served(monkeypatch) -> list[dict[str, Any]]:
    """The arguments each eval hands ``serve_robolab``, with no server launched."""
    calls: list[dict[str, Any]] = []

    def serve(**kwargs):
        calls.append(kwargs)
        return nullcontext(('localhost', 0))

    monkeypatch.setattr(robolab_cfg, 'serve_robolab', serve)
    return calls


def test_an_eval_that_names_no_robot_serves_the_droid_module(served):
    robolab_cfg.banana_in_bowl.instantiate()

    assert served[0]['robot'].env == 'droid_env:DroidEnv'
    assert served[0]['robot'].env_dir == launcher.ROBOT_DIR


def test_a_yam_eval_serves_the_yam_module(served):
    robolab_cfg.yam_banana_in_bowl.instantiate()

    assert served[0]['robot'].env == 'yam_env:YamEnv'


def test_an_eval_of_a_robot_from_another_package_serves_its_module(outside_arm, served):
    robolab_cfg.banana_in_bowl.override(robot=outside_arm).instantiate()

    assert served[0]['robot'].env == 'one_arm_env:OneArmEnv'
    assert served[0]['robot'].env_dir == _OUTSIDE_SERVER_DIR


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

    with launcher.serve_robolab(task_libs=libs):
        pass

    flags = [spawned[0][i + 1] for i, arg in enumerate(spawned[0]) if arg == '--task-lib']
    assert flags == [str(lib) for lib in libs]


def test_a_directory_without_task_metadata_fails_before_any_spawn(spawned, tmp_path):
    with pytest.raises(FileNotFoundError, match='no task library'):
        with launcher.serve_robolab(task_libs=(tmp_path,)):
            pass

    assert spawned == []


def test_a_yam_server_gets_its_task_library(spawned, tmp_path):
    (tmp_path / '_metadata').mkdir()
    (tmp_path / '_metadata' / 'task_metadata.json').write_text('[]')

    with launcher.serve_robolab(robot=robolab_keys.YAM, task_libs=(tmp_path,)):
        pass

    command = spawned[0]
    assert command[command.index('--robot') + 1] == 'yam_env:YamEnv'
    assert [command[i + 1] for i, arg in enumerate(command) if arg == '--task-lib'] == [str(tmp_path)]


def test_one_task_library_path_is_one_library(served, tmp_path):
    robolab_cfg.benchmark.override(task_libs=str(tmp_path)).instantiate()

    assert [call['task_libs'] for call in served] == [(tmp_path.resolve(),)]


def test_each_task_library_path_is_absolute_with_the_home_expanded(served, tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.chdir(tmp_path)

    robolab_cfg.benchmark.override(task_libs=['~/a', 'b']).instantiate()

    assert [call['task_libs'] for call in served] == [(tmp_path.resolve() / 'a', tmp_path.resolve() / 'b')]
