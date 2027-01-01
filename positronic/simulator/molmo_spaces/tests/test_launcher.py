"""The MolmoSpaces environment install, checked without uv or the network."""

import os
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from positronic.drivers.roboarm.standalone import motion_guard
from positronic.simulator.env_server.client import EnvConnection
from positronic.simulator.env_server.launcher import PYTHONPATH_ENV
from positronic.simulator.molmo_spaces import launcher

_MAIN_LOCK = Path(__file__).resolve().parents[4] / 'uv.lock'


def test_the_install_passes_the_overrides(tmp_path, monkeypatch):
    installs: list[list[str]] = []
    monkeypatch.setattr(launcher, '_MOLMO_SRC', tmp_path / 'src')
    monkeypatch.setattr(launcher, 'ensure_pinned_checkout', lambda repo, commit, src: src)
    monkeypatch.setattr(launcher, 'ensure_venv', lambda venv, python: venv / 'bin' / 'python')
    monkeypatch.setattr(launcher, 'uv_pip_install', lambda venv, args, cwd=None: installs.append(list(args)))

    launcher.ensure_molmo_venv()

    (args,) = installs
    assert args[args.index('--override') + 1] == str(launcher._MOLMO_OVERRIDES)


def test_the_server_reaches_the_wire_modules_its_own_and_the_shared_arm_modules():
    assert launcher.molmo_subprocess_env()[PYTHONPATH_ENV].split(os.pathsep) == [
        str(launcher._ENV_SERVER_DIR),
        str(launcher._MAPPING_DIR),
        str(Path(motion_guard.__file__).parent),
    ]


def _requirements(path: Path) -> list[Requirement]:
    lines = path.read_text().splitlines()
    return [Requirement(line) for line in lines if line.strip() and not line.startswith('#')]


def test_the_overrides_keep_out_evdev_on_every_platform():
    (evdev,) = (override for override in _requirements(launcher._MOLMO_OVERRIDES) if override.name == 'evdev')
    assert evdev.marker is not None
    for platform in ('linux', 'darwin'):
        assert not evdev.marker.evaluate({'sys_platform': platform})


def _constrained_version(name: str) -> Version:
    (pin,) = (requirement for requirement in _requirements(launcher._MOLMO_CONSTRAINTS) if requirement.name == name)
    (exact,) = pin.specifier
    return Version(exact.version)


def test_the_overrides_and_the_constraints_pin_one_version_of_mujoco_and_of_its_warp_backend():
    """``mujoco-warp`` fails at import on a MuJoCo of another version."""
    pins = {pin.name: pin.specifier for pin in _requirements(launcher._MOLMO_OVERRIDES)}
    version = _constrained_version('mujoco')
    assert _constrained_version('mujoco-warp') == version
    assert pins['mujoco'] == pins['mujoco-warp'] == SpecifierSet(f'=={version}')


def _locked_version(name: str) -> Version:
    (package,) = (package for package in tomllib.loads(_MAIN_LOCK.read_text())['package'] if package['name'] == name)
    return Version(package['version'])


def test_the_constraints_pin_certifi_no_older_than_the_main_lock():
    """certifi holds the trusted CAs, so an older release still trusts a CA that the main lock removed."""
    assert _constrained_version('certifi') >= _locked_version('certifi')


class _Router:
    """A ``HookRouter`` that records its arguments and serves nothing."""

    made: list['_Router'] = []

    def __init__(self, spawn, hook_root, host, port):
        self.spawn, self.hook_root, self.host, self.port = spawn, hook_root, host, port
        _Router.made.append(self)

    def serve_forever(self) -> None:
        pass


class _Popen:
    """The command and the environment of each process that the launcher starts."""

    def __init__(self) -> None:
        self.started: list[tuple[list[str], dict[str, str]]] = []

    def __call__(self, command: list[str], env: dict[str, str]) -> None:
        self.started.append((command, env))


def _hook_file(directory: Path) -> launcher.mapping.HookFile:
    path = directory / 'droid_hook.py'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('')
    return launcher.mapping.HookFile.read(path)


@pytest.fixture
def launched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Popen:
    """The processes that the env servers of the launcher command start."""
    popen = _Popen()
    monkeypatch.setenv(launcher.mapping.ASSETS_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(launcher, 'ensure_molmo_venv', lambda: Path(sys.executable))
    monkeypatch.setattr(launcher, 'subprocess', SimpleNamespace(Popen=popen))
    monkeypatch.setattr(launcher, 'HookRouter', _Router)
    monkeypatch.setattr(_Router, 'made', [])
    return popen


def test_the_launcher_command_serves_its_port_and_starts_each_env_server_with_its_hook_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launched: _Popen
) -> None:
    monkeypatch.setattr(sys, 'argv', ['launcher', '--port', '8765', '--hook-root', str(tmp_path)])

    launcher.main()

    (router,) = _Router.made
    assert (router.port, router.hook_root) == (8765, tmp_path)
    router.spawn(None, 'localhost', 8766)
    ((command, _),) = launched.started
    assert command[command.index('--port') + 1] == '8766'
    assert command[command.index('--hook-root') + 1] == str(tmp_path)


def test_the_env_server_of_a_hook_file_gets_the_variables_of_each_directory_that_holds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launched: _Popen
) -> None:
    root = tmp_path / 'hooks'
    argv = ['launcher', '--port', '8765', '--hook-root', str(root)]
    argv += ['--hook-env', str(root / 'fixed'), 'OBJECTS=fixed', '--hook-env', str(root), 'OBJECTS=root']
    argv += ['--hook-env', str(root), 'SHARED=1']
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.delenv('OBJECTS', raising=False)
    launcher.main()
    (router,) = _Router.made

    for hook_file in (_hook_file(root / 'fixed' / 'closed_loop'), _hook_file(root / 'v8'), None):
        router.spawn(hook_file, 'localhost', 8766)

    envs = [env for _, env in launched.started]
    assert [(env.get('OBJECTS'), env.get('SHARED')) for env in envs] == [('fixed', '1'), ('root', '1'), (None, None)]


def test_the_launcher_command_refuses_a_hook_env_directory_outside_the_hook_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launched: _Popen
) -> None:
    argv = ['launcher', '--port', '8765', '--hook-root', str(tmp_path / 'hooks')]
    monkeypatch.setattr(sys, 'argv', [*argv, '--hook-env', str(tmp_path / 'other'), 'OBJECTS=x'])

    with pytest.raises(ValueError, match='is not under the hook root'):
        launcher.main()
    assert _Router.made == []


def test_the_launcher_command_refuses_a_hook_env_pythonpath_that_hides_the_env_server_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launched: _Popen
) -> None:
    argv = ['launcher', '--port', '8765', '--hook-root', str(tmp_path)]
    monkeypatch.setattr(sys, 'argv', [*argv, '--hook-env', str(tmp_path), f'{PYTHONPATH_ENV}={tmp_path}'])

    with pytest.raises(ValueError, match=PYTHONPATH_ENV):
        launcher.main()
    assert _Router.made == []


def test_the_launcher_command_refuses_a_hook_env_variable_without_a_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launched: _Popen
) -> None:
    argv = ['launcher', '--port', '8765', '--hook-root', str(tmp_path)]
    monkeypatch.setattr(sys, 'argv', [*argv, '--hook-env', str(tmp_path), 'OBJECTS'])

    with pytest.raises(SystemExit):
        launcher.main()
    assert _Router.made == []


def test_the_launcher_command_starts_each_env_server_with_the_script_of_the_robot_it_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setenv(launcher.mapping.ASSETS_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(launcher, 'ensure_molmo_venv', lambda: Path(sys.executable))
    monkeypatch.setattr(launcher, 'subprocess', SimpleNamespace(Popen=lambda command, env: commands.append(command)))
    monkeypatch.setattr(launcher, 'HookRouter', _Router)
    monkeypatch.setattr(_Router, 'made', [])
    monkeypatch.setattr(sys, 'argv', ['launcher', '--port', '8765', '--robot', 'yam'])

    launcher.main()

    (router,) = _Router.made
    router.spawn(None, 'localhost', 8766)
    (command,) = commands
    assert Path(command[1]).name == 'yam_env.py'


def test_a_served_router_names_its_robot_and_refuses_an_unknown_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setenv(launcher.mapping.ASSETS_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(launcher, 'subprocess', SimpleNamespace(Popen=lambda command: commands.append(command)))

    launcher._spawn_router(launcher.Robot.YAM, None, {}, 'localhost', 8765)
    monkeypatch.setattr(sys, 'argv', ['launcher', '--port', '8765', '--robot', 'franka'])
    with pytest.raises(SystemExit) as exc:
        launcher.main()
    assert exc.value.code == 2

    (command,) = commands
    assert command[command.index('--robot') + 1] == 'yam'


def test_a_launched_server_routes_by_hook_file_and_starts_no_env_server_for_a_refused_one(tmp_path, monkeypatch):
    monkeypatch.setenv(launcher.mapping.ASSETS_DIR_ENV, str(tmp_path))
    hook = tmp_path / 'outside' / 'droid_hook.py'
    hook.parent.mkdir()
    hook.write_text('')

    with launcher.serve_molmo_spaces(hook_root=tmp_path / 'hooks') as (host, port):
        connection = EnvConnection(host, port, connect_deadline=60.0)
        try:
            with pytest.raises(RuntimeError, match='is not under the hook root'):
                connection.tasks(launcher.mapping.HookFile.read(hook).request())
        finally:
            connection.close()
