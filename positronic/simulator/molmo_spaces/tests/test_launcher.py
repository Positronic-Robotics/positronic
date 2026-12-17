"""The MolmoSpaces environment install, checked without uv or the network."""

import subprocess
import sys
import tomllib
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

from positronic.simulator.env_server.client import EnvConnection
from positronic.simulator.molmo_spaces import launcher


class _Site:
    """A directory of installed package metadata, which the requirements check reads from ``PYTHONPATH``."""

    def __init__(self, path: Path):
        self.path = path

    def install(self, name: str, version: str, requires: tuple[str, ...] = ()) -> None:
        info = self.path / f'{name.replace("-", "_")}-{version}.dist-info'
        info.mkdir(parents=True)
        lines = ['Metadata-Version: 2.1', f'Name: {name}', f'Version: {version}']
        (info / 'METADATA').write_text('\n'.join([*lines, *(f'Requires-Dist: {r}' for r in requires)]) + '\n')


# What MolmoSpaces declares, in the form of its `pyproject.toml`: a base requirement and one per extra. No
# environment of the tests installs these names, so the check finds each one only in the test's own site.
_BASE, _ENGINE = 'molmo-test-base', 'molmo-test-engine'
_DECLARED = (_BASE, f'{_ENGINE}~=3.5.0; extra == "mujoco"', f'{_ENGINE}==3.7.1; extra == "mujoco-filament"')


@pytest.fixture
def install(tmp_path, monkeypatch):
    """Run ``ensure_molmo_venv`` with this interpreter as the MolmoSpaces one, and yield the uv install arguments."""
    installs: list[list[str]] = []
    site = _Site(tmp_path / 'site')
    site.install('molmo-spaces', '0.1.0', _DECLARED)
    site.install(_BASE, '1.0.0')
    monkeypatch.setenv('PYTHONPATH', str(site.path))
    monkeypatch.setattr(launcher, '_MOLMO_SRC', tmp_path / 'src')
    monkeypatch.setattr(launcher, 'ensure_pinned_checkout', lambda repo, commit, src: src)
    monkeypatch.setattr(launcher, 'ensure_venv', lambda venv, python: Path(sys.executable))
    monkeypatch.setattr(launcher, 'uv_pip_install', lambda venv, args, cwd=None: installs.append(list(args)))

    def run() -> list[str]:
        launcher.ensure_molmo_venv()
        (args,) = installs
        return args

    return site, run


def test_the_install_passes_the_overrides(install):
    site, run = install
    site.install(_ENGINE, '3.5.0')

    args = run()

    assert args[args.index('--override') + 1] == str(launcher._MOLMO_OVERRIDES)


@pytest.mark.parametrize('engine', [None, '4.0.1'], ids=['missing', 'outside_the_range'])
def test_the_install_refuses_a_package_that_misses_the_range_molmospaces_declares_for_an_installed_extra(
    install, engine
):
    site, run = install
    if engine is not None:
        site.install(_ENGINE, engine)

    with pytest.raises(subprocess.CalledProcessError):
        run()


def test_the_install_ignores_what_molmospaces_declares_for_an_extra_it_does_not_install(install):
    site, run = install
    site.install(_ENGINE, '3.5.0')

    run()


def test_the_install_checks_the_requirements_with_a_bound_before_it_releases_the_setup_lock(install, monkeypatch):
    site, run = install
    site.install(_ENGINE, '3.5.0')
    events: list[str] = []
    timeouts: list[float] = []

    @contextmanager
    def setup_lock(cache):
        events.append('lock')
        yield
        events.append('unlock')

    def check(command, **kwargs):
        events.append('check')
        timeouts.append(kwargs['timeout'])
        return subprocess.run(command, **kwargs)

    monkeypatch.setattr(launcher, 'setup_lock', setup_lock)
    monkeypatch.setattr(launcher, 'subprocess', SimpleNamespace(run=check))

    run()

    assert events == ['lock', 'check', 'unlock']
    assert timeouts == [launcher._REQUIREMENTS_CHECK_TIMEOUT_S]


def _requirements(path: Path) -> list[Requirement]:
    lines = path.read_text().splitlines()
    return [Requirement(line) for line in lines if line.strip() and not line.startswith('#')]


def test_the_overrides_keep_out_evdev_on_every_platform():
    (evdev,) = _requirements(launcher._MOLMO_OVERRIDES)
    assert evdev.name == 'evdev'
    assert evdev.marker is not None
    for platform in ('linux', 'darwin'):
        assert not evdev.marker.evaluate({'sys_platform': platform})


def _constrained_version(name: str) -> Version:
    (pin,) = (requirement for requirement in _requirements(launcher._MOLMO_CONSTRAINTS) if requirement.name == name)
    (exact,) = pin.specifier
    return Version(exact.version)


_MAIN_LOCK = Path(__file__).resolve().parents[4] / 'uv.lock'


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


def test_the_launcher_command_serves_its_port_and_starts_each_env_server_with_its_hook_root(tmp_path, monkeypatch):
    commands: list[list[str]] = []
    monkeypatch.setenv(launcher.mapping.ASSETS_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(launcher, 'ensure_molmo_venv', lambda: Path(sys.executable))
    monkeypatch.setattr(launcher, 'subprocess', SimpleNamespace(Popen=lambda command, env: commands.append(command)))
    monkeypatch.setattr(launcher, 'HookRouter', _Router)
    monkeypatch.setattr(_Router, 'made', [])
    monkeypatch.setattr(sys, 'argv', ['launcher', '--port', '8765', '--hook-root', str(tmp_path)])

    launcher.main()

    (router,) = _Router.made
    assert (router.port, router.hook_root) == (8765, tmp_path)
    router.spawn('localhost', 8766)
    (command,) = commands
    assert command[command.index('--port') + 1] == '8766'
    assert command[command.index('--hook-root') + 1] == str(tmp_path)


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
