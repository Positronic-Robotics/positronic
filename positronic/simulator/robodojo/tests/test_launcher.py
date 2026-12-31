"""What the launcher installs, fetches and hands its env-server subprocess."""

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from positronic.simulator.robodojo import launcher
from positronic.tests.testing_sigterm import SLEEP, check_sigterm_ends_the_child

_ASSETS = ('Scenes/kitchen/table.usd', 'Robots/x5/curobo_tmp.yml')


# rules-allow: hardcoded-keys — the test writes the records that huggingface_hub writes to a local dir.
def _write_assets(src: Path, names: tuple[str, ...] = _ASSETS, revision: str = launcher._ASSETS_REVISION) -> None:
    """Write ``names`` under ``src/Assets`` with the records of a finished download of each at ``revision``."""
    for name in names:
        asset = src / 'Assets' / name
        record = src / '.cache' / 'huggingface' / 'download' / 'Assets' / f'{name}.metadata'
        for path in (asset, record):
            path.parent.mkdir(parents=True, exist_ok=True)
        asset.write_text('')
        record.write_text(f'{revision}\netag\n0\n')


_Spawn = Callable[..., SimpleNamespace]


class _StubProcess:
    """Stands in for the spawned server, and ends at once."""

    def terminate(self) -> None:
        pass

    def wait(self, timeout: float | None = None) -> int:
        return 0


@pytest.fixture
def spawn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Spawn:
    """Run one ``_spawn``, where the fetch does ``fetch`` to the checkout; return its commands, installs and server."""
    runs: list[SimpleNamespace] = []
    installs: list[tuple[list[str], dict]] = []
    server: dict = {}
    isaaclab = tmp_path / 'third_party' / 'IsaacLab' / 'source'
    for package in ('isaaclab_tasks', 'isaaclab'):
        (isaaclab / package).mkdir(parents=True)
        (isaaclab / package / 'setup.py').write_text('')
    (isaaclab / 'docs').mkdir()
    monkeypatch.setattr(launcher, 'ROBODOJO_SRC', tmp_path)
    monkeypatch.setattr(launcher, '_ROBODOJO_CACHE', tmp_path / 'cache')
    monkeypatch.setattr(launcher, '_ASSETS_FILES', len(_ASSETS))
    monkeypatch.setattr(launcher, 'ensure_pinned_checkout', lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(launcher, 'ensure_venv', lambda venv, python: venv / 'bin' / 'python')
    monkeypatch.setattr(
        launcher, 'uv_pip_install', lambda venv, args, cwd=None: installs.append((list(args), {'cwd': cwd}))
    )

    def spawn_once(fetch: Callable[[Path], None] = _write_assets, max_envs: int = 1) -> SimpleNamespace:
        def run(command: list[Any], **kwargs: Any) -> None:
            runs.append(
                SimpleNamespace(command=[str(part) for part in command], cwd=kwargs.get('cwd'), env=kwargs.get('env'))
            )
            if str(launcher._FETCH_SCRIPT) in runs[-1].command:
                fetch(tmp_path)

        def popen(command: list[str], **kwargs: Any) -> _StubProcess:
            server.update(command=command, **kwargs)
            return _StubProcess()

        monkeypatch.setattr(launcher, 'subprocess', SimpleNamespace(run=run, Popen=popen))
        launcher._spawn('localhost', 4242, max_envs)
        return SimpleNamespace(runs=runs, installs=installs, server=server, src=tmp_path)

    return spawn_once


@pytest.fixture
def spawned(spawn: _Spawn) -> SimpleNamespace:
    """The commands, the installs and the server process of one ``_spawn`` on a checkout with no assets."""
    return spawn()


def _files(args: list[str], option: tuple[str, ...]) -> set[str]:
    """The files that ``args`` give to a uv option, as the next argument or after ``=``."""
    files = {value for flag, value in zip(args, args[1:], strict=False) if flag in option}
    return files | {arg.split('=', 1)[1] for arg in args if arg.split('=', 1)[0] in option and '=' in arg}


def test_every_install_runs_in_the_checkout_under_the_pinned_versions(spawned: SimpleNamespace):
    # rules-allow: hardcoded-keys — these are the spellings that uv takes for its options.
    constraints = ('-c', '--constraint', '--constraints')
    overrides = ('--override', '--overrides')

    assert spawned.installs
    for args, options in spawned.installs:
        assert str(launcher._ROBODOJO_CONSTRAINTS) in _files(args, constraints)
        assert str(launcher._ROBODOJO_OVERRIDES) in _files(args, overrides)
        assert options['cwd'] == spawned.src


def test_each_isaac_lab_package_installs_editable(spawned: SimpleNamespace):
    source = spawned.src / 'third_party' / 'IsaacLab' / 'source'
    args = [arg for install, _ in spawned.installs for arg in install]
    editable = {args[index + 1] for index, arg in enumerate(args) if arg == '-e'}

    assert {str(source / 'isaaclab'), str(source / 'isaaclab_tasks')} <= editable
    assert str(source / 'docs') not in editable


# rules-allow: hardcoded-keys — the assertion spells the extra that cuRobo declares, so a test built from the launcher's
# own constant would check the derivation against itself.
def test_curobo_installs_editable_for_cuda_12_without_build_isolation(spawned: SimpleNamespace):
    (curobo,) = [args for args, _ in spawned.installs if '--no-build-isolation' in args]

    assert curobo[curobo.index('-e') + 1] == f'{spawned.src / "third_party" / "curobo"}[cu12]'


# rules-allow: hardcoded-keys — the test removes the variable that the Isaac app reads.
def test_a_spawn_without_home_fails_before_the_install(monkeypatch: pytest.MonkeyPatch):
    installs: list[None] = []
    monkeypatch.setattr(launcher, 'ensure_robodojo', lambda: installs.append(None))
    monkeypatch.delenv('HOME', raising=False)

    with pytest.raises(RuntimeError, match='HOME'):
        launcher._spawn('localhost', 4242)
    assert installs == []


def test_the_submodules_follow_the_pinned_checkout(spawned: SimpleNamespace):
    (update,) = [run.command for run in spawned.runs if 'submodule' in run.command]

    assert update[-2:] == [str(Path('third_party') / 'IsaacLab'), str(Path('third_party') / 'curobo')]


def _fetches(spawned: SimpleNamespace) -> list[SimpleNamespace]:
    return [run for run in spawned.runs if str(launcher._FETCH_SCRIPT) in run.command]


def _fetch(spawned: SimpleNamespace) -> SimpleNamespace:
    (fetch,) = _fetches(spawned)
    return fetch


def test_the_assets_come_from_the_pinned_revision_into_the_checkout(spawned: SimpleNamespace):
    fetch = _fetch(spawned).command

    assert fetch[-4:] == [launcher._ASSETS_REPO, launcher._ASSETS_REVISION, 'Assets', str(spawned.src)]


def test_a_start_with_the_pinned_assets_on_disk_fetches_nothing(spawn: _Spawn, tmp_path: Path):
    _write_assets(tmp_path)

    spawned = spawn()

    assert _fetches(spawned) == []
    assert spawned.server


def _a_missing_file(src: Path) -> None:
    _write_assets(src, _ASSETS[:1])


def _a_file_of_another_revision(src: Path) -> None:
    _write_assets(src, _ASSETS[:1])
    _write_assets(src, _ASSETS[1:], revision='0' * 40)


def _a_record_with_no_file(src: Path) -> None:
    _write_assets(src)
    (src / 'Assets' / _ASSETS[0]).unlink()


@pytest.mark.parametrize('write_partial', [_a_missing_file, _a_file_of_another_revision, _a_record_with_no_file])
def test_a_start_with_part_of_the_assets_fetches_them(
    spawn: _Spawn, tmp_path: Path, write_partial: Callable[[Path], None]
):
    write_partial(tmp_path)

    assert len(_fetches(spawn())) == 1


def test_a_fetch_that_leaves_part_of_the_assets_fails(spawn: _Spawn):
    with pytest.raises(RuntimeError, match=launcher._ASSETS_REVISION):
        spawn(fetch=lambda src: _write_assets(src, _ASSETS[:1]))


# rules-allow: hardcoded-keys — the assertion spells the variable that huggingface_hub reads.
def test_the_assets_download_over_plain_http(spawned: SimpleNamespace):
    # Over Xet, each file asks the hub's API for a token, and the API limits an anonymous client to a few hundred
    # requests in 5 minutes.
    assert _fetch(spawned).env['HF_HUB_DISABLE_XET'] == '1'


# rules-allow: hardcoded-keys — the assertion spells the script of RoboDojo's own setup.
def test_the_robot_configs_take_the_asset_path_after_the_fetch(spawned: SimpleNamespace):
    # cuRobo reads ``Assets/Robots/*/curobo.yml``, which RoboDojo's script writes from each ``curobo_tmp.yml``.
    (configure,) = [run for run in spawned.runs if 'update_embodiment_config_path.py' in ' '.join(run.command)]

    assert spawned.runs.index(configure) > spawned.runs.index(_fetch(spawned))
    assert configure.command[0] == str(spawned.src / '.venv-isaac60' / 'bin' / 'python')
    assert configure.cwd == str(spawned.src)


# rules-allow: hardcoded-keys — these assertions spell the names that the subprocess reads.
def test_the_server_runs_in_the_checkout_and_reaches_the_wire_modules_and_robodojo(spawned: SimpleNamespace):
    server = spawned.server

    assert server['command'][:2] == [str(spawned.src / '.venv-isaac60' / 'bin' / 'python'), str(launcher._ENV_SCRIPT)]
    assert server['cwd'] == str(spawned.src)
    assert server['env']['PYTHONPATH'].split(':') == [
        str(Path(launcher.__file__).parents[1] / 'env_server'),
        str(spawned.src),
    ]
    assert server['env']['OMNI_KIT_ACCEPT_EULA'] == 'YES'


def _pins(constraints: Path) -> list[str]:
    lines = [line.strip() for line in constraints.read_text().splitlines()]
    return [line for line in lines if line and not line.startswith('#')]


def _names(pins: Path) -> list[str]:
    return [pin.split('=')[0].split('<')[0].split('>')[0] for pin in _pins(pins)]


def test_each_package_has_one_constraint():
    names = _names(launcher._ROBODOJO_CONSTRAINTS)

    assert len(names) == len(set(names))


def test_each_override_is_the_version_that_the_constraints_pin():
    # uv ignores the constraint of a package that has an override, so a difference is a silent downgrade.
    assert set(_pins(launcher._ROBODOJO_OVERRIDES)) <= set(_pins(launcher._ROBODOJO_CONSTRAINTS))


def _flag(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


@pytest.mark.parametrize('max_envs', [1, 5])
def test_the_server_steps_the_episodes_that_the_launcher_asks_for(spawn: _Spawn, max_envs: int):
    command = spawn(max_envs=max_envs).server['command']

    assert _flag(command, '--max-envs') == str(max_envs)


def test_the_command_of_a_shared_server_passes_its_arguments_to_the_env_server(
    spawned: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
):
    argv = ['launcher', '--max-envs', '8', '--host', '0.0.0.0', '--port', '9000', '--join-deadline', '45']
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit) as exit_info:
        launcher.main()

    command = spawned.server['command']
    assert exit_info.value.code == 0
    assert _flag(command, '--max-envs') == '8'
    assert _flag(command, '--host') == '0.0.0.0'
    assert _flag(command, '--port') == '9000'
    assert _flag(command, '--join-deadline') == '45.0'


def _run_the_shared_server() -> None:
    launcher._spawn = lambda *args: subprocess.Popen(SLEEP)
    sys.argv = ['launcher', '--max-envs', '8', '--port', '9000']
    launcher.main()


def test_sigterm_ends_the_shared_server_with_its_launcher():
    check_sigterm_ends_the_child(_run_the_shared_server)
