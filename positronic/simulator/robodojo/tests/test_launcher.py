"""What the launcher installs, fetches and hands its env-server subprocess."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from positronic.simulator.robodojo import launcher


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The commands, the installs and the server process of one ``_spawn``."""
    runs: list[SimpleNamespace] = []
    installs: list[tuple[list[str], dict]] = []
    server: dict = {}
    isaaclab = tmp_path / 'third_party' / 'IsaacLab' / 'source'
    for package in ('isaaclab_tasks', 'isaaclab'):
        (isaaclab / package).mkdir(parents=True)
        (isaaclab / package / 'setup.py').write_text('')
    (isaaclab / 'docs').mkdir()
    monkeypatch.setattr(launcher, '_ROBODOJO_SRC', tmp_path)
    monkeypatch.setattr(launcher, '_ROBODOJO_CACHE', tmp_path / 'cache')
    monkeypatch.setattr(launcher, 'ensure_pinned_checkout', lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(launcher, 'ensure_venv', lambda venv, python: venv / 'bin' / 'python')
    monkeypatch.setattr(
        launcher, 'uv_pip_install', lambda venv, args, cwd=None: installs.append((list(args), {'cwd': cwd}))
    )
    monkeypatch.setattr(
        launcher,
        'subprocess',
        SimpleNamespace(
            run=lambda command, **kwargs: runs.append(
                SimpleNamespace(command=[str(part) for part in command], cwd=kwargs.get('cwd'), env=kwargs.get('env'))
            ),
            Popen=lambda command, **kwargs: server.update(command=command, **kwargs),
        ),
    )
    launcher._spawn('localhost', 4242)
    return SimpleNamespace(runs=runs, installs=installs, server=server, src=tmp_path)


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


def _fetch(spawned: SimpleNamespace) -> SimpleNamespace:
    (fetch,) = [run for run in spawned.runs if str(launcher._FETCH_SCRIPT) in run.command]
    return fetch


def test_the_assets_come_from_the_pinned_revision_into_the_checkout(spawned: SimpleNamespace):
    fetch = _fetch(spawned).command

    assert fetch[-4:] == [launcher._ASSETS_REPO, launcher._ASSETS_REVISION, 'Assets', str(spawned.src)]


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
    assert configure.command[0] == str(spawned.src / '.venv' / 'bin' / 'python')
    assert configure.cwd == str(spawned.src)


# rules-allow: hardcoded-keys — these assertions spell the names that the subprocess reads.
def test_the_server_runs_in_the_checkout_and_reaches_the_wire_modules_and_robodojo(spawned: SimpleNamespace):
    server = spawned.server

    assert server['command'][:2] == [str(spawned.src / '.venv' / 'bin' / 'python'), str(launcher._ENV_SCRIPT)]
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


def test_isaac_sims_starlette_overrides_the_pin_of_isaac_lab():
    # Isaac Lab pins starlette==0.49.1, and Isaac Sim's fastapi takes starlette<0.46: uv resolves neither alone.
    assert 'starlette==0.45.3' in _pins(launcher._ROBODOJO_OVERRIDES)
