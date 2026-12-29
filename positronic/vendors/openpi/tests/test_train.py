"""The scripts that run a command of the OpenPI checkout to train a model or to compute its statistics."""

import os
from pathlib import Path
from types import ModuleType

import pytest

from positronic import utils
from positronic.tests.testing_sigterm import check_sigterm_ends_the_child, install_sleep
from positronic.vendors.openpi import stats, train


def _script_path(root: Path) -> Path:
    """The path of a script whose OpenPI checkout is ``root / 'openpi'``."""
    return root / 'positronic' / 'positronic' / 'vendors' / 'openpi' / 'script.py'


def _stand_in_openpi(script: ModuleType, root: Path) -> None:
    """Give ``script`` an OpenPI checkout under ``root``, and a ``uv`` that runs until it is stopped."""
    (root / 'openpi').mkdir()
    script.__file__ = str(_script_path(root))
    install_sleep(root / 'bin' / 'uv')
    os.environ['PATH'] = os.pathsep.join([str(root / 'bin'), os.environ['PATH']])
    script.utils.save_run_metadata = lambda *args, **kwargs: None


def _train(root: Path) -> None:
    _stand_in_openpi(train, root)
    train.main(input_path=str(root / 'lerobot'), stats_path=str(root), output_path=str(root / 'output'), exp_name='run')


def _compute_stats(root: Path) -> None:
    _stand_in_openpi(stats, root)
    stats.main(input_path=str(root / 'lerobot'), output_path=str(root / 'output'))


@pytest.mark.parametrize('script', [_train, _compute_stats])
def test_sigterm_ends_the_openpi_command_with_the_script(tmp_path, script):
    check_sigterm_ends_the_child(script, tmp_path)


@pytest.mark.parametrize(('script', 'arguments'), [(train, {'stats_path': 'stats', 'exp_name': 'run'}), (stats, {})])
def test_a_script_prints_the_variables_it_sets_and_not_the_inherited_ones(
    tmp_path, monkeypatch, capsys, script, arguments
):
    environments = []

    def run(command: list[str], env: dict[str, str], cwd: Path) -> None:
        environments.append(env)
        (cwd / 'assets').mkdir(parents=True)

    monkeypatch.setenv('INHERITED', 'inherited-value')
    monkeypatch.setattr(script, '__file__', str(_script_path(tmp_path)))
    monkeypatch.setattr(utils, 'save_run_metadata', lambda *args, **kwargs: None)
    monkeypatch.setattr(utils, 'run_and_pass_sigterm', run)
    script.main(input_path=str(tmp_path / 'lerobot'), output_path=str(tmp_path / 'output'), **arguments)

    printed = capsys.readouterr().out
    prints_inherited = 'inherited-value' in printed
    assert not prints_inherited  # `printed` stays out of this assert, because pytest prints the values of a failed one.
    assert f"'HF_LEROBOT_HOME': '{tmp_path}'" in printed
    [environment] = environments
    assert environment['HF_LEROBOT_HOME'] == str(tmp_path)
    assert environment['INHERITED'] == 'inherited-value'
