"""The scripts that run a command of the OpenPI checkout to train a model or to compute its statistics."""

import os
from pathlib import Path
from types import ModuleType

import pytest

from positronic.tests.testing_sigterm import check_sigterm_ends_the_child, install_sleep
from positronic.vendors.openpi import stats, train


def _stand_in_openpi(script: ModuleType, root: Path) -> None:
    """Give ``script`` an OpenPI checkout under ``root``, and a ``uv`` that runs until it is stopped."""
    (root / 'openpi').mkdir()
    script.__file__ = str(root / 'positronic' / 'positronic' / 'vendors' / 'openpi' / 'script.py')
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
