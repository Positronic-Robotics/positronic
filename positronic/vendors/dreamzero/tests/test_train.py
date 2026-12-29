from pathlib import Path

import pos3

from positronic.tests.testing_sigterm import check_sigterm_ends_the_child, install_sleep
from positronic.vendors.dreamzero import train


def _train(root: Path) -> None:
    """Train in a DreamZero checkout under ``root``, with a ``torchrun`` that runs until it is stopped."""
    (root / 'dreamzero').mkdir()
    train.__file__ = str(root / 'positronic' / 'positronic' / 'vendors' / 'dreamzero' / 'train.py')
    install_sleep(root / 'venv' / 'bin' / 'torchrun')
    train.utils.save_run_metadata = lambda *args, **kwargs: None
    with pos3.mirror():
        train.main(
            input_path=str(root), output_path=str(root / 'output'), exp_name='run', dreamzero_venv=str(root / 'venv')
        )


def test_sigterm_ends_the_dreamzero_command_with_the_script(tmp_path):
    check_sigterm_ends_the_child(_train, tmp_path)
