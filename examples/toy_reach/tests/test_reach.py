import importlib
import sys
from pathlib import Path

import pos3
import pytest

from positronic.cli.eval.run import main
from positronic.dataset.local_dataset import LocalDataset
from positronic.eval import keys as eval_keys


def _toy_reach_modules() -> list[str]:
    return [name for name in sys.modules if name == 'toy_reach' or name.startswith('toy_reach.')]


@pytest.fixture
def toy_reach(monkeypatch):
    """Make `toy_reach` importable as a package of its own, as `PYTHONPATH=examples/toy_reach` does.

    A test of positronic imports a fake `toy_reach`, so the fixture removes every `toy_reach` module before and after.
    """
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    for name in _toy_reach_modules():
        monkeypatch.delitem(sys.modules, name)
    yield
    for name in _toy_reach_modules():
        sys.modules.pop(name)


@pytest.mark.timeout(60.0)
def test_the_policy_touches_every_marker(toy_reach, tmp_path: Path):
    reach = importlib.import_module('toy_reach.evals').reach
    go_to_marker = importlib.import_module('toy_reach.policies').go_to_marker

    recording = tmp_path / 'recording'
    with pos3.mirror(cache_root=str(tmp_path / 'mirror'), show_progress=False):
        main(policy=go_to_marker.instantiate(), evals=[reach.instantiate()], output_dir=recording)

    episodes = LocalDataset(recording)
    assert [episodes[i][eval_keys.SUCCESS] for i in range(len(episodes))] == [True, True, True]
