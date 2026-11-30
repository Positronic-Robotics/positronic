from pathlib import Path

import pos3
import pytest
from toy_reach.evals import reach
from toy_reach.policies import go_to_marker

from positronic.cli.eval.run import main
from positronic.dataset.local_dataset import LocalDataset
from positronic.eval import keys as eval_keys


@pytest.mark.timeout(60.0)
def test_the_policy_touches_every_marker(tmp_path: Path):
    recording = tmp_path / 'recording'
    with pos3.mirror(cache_root=str(tmp_path / 'mirror'), show_progress=False):
        main(policy=go_to_marker.instantiate(), evals=[reach.instantiate()], output_dir=recording)

    episodes = LocalDataset(recording)
    assert [episodes[i][eval_keys.SUCCESS] for i in range(len(episodes))] == [True, True, True]
