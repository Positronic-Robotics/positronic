from pathlib import Path

import pytest

from utilities.shard_tests import ROOT, discover_test_files, shard_files


def test_shards_partition_all_discovered_test_files():
    files = discover_test_files(ROOT)
    assert files, 'expected at least one test file'
    s0 = shard_files(files, 2, 0, ROOT)
    s1 = shard_files(files, 2, 1, ROOT)
    assert set(s0).isdisjoint(s1)
    assert sorted(s0 + s1) == files
    assert s0 and s1


def test_discover_respects_pyproject_and_extra_ignores():
    yam_ignored = ['positronic/drivers/roboarm/tests/test_yam.py']
    files = discover_test_files(ROOT, extra_ignores=yam_ignored)
    paths = {p.as_posix() for p in files}
    assert 'positronic/drivers/roboarm/tests/test_yam.py' not in paths
    # Configured --ignore directory in pyproject.toml is excluded
    assert not any(p.startswith('positronic/vendors/lerobot/tests/') for p in paths)
    assert 'positronic/simulator/libero/tests/test_e2e.py' not in paths


def test_shard_files_validates_bounds(tmp_path: Path):
    f = tmp_path / 'test_a.py'
    f.write_text('pass\n')
    with pytest.raises(ValueError, match='shards'):
        shard_files([Path('test_a.py')], 0, 0, tmp_path)
    with pytest.raises(ValueError, match='shard'):
        shard_files([Path('test_a.py')], 2, 2, tmp_path)
