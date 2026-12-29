from pathlib import Path

import pytest

from utilities import shard_tests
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
    yam_ignored = [Path('positronic/drivers/roboarm/tests/test_yam.py')]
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


def test_discover_parses_string_and_two_token_ignore(tmp_path: Path):
    (tmp_path / 'pkg' / 'tests').mkdir(parents=True)
    (tmp_path / 'pkg' / 'tests' / 'test_keep.py').write_text('pass\n')
    (tmp_path / 'pkg' / 'tests' / 'test_skip_eq.py').write_text('pass\n')
    (tmp_path / 'pkg' / 'tests' / 'test_skip_sep.py').write_text('pass\n')
    (tmp_path / 'pyproject.toml').write_text(
        '[tool.pytest.ini_options]\n'
        'testpaths = ["pkg"]\n'
        'addopts = "--ignore=pkg/tests/test_skip_eq.py --ignore pkg/tests/test_skip_sep.py"\n'
    )
    assert discover_test_files(tmp_path) == [Path('pkg/tests/test_keep.py')]


def test_main_returns_zero_when_shard_is_empty(monkeypatch):
    called = False

    def fail_run(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError('pytest must not run for an empty shard')

    monkeypatch.setattr(shard_tests, 'discover_test_files', lambda *_a, **_kw: [])
    monkeypatch.setattr(shard_tests.subprocess, 'run', fail_run)
    assert shard_tests.main(['--shards', '2', '--shard', '0']) == 0
    assert not called
