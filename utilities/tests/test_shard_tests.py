import tomllib
from pathlib import Path

import pytest

from utilities import shard_tests
from utilities.shard_tests import ROOT, discover_test_files, estimate_seconds, shard_files


def test_shards_partition_all_discovered_test_files():
    files = discover_test_files(ROOT)
    assert files, 'expected at least one test file'
    seconds = estimate_seconds(files, ROOT)
    s0 = shard_files(seconds, 2, 0)
    s1 = shard_files(seconds, 2, 1)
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


def test_shard_files_validates_bounds():
    with pytest.raises(ValueError, match='shards'):
        shard_files({Path('test_a.py'): 1.0}, 0, 0)
    with pytest.raises(ValueError, match='shard'):
        shard_files({Path('test_a.py'): 1.0}, 2, 2)


def test_shards_balance_the_seconds_of_the_files():
    seconds = {Path('test_a.py'): 60.0, Path('test_b.py'): 30.0, Path('test_c.py'): 20.0, Path('test_d.py'): 10.0}
    assert shard_files(seconds, 2, 0) == [Path('test_a.py')]
    assert shard_files(seconds, 2, 1) == [Path('test_b.py'), Path('test_c.py'), Path('test_d.py')]


def test_a_measured_time_replaces_the_estimate_from_the_size(tmp_path: Path):
    (tmp_path / 'pyproject.toml').write_text(
        '[tool.shard_tests]\nseconds_per_kilobyte = 0.5\n[tool.shard_tests.file_seconds]\n"test_slow.py" = 90\n'
    )
    for name in ('test_slow.py', 'test_other.py'):
        (tmp_path / name).write_bytes(b'#' * 2000)
    seconds = estimate_seconds([Path('test_slow.py'), Path('test_other.py')], tmp_path)
    assert seconds == {Path('test_slow.py'): 90, Path('test_other.py'): pytest.approx(1.0)}


def test_each_file_with_a_measured_time_exists():
    table = tomllib.loads((ROOT / 'pyproject.toml').read_text())['tool']['shard_tests']
    assert [path for path in table['file_seconds'] if not (ROOT / path).is_file()] == []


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
