"""Split pytest test files across CI shards so that each shard takes about the same time.

Reads ``testpaths``, ``python_files``, and ``--ignore=`` entries from ``pyproject.toml`` so the union of all shards
matches the default ``pytest`` file discovery, minus any extra ``--ignore`` paths passed on the command line.

``[tool.shard_tests]`` gives the test time of each slow file. The size of any other file gives an estimate.
"""

from __future__ import annotations

import argparse
import fnmatch
import shlex
import subprocess
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _is_ignored(rel: Path, ignored: Sequence[Path]) -> bool:
    return any(rel == ig or ig in rel.parents for ig in ignored)


def discover_test_files(root: Path = ROOT, extra_ignores: Sequence[Path] = ()) -> list[Path]:
    """Return sorted relative paths of all test files selected by ``pyproject.toml``."""
    data = tomllib.loads((root / 'pyproject.toml').read_text())
    pytest_cfg = data['tool']['pytest']['ini_options']
    testpaths: list[Path] = [Path(entry) for entry in pytest_cfg.get('testpaths', ['.'])]
    patterns: list[str] = list(pytest_cfg.get('python_files', ['test_*.py', '*_test.py']))
    raw_addopts = pytest_cfg.get('addopts', [])
    addopts: list[str] = shlex.split(raw_addopts) if isinstance(raw_addopts, str) else list(raw_addopts)

    ignored: list[Path] = []
    idx = 0
    while idx < len(addopts):
        opt = addopts[idx]
        if opt.startswith('--ignore='):
            ignored.append(Path(opt.removeprefix('--ignore=')))
        elif opt == '--ignore' and idx + 1 < len(addopts):
            ignored.append(Path(addopts[idx + 1]))
            idx += 1
        idx += 1
    ignored.extend(extra_ignores)

    found: set[Path] = set()
    for base in testpaths:
        base_dir = root / base
        if not base_dir.exists():
            continue
        for path in base_dir.rglob('*.py'):
            rel = path.relative_to(root)
            if any(part.startswith('.') or part == '__pycache__' for part in rel.parts):
                continue
            if not any(fnmatch.fnmatch(path.name, pat) for pat in patterns):
                continue
            if _is_ignored(rel, ignored):
                continue
            found.add(rel)
    return sorted(found)


def estimate_seconds(files: Sequence[Path], root: Path = ROOT) -> dict[Path, float]:
    """Return the expected test time of each file, from ``[tool.shard_tests]`` in ``pyproject.toml``."""
    table = tomllib.loads((root / 'pyproject.toml').read_text())['tool']['shard_tests']
    measured: dict[str, float] = table['file_seconds']
    seconds_per_byte = table['seconds_per_kilobyte'] / 1000
    return {path: measured.get(path.as_posix(), (root / path).stat().st_size * seconds_per_byte) for path in files}


def shard_files(seconds: Mapping[Path, float], shards: int, shard: int) -> list[Path]:
    """Partition the files of ``seconds`` into ``shards`` buckets of about equal time and return bucket ``shard``."""
    if shards < 1:
        raise ValueError(f'shards must be >= 1, got {shards}')
    if not 0 <= shard < shards:
        raise ValueError(f'shard must be in [0, {shards}), got {shard}')
    loads = [0.0] * shards
    buckets: list[list[Path]] = [[] for _ in range(shards)]
    for path in sorted(seconds, key=lambda p: (-seconds[p], p.as_posix())):
        idx = min(range(shards), key=lambda i: (loads[i], i))
        buckets[idx].append(path)
        loads[idx] += seconds[path]
    return sorted(buckets[shard])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Run or list one balanced shard of pytest files.')
    parser.add_argument('--shards', type=int, required=True, help='Total number of shards.')
    parser.add_argument('--shard', type=int, required=True, help='Zero-based shard index.')
    parser.add_argument(
        '--ignore', action='append', type=Path, default=[], help='Additional relative file or directory to skip.'
    )
    parser.add_argument('--list', action='store_true', help='Print selected files instead of running pytest.')
    parser.add_argument('pytest_args', nargs=argparse.REMAINDER, help='Arguments forwarded to pytest after `--`.')
    args = parser.parse_args(argv)

    files = discover_test_files(ROOT, args.ignore)
    selected = shard_files(estimate_seconds(files, ROOT), args.shards, args.shard)
    if args.list:
        for path in selected:
            print(path.as_posix())
        return 0
    if not selected:
        return 0

    pytest_args = list(args.pytest_args)
    if pytest_args and pytest_args[0] == '--':
        pytest_args = pytest_args[1:]
    cmd = [sys.executable, '-m', 'pytest', *pytest_args, *(p.as_posix() for p in selected)]
    return subprocess.run(cmd, cwd=ROOT).returncode


if __name__ == '__main__':
    raise SystemExit(main())
