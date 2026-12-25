"""A pinned checkout after a call that was killed while git worked on it."""

import fcntl
import multiprocessing
import os
import socket
import subprocess
import time
from contextlib import suppress
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import NamedTuple

import psutil
import pytest

from positronic.simulator.env_server import launcher
from positronic.simulator.env_server.launcher import ensure_pinned_checkout

_SCENE = 'scene.xml'
_DEADLINE_S = 30.0


def _git(repo: Path, *args: str) -> str:
    identity = ['-c', 'user.name=test', '-c', 'user.email=test@example.com', '-c', 'commit.gpgsign=false']
    command = ['git', '-C', str(repo), *identity, *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


class Upstream(NamedTuple):
    url: str
    first: str
    second: str


@pytest.fixture
def upstream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Upstream:
    """A repository whose two commits hold `first` and `second` in ``_SCENE``, which goes through a filter."""
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    repo = tmp_path / 'upstream'
    repo.mkdir()
    _git(repo, 'init', '-q')
    (repo / '.gitattributes').write_text(f'{_SCENE} filter=pause\n')
    for content in ('first', 'second'):
        (repo / _SCENE).write_text(content)
        _git(repo, 'add', '.')
        _git(repo, 'commit', '-q', '-m', content)
    return Upstream(f'file://{repo}', *_git(repo, 'rev-list', '--reverse', 'HEAD').splitlines())


def _run_until_git_waits(
    monkeypatch: pytest.MonkeyPatch, setting: str, repo_url: str, commit: str, dest: Path
) -> tuple[BaseProcess, list[psutil.Process]]:
    """A process that makes the checkout while its git runs a command of ``setting`` that waits, and all below it."""
    root = dest.parents[1]
    reached = root / 'reached'
    wait = root / 'wait'
    wait.write_text(f'#!/bin/sh\ntouch {reached}\nexec sleep 60\n')
    wait.chmod(0o755)
    config = root / 'gitconfig'
    _git(root, 'config', '--file', str(config), setting, str(wait))
    with monkeypatch.context() as patch:
        patch.setenv('GIT_CONFIG_GLOBAL', str(config))
        process = multiprocessing.get_context('spawn').Process(
            target=ensure_pinned_checkout, args=(repo_url, commit, dest)
        )
        process.start()
    end = time.monotonic() + _DEADLINE_S
    while not reached.exists():
        assert process.is_alive() and time.monotonic() < end, f'git did not run {setting}'
        time.sleep(0.01)
    return process, psutil.Process(process.pid).children(recursive=True)


def _kill_all(processes: list[psutil.Process]) -> None:
    for process in processes:
        # A git process can exit by itself when the process above or below it dies.
        with suppress(psutil.NoSuchProcess):
            process.kill()


def _assert_checkout(dest: Path, commit: str, content: str) -> None:
    assert _git(dest, 'rev-parse', 'HEAD') == commit
    assert (dest / _SCENE).read_text() == content
    assert not _git(dest, 'status', '--porcelain')
    assert {path.name for path in dest.parent.iterdir()} == {'src', 'src.lock'}


# Git runs this command for each file of the filter `pause` that a checkout writes.
_SMUDGE = 'filter.pause.smudge'
_when_git_is_stopped = pytest.mark.parametrize(
    ('has_checkout', 'setting'),
    [(False, 'uploadpack.packObjectsHook'), (False, _SMUDGE), (True, _SMUDGE)],
    ids=['clone_receives_objects', 'clone_writes_files', 'checkout_writes_files'],
)


@pytest.mark.timeout(120.0)
@_when_git_is_stopped
def test_a_call_makes_the_checkout_that_a_killed_call_left_half_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, upstream: Upstream, has_checkout: bool, setting: str
):
    dest = tmp_path / 'cache' / 'src'
    if has_checkout:
        ensure_pinned_checkout(upstream.url, upstream.first, dest)
    process, below = _run_until_git_waits(monkeypatch, setting, upstream.url, upstream.second, dest)
    process.kill()
    _kill_all(below)
    process.join()

    ensure_pinned_checkout(upstream.url, upstream.second, dest)
    _assert_checkout(dest, upstream.second, 'second')


@pytest.mark.timeout(120.0)
@_when_git_is_stopped
def test_the_git_that_outlives_a_killed_call_holds_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, upstream: Upstream, has_checkout: bool, setting: str
):
    dest = tmp_path / 'cache' / 'src'
    if has_checkout:
        ensure_pinned_checkout(upstream.url, upstream.first, dest)
    process, below = _run_until_git_waits(monkeypatch, setting, upstream.url, upstream.second, dest)
    process.kill()
    process.join()
    try:
        with open(dest.parent / 'src.lock', 'w') as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        _kill_all(below)

    ensure_pinned_checkout(upstream.url, upstream.second, dest)
    _assert_checkout(dest, upstream.second, 'second')


def test_a_checkout_runs_no_hook_of_the_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, upstream: Upstream):
    hook = tmp_path / 'hooks' / 'post-checkout'
    hook.parent.mkdir()
    ran = tmp_path / 'ran'
    hook.write_text(f'#!/bin/sh\ntouch {ran}\n')
    hook.chmod(0o755)
    config = tmp_path / 'gitconfig'
    _git(tmp_path, 'config', '--file', str(config), 'core.hooksPath', str(hook.parent))
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', str(config))

    ensure_pinned_checkout(upstream.url, upstream.first, tmp_path / 'cache' / 'src')
    assert not ran.exists()


@pytest.mark.timeout(120.0)
def test_a_clone_ends_when_the_server_sends_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(launcher, '_GIT_STALL_S', 1)
    with socket.create_server(('localhost', 0)) as silent, pytest.raises(subprocess.CalledProcessError):
        ensure_pinned_checkout(f'http://localhost:{silent.getsockname()[1]}/repo.git', 'commit', tmp_path / 'src')
