"""Shared machinery for benchmark env servers launched as subprocesses.

A benchmark's launcher keeps only what identifies it — the shape of its ``_spawn`` (PEP 723 script vs uv
project, its ``PYTHONPATH`` entries) and its pinned source checkout — and composes these pieces.
"""

import fcntl
import os
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path

import psutil

# What ``server`` and ``protocol`` import beyond the benchmark's own dependencies.
SERVER_DEPS = ('websockets>=15.0.1', 'msgpack')

PYTHONPATH_ENV = 'PYTHONPATH'
GL_BACKEND_ENV = 'MUJOCO_GL'


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('', 0))
        return sock.getsockname()[1]


# How long a git transfer can receive no data before git ends it, in seconds.
_GIT_STALL_S = 300


def ensure_pinned_checkout(repo_url: str, commit: str, dest: Path, *, lfs: bool = False) -> Path:
    """Clone ``repo_url`` into ``dest``, force it onto ``commit``, and return ``dest``.

    The pin is enforced on every call: a cache sitting at another revision, or at the pinned commit but with
    locally modified tracked files, would otherwise be imported as-is, mismatching committed fixtures and the
    assumptions pinned against the commit. With ``lfs``, ``git lfs pull`` runs each time too, since a clone made
    without git-lfs installed carries only pointer stubs. Callers sharing ``dest`` (a fan-out of eval jobs
    mounting one cache filesystem) serialize on a lock file beside it — concurrent forced checkouts of the same
    worktree would otherwise collide on ``.git/index.lock`` or reset files from under a starting process.
    A call that is killed half-way does not break the next one.
    """
    if lfs and shutil.which('git-lfs') is None:
        raise RuntimeError("git-lfs is required to fetch the checkout's LFS assets; install it and re-run")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest.parent / f'{dest.name}.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        def git(*args: str) -> None:
            # Git holds the lock too, so the next caller waits for a git that outlives this process. These settings
            # bound that wait: git ends a stalled transfer, and starts no hook and no ``core.fsmonitor`` daemon.
            # git-lfs has its own limit for a stalled transfer, ``lfs.activitytimeout``.
            settings = (
                'http.lowSpeedLimit=1',
                f'http.lowSpeedTime={_GIT_STALL_S}',
                f'core.hooksPath={os.devnull}',
                'core.fsmonitor=false',
            )
            options = [arg for setting in settings for arg in ('-c', setting)]
            subprocess.run(['git', *options, *args], check=True, pass_fds=[lock.fileno()])

        if not (dest / '.git').exists():
            # A clone gets the name ``dest`` when it is complete, so ``partial`` is what a killed clone left.
            partial = dest.with_name(f'{dest.name}.partial')
            if partial.exists():
                shutil.rmtree(partial)
            git('clone', repo_url, str(partial))
            partial.rename(dest)
        head = subprocess.run(
            ['git', '-C', str(dest), 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True
        ).stdout.strip()
        if head != commit:
            git('-C', str(dest), 'fetch', 'origin', commit)
        # A killed checkout leaves this file, and git then refuses each later one.
        (dest / '.git' / 'index.lock').unlink(missing_ok=True)
        # Force onto the pin unconditionally: a cache already at the pinned commit but with locally modified
        # tracked files would otherwise import altered benchmark code or assets despite the pin.
        git('-C', str(dest), 'checkout', '-f', commit)
        if lfs:
            git('-C', str(dest), 'lfs', 'pull')
    return dest


@contextmanager
def setup_lock(cache: Path) -> Iterator[None]:
    """Serialize a benchmark's setup (checkout, install, assets) across the processes that share ``cache``.

    A fan-out of eval jobs mounts one cache, so two setups at once would install into a half-written tree.
    """
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / 'setup.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def ensure_venv(venv: Path, python: str) -> Path:
    """The interpreter of ``venv``; uv makes the venv on Python ``python`` when it is absent."""
    if not venv.exists():
        subprocess.run(['uv', 'venv', '--python', python, str(venv)], check=True)
    return venv / 'bin' / 'python'


def uv_pip_install(venv: Path, args: Sequence[str], cwd: Path | None = None) -> None:
    subprocess.run(
        ['uv', 'pip', 'install', *args],
        cwd=None if cwd is None else str(cwd),
        env={**os.environ, 'VIRTUAL_ENV': str(venv)},
        check=True,
    )


def mujoco_server_env(pythonpath: Sequence[Path]) -> dict[str, str]:
    """This process's environment with ``pythonpath``, and a MuJoCo GL backend where the operator set none."""
    return {
        **os.environ,
        PYTHONPATH_ENV: os.pathsep.join(str(path) for path in pythonpath),
        GL_BACKEND_ENV: os.environ.get(GL_BACKEND_ENV, 'cgl' if sys.platform == 'darwin' else 'egl'),
    }


# How long a process has to end on SIGTERM, in seconds.
_STOP_DEADLINE = 10.0


def terminate(proc: subprocess.Popen) -> None:
    """End ``proc`` with SIGTERM. At the deadline, kill it and each process below it.

    ``proc`` can be ``uv``, which passes SIGTERM on to its server and cannot pass SIGKILL on.
    """
    proc.terminate()
    try:
        proc.wait(timeout=_STOP_DEADLINE)
    except subprocess.TimeoutExpired:
        below: list[psutil.Process] = []
        with suppress(psutil.NoSuchProcess):  # It can end between the deadline and this line.
            below = psutil.Process(proc.pid).children(recursive=True)
        proc.kill()
        for process in below:
            with suppress(psutil.NoSuchProcess):
                process.kill()


# Server startup can include shader compilation and asset loading.
_BIND_DEADLINE = 1800.0
_BIND_POLL_INTERVAL = 0.2


def _await_bind(proc: subprocess.Popen, host: str, port: int, deadline: float) -> None:
    """Wait for a TCP connection; raise if the process exits or ``deadline`` seconds elapse."""
    end = time.monotonic() + deadline
    while True:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except OSError:
            pass
        status = proc.poll()
        if status is not None:
            raise RuntimeError(f'env server exited with status {status} before binding {host}:{port}')
        if time.monotonic() >= end:
            raise TimeoutError(f'env server did not bind {host}:{port} within {deadline:.0f}s')
        time.sleep(_BIND_POLL_INTERVAL)


# One lock file per port that a launcher holds for its server. Do not remove a lock file: a launcher that
# opened it before the removal and a launcher that opens it after can both hold the port.
_PORT_LOCKS = Path.home() / '.cache' / 'positronic' / 'env_server_ports'


@contextmanager
def _reserved_port() -> Iterator[int]:
    """Yield a free port that no other launcher on this machine holds, and hold it for the context.

    A server binds its port only after its imports, and until then the kernel can give the port again.
    """
    _PORT_LOCKS.mkdir(parents=True, exist_ok=True)
    while True:
        port = free_port()
        lock = open(_PORT_LOCKS / f'{port}.lock', 'w')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            continue
        with lock:
            yield port
        return


@contextmanager
def serve_subprocess(
    spawn: Callable[[str, int], subprocess.Popen], host: str, bind_deadline: float = _BIND_DEADLINE
) -> Iterator[tuple[str, int]]:
    """Yield the server's (host, port) once it accepts TCP connections; terminate the process on exit.

    SIGTERM skips that exit unless the program handles the signal, as ``pimm.World`` and ``sigterm_calls`` do.
    """
    with _reserved_port() as port:
        proc = spawn(host, port)
        try:
            _await_bind(proc, host, port, bind_deadline)
            yield host, port
        finally:
            terminate(proc)
