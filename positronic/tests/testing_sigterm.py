"""What SIGTERM does to a process that waits for a child process."""

import multiprocessing
import signal
import subprocess
from collections.abc import Callable
from multiprocessing.connection import Connection
from pathlib import Path

import psutil

# A child that runs until it is stopped.
SLEEP = ('sleep', '600')


def install_sleep(path: Path) -> None:
    """Make ``path`` a command that ignores its arguments and runs until it is stopped."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nexec {" ".join(SLEEP)}\n')
    path.chmod(0o755)


def _run_and_report(awaited: Connection, run: Callable[..., object], args: tuple[object, ...]) -> None:
    class ReportsAwaited(subprocess.Popen):
        """Sends its pid when this process waits for it, because the signal must not arrive before that."""

        def poll(self) -> int | None:
            awaited.send(self.pid)
            return super().poll()

        def wait(self, timeout: float | None = None) -> int:
            awaited.send(self.pid)
            return super().wait(timeout)

    subprocess.Popen = ReportsAwaited
    run(*args)


_DEADLINE_S = 60.0


def check_sigterm_ends_the_child(run: Callable[..., object], *args: object) -> None:
    """Check that SIGTERM to a process that runs ``run(*args)`` ends the child it waits for, and then the process."""
    context = multiprocessing.get_context('spawn')
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_run_and_report, args=(sender, run, args))
    process.start()
    sender.close()
    child = None
    try:
        assert receiver.poll(_DEADLINE_S), 'the process waits for no child'
        child = psutil.Process(receiver.recv())
        process.terminate()
        process.join(_DEADLINE_S)
        assert process.exitcode == -signal.SIGTERM
        assert not child.is_running(), 'the child outlived the process'
    finally:
        process.kill()
        if child is not None and child.is_running():
            child.kill()
