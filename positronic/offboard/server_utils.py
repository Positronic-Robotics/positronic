"""Sync helpers a model's build runs: a long download, a subprocess boot, a first inference.

Each logs how long it has run every few seconds, so a load that takes minutes shows in the server log.
"""

import logging
import socket
import threading
import time
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from positronic.offboard.spec import Model

logger = logging.getLogger(__name__)

PROGRESS_LOG_INTERVAL_S = 5.0


def run_with_progress(fn: Callable[[], Any], description: str) -> Any:
    """Run blocking ``fn``, logging ``description`` with elapsed time every few seconds."""
    done = threading.Event()
    start = time.monotonic()

    def tick():
        while not done.wait(PROGRESS_LOG_INTERVAL_S):
            logger.info(f'{description}... ({time.monotonic() - start:.0f}s elapsed)')

    ticker = threading.Thread(target=tick, daemon=True)
    ticker.start()
    try:
        return fn()
    finally:
        done.set()
        ticker.join()


def warmup(policy: Model, obs: dict[str, Any], calls: int = 1) -> None:
    """Run ``calls`` inferences of one session through ``policy``, so a backend's first-call cost is paid before it
    serves.

    ``obs`` has to be an observation the loaded backend accepts.
    """
    session_id = uuid4().hex

    def infer() -> None:
        for _ in range(calls):
            policy(obs, session_id=session_id)

    try:
        run_with_progress(infer, 'Running warmup inference')
    finally:
        cleanup = policy.end_session(session_id)
        if cleanup is not None:
            cleanup.result()


def refuse_held_port(port: int) -> None:
    """Raise ``OSError`` where a process listens on the loopback ``port``, which a readiness probe would reach in
    place of a new backend."""
    with socket.socket() as probe:
        # The closed connections of a stopped backend stay on its port for a minute, and no process holds it.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(('127.0.0.1', port))
        except OSError as error:
            raise OSError(error.errno, f'Port {port}: {error.strerror}') from error


def wait_for_subprocess_ready(
    check_ready: Callable[[], bool],
    check_crashed: Callable[[], tuple[bool, int | None]],
    description: str,
    max_wait: float = 300.0,
) -> None:
    """Poll a subprocess until ready, logging how long it has run."""
    start = time.monotonic()
    last_update = start
    while time.monotonic() - start < max_wait:
        crashed, exit_code = check_crashed()
        if crashed:
            raise RuntimeError(f'{description} exited with code {exit_code}')
        if check_ready():
            logger.info(f'{description} ready after {time.monotonic() - start:.0f}s')
            return
        if time.monotonic() - last_update >= PROGRESS_LOG_INTERVAL_S:
            logger.info(f'Starting {description}... ({time.monotonic() - start:.0f}s elapsed)')
            last_update = time.monotonic()
        time.sleep(1.0)
    raise RuntimeError(f'{description} did not become ready within {max_wait}s')
