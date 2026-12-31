import asyncio
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import uvicorn.server
from positronic_model_server.websocket_wire import ServedUnixSocket
from positronic_wire import registry
from positronic_wire.wire import SESSION_PATH, UnixSocketAddress

from positronic import keys
from positronic.drivers import webxr
from positronic.eval import InferenceCharge
from positronic.offboard.client import InferenceClient, InferenceSession
from positronic.policy.executor import Executor
from positronic.policy.tests.conftest import statics as statics
from positronic.teleop import service as service_module
from positronic.teleop.leader import LeaderReading, RestOutcome
from positronic.teleop.service import TeleopService

HOLD_SEC = 0.2
FOLLOWER_JOINTS = {
    keys.LEFT_ARM: np.array([0.0, 0.5, -0.5, 0.0, 0.2, 0.0]),
    keys.RIGHT_ARM: np.array([0.1, 0.4, -0.4, 0.0, 0.1, 0.0]),
}


@pytest.fixture(autouse=True)
def _prompt_server_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop each service at once: cut the sleeps of uvicorn's server to 20 ms. It polls its stop flag every 0.1 s, and
    sleeps 0.1 s more in its shutdown."""

    async def short_sleep(seconds: float) -> None:
        await asyncio.sleep(min(seconds, 0.02))

    monkeypatch.setattr(uvicorn.server, 'asyncio', SimpleNamespace(**(vars(asyncio) | {'sleep': short_sleep})))


@pytest.fixture
def socket_path():
    # A Unix socket path has a short length limit, so it does not go under the long pytest directory.
    with tempfile.TemporaryDirectory(prefix='teleop-') as directory:
        yield Path(directory) / 'teleop.sock'


@pytest.fixture
def runtime():
    executor = Executor(time.monotonic_ns, simulated=False, charge=InferenceCharge.ZERO)
    yield executor
    executor.close()


class TeleopConnection:
    """A session of the teleop service, which a test drives one frame at a time, as the client stack does.

    The session opens in the background, because its preparation waits for Ready.
    """

    def __init__(self, socket_path: Path, query: str = '', headers: dict[str, str] | None = None):
        address = UnixSocketAddress(socket_path, SESSION_PATH, query)
        wire = registry.client_wire('websocket_unix')
        client = InferenceClient(
            wire, address, headers=headers, infer_timeout=5, connect_deadline=5, reconnect_deadline=1
        )
        self._pool = ThreadPoolExecutor(max_workers=1)
        self.opening: Future[InferenceSession] = self._pool.submit(client.new_session)

    @property
    def session(self) -> InferenceSession:
        return self.opening.result(5)

    def wait_open(self) -> None:
        """Wait until the session is ready, or raise what its opening raised."""
        self.opening.result(5)

    def frame(self, request: dict) -> dict:
        """The one element of the reply to the frame ``request``."""
        [element] = self.session.infer(request)
        return element

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        if self.opening.exception() is None:
            self.session.close()


@pytest.fixture
def connect():
    """Open ``TeleopConnection`` sessions, and close them at the end of the test. A test ends each wait for Ready."""
    opened: list[TeleopConnection] = []

    def open_connection(socket_path: Path, query: str = '', headers: dict[str, str] | None = None) -> TeleopConnection:
        opened.append(TeleopConnection(socket_path, query, headers))
        return opened[-1]

    yield open_connection
    for connection in opened:
        connection.close()


@pytest.fixture
def frontend() -> webxr.Frontend:
    return webxr.Frontend.HEADSET


@pytest.fixture
def service(socket_path: Path, frontend: webxr.Frontend) -> Iterator[TeleopService]:
    # No step of a test comes near these limits, so a loaded host ends no wait for Ready and turns no control off.
    with TeleopService(
        ServedUnixSocket(socket_path), ready_limit=60.0, silence_limit=60.0, hold_sec=HOLD_SEC, frontend=frontend
    ) as served:
        yield served


class _SkippingTime:
    """The ``time`` module as one module sees it: the real clock, ahead by the time that the test skipped.

    It runs on, for a test in which other threads send samples and leader readings with real instants. A test that
    checks exact instants takes ``_FakeTime``."""

    time_ns = staticmethod(time.time_ns)

    def __init__(self) -> None:
        self._ahead_ns = 0

    def skip(self, seconds: float) -> None:
        self._ahead_ns += round(seconds * 1e9)

    def monotonic_ns(self) -> int:
        return time.monotonic_ns() + self._ahead_ns

    def monotonic(self) -> float:
        return time.monotonic() + self._ahead_ns / 1e9


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _SkippingTime:
    """The clock of the teleop service. A test skips a hold or a limit on it, and does not wait for it."""
    skipping = _SkippingTime()
    monkeypatch.setattr(service_module, 'time', skipping)
    return skipping


class _Leader:
    """A leader arm at ``joints`` with ``grip``. A silent leader reports its last change of state a minute ago."""

    joint_count = 6

    def __init__(self, joints: np.ndarray):
        self.joints, self.grip, self.silent = joints, 0.0, False
        # Each travel that the service asked for, and None for each free. A leader that arrives is at once at the end.
        self.travels: list[np.ndarray | None] = []
        self.arrives = True
        # The opens, the closes and the travels to rest of the leader, and the failure of an open
        self.opens, self.closes, self.rests = 0, 0, 0
        self.open_fails: Exception | None = None

    def rest(self) -> RestOutcome:
        self.rests += 1
        return RestOutcome.AT_REST

    def travel_to(self, joints: np.ndarray | None) -> None:
        self.travels.append(joints)
        if joints is not None and self.arrives:
            self.joints = joints

    def reading(self) -> LeaderReading:
        taken_ns = time.monotonic_ns() - (61_000_000_000 if self.silent else 0)
        return LeaderReading(np.array(self.joints, dtype=float), self.grip, taken_ns)

    def __enter__(self) -> '_Leader':
        if self.open_fails is not None:
            raise self.open_fails
        self.opens += 1
        return self

    def __exit__(self, *exc: object) -> None:
        self.closes += 1


@pytest.fixture
def leaders() -> dict[str | None, _Leader]:
    return {arm: _Leader(FOLLOWER_JOINTS[arm] + 0.5) for arm in keys.BIMANUAL_ARMS}


@pytest.fixture
def leader_service(socket_path: Path, leaders: dict[str | None, _Leader]) -> Iterator[TeleopService]:
    with TeleopService(
        ServedUnixSocket(socket_path), ready_limit=60.0, silence_limit=60.0, hold_sec=HOLD_SEC, leaders=leaders
    ) as served:
        yield served
