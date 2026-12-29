"""The MolmoSpaces hook router, with env servers that answer with the ID of their process."""

import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.client import EnvConnection
from positronic.simulator.env_server.launcher import free_port
from positronic.simulator.molmo_spaces import mapping
from positronic.simulator.molmo_spaces.hook_router import HookRouter

pytestmark = pytest.mark.timeout(120)

# Each task, observation and scene names the process ID of the env server.
_SERVE_PID = """
import os
import sys
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.server import EnvProtocol, EnvServer

PID = os.getpid()

class Pid(EnvProtocol):
    def tasks(self, spec):
        return [{'pid': PID, protocol.TASK_INSTRUCTION: 'wait'}]
    def reset(self, token, draws, slots=None):
        frame = {protocol.SLOTS: [{protocol.FRAME_OBS: PID}], protocol.FRAME_META: {'pid': PID}}
        return {**frame, protocol.FRAME_ROBOT_META: {}, protocol.FRAME_CONTROL_DT: 0.1}
    def step(self, actions):
        return {protocol.SLOTS: [{protocol.FRAME_OBS: PID, protocol.FRAME_DONE: False}], protocol.FRAME_CONTROL_DT: 0.1}
    def close(self):
        pass

EnvServer(Pid(), 'localhost', int(sys.argv[1])).serve_forever()
"""


# An env server that never binds its port.
_NEVER_BINDS = 'import time; time.sleep(600)'


class _Spawns:
    """The env server processes that a router started, each of which runs ``script``."""

    def __init__(self) -> None:
        self.processes: list[subprocess.Popen] = []
        self.script = _SERVE_PID
        self.hook_files: list[mapping.HookFile | None] = []

    def __call__(self, hook_file: mapping.HookFile | None, host: str, port: int) -> subprocess.Popen:
        process = subprocess.Popen([sys.executable, '-c', self.script, str(port)])
        self.processes.append(process)
        self.hook_files.append(hook_file)
        return process


@pytest.fixture
def spawns() -> _Spawns:
    return _Spawns()


@pytest.fixture
def hook_root(tmp_path: Path) -> Path:
    return tmp_path / 'hooks'


@pytest.fixture
def address() -> tuple[str, int]:
    return 'localhost', free_port()


@pytest.fixture
def router(spawns: _Spawns, hook_root: Path, address: tuple[str, int]) -> Iterator[HookRouter]:
    router = HookRouter(spawns, hook_root, *address)
    thread = threading.Thread(target=router.serve_forever)
    thread.start()
    yield router
    router.shutdown()
    thread.join()


@pytest.fixture
def client(router: HookRouter, address: tuple[str, int]) -> Iterator[EnvConnection]:
    connection = EnvConnection(*address, connect_deadline=30.0)
    yield connection
    connection.close()


def _hook(hook_root: Path, directory: str) -> dict[str, str]:
    """The request keys of a hook file in ``directory`` under ``hook_root``."""
    path = hook_root / directory / 'droid_hook.py'
    path.parent.mkdir(parents=True)
    path.write_text(f'# {directory}\n')
    return mapping.HookFile.read(path).request()


def _pid(client: EnvConnection, spec: dict[str, str]) -> int:
    (task,) = client.tasks(spec)
    return task['pid']


def test_each_hook_file_runs_in_an_env_server_process_of_its_own(client, spawns, hook_root):
    v8, fixed = _hook(hook_root, 'v8'), _hook(hook_root, 'fixed')

    pids = [_pid(client, v8), _pid(client, fixed), _pid(client, {}), _pid(client, v8)]

    assert pids == [process.pid for process in spawns.processes] + [spawns.processes[0].pid]
    assert spawns.hook_files == [mapping.HookFile.of(v8), mapping.HookFile.of(fixed), None]


def test_a_reset_runs_on_the_env_server_of_its_hook_file_and_each_step_follows_it(client, hook_root):
    v8, fixed = _hook(hook_root, 'v8'), _hook(hook_root, 'fixed')
    fixed_pid = _pid(client, fixed)
    _pid(client, v8)

    frame = client.reset(fixed)

    assert frame[protocol.FRAME_META]['pid'] == fixed_pid
    assert client.step({})[protocol.FRAME_OBS] == fixed_pid


def test_the_next_client_of_a_hook_file_runs_on_its_env_server_after_the_last_one_closes(
    client, address, spawns, hook_root
):
    v8 = _hook(hook_root, 'v8')
    first = _pid(client, v8)
    client.close()

    after = EnvConnection(*address, connect_deadline=30.0)
    try:
        assert _pid(after, v8) == first
    finally:
        after.close()
    assert len(spawns.processes) == 1


def test_a_hook_file_outside_the_hook_root_is_refused_and_starts_no_env_server(client, spawns, tmp_path):
    outside = _hook(tmp_path, 'outside')

    with pytest.raises(RuntimeError, match='is not under the hook root'):
        client.tasks(outside)
    assert spawns.processes == []


def test_a_step_before_a_reset_is_refused(client, spawns):
    with pytest.raises(RuntimeError, match='a step needs a reset first'):
        client.step({})
    assert spawns.processes == []


def test_the_env_server_of_each_hook_file_stops_with_the_router(router, client, spawns, hook_root):
    _pid(client, _hook(hook_root, 'v8'))
    _pid(client, {})
    client.close()

    router.shutdown()

    for process in spawns.processes:
        assert process.wait(timeout=30) is not None


def test_a_router_that_stops_ends_the_start_of_an_env_server_and_its_process(router, address, spawns, hook_root):
    spawns.script = _NEVER_BINDS
    errors: list[BaseException] = []

    def list_tasks() -> None:
        connection = EnvConnection(*address, connect_deadline=30.0)
        try:
            connection.tasks(_hook(hook_root, 'v8'))
        except Exception as e:  # The test asserts that the listing fails.
            errors.append(e)
        finally:
            connection.close()

    listing = threading.Thread(target=list_tasks)
    listing.start()
    while not spawns.processes:
        listing.join(timeout=0.1)

    router.shutdown()

    assert spawns.processes[0].wait(timeout=30) is not None
    listing.join(timeout=30)
    assert not listing.is_alive()
    assert errors
