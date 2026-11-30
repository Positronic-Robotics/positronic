import socket
import subprocess
import sys

import pytest

from positronic.tests.testing_inference import _WORKER_BLOCKS, _XDIST_WORKER_ENV, _XDIST_WORKER_PREFIX, free_port

# Takes each free port of its worker block with a server, and prints the ports.
_TAKE_THE_BLOCK = """
import socket
from positronic.tests.testing_inference import free_port
servers = []
try:
    while True:
        servers.append(socket.create_server(('127.0.0.1', free_port())))
except RuntimeError:
    print(*(server.getsockname()[1] for server in servers))
"""


def test_a_concurrent_test_run_does_not_take_a_free_port_before_its_server_binds_it(monkeypatch):
    # The last worker block, which a run with fewer workers does not use.
    monkeypatch.setenv(_XDIST_WORKER_ENV, f'{_XDIST_WORKER_PREFIX}{_WORKER_BLOCKS - 1}')
    port = free_port()
    other_run = subprocess.run([sys.executable, '-c', _TAKE_THE_BLOCK], capture_output=True, text=True, check=True)
    taken = {int(taken) for taken in other_run.stdout.split()}
    assert taken and port not in taken


@pytest.mark.parametrize('host', ['127.0.0.1', '0.0.0.0'])
def test_a_server_of_this_run_binds_a_free_port(host):
    with socket.create_server((host, free_port())) as server:
        assert server.getsockname()[1] > 0
