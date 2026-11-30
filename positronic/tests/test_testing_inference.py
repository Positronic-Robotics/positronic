import socket
import subprocess
import sys

import pytest

from positronic.tests.testing_inference import free_port

# Takes each port that free_port gives with a server, until it gives no more, and prints the ports.
_TAKE_EVERY_FREE_PORT = """
import socket
from positronic.tests.testing_inference import free_port
servers = []
try:
    while True:
        servers.append(socket.create_server(('127.0.0.1', free_port())))
except RuntimeError:
    print(*(server.getsockname()[1] for server in servers))
"""


def test_another_process_does_not_get_a_free_port_that_this_process_took():
    port = free_port()
    other = subprocess.run([sys.executable, '-c', _TAKE_EVERY_FREE_PORT], capture_output=True, text=True, check=True)
    taken = {int(taken) for taken in other.stdout.split()}
    assert taken and port not in taken


@pytest.mark.parametrize('host', ['127.0.0.1', '0.0.0.0'])
def test_a_server_of_this_process_binds_a_free_port(host):
    with socket.create_server((host, free_port())) as server:
        assert server.getsockname()[1] > 0
