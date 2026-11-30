import socket
import subprocess
import sys

import pytest

from positronic.tests.testing_inference import free_port

# Asks for a free port 3000 times, which covers a worker block many times over, and prints the ports.
_ASK_FOR_FREE_PORTS = """
from positronic.tests.testing_inference import free_port
print(*{free_port() for _ in range(3000)})
"""


def test_another_process_does_not_get_a_free_port_that_this_process_took():
    port = free_port()
    other = subprocess.run([sys.executable, '-c', _ASK_FOR_FREE_PORTS], capture_output=True, text=True, check=True)
    taken = {int(taken) for taken in other.stdout.split()}
    assert taken and port not in taken


@pytest.mark.parametrize('host', ['127.0.0.1', '0.0.0.0'])
def test_a_server_of_this_process_binds_a_free_port(host):
    with socket.create_server((host, free_port())) as server:
        assert server.getsockname()[1] > 0
