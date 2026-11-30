import socket
import subprocess
import sys
from subprocess import PIPE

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


# Asks for a free port 6000 times, prints a line, and holds the ports it took until its input ends.
_ASK_FOR_FREE_PORTS_AND_HOLD = """
import sys
from positronic.tests.testing_inference import free_port
for _ in range(6000):
    free_port()
print('asked', flush=True)
sys.stdin.read()
"""
# Prints a line once it starts, and asks for one free port when it reads a line.
_ASK_FOR_A_FREE_PORT_ON_A_LINE = """
import sys
from positronic.tests.testing_inference import free_port
print('ready', flush=True)
sys.stdin.readline()
print(free_port(), flush=True)
"""


def _python(script: str) -> subprocess.Popen[str]:
    return subprocess.Popen([sys.executable, '-c', script], stdin=PIPE, stdout=PIPE, text=True)


def test_a_port_that_was_busy_while_another_process_asked_is_free_once_its_server_closes():
    first = subprocess.run([sys.executable, '-c', _ASK_FOR_FREE_PORTS], capture_output=True, text=True, check=True)
    occupant = socket.create_server(('127.0.0.1', int(first.stdout.split()[0])))
    with _python(_ASK_FOR_A_FREE_PORT_ON_A_LINE) as last, _python(_ASK_FOR_FREE_PORTS_AND_HOLD) as holder:
        assert last.stdin and last.stdout and holder.stdin and holder.stdout
        assert last.stdout.readline() == 'ready\n'
        with occupant:
            assert holder.stdout.readline() == 'asked\n'
        last.stdin.write('\n')
        last.stdin.flush()
        answer = last.stdout.readline()
        holder.stdin.close()
    assert answer.strip().isdigit(), 'the closed port is still held by the process that found it busy'


@pytest.mark.parametrize('host', ['127.0.0.1', '0.0.0.0'])
def test_a_server_of_this_process_binds_a_free_port(host):
    with socket.create_server((host, free_port())) as server:
        assert server.getsockname()[1] > 0
