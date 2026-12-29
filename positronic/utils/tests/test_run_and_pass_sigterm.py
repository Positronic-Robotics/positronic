import subprocess
import sys

import psutil
import pytest

from positronic.tests.testing_sigterm import SLEEP
from positronic.utils import run_and_pass_sigterm


def test_a_command_that_fails_raises_its_status():
    with pytest.raises(subprocess.CalledProcessError) as raised:
        run_and_pass_sigterm([sys.executable, '-c', 'raise SystemExit(3)'])
    assert raised.value.returncode == 3


def test_a_command_that_reaches_the_timeout_is_killed():
    with pytest.raises(subprocess.TimeoutExpired):
        run_and_pass_sigterm(SLEEP, timeout=0.01)
    assert SLEEP[0] not in [child.name() for child in psutil.Process().children()]
