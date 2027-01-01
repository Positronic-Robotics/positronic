"""A drill of Avrana's alert for a red main, on the branch `avrana/main-red-fixture` only. Never merge this to main.

The test passes on Linux and fails on macOS, which has no `/proc`. It stands for a change that passes the
pull request's checks, which run on Ubuntu alone, and then breaks the macOS job.
"""

from pathlib import Path


def uptime_sec() -> float:
    return float(Path('/proc/uptime').read_text().split()[0])


def test_uptime_is_positive():
    assert uptime_sec() > 0
