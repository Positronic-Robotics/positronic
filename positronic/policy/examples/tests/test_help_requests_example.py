"""`help_requests.py`: a request that repeats on five elements counts one time, and an answer ends it."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from positronic.policy.help import HelpOutcome

SCRIPT = Path(__file__).resolve().parents[1] / 'help_requests.py'


@pytest.fixture(scope='module')
def example() -> dict[str, Any]:
    """The script's globals, loaded from its path: the examples directory is not a package."""
    return runpy.run_path(str(SCRIPT))


def test_each_request_starts_one_time_and_ends_one_time(example: dict[str, Any]):
    events = example['run'](example['STEPS'])
    started = [(i, request) for i, (request, _) in enumerate(events) if request is not None]
    ended = [(i, result.outcome) for i, (_, result) in enumerate(events) if result is not None]
    assert started == [(0, example['APPROVE']), (6, example['TAKEOVER'])]
    assert ended == [(3, HelpOutcome.ANSWERED), (8, HelpOutcome.HANDED_BACK)]


def test_the_script_runs(example: dict[str, Any], capsys):
    example['main']()
    assert 'step 8: starts None, ends handed_back' in capsys.readouterr().out
