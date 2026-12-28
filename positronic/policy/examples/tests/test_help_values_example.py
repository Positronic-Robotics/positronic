"""`help_values.py`: a model answer that holds only a help request passes the action codec."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from positronic import keys

SCRIPT = Path(__file__).resolve().parents[1] / 'help_values.py'


@pytest.fixture(scope='module')
def example() -> dict[str, Any]:
    """The script's globals, loaded from its path: the examples directory is not a package."""
    return runpy.run_path(str(SCRIPT))


def test_the_help_element_decodes_to_no_command_and_the_moves_decode_to_targets(example: dict[str, Any]):
    *moves, asks = example['decode'](example['model_answer']())
    assert all(keys.ROBOT_COMMAND in move for move in moves)
    assert asks == {}


def test_the_request_comes_back_out_of_the_last_element(example: dict[str, Any]):
    request, rest = example['Help'].from_commands(example['model_answer']()[-1])
    assert request == example['REQUEST'] and rest == {}


def test_the_script_runs(example: dict[str, Any], capsys):
    example['main']()
    assert "['help'] -> []" in capsys.readouterr().out
