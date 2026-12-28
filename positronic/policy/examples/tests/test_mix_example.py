"""`mix.py`: the rig's commands at the manager weights 0, 0.5 and 1."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'mix.py'


@pytest.fixture(scope='module')
def example() -> dict[str, Any]:
    """The script's globals, loaded from its path: the examples directory is not a package."""
    return runpy.run_path(str(SCRIPT))


def test_the_example_prints_the_base_pose_the_midpoint_and_the_manager_pose(example: dict[str, Any], capsys):
    example['main']()

    assert capsys.readouterr().out.splitlines() == [
        'weight 0.0: position [0.4 0.  0.3], yaw 0 deg, grip 1.0',
        'weight 0.5: position [0.4 0.1 0.4], yaw 45 deg, grip 1.0',
        'weight 1.0: position [0.4 0.2 0.5], yaw 90 deg, grip None',
    ]
