"""`confidence_gate.py` runs, and its record says who drove each step."""

import re
import runpy
from pathlib import Path

import pytest

from positronic.policy.base import Step
from positronic.policy.control import CONTROL_SOURCE
from positronic.policy.dagger import BASE, MANAGER

SCRIPT = Path(__file__).resolve().parents[1] / 'confidence_gate.py'


def test_the_manager_drives_only_the_step_where_the_base_is_unsure_and_the_manager_sends_commands():
    sure, unsure, idle = runpy.run_path(str(SCRIPT))['main']()
    assert sure == Step(
        {'joint': 0.0}, 10, {CONTROL_SOURCE: 'base', 'base.confidence': 0.9, 'shadow.manager.joint': 1.0}
    )
    assert unsure == Step(
        {'joint': 1.1}, 10, {CONTROL_SOURCE: 'manager', 'base.confidence': 0.2, 'shadow.base.joint': 0.1}
    )
    assert idle == Step({'joint': 0.2}, 10, {CONTROL_SOURCE: 'base', 'base.confidence': 0.3})


def test_the_gate_fails_on_a_base_step_with_no_confidence():
    example = runpy.run_path(str(SCRIPT))
    pick = example['confidence_gate'](0.5)
    with pytest.raises(KeyError, match=re.escape(example['CONFIDENCE'])):
        pick({BASE: Step({'joint': 0.0}, 10), MANAGER: Step({'joint': 1.0}, 10)})
