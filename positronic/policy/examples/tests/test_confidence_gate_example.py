"""`confidence_gate.py` runs, and its record says who drove each step."""

import runpy
from pathlib import Path

from positronic.policy.base import At, Step
from positronic.policy.control import CONTROL_SOURCE

SCRIPT = Path(__file__).resolve().parents[1] / 'confidence_gate.py'


def test_the_manager_drives_only_the_step_where_the_base_is_unsure_and_the_manager_sends_commands():
    sure, unsure, idle = runpy.run_path(str(SCRIPT))['main']()
    assert sure == Step(
        {'joint': 0.0}, At(10), {CONTROL_SOURCE: 'base', 'base.confidence': 0.9, 'shadow.manager.joint': 1.0}
    )
    assert unsure == Step(
        {'joint': 1.1}, At(10), {CONTROL_SOURCE: 'manager', 'base.confidence': 0.2, 'shadow.base.joint': 0.1}
    )
    assert idle == Step({'joint': 0.2}, At(10), {CONTROL_SOURCE: 'base', 'base.confidence': 0.3})
