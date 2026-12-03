"""`record.py` runs, and its steps keep only the control record and the confidence of the base."""

import runpy
from pathlib import Path

from positronic.policy.base import Step
from positronic.policy.control import CONTROL_SOURCE

SCRIPT = Path(__file__).resolve().parents[1] / 'record.py'


def test_the_record_keeps_the_source_and_the_confidence_and_drops_the_shadow(capsys):
    first, second = runpy.run_path(str(SCRIPT))['main']()

    assert first == Step({'joint': 0.0}, 10, {CONTROL_SOURCE: 'base', 'base.confidence': 0.9})
    assert second == Step({'joint': 1.0}, 10, {CONTROL_SOURCE: 'manager', 'base.confidence': 0.2})
    assert capsys.readouterr().out.count(CONTROL_SOURCE) == 2
