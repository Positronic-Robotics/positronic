"""`pause.py` runs, and the program drives on from where it stopped at the hand back only with the pause."""

import runpy
from pathlib import Path

from positronic.policy.base import Step
from positronic.policy.control import CONTROL_SOURCE

SCRIPT = Path(__file__).resolve().parents[1] / 'pause.py'


def test_the_program_that_pauses_drives_on_from_its_next_waypoint_and_records_no_shadow_while_the_person_drives():
    runs = runpy.run_path(str(SCRIPT))['main']()
    assert runs['pause'] == [
        Step({'joint': 1}, 10, {CONTROL_SOURCE: 'base'}),
        Step({'grip': 1}, 10, {CONTROL_SOURCE: 'manager'}),
        Step({'grip': 2}, 10, {CONTROL_SOURCE: 'manager'}),
        Step({'joint': 2}, 10, {CONTROL_SOURCE: 'base'}),
    ]
    assert runs['no pause'] == [
        Step({'joint': 1}, 10, {CONTROL_SOURCE: 'base'}),
        Step({'grip': 1}, 10, {CONTROL_SOURCE: 'manager', 'shadow.base.joint': 2}),
        Step({'grip': 2}, 10, {CONTROL_SOURCE: 'manager', 'shadow.base.joint': 3}),
        Step({'joint': 4}, 10, {CONTROL_SOURCE: 'base'}),
    ]
