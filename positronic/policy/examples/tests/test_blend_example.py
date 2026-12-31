"""`blend.py` runs, and its record says which steps the rig got as a mix."""

import runpy
from pathlib import Path

from positronic.policy.base import At, Step
from positronic.policy.control import CONTROL_SOURCE, CONTROL_USES, CONTROL_WEIGHT

SCRIPT = Path(__file__).resolve().parents[1] / 'blend.py'
ALONE = {CONTROL_SOURCE: 'base', CONTROL_USES: '["base"]', CONTROL_WEIGHT: 0.0}


def test_the_rig_gets_the_mix_only_on_the_step_where_the_manager_sends_commands():
    idle, mixed, idle_again = runpy.run_path(str(SCRIPT))['main']()
    assert idle == Step({'joint': 0.0}, At(10), ALONE)
    assert mixed == Step(
        {'joint': 1.5},
        At(10),
        {
            CONTROL_SOURCE: 'mix',
            CONTROL_USES: '["base", "manager"]',
            CONTROL_WEIGHT: 0.5,
            'shadow.base.joint': 1.0,
            'shadow.manager.joint': 2.0,
        },
    )
    assert idle_again == Step({'joint': 2.0}, At(10), ALONE)


def test_the_manager_gets_more_of_the_mix_when_the_base_is_less_confident():
    idle, unsure, more_unsure = runpy.run_path(str(SCRIPT))['by_confidence']()
    assert idle == Step({'joint': 1.0}, At(10), ALONE | {'base.confidence': 0.5})
    mixed = {CONTROL_SOURCE: 'mix', CONTROL_USES: '["base", "manager"]', 'shadow.base.joint': 1.0}
    assert unsure == Step(
        {'joint': 1.25}, At(10), mixed | {CONTROL_WEIGHT: 0.25, 'base.confidence': 0.75, 'shadow.manager.joint': 2.0}
    )
    assert more_unsure == Step(
        {'joint': 1.75}, At(10), mixed | {CONTROL_WEIGHT: 0.75, 'base.confidence': 0.25, 'shadow.manager.joint': 2.0}
    )
