"""`needs.py`: the check names what the rig does not give, and `Dagger` gives the base its manager."""

import runpy
from pathlib import Path

from positronic.policy import control
from positronic.policy.base import Step
from positronic.policy.dagger import BASE

SCRIPT = Path(__file__).resolve().parents[1] / 'needs.py'


def test_the_error_names_the_missing_wrist_camera_and_what_the_rig_sends(capsys):
    error = runpy.run_path(str(SCRIPT))['main']()

    assert str(error) == (
        'This run does not give what the policy needs.\n'
        '  observation image.wrist: the run gives no image.wrist\n'
        'The run gives the observations: descriptor, grip, image.exterior, robot_state.ee_pose, task\n'
        'The run gives the helpers: none'
    )
    assert capsys.readouterr().out == f'{error}\n'


def test_a_base_that_needs_a_manager_fails_alone_and_starts_in_dagger(capsys):
    alone, step = runpy.run_path(str(SCRIPT))['base_needs_a_manager']()

    assert str(alone) == (
        'This run does not give what the policy needs.\n'
        '  helper manager: the run has no manager\n'
        'The run gives the observations: descriptor, grip, image.exterior, robot_state.ee_pose, task\n'
        'The run gives the helpers: none'
    )
    assert step == Step({'joint': 0.0}, 10, {control.CONTROL_SOURCE: BASE})
    assert capsys.readouterr().out == f'Alone:\n{alone}\nIn Dagger: {step}\n'
