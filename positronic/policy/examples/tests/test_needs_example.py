"""`needs.py`: the check names the wrist camera that the rig does not send."""

import runpy
from pathlib import Path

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
