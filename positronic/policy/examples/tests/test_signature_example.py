import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'signature.py'


def test_the_error_names_the_missing_wrist_camera_and_what_the_rig_sends(capsys: pytest.CaptureFixture[str]):
    runpy.run_path(str(SCRIPT), run_name='__main__')

    assert capsys.readouterr().out == (
        'This run does not give what the policy needs.\n'
        '  observation image.wrist: the run gives no image.wrist\n'
        'The run gives the observations: descriptor, grip, image.exterior, robot_state.ee_pose, task\n'
    )
