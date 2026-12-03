"""`who_drives.py` runs, and its base sees the takeover and the hand back."""

import runpy
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'who_drives.py'


def test_the_base_sees_the_manager_drive_the_two_steps_after_the_takeover(capsys):
    assert runpy.run_path(str(SCRIPT))['main']() == [None, 'base', 'manager', 'manager', 'base']
    assert capsys.readouterr().out.splitlines() == [
        'step 1: the last step came from no source',
        'step 2: the last step came from base',
        'step 3: the last step came from manager',
        'step 4: the last step came from manager',
        'step 5: the last step came from base',
    ]
