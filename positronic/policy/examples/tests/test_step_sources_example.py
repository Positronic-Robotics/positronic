"""`step_sources.py`: the source of each step of a `Dagger` record that a harness wrote."""

import runpy
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'step_sources.py'


def test_the_manager_drives_the_steps_where_it_sends_a_command(capsys):
    source = runpy.run_path(str(SCRIPT))['main']()

    assert source == ('base', 'manager', 'manager', 'base')
    assert capsys.readouterr().out == f'{source}\n'
