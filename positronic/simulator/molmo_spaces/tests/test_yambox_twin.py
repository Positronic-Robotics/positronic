"""The MolmoSpaces bottles-in-bin twin, checked in the MolmoSpaces interpreter on each layout.

Importing MolmoSpaces needs the asset packs, so the tests skip when ``MLSPACES_ASSETS_DIR`` is unset.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from positronic.simulator.molmo_spaces import launcher, mapping, yambox

_PROBE = Path(__file__).with_name('yambox_twin_probe.py')
_LAYOUTS = sorted(yambox.LAYOUTS_DIR.glob('bottles-in-bin__*.json'))


@pytest.fixture(scope='module')
def probe() -> dict[str, Any]:
    if not os.environ.get(mapping.ASSETS_DIR_ENV):
        pytest.skip(f'{mapping.ASSETS_DIR_ENV} is unset — importing MolmoSpaces needs the asset packs')
    rig = json.dumps(yambox.rig_fields(yambox.STAND_HEIGHT))
    result = subprocess.run(
        [str(launcher.ensure_molmo_venv()), str(_PROBE), rig, *map(str, _LAYOUTS)],
        env=launcher.molmo_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    # MuJoCo prints a warning about the keyframes of upstream's arm model to stdout before the JSON line.
    return json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith('{')))


def test_the_three_bottle_layouts_are_in_the_assets():
    assert len(_LAYOUTS) == 3


@pytest.mark.parametrize('layout', [p.stem for p in _LAYOUTS])
def test_no_bottle_is_in_the_tote_at_reset(probe, layout):
    assert probe[layout]['at_reset'] == {'items': [], 'success': False}


@pytest.mark.parametrize('layout', [p.stem for p in _LAYOUTS])
def test_the_bottles_stay_at_their_layout_poses(probe, layout):
    # The settle stage of the RoboLab GPU check: each object stays within 3 cm and ends slower than 0.05 m/s.
    for bottle in probe[layout]['settle'].values():
        assert bottle['moved_m'] < 0.03
        assert bottle['speed_mps'] < 0.05


@pytest.mark.parametrize('layout', [p.stem for p in _LAYOUTS])
def test_bottles_dropped_into_the_tote_are_a_success(probe, layout):
    assert probe[layout]['dropped'] == {'items': ['bottle_1', 'bottle_2', 'bottle_3'], 'success': True}
