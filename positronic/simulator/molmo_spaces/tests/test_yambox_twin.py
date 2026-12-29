"""The MolmoSpaces bottles-in-bin twin, checked in the MolmoSpaces interpreter on each layout.

Importing MolmoSpaces needs the asset packs, so the tests skip when ``MLSPACES_ASSETS_DIR`` is unset.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pimm.time import EMITTED_WORLD, Time
from positronic import keys
from positronic.dataset.local_dataset import LocalDatasetWriter
from positronic.simulator.molmo_spaces import launcher, mapping, yambox
from positronic.simulator.robolab import yam_spec

_PROBE = Path(__file__).with_name('yambox_twin_probe.py')
_LAYOUTS = sorted(yambox.LAYOUTS_DIR.glob('bottles-in-bin__*.json'))


@pytest.fixture(scope='module')
def assets() -> None:
    if not os.environ.get(mapping.ASSETS_DIR_ENV):
        pytest.skip(f'{mapping.ASSETS_DIR_ENV} is unset — importing MolmoSpaces needs the asset packs')


@pytest.fixture(scope='module')
def probe(assets: None) -> dict[str, Any]:
    rig = json.dumps(yambox.rig_fields(yambox.STAND_HEIGHT))
    result = subprocess.run(
        [str(launcher.ensure_molmo_venv()), str(_PROBE), rig, str(yam_spec.FINGER_OPEN), *map(str, _LAYOUTS)],
        env=launcher.molmo_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    # MuJoCo prints a warning about the keyframes of upstream's arm model to stdout before the JSON line.
    return json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith('{')))


def test_the_three_bottle_layouts_are_in_the_assets() -> None:
    assert len(_LAYOUTS) == 3


@pytest.mark.parametrize('layout', [p.stem for p in _LAYOUTS])
def test_each_hand_opens_as_wide_as_on_the_rig(probe: dict[str, Any], layout: str) -> None:
    for side in keys.BIMANUAL_ARMS:
        assert probe[layout]['opened'][side] == pytest.approx([yam_spec.FINGER_OPEN] * 2, abs=5e-4)


@pytest.mark.parametrize('layout', [p.stem for p in _LAYOUTS])
def test_no_bottle_is_in_the_tote_at_reset(probe: dict[str, Any], layout: str) -> None:
    assert probe[layout]['at_reset'] == {'items': [], 'success': False}


@pytest.mark.parametrize('layout', [p.stem for p in _LAYOUTS])
def test_the_bottles_stay_at_their_layout_poses(probe: dict[str, Any], layout: str) -> None:
    # The settle stage of the RoboLab GPU check: each object stays within 3 cm and ends slower than 0.05 m/s.
    for bottle in probe[layout]['settle'].values():
        assert bottle['moved_m'] < 0.03
        assert bottle['speed_mps'] < 0.05


@pytest.mark.parametrize('layout', [p.stem for p in _LAYOUTS])
def test_bottles_dropped_into_the_tote_are_a_success(probe: dict[str, Any], layout: str) -> None:
    assert probe[layout]['dropped'] == {'items': ['bottle_1', 'bottle_2', 'bottle_3'], 'success': True}


@pytest.mark.parametrize(
    ('source', 'drives'),
    [(yambox.JointSource.STATE, yambox.DriveMode.RIG), (yambox.JointSource.COMMAND, yambox.DriveMode.UPSTREAM)],
)
def test_replay_reads_both_arms_of_a_recorded_episode(
    assets: None, tmp_path: Path, source: yambox.JointSource, drives: yambox.DriveMode
) -> None:
    with LocalDatasetWriter(tmp_path) as writer, writer.new_episode() as episode:
        for ns in (0, 100_000_000):
            at = Time(**{EMITTED_WORLD: ns})
            for side, target, grip in zip(keys.BIMANUAL_ARMS, (0.2, 0.3), (0.4, 0.5), strict=True):
                episode.append(keys.arm_signal(keys.TARGET_JOINTS, side), np.array(yam_spec.HOME_JOINTS), at)
                if source is yambox.JointSource.STATE:
                    episode.append(keys.arm_signal(keys.JOINTS, side), np.array(yam_spec.HOME_JOINTS), at)
                episode.append(keys.arm_channel(keys.TARGET_GRIP, side), target, at)
                episode.append(keys.arm_channel(keys.GRIP, side), grip, at)

    result = yambox.replay(episode.path, _LAYOUTS[0], source, drives, seed=None)
    assert result['source'] == source and result['drives'] == drives
    assert result['played_s'] == pytest.approx(0.1)
    assert len(result['grips']) == 2
    for _, left, measured_left, _, right, measured_right, _ in result['grips']:
        assert (left, measured_left, right, measured_right) == pytest.approx((0.2, 0.4, 0.3, 0.5))


@pytest.mark.parametrize('layout', [p.stem for p in _LAYOUTS])
def test_only_bottle_colliders_have_spring_contacts_with_both_hands(probe: dict[str, Any], layout: str) -> None:
    pairs = probe[layout]['pairs']
    for pair in pairs:
        assert pair['collides']
        assert pair['solref'] == pytest.approx([-6000, -40])
    for bottle in ('bottle_1', 'bottle_2', 'bottle_3'):
        fingers = {pair['finger'] for pair in pairs if pair['bottle'] == bottle}
        for side in keys.BIMANUAL_ARMS:
            assert any(side in name for name in fingers)
