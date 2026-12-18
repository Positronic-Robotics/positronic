"""The MolmoSpaces two-arm YAM on the rig plate, checked in the MolmoSpaces interpreter against the RoboLab YAM.

Importing MolmoSpaces needs the asset packs, so the tests skip when ``MLSPACES_ASSETS_DIR`` is unset.
"""

import json
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from positronic.simulator.molmo_spaces import launcher, mapping
from positronic.simulator.robolab import yam_spec

_PROBE = Path(__file__).with_name('yam_rig_probe.py')
_STAND_HEIGHT = 0.7


def _joint1_above_base_frame() -> float:
    joint = ET.parse(yam_spec.I2RT_URDF).getroot().find("joint[@name='joint1']")
    assert joint is not None
    origin = joint.find('origin')
    assert origin is not None
    xyz = origin.get('xyz')
    assert xyz is not None
    return float(xyz.split()[2])


_RIG = {
    'mount_y': yam_spec.MOUNT_Y,
    'plate_size': yam_spec.PLATE_SIZE,
    'plate_thickness': yam_spec.PLATE_THICKNESS,
    'plate_center_x': yam_spec.PLATE_CENTER_X,
    'joint1_above_plate_top': _joint1_above_base_frame() - yam_spec.BASE_UNDER_PLATE_TOP,
    'stand_x': yam_spec.STAND_X,
    'stand_y': yam_spec.STAND_Y,
    'stand_height': _STAND_HEIGHT,
}


@pytest.fixture(scope='module')
def scene() -> dict[str, Any]:
    if not os.environ.get(mapping.ASSETS_DIR_ENV):
        pytest.skip(f'{mapping.ASSETS_DIR_ENV} is unset — importing MolmoSpaces needs the asset packs')
    result = subprocess.run(
        [str(launcher.ensure_molmo_venv()), str(_PROBE), json.dumps(_RIG)],
        env=launcher.molmo_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    # MuJoCo prints a warning about the keyframes of upstream's arm model to stdout after the JSON line.
    return json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith('{')))


def test_the_plate_has_the_rig_size_on_top_of_the_stand(scene: dict[str, Any]) -> None:
    assert scene['plate_size'] == pytest.approx([*yam_spec.PLATE_SIZE, yam_spec.PLATE_THICKNESS])
    plate_z = _STAND_HEIGHT + yam_spec.PLATE_THICKNESS / 2
    assert scene['plate_center'] == pytest.approx([yam_spec.PLATE_CENTER_X, 0.0, plate_z])
    assert scene['stand_size'][2] == pytest.approx(_STAND_HEIGHT)


def test_each_joint1_is_where_the_robolab_yam_has_it(scene: dict[str, Any]) -> None:
    # The upstream arm model and the i2rt model differ in the joint1 height above the arm frame.
    # The joint1 axes must agree, as the two sims must agree with the rig.
    for side, y in ((yam_spec.LEFT, yam_spec.MOUNT_Y), (yam_spec.RIGHT, -yam_spec.MOUNT_Y)):
        mount = yam_spec.mount_xyz(side, yam_spec.YAMBOX)
        expected_z = _STAND_HEIGHT + mount[2] + _joint1_above_base_frame()
        assert scene['joint1'][side] == pytest.approx([mount[0], y, expected_z], abs=1e-6)


def test_the_arms_at_their_initial_joints_do_not_touch_the_plate_or_the_stand(scene: dict[str, Any]) -> None:
    assert scene['arm_contacts'] == []


def test_the_robot_view_has_both_arms_and_both_grippers(scene: dict[str, Any]) -> None:
    assert {'left_arm', 'right_arm', 'left_gripper', 'right_gripper'} <= set(scene['move_groups'])
