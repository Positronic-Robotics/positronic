"""The MolmoSpaces two-arm YAM on the rig plate, checked in the MolmoSpaces interpreter against the RoboLab YAM.

Importing MolmoSpaces needs the asset packs, so the tests skip when ``MLSPACES_ASSETS_DIR`` is unset.
"""

import json
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from positronic.simulator.molmo_spaces import launcher, mapping, yambox
from positronic.simulator.robolab import yam_spec

_PROBE = Path(__file__).with_name('yam_rig_probe.py')
_STAND_HEIGHT = 0.7
_RIG = yambox.rig_fields(_STAND_HEIGHT)
# Arm joints across the workspace, in the joint limits of both models.
_ARM_JOINTS = [[0.0, 1.047, 1.047, 0.0, 0.0, 0.0], [0.3, 0.8, 1.2, 0.2, -0.3, 0.5], [-0.5, 1.5, 0.9, -0.4, 0.6, -1.0]]
# The upstream link6 frame turns by this fixed rotation from the i2rt link6 frame.
_WRIST_TURN = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


@pytest.fixture(scope='module')
def scene() -> dict[str, Any]:
    if not os.environ.get(mapping.ASSETS_DIR_ENV):
        pytest.skip(f'{mapping.ASSETS_DIR_ENV} is unset — importing MolmoSpaces needs the asset packs')
    result = subprocess.run(
        [str(launcher.ensure_molmo_venv()), str(_PROBE), json.dumps(_RIG), json.dumps(_ARM_JOINTS)],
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


def test_each_joint1_axis_is_over_its_rig_mount(scene: dict[str, Any]) -> None:
    for side in (yam_spec.LEFT, yam_spec.RIGHT):
        mount = yam_spec.mount_xyz(side, yam_spec.YAMBOX)
        assert scene['joint1'][side][:2] == pytest.approx(mount[:2], abs=1e-6)


def test_each_wrist_is_where_the_robolab_yam_has_it(scene: dict[str, Any]) -> None:
    # The upstream arm model and the i2rt model differ in the joint2 height above the arm frame. A replay of the rig
    # joints must put the wrists where the rig has them.
    urdf = ET.fromstring(yam_spec.bimanual_urdf(yam_spec.YAMBOX))
    root = np.array([0.0, 0.0, _STAND_HEIGHT])
    for arm_joints, wrists in zip(_ARM_JOINTS, scene['wrists'], strict=True):
        for side in (yam_spec.LEFT, yam_spec.RIGHT):
            pos, rot, _ = yam_spec.UrdfChain(urdf, f'{side}_link6').kinematics(arm_joints)
            assert wrists[side]['pos'] == pytest.approx(root + pos, abs=5e-4)
            assert rot.T @ np.array(wrists[side]['rot']) == pytest.approx(_WRIST_TURN, abs=1e-3)


def test_the_finger_boxes_are_where_the_robolab_yam_has_them(scene: dict[str, Any]) -> None:
    for wrists in scene['wrists']:
        for side in (yam_spec.LEFT, yam_spec.RIGHT):
            boxes = wrists[side]['finger_boxes']
            for pad, mirror in (('lf_down', 1.0), ('rf_down', -1.0)):
                for part, box in yam_spec.FINGER_BOXES.items():
                    x, y, z = box['center']
                    expected = _WRIST_TURN @ np.array([x, mirror * y, z])
                    assert boxes[f'{pad}_{part}'] == pytest.approx(expected, abs=1e-6)


def test_the_arms_at_their_initial_joints_do_not_touch_the_plate_or_the_stand(scene: dict[str, Any]) -> None:
    assert scene['arm_contacts'] == []


def test_the_robot_view_has_both_arms_and_both_grippers(scene: dict[str, Any]) -> None:
    assert {'left_arm', 'right_arm', 'left_gripper', 'right_gripper'} <= set(scene['move_groups'])
