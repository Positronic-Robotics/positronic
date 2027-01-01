"""The MolmoSpaces two-arm YAM on the rig plate, checked in the MolmoSpaces interpreter against the RoboLab YAM.

Importing MolmoSpaces needs the asset packs, so the tests skip when ``MLSPACES_ASSETS_DIR`` is unset.
"""

import json
import math
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.client import EnvConnection
from positronic.simulator.env_server.urdf_chain import UrdfChain
from positronic.simulator.molmo_spaces import launcher, mapping
from positronic.simulator.robolab import yam_spec

_PROBE = Path(__file__).with_name('yam_rig_probe.py')
_STAND_HEIGHT = 0.7
_PICK_BENCHMARK = 'FrankaPickHardBench'
# Arm joints across the workspace, in the joint limits of both models.
_ARM_JOINTS = [[0.0, 1.047, 1.047, 0.0, 0.0, 0.0], [0.3, 0.8, 1.2, 0.2, -0.3, 0.5], [-0.5, 1.5, 0.9, -0.4, 0.6, -1.0]]
# The upstream link6 frame turns by this fixed rotation from the i2rt link6 frame.
_WRIST_TURN = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def _assets() -> Path:
    assets = os.environ.get(mapping.ASSETS_DIR_ENV)
    if not assets:
        pytest.skip(f'{mapping.ASSETS_DIR_ENV} is unset — importing MolmoSpaces needs the asset packs')
    return Path(assets)


@pytest.fixture(scope='module')
def scene() -> dict[str, Any]:
    _assets()
    result = subprocess.run(
        [str(launcher.ensure_molmo_venv()), str(_PROBE), json.dumps(_ARM_JOINTS)],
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
            pos, rot, _ = UrdfChain(urdf, f'{side}_link6').kinematics(arm_joints)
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


def test_each_camera_matches_the_rig_across_the_workspace(scene: dict[str, Any]) -> None:
    urdf = ET.fromstring(yam_spec.bimanual_urdf(yam_spec.YAMBOX))
    root = np.array([0.0, 0.0, _STAND_HEIGHT])
    for joints, cameras in zip(_ARM_JOINTS, scene['cameras'], strict=True):
        for name, camera in yam_spec.CAMERAS.items():
            if camera.parent == 'base_plate':
                pos, rot = np.zeros(3), np.eye(3)
            else:
                pos, rot, _ = UrdfChain(urdf, camera.parent).kinematics(joints)
            w, x, y, z = camera.rot_wxyz
            expected = rot @ Rotation.from_quat([x, y, z, w]).as_matrix()
            fovy = math.degrees(2 * math.atan(camera.vertical_aperture / (2 * yam_spec.CAMERA_FOCAL_LENGTH)))
            observed = cameras[name]
            assert observed['pos'] == pytest.approx(root + pos + rot @ camera.pos, abs=1e-3)
            assert np.ravel(observed['rot']) == pytest.approx(expected.ravel(), abs=1e-3)
            assert observed['fovy'] == pytest.approx(fovy)


def _bimanual_action(commands: dict[str, dict[str, Any]], grips: dict[str, float]) -> dict[str, Any]:
    return {
        **{protocol.arm_channel(protocol.ROBOT_COMMAND, side): command for side, command in commands.items()},
        **{protocol.arm_channel(protocol.TARGET_GRIP, side): grip for side, grip in grips.items()},
    }


def test_the_server_answers_a_reset_and_a_step_with_the_rig_yam():
    assets = _assets()
    benches = [b for b in mapping.discover_benchmarks(assets) if b.task_config == _PICK_BENCHMARK]
    if not benches:
        pytest.skip(f'the asset packs hold no {_PICK_BENCHMARK} benchmark')
    with launcher.serve_molmo_spaces(robot=launcher.Robot.YAM) as (host, port):
        conn = EnvConnection(host, port)
        try:
            (record,) = conn.tasks({
                **benches[0]._asdict(),
                mapping.WITH_RIGHT_SHOULDER: False,
                mapping.SELECT_EPISODES: 0,
            })
            token = {**{d: record[d] for d in mapping.BenchmarkPath._fields}, mapping.WITH_RIGHT_SHOULDER: False}
            frame = conn.reset(token, {mapping.DRAW_EPISODE_INDEX: 0, mapping.DRAW_SEED: None})
            obs = frame[protocol.FRAME_OBS]
            for name in yam_spec.CAMERAS:
                assert obs[name].shape == (yam_spec.CAMERA_HEIGHT, yam_spec.CAMERA_WIDTH, 3)
            mounts = frame[protocol.FRAME_ROBOT_META][protocol.MOUNTS]
            for side in yam_spec.SIDES:
                joints = protocol.arm_channel(protocol.ROBOT_STATE, side) + protocol.JOINTS_SUFFIX
                expected = np.add(yam_spec.mount_xyz(side, yam_spec.YAMBOX), yam_spec.ROOT_IN_RIG_WORLD)
                assert mounts[joints] == pytest.approx(expected.tolist())
                assert obs[protocol.arm_channel(protocol.OBS_JOINT_POS, side)] == pytest.approx(yam_spec.HOME_JOINTS)
                assert obs[protocol.arm_channel(protocol.OBS_GRIP, side)] == pytest.approx(0.0, abs=0.01)

            # The left hand goes 5 cm down and closes; the right arm holds.
            pos = np.asarray(obs[protocol.arm_channel(protocol.OBS_EEF_POS, yam_spec.LEFT)], dtype=np.float64)
            w, x, y, z = obs[protocol.arm_channel(protocol.OBS_EEF_QUAT, yam_spec.LEFT)]
            rot = Rotation.from_quat([x, y, z, w]).as_matrix()
            target = pos + [0.0, 0.0, -0.05]
            pose = {protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: [*target, *rot.reshape(9)]}
            action = _bimanual_action(
                {yam_spec.LEFT: pose, yam_spec.RIGHT: {protocol.COMMAND_TYPE: protocol.HOLD}},
                {yam_spec.LEFT: 1.0, yam_spec.RIGHT: 0.0},
            )
            for _ in range(30):
                frame = conn.step(action)
            obs = frame[protocol.FRAME_OBS]
            assert not obs[protocol.OBS_ARM_ERROR]
            assert obs[protocol.arm_channel(protocol.OBS_EEF_POS, yam_spec.LEFT)] == pytest.approx(target, abs=0.005)
            assert obs[protocol.arm_channel(protocol.OBS_GRIP, yam_spec.LEFT)] > 0.9
            assert obs[protocol.arm_channel(protocol.OBS_JOINT_POS, yam_spec.RIGHT)] == pytest.approx(
                yam_spec.HOME_JOINTS, abs=1e-3
            )
        finally:
            conn.close()
