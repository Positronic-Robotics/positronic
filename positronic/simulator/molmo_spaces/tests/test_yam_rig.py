"""The rig YAM of MolmoSpaces, checked in the MolmoSpaces interpreter against the RoboLab YAM of ``yam_spec``.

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
from positronic.simulator.molmo_spaces import launcher, mapping
from positronic.simulator.robolab import keys as robolab_keys
from positronic.simulator.robolab import yam_spec

_PROBE = Path(__file__).with_name('yam_rig_probe.py')
# Random joints inside the limits of ``yam_spec``, one set for each arm.
_rng = np.random.default_rng(7)
_JOINTS = {side: [float(_rng.uniform(lower, upper)) for lower, upper in yam_spec.ARM_LIMITS] for side in yam_spec.SIDES}
# The pick benchmark that the server test runs.
_PICK_BENCHMARK = 'FrankaPickHardBench'


def _assets() -> Path:
    assets = os.environ.get(mapping.ASSETS_DIR_ENV)
    if not assets:
        pytest.skip(f'{mapping.ASSETS_DIR_ENV} is unset — importing MolmoSpaces needs the asset packs')
    return Path(assets)


@pytest.fixture(scope='module')
def scene() -> dict[str, Any]:
    _assets()
    result = subprocess.run(
        [str(launcher.ensure_molmo_venv()), str(_PROBE), json.dumps(_JOINTS)],
        env=launcher.molmo_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    # MuJoCo prints a warning about the keyframes of upstream's arm model to stdout after the JSON line.
    return json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith('{')))


def _i2rt_link6(side: str, stand_height: float) -> tuple[np.ndarray, np.ndarray]:
    """The world pose of the i2rt ``link6`` of ``side`` at ``_JOINTS``, with the robot root on the stand."""
    chain = yam_spec.UrdfChain(ET.fromstring(yam_spec.bimanual_urdf()), f'{side}_{yam_spec.WRIST_LINK}')
    pos, rot, _ = chain.kinematics(_JOINTS[side])
    return pos + [0.0, 0.0, stand_height], rot


def test_the_plate_has_the_rig_size_on_top_of_the_stand(scene):
    stand_height = scene['stand_height']
    assert scene['plate_size'] == pytest.approx([*yam_spec.PLATE_SIZE, yam_spec.PLATE_THICKNESS])
    plate_z = stand_height + yam_spec.PLATE_THICKNESS / 2
    assert scene['plate_center'] == pytest.approx([yam_spec.PLATE_CENTER_X, 0.0, plate_z])
    assert scene['stand_size'][2] == pytest.approx(stand_height)


def test_each_wrist_is_where_the_robolab_yam_has_it_at_the_same_joints(scene):
    # The two arm models have other link frames, so the wrist link is the one link that the test compares.
    turn = np.asarray(scene['i2rt_link6_in_link_6'])
    for side in yam_spec.SIDES:
        pos, rot = _i2rt_link6(side, scene['stand_height'])
        link6 = scene['link6'][side]
        assert link6['pos'] == pytest.approx(pos.tolist(), abs=1e-3)
        assert (np.asarray(link6['rot']) @ turn).ravel() == pytest.approx(rot.ravel(), abs=1e-3)


def test_each_camera_is_where_the_robolab_yam_has_it(scene):
    for name, camera in yam_spec.CAMERAS.items():
        if camera.parent == 'base_plate':
            parent_pos, parent_rot = np.array([0.0, 0.0, scene['stand_height']]), np.eye(3)
        else:
            side = next(side for side in yam_spec.SIDES if camera.parent == f'{side}_{yam_spec.WRIST_LINK}')
            parent_pos, parent_rot = _i2rt_link6(side, scene['stand_height'])
        w, x, y, z = camera.rot_wxyz
        rot = parent_rot @ Rotation.from_quat([x, y, z, w]).as_matrix()
        fovy = math.degrees(2 * math.atan(camera.vertical_aperture / (2 * yam_spec.CAMERA_FOCAL_LENGTH)))
        observed = scene['cameras'][name]
        assert observed['pos'] == pytest.approx((parent_pos + parent_rot @ camera.pos).tolist(), abs=1e-3)
        assert np.ravel(observed['rot']) == pytest.approx(rot.ravel(), abs=1e-3)
        assert observed['fovy'] == pytest.approx(fovy)


def test_the_arms_at_their_initial_joints_do_not_touch_the_plate_or_the_stand(scene):
    assert scene['arm_contacts'] == []


def test_the_robot_view_has_both_arms_and_both_grippers(scene):
    assert {'left_arm', 'right_arm', 'left_gripper', 'right_gripper'} <= set(scene['move_groups'])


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
    with launcher.serve_molmo_spaces(robot=robolab_keys.YAM) as (host, port):
        conn = EnvConnection(host, port)
        try:
            (record,) = conn.tasks({
                **benches[0]._asdict(),
                mapping.WITH_RIGHT_SHOULDER: False,
                mapping.SELECT_EPISODES: 0,
            })
            frame = conn.reset({
                **{d: record[d] for d in mapping.BenchmarkPath._fields},
                mapping.TOKEN_EPISODE_INDEX: 0,
                mapping.WITH_RIGHT_SHOULDER: False,
            })
            obs = frame[protocol.FRAME_OBS]
            for name in yam_spec.CAMERAS:
                assert obs[name].shape == (yam_spec.CAMERA_HEIGHT, yam_spec.CAMERA_WIDTH, 3)
            mounts = frame[protocol.FRAME_ROBOT_META][protocol.MOUNTS]
            for side in yam_spec.SIDES:
                joints = protocol.arm_channel(protocol.ROBOT_STATE, side) + protocol.JOINTS_SUFFIX
                expected = np.add(yam_spec.mount_xyz(side), yam_spec.ROOT_IN_RIG_WORLD)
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
                out = conn.step(action)
            obs = out[protocol.FRAME_OBS]
            assert not obs[protocol.OBS_ARM_ERROR]
            assert obs[protocol.arm_channel(protocol.OBS_EEF_POS, yam_spec.LEFT)] == pytest.approx(target, abs=0.005)
            assert obs[protocol.arm_channel(protocol.OBS_GRIP, yam_spec.LEFT)] > 0.9
            assert obs[protocol.arm_channel(protocol.OBS_JOINT_POS, yam_spec.RIGHT)] == pytest.approx(
                yam_spec.HOME_JOINTS, abs=1e-3
            )
        finally:
            conn.close()
