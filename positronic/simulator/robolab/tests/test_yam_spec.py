"""The two-arm YAM robot of the RoboLab env server, checked without Isaac Lab: the URDF it builds, its kinematics
against the i2rt model, its labels, and the action that the wire commands map to."""

import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest

import positronic.cfg.hardware.roboarm as roboarm_cfg
from positronic import keys
from positronic.cfg import embodiment
from positronic.simulator.amazon_abc import mapping as abc_mapping
from positronic.simulator.env_server import protocol
from positronic.simulator.robolab import keys as robolab_keys
from positronic.simulator.robolab import yam_spec as spec


@pytest.fixture(scope='module')
def urdf() -> ET.Element:
    return ET.fromstring(spec.bimanual_urdf(spec.YAMBOX))


@pytest.fixture(scope='module')
def model() -> mujoco.MjModel:
    compiler = '<mujoco><compiler discardvisual="false" fusestatic="false" strippath="false"/></mujoco>'
    text = spec.bimanual_urdf(spec.YAMBOX).replace(
        '<robot name="yam_bimanual">', '<robot name="yam_bimanual">' + compiler, 1
    )
    return mujoco.MjModel.from_xml_string(text)


def _set_joints(model: mujoco.MjModel, data: mujoco.MjData, side: str, values: dict[str, float]) -> None:
    for name, value in values.items():
        data.qpos[model.jnt_qposadr[model.joint(f'{side}_{name}').id]] = value
    mujoco.mj_kinematics(model, data)


def test_the_arms_are_the_bimanual_arms_of_positronic():
    assert spec.SIDES == keys.BIMANUAL_ARMS


def test_the_urdf_is_one_tree_on_the_base_plate(urdf):
    links = {link.attrib['name'] for link in urdf.findall('link')}
    children = {joint.find('child').attrib['link'] for joint in urdf.findall('joint')}
    parents = {joint.find('parent').attrib['link'] for joint in urdf.findall('joint')}
    assert links - children == {'base_plate'}
    assert parents | children <= links
    for side in spec.SIDES:
        mount = urdf.find(f"joint[@name='{side}_mount']")
        assert mount.attrib['type'] == 'fixed'
        assert [float(v) for v in mount.find('origin').attrib['xyz'].split()] == pytest.approx(
            spec.mount_xyz(side, spec.YAMBOX)
        )


def test_each_joint_has_the_spec_limits_and_joint8_mimics_joint7(urdf):
    for side in spec.SIDES:
        for i, name in enumerate(spec.ARM_JOINTS):
            limit = urdf.find(f"joint[@name='{side}_{name}']/limit")
            assert (float(limit.attrib['lower']), float(limit.attrib['upper'])) == pytest.approx(spec.ARM_LIMITS[i])
            assert float(limit.attrib['effort']) == spec.ARM_EFFORT[i]
        for name in (spec.FINGER_JOINT, spec.FINGER_MIMIC_JOINT):
            limit = urdf.find(f"joint[@name='{side}_{name}']/limit")
            assert (float(limit.attrib['lower']), float(limit.attrib['upper'])) == (
                spec.FINGER_CLOSED,
                spec.FINGER_OPEN,
            )
            assert float(limit.attrib['effort']) == spec.YAMBOX_FINGERS.effort
        mimic = urdf.find(f"joint[@name='{side}_{spec.FINGER_MIMIC_JOINT}']/mimic")
        assert mimic.attrib == {'joint': f'{side}_{spec.FINGER_JOINT}', 'multiplier': '1', 'offset': '0'}


def test_every_body_link_collides_and_the_gripper_link_does_not(urdf):
    for link in urdf.findall('link'):
        name = link.attrib['name']
        collisions = link.findall('collision')
        if name.endswith(f'_{spec.GRIPPER_SITE}'):
            assert not collisions
        elif name.endswith(spec.FINGER_LINKS):
            assert [c.find('geometry')[0].tag for c in collisions] == ['mesh', 'mesh']
        else:
            assert len(collisions) == 1, name
    names = [c.attrib['name'] for c in urdf.iter('collision')]
    assert len(names) == len(set(names))


def test_the_meshes_are_those_of_the_i2rt_model(urdf):
    meshes = {mesh.attrib['filename'] for mesh in urdf.iter('mesh')}
    assert meshes
    assert all((spec.I2RT_URDF.parent / name).is_file() for name in meshes)


def test_the_gripper_link_is_the_gripper_site_of_the_single_arm_model(model):
    data = mujoco.MjData(model)
    single = mujoco.MjModel.from_xml_path(str(spec.I2RT_URDF.with_name('yam.xml')))
    single_data = mujoco.MjData(single)
    site = single.site(spec.GRIPPER_SITE).id
    rng = np.random.default_rng(19)
    for _ in range(5):
        q = [rng.uniform(lo + 0.1, hi - 0.1) for lo, hi in spec.ARM_LIMITS]
        single_data.qpos[:6] = q
        mujoco.mj_kinematics(single, single_data)
        for side in spec.SIDES:
            data.qpos[:] = 0
            _set_joints(model, data, side, dict(zip(spec.ARM_JOINTS, q, strict=True)))
            body = model.body(f'{side}_{spec.GRIPPER_SITE}').id
            assert data.xpos[body] - spec.mount_xyz(side, spec.YAMBOX) == pytest.approx(
                single_data.site_xpos[site], abs=1e-7
            )
            assert data.xmat[body] == pytest.approx(single_data.site_xmat[site], abs=1e-7)


def _geom_in_wrist(model: mujoco.MjModel, data: mujoco.MjData, side: str, geom: int) -> np.ndarray:
    """The vertices of a mesh geom in the wrist link of ``side``."""
    mesh = model.geom_dataid[geom]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
    in_world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
    wrist = model.body(f'{side}_{spec.WRIST_LINK}').id
    return (in_world - data.xpos[wrist]) @ data.xmat[wrist].reshape(3, 3)


@pytest.mark.parametrize('side', spec.SIDES)
def test_the_pads_meet_on_the_wrist_axis_when_closed_and_open_95_mm(model, side):
    data = mujoco.MjData(model)
    for travel, gap in ((spec.FINGER_CLOSED, 0.0), (spec.FINGER_OPEN, 0.095)):
        _set_joints(model, data, side, {spec.FINGER_JOINT: travel, spec.FINGER_MIMIC_JOINT: travel})
        left, right = (
            _geom_in_wrist(model, data, side, model.geom(f'{side}_{finger}_pad').id) for finger in spec.FINGER_LINKS
        )
        assert right[:, 1].min() - left[:, 1].max() == pytest.approx(gap, abs=1e-6)
        assert right[:, 1].min() + left[:, 1].max() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize('side', spec.SIDES)
@pytest.mark.parametrize('finger', spec.FINGER_LINKS)
def test_the_finger_colliders_follow_the_outline_of_the_i2rt_tip(model: mujoco.MjModel, side: str, finger: str):
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    (visual,) = [
        geom
        for geom in range(model.ngeom)
        if model.geom_bodyid[geom] == model.body(f'{side}_{finger}').id and model.geom_contype[geom] == 0
    ]
    tip = _geom_in_wrist(model, data, side, visual)
    pad, carriage = (
        _geom_in_wrist(model, data, side, model.geom(f'{side}_{finger}_{part}').id)
        for part in (spec.PAD_BOX, spec.CARRIAGE_BOX)
    )
    assert pad[:, 2].min() == pytest.approx(tip[:, 2].min(), abs=1e-4)
    assert carriage[:, 2].min() == pytest.approx(pad[:, 2].max(), abs=1e-6)
    box = spec.FINGER_BOXES[spec.CARRIAGE_BOX]
    assert carriage[:, 2].max() == pytest.approx(box['center'][2] + box['size'][2] / 2, abs=1e-6)
    # The levels where the i2rt tip has vertices all around: the ends of the pad and the widest part of the carriage.
    for part, z in ((pad, pad[:, 2].min()), (pad, pad[:, 2].max()), (carriage, -0.0757)):
        ring, slab = part[np.isclose(part[:, 2], z, atol=1e-6)], tip[np.abs(tip[:, 2] - z) < 2e-3]
        assert np.ptp(ring[:, 0]) == pytest.approx(np.ptp(slab[:, 0]), abs=2.5e-3)
        assert np.abs(ring[:, 1]).max() == pytest.approx(np.abs(slab[:, 1]).max(), abs=1e-3)
    # The inner face of the carriage recedes from the pad plane, as the tip does.
    recess = [np.abs(carriage[np.isclose(carriage[:, 2], z, atol=1e-6)][:, 1]).min() for z in (-0.1162, -0.0757)]
    assert recess == pytest.approx([0.2e-3, 2.62e-3], abs=1e-6)


def test_the_robolab_labels_name_links_and_joints_of_the_urdf(urdf):
    links = {link.attrib['name'] for link in urdf.findall('link')}
    joints = {joint.attrib['name'] for joint in urdf.findall('joint')}
    fingers = [spec.finger_label(side, finger) for side in spec.SIDES for finger in spec.FINGER_LINKS]
    for label in fingers:
        assert spec.CONTACT_GRIPPER[label].removeprefix('{ENV_REGEX_NS}/robot/') in links
    assert set(spec.EE_RECORDER_BODIES.values()) <= links
    assert {entry['joint'] for entry in spec.GRIPPER_CLOSURE.values()} <= joints
    assert {joint for _, names in spec.ACTION_TERMS for joint in names} <= joints
    assert {camera.parent for camera in spec.CAMERAS.values()} <= links


def test_the_contact_groups_cover_every_finger_of_their_hands():
    """The groups are flat, as RoboLab takes them: each names fingers only, and the gripper group names all four."""
    fingers = {label for label, target in spec.CONTACT_GRIPPER.items() if isinstance(target, str)}
    assert len(fingers) == len(spec.SIDES) * len(spec.FINGER_LINKS)
    for side in spec.SIDES:
        assert spec.CONTACT_GRIPPER[side] == [spec.finger_label(side, finger) for finger in spec.FINGER_LINKS]
    assert set(spec.CONTACT_GRIPPER[spec.CONTACT_GRIPPERS]) == fingers
    assert len(spec.CONTACT_GRIPPER[spec.CONTACT_GRIPPERS]) == len(fingers)


def test_the_stand_is_under_the_plate_and_reaches_the_table_top():
    (x0, x1), (y0, y1), (_z0, z1) = spec.STAND_X, spec.STAND_Y, spec.STAND_Z
    # The stand front is the plate front, so the bound takes float round-off.
    assert x0 <= spec.PLATE_CENTER_X - spec.PLATE_SIZE[0] / 2
    assert spec.PLATE_CENTER_X + spec.PLATE_SIZE[0] / 2 <= x1 + 1e-9
    assert y0 <= -spec.PLATE_SIZE[1] / 2 and spec.PLATE_SIZE[1] / 2 <= y1
    assert z1 == 0.0
    assert 'PhysicsCollisionAPI' in spec.stand_usda(spec.YAMBOX)


def test_the_plate_in_the_rig_world_is_the_yambox_plate_obstacle():
    plate = roboarm_cfg.yambox_plate.instantiate()
    root_x, root_y, root_z = spec.ROOT_IN_RIG_WORLD
    (length, width), center = spec.PLATE_SIZE, spec.PLATE_CENTER_X
    lower = (root_x + center - length / 2, root_y - width / 2, root_z)
    upper = (root_x + center + length / 2, root_y + width / 2, root_z + spec.PLATE_THICKNESS)
    assert lower == pytest.approx(plate.lower)
    assert upper == pytest.approx(plate.upper)


def test_the_arm_mounts_in_the_rig_world_are_those_of_the_rig():
    mounts = embodiment.yam_bimanual_yambox.kwargs['mounts']
    for side in spec.SIDES:
        assert np.add(spec.mount_xyz(side, spec.YAMBOX), spec.ROOT_IN_RIG_WORLD) == pytest.approx(mounts[side])


def _joint_command(q) -> dict:
    return {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: q}


def _wire(left: dict, right: dict, grips=(0.0, 0.0)) -> dict:
    wire = {}
    for side, command, grip in zip(spec.SIDES, (left, right), grips, strict=True):
        wire[protocol.arm_channel(protocol.ROBOT_COMMAND, side)] = command
        wire[protocol.arm_channel(protocol.TARGET_GRIP, side)] = grip
    return wire


_MEASURED = np.arange(12, dtype=np.float32).reshape(len(spec.SIDES), 6) / 10
_HOLD = {protocol.COMMAND_TYPE: protocol.HOLD}


def test_the_action_holds_each_arm_then_its_grip_in_the_term_order():
    left, right = np.full(6, 0.5, dtype=np.float32), np.full(6, -0.5, dtype=np.float32)

    action, grips, refused = spec.action(
        _wire(_joint_command(left), _joint_command(right), (1.0, 0.0)), _MEASURED, np.zeros(2), spec.YAMBOX
    )

    assert spec.ACTION_DIM == action.shape[0] == 14
    assert [name for name, _ in spec.ACTION_TERMS] == ['left_arm', 'left_gripper', 'right_arm', 'right_gripper']
    np.testing.assert_array_equal(action, np.concatenate([left, [1.0], right, [0.0]]))
    np.testing.assert_array_equal(grips, [1.0, 0.0])
    assert refused == (False, False)


def test_a_joint_delta_moves_from_the_measured_joints_and_a_hold_keeps_them():
    delta = {protocol.COMMAND_TYPE: protocol.JOINT_DELTA, protocol.COMMAND_JOINT_DELTA: np.full(6, 0.25)}

    action = spec.action(_wire(delta, _HOLD), _MEASURED, np.zeros(2), spec.YAMBOX).values

    np.testing.assert_allclose(action[:6], _MEASURED[0] + 0.25)
    np.testing.assert_array_equal(action[7:13], _MEASURED[1])


def _joint_delta(dq) -> dict:
    return {protocol.COMMAND_TYPE: protocol.JOINT_DELTA, protocol.COMMAND_JOINT_DELTA: dq}


@pytest.mark.parametrize(
    'command',
    [_joint_command(np.full(6, np.nan)), _joint_command(np.zeros(7)), _joint_delta(np.zeros(7)), _joint_delta([0.1])],
    ids=['not finite', 'wrong width', 'delta too wide', 'delta too narrow'],
)
def test_an_arm_holds_its_measured_joints_on_a_command_the_rig_refuses_and_a_warning_names_it(command, caplog):
    act = spec.action(_wire(command, _HOLD), _MEASURED, np.zeros(2), spec.YAMBOX)

    np.testing.assert_array_equal(act.values[:6], _MEASURED[0])
    assert act.refused == (True, False)
    (record,) = caplog.records
    assert f'the {spec.LEFT} arm holds' in record.getMessage()


def test_an_arm_keeps_its_last_grip_when_the_wire_grip_is_not_finite():
    action, grips, _ = spec.action(
        _wire(_HOLD, _HOLD, (float('nan'), 1.0)), _MEASURED, np.array([1.0, 0.0]), spec.YAMBOX
    )

    assert (action[6], action[13]) == (1.0, 1.0)
    np.testing.assert_array_equal(grips, [1.0, 1.0])


# Joints well inside the limits of each arm, and the joints of a pose command near them.
_START = np.array([0.2, 1.2, 1.0, -0.3, 0.2, 0.3])
_TARGET = _START + np.array([0.15, 0.1, -0.1, 0.2, -0.15, 0.1])


def _gripper_pose(model: mujoco.MjModel, side: str, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pose of the ``<side>_gripper`` link of the URDF at the joints ``q`` of the arm, in the rig world frame."""
    data = mujoco.MjData(model)
    _set_joints(model, data, side, dict(zip(spec.ARM_JOINTS, q, strict=True)))
    body = model.body(f'{side}_{spec.GRIPPER_SITE}').id
    return data.xpos[body] + spec.ROOT_IN_RIG_WORLD, data.xmat[body].reshape(3, 3)


def _pose_command(pos: np.ndarray, rot: np.ndarray, kind: str = protocol.CARTESIAN) -> dict:
    field = protocol.COMMAND_POSE if kind == protocol.CARTESIAN else protocol.COMMAND_DELTA
    return {protocol.COMMAND_TYPE: kind, field: np.concatenate([pos, np.asarray(rot).reshape(-1)])}


@pytest.mark.parametrize('side', spec.SIDES)
def test_the_chain_of_each_arm_gives_the_pose_and_the_jacobian_of_its_gripper_link(model, side):
    chain = spec.arm_chains(spec.YAMBOX)[side]
    rng = np.random.default_rng(7)
    assert chain.joints == tuple(f'{side}_{joint}' for joint in spec.ARM_JOINTS)
    np.testing.assert_allclose(np.stack([chain.lower, chain.upper], axis=1), spec.ARM_LIMITS)
    for _ in range(5):
        q = np.array([rng.uniform(lo + 0.1, hi - 0.1) for lo, hi in spec.ARM_LIMITS])
        pos, rot, jac = chain.kinematics(q)
        expected_pos, expected_rot = _gripper_pose(model, side, q)
        np.testing.assert_allclose(pos + spec.ROOT_IN_RIG_WORLD, expected_pos, atol=1e-9)
        np.testing.assert_allclose(rot, expected_rot, atol=1e-9)
        for joint in range(len(q)):
            moved = q.copy()
            moved[joint] += 1e-6
            moved_pos, _, _ = chain.kinematics(moved)
            np.testing.assert_allclose((moved_pos - pos) / 1e-6, jac[:3, joint], atol=1e-5)


@pytest.mark.parametrize('side', spec.SIDES)
def test_a_pose_command_solves_to_joints_that_reach_the_pose_and_the_other_arm_moves(model, side):
    target_pos, target_rot = _gripper_pose(model, side, _TARGET)
    measured = np.stack([_START, _START]).astype(np.float32)
    joints = np.full(6, 0.4, dtype=np.float32)
    commands = {side: _pose_command(target_pos, target_rot)}
    other = next(arm for arm in spec.SIDES if arm != side)
    commands[other] = _joint_command(joints)

    values = spec.action(_wire(commands[spec.LEFT], commands[spec.RIGHT]), measured, np.zeros(2), spec.YAMBOX).values

    arm = spec.SIDES.index(side)
    reached_pos, reached_rot = _gripper_pose(model, side, values[arm * 7 : arm * 7 + 6])
    np.testing.assert_allclose(reached_pos, target_pos, atol=1e-3)
    np.testing.assert_allclose(reached_rot, target_rot, atol=1e-2)
    other_arm = spec.SIDES.index(other)
    np.testing.assert_array_equal(values[other_arm * 7 : other_arm * 7 + 6], joints)


def test_a_cartesian_delta_moves_the_gripper_link_from_its_measured_pose(model):
    measured = np.stack([_START, _START]).astype(np.float32)
    start_pos, start_rot = _gripper_pose(model, spec.LEFT, _START)
    shift = np.array([0.01, -0.02, 0.015])
    delta = _pose_command(shift, np.eye(3), protocol.CARTESIAN_DELTA)

    values = spec.action(_wire(delta, _HOLD), measured, np.zeros(2), spec.YAMBOX).values

    reached_pos, reached_rot = _gripper_pose(model, spec.LEFT, values[:6])
    np.testing.assert_allclose(reached_pos, start_pos + shift, atol=1e-3)
    np.testing.assert_allclose(reached_rot, start_rot, atol=1e-2)


def test_a_pose_out_of_reach_holds_its_arm_and_a_warning_names_it(caplog):
    far = _pose_command(np.array([2.0, 0.0, 2.0]), np.eye(3))

    values = spec.action(_wire(far, _HOLD), _MEASURED, np.zeros(2), spec.YAMBOX).values

    np.testing.assert_array_equal(values[:6], _MEASURED[0])
    (record,) = caplog.records
    assert f'the {spec.LEFT} arm holds: no IK solution' in record.getMessage()


def test_a_channel_of_no_arm_is_refused():
    wire = {**_wire(_HOLD, _HOLD), protocol.ROBOT_COMMAND: _HOLD}

    with pytest.raises(ValueError, match='cannot act on channels'):
        spec.action(wire, _MEASURED, np.zeros(2), spec.YAMBOX)


def test_only_the_abc_station_replaces_robolabs_light():
    assert spec.YAMBOX.look is None
    look = spec.ABC.look
    assert look is not None
    settings = look.settings()
    # Clamp tonemap and no bounce light: the pixel is albedo times light, as MuJoCo writes it.
    assert settings['/rtx/post/tonemap/op'] == 0
    assert settings['/rtx/indirectDiffuse/enabled'] is False
    assert settings[spec.AMBIENT_SETTING] == look.ambient
    assert settings[spec.AMBIENT_COLOR_SETTING] == spec.AMBIENT_COLOR
    # ABC's directional light has diffuse 0.3, and its material ``black`` is 0.3 grey.
    assert look.sun == pytest.approx(0.3)
    assert look.arm_rgb == (0.3, 0.3, 0.3)


@pytest.mark.parametrize(
    ('camera', 'fov_y_deg'),
    [(robolab_keys.TOP_CAMERA, 78.9), (robolab_keys.LEFT_WRIST_CAMERA, 85.9), (robolab_keys.RIGHT_WRIST_CAMERA, 85.7)],
)
def test_each_camera_has_square_pixels_and_the_fitted_field_of_view(camera, fov_y_deg):
    cam = spec.CAMERAS[camera]
    assert cam.horizontal_aperture / cam.vertical_aperture == pytest.approx(spec.CAMERA_WIDTH / spec.CAMERA_HEIGHT)
    fov_y = np.degrees(2 * np.arctan(cam.vertical_aperture / 2 / spec.CAMERA_FOCAL_LENGTH))
    assert fov_y == pytest.approx(fov_y_deg, abs=0.1)


_ABC_DIR = Path(abc_mapping.__file__).parent
# ABC's arm base bodies in ABC's world, ABC 6c467ce.
_ABC_ARM_BASES = {spec.LEFT: (0.2525, 0.31, 0.76), spec.RIGHT: (0.2525, -0.31, 0.76)}


@pytest.fixture
def camera_fit(monkeypatch):
    """ABC's ``camera_fit`` module, loaded as ABC's interpreter loads it, beside its ``mapping``."""
    for name in ('mapping', 'camera_fit'):
        module_spec = importlib.util.spec_from_file_location(name, _ABC_DIR / f'{name}.py')
        assert module_spec is not None and module_spec.loader is not None
        module = importlib.util.module_from_spec(module_spec)
        monkeypatch.setitem(sys.modules, name, module)
        module_spec.loader.exec_module(module)
    return sys.modules['camera_fit']


def test_the_abc_arm_bases_are_those_of_abc_scenes():
    for side in spec.SIDES:
        base = np.add(spec.mount_xyz(side, spec.ABC), spec.ABC.root_in_world)
        assert base == pytest.approx(np.add(_ABC_ARM_BASES[side], abc_mapping.BUNDLED_YAM_BASE))


def test_the_yambox_station_holds_the_rig_constants():
    assert spec.mount_xyz(spec.LEFT, spec.YAMBOX) == (
        0.0,
        spec.MOUNT_Y,
        spec.PLATE_THICKNESS - spec.BASE_UNDER_PLATE_TOP,
    )
    assert spec.YAMBOX.cameras is spec.CAMERAS


def _plate_geoms(station: spec.Station) -> list[ET.Element]:
    plate = ET.fromstring(spec.bimanual_urdf(station)).find("link[@name='base_plate']")
    assert plate is not None
    return plate.findall('visual') + plate.findall('collision')


def test_the_rig_has_a_plate_and_abc_none():
    assert len(_plate_geoms(spec.YAMBOX)) == 2
    # ABC's arm bases stand on its gate, with no plate: the top camera sees the gate under the arms.
    assert _plate_geoms(spec.ABC) == []


def test_each_abc_base_frame_is_bundled_yam_base_under_its_abc_base_body():
    for side in spec.SIDES:
        base = np.add(spec.mount_xyz(side, spec.ABC), spec.ABC.root_in_world)
        assert base[2] == pytest.approx(_ABC_ARM_BASES[side][2] - spec.BASE_UNDER_PLATE_TOP)


@pytest.mark.parametrize(
    ('camera', 'fov_y_deg'),
    [(robolab_keys.TOP_CAMERA, 78.8), (robolab_keys.LEFT_WRIST_CAMERA, 79.7), (robolab_keys.RIGHT_WRIST_CAMERA, 79.7)],
)
def test_each_abc_camera_has_square_pixels_and_the_zed_x_field_of_view(camera, fov_y_deg):
    cam = spec.ABC.cameras[camera]
    width, height = spec.ABC.camera_size
    assert cam.horizontal_aperture / cam.vertical_aperture == pytest.approx(width / height)
    fov_y = np.degrees(2 * np.arctan(cam.vertical_aperture / 2 / spec.CAMERA_FOCAL_LENGTH))
    assert fov_y == pytest.approx(fov_y_deg, abs=1e-9)


def test_the_abc_top_camera_is_the_zed_x_fit_over_the_arm_bases(camera_fit):
    top = camera_fit.ZED_X_FIT.top
    cam = spec.ABC.cameras[robolab_keys.TOP_CAMERA]
    assert cam.parent == 'base_plate'
    # The fit is over the midpoint of ABC's arm base bodies.
    mounts = np.mean(list(_ABC_ARM_BASES.values()), axis=0) - spec.ABC.root_in_world
    np.testing.assert_allclose(cam.pos, mounts + np.asarray(top.offset), atol=1e-9)
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, np.asarray(cam.rot_wxyz, dtype=float) / np.linalg.norm(cam.rot_wxyz))
    np.testing.assert_allclose(rot.reshape(3, 3), camera_fit.top_camera_axes(top), atol=1e-5)
    assert top.fovy_deg == 78.8


def test_the_abc_stand_is_under_the_plate_footprint_reaches_the_table_top_and_is_invisible():
    (x0, x1), (y0, y1), (_z0, z1) = spec.ABC.stand
    assert x0 <= spec.PLATE_CENTER_X - spec.PLATE_SIZE[0] / 2
    assert spec.PLATE_CENTER_X + spec.PLATE_SIZE[0] / 2 <= x1
    assert y0 <= -spec.PLATE_SIZE[1] / 2 and spec.PLATE_SIZE[1] / 2 <= y1
    assert z1 == 0.0
    assert 'token visibility = "invisible"' in spec.stand_usda(spec.ABC)
    assert 'visibility' not in spec.stand_usda(spec.YAMBOX)


def test_the_abc_fingers_take_the_finger_drive_and_pad_friction_of_abc():
    # ABC's YAM model: the ``finger`` class (kp 400, kv 14, armature 0.1), the pad boxes (friction 4.0, priority 2)
    # and the finger capsules (friction 2.0). ABC scales the policy's opening to its 0.0475 m travel.
    fingers = spec.ABC.fingers
    assert (fingers.stiffness, fingers.damping, fingers.armature) == (400.0, 14.0, 0.1)
    assert (fingers.pad_friction, fingers.carriage_friction) == (4.0, 2.0)
    assert spec.FINGER_FRICTION_COMBINE == 'max'
    assert spec.FINGER_OPEN == 0.0475
    # ABC caps neither the finger force nor the speed, so the caps must lie above what the drive can reach.
    assert fingers.effort > fingers.stiffness * spec.FINGER_OPEN
    urdf = ET.fromstring(spec.bimanual_urdf(station=spec.ABC))
    for side in spec.SIDES:
        for name in (spec.FINGER_JOINT, spec.FINGER_MIMIC_JOINT):
            limit = urdf.find(f"joint[@name='{side}_{name}']/limit")
            assert limit is not None
            caps = (float(limit.attrib['effort']), float(limit.attrib['velocity']))
            assert caps == (fingers.effort, fingers.velocity)
    # The YAM rig keeps its assumed finger drive and the scene's default friction.
    rig = spec.YAMBOX.fingers
    assert (rig.stiffness, rig.damping, rig.effort, rig.velocity) == (10000.0, 50.0, 40.0, 0.2)
    assert (rig.armature, rig.pad_friction, rig.carriage_friction) == (None, None, None)


def test_the_abc_fingers_keep_the_boxes_and_jump_to_the_grip():
    assert spec.ABC.fingers.ramp is None
    colliders = [c for c in ET.fromstring(spec.bimanual_urdf(spec.ABC)).iter('collision') if 'tip' in c.attrib['name']]
    assert len(colliders) == 2 * len(spec.SIDES) * len(spec.FINGER_LINKS)
    assert all(collider.find('geometry/box') is not None for collider in colliders)


def test_the_box_station_closes_at_the_speed_of_the_rig_and_opens_at_the_drive_limit():
    ramp = spec.YAMBOX.fingers.ramp
    assert ramp is not None
    assert (ramp.close, ramp.open) == (0.0875, spec.YAMBOX.fingers.velocity)


def test_a_grip_ramp_moves_at_its_speeds_and_stops_at_the_goal():
    ramp = spec.GripRamp(close=0.1, open=0.2)
    target = np.array([0.04, 0.04, 0.04, 0.04])
    goal = np.array([0.0, 0.0395, 0.06, 0.0405])
    np.testing.assert_allclose(ramp.step(target, goal, dt=0.01), [0.039, 0.0395, 0.042, 0.0405], atol=1e-12)


def test_finger_box_tells_the_pad_from_the_carriage_by_size_in_any_order():
    pad, carriage = (spec.FINGER_BOXES[name]['size'] for name in (spec.PAD_BOX, spec.CARRIAGE_BOX))
    assert spec.finger_box(pad) == spec.PAD_BOX
    assert spec.finger_box(tuple(reversed(pad))) == spec.PAD_BOX
    assert spec.finger_box(tuple(e + 0.001 for e in carriage)) == spec.CARRIAGE_BOX
    assert spec.finger_box((0.1, 0.1, 0.1)) is None
    assert spec.finger_box(tuple(e + 0.003 for e in pad)) is None


def test_the_abc_home_joints_are_inside_the_limits():
    for side in spec.SIDES:
        for q, (lo, hi) in zip(spec.ABC.home_joints[side], spec.ARM_LIMITS, strict=True):
            assert lo < q < hi


def test_the_abc_urdf_moves_each_arm_by_the_mount_difference():
    q = _START
    for side in spec.SIDES:
        abc_pos, abc_rot, _ = spec.arm_chains(spec.ABC)[side].kinematics(q)
        box_pos, box_rot, _ = spec.arm_chains(spec.YAMBOX)[side].kinematics(q)
        shift = np.subtract(spec.mount_xyz(side, spec.ABC), spec.mount_xyz(side, spec.YAMBOX))
        np.testing.assert_allclose(abc_pos - box_pos, shift, atol=1e-9)
        np.testing.assert_allclose(abc_rot, box_rot, atol=1e-9)


def test_a_pose_command_at_abc_solves_in_the_world_of_abc():
    chain = spec.arm_chains(spec.ABC)[spec.LEFT]
    pos, rot, _ = chain.kinematics(_TARGET)
    target_pos = pos + spec.ABC.root_in_world
    measured = np.stack([_START, _START]).astype(np.float32)

    values = spec.action(_wire(_pose_command(target_pos, rot), _HOLD), measured, np.zeros(2), station=spec.ABC).values

    reached_pos, reached_rot, _ = chain.kinematics(values[:6].astype(float))
    np.testing.assert_allclose(reached_pos + spec.ABC.root_in_world, target_pos, atol=1e-3)
    np.testing.assert_allclose(reached_rot, rot, atol=1e-2)


def test_the_abc_station_steps_its_control_at_abc_control_dt():
    assert spec.ABC.physics_dt * spec.ABC.decimation == pytest.approx(abc_mapping.ABC_CONTROL_DT)


# ABC's body ``<side>_camera_d405`` in ABC's ``link_6``, and ABC's ``link_6`` in the i2rt ``link6``, ABC 6c467ce.
_ABC_D405_IN_LINK_6 = ((-0.0107, 0.095, 0.062), (0.906, 0.423, 0.0, 0.0))
_ABC_LINK_6_IN_WRIST = ((0.0, 0.0, 0.0003), ((0.0, -1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)))


def test_only_the_abc_station_has_a_wrist_case():
    assert spec.YAMBOX.wrist_case is None
    urdf = ET.fromstring(spec.bimanual_urdf(spec.YAMBOX))
    assert not [link for link in urdf.findall('link') if link.attrib['name'].endswith('_d405')]


def test_the_abc_wrist_case_is_abc_d405_on_each_wrist():
    case = spec.ABC.wrist_case
    assert case is not None
    compiler = '<mujoco><compiler discardvisual="false" fusestatic="false" strippath="false"/></mujoco>'
    text = spec.bimanual_urdf(station=spec.ABC)
    model = mujoco.MjModel.from_xml_string(
        text.replace('<robot name="yam_bimanual">', '<robot name="yam_bimanual">' + compiler, 1)
    )
    data = mujoco.MjData(model)
    pos, quat = _ABC_D405_IN_LINK_6
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, np.asarray(quat) / np.linalg.norm(quat))
    link_6_pos, link_6_rot = (np.asarray(v) for v in _ABC_LINK_6_IN_WRIST)
    rng = np.random.default_rng(7)
    for side in spec.SIDES:
        data.qpos[:] = 0
        _set_joints(
            model,
            data,
            side,
            dict(zip(spec.ARM_JOINTS, [rng.uniform(lo, hi) for lo, hi in spec.ARM_LIMITS], strict=True)),
        )
        wrist = model.body(f'{side}_{spec.WRIST_LINK}').id
        body = model.body(spec.case_link(side)).id
        wrist_rot = data.xmat[wrist].reshape(3, 3)
        expected_pos = data.xpos[wrist] + wrist_rot @ (link_6_pos + link_6_rot @ pos)
        np.testing.assert_allclose(data.xpos[body], expected_pos, atol=1e-9)
        np.testing.assert_allclose(data.xmat[body].reshape(3, 3), wrist_rot @ link_6_rot @ rot.reshape(3, 3), atol=1e-9)
    # ABC's case is a 42 x 42 x 23 mm mesh of rgba (0.22, 0.22, 0.24), with a 0.02 m sphere that collides.
    stl = case.mesh.read_bytes()
    count = int(np.frombuffer(stl, np.uint32, 1, 80)[0])
    triangles = np.frombuffer(stl, np.dtype([('normal', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')]), count, 84)
    vertices = triangles['v'].reshape(-1, 3)
    np.testing.assert_allclose(vertices.max(0) - vertices.min(0), (0.042, 0.042, 0.023), atol=5e-4)
    for side in spec.SIDES:
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body(spec.case_link(side)).id]
        assert sorted(int(model.geom_type[g]) for g in geoms) == sorted([
            int(mujoco.mjtGeom.mjGEOM_SPHERE),
            int(mujoco.mjtGeom.mjGEOM_MESH),
        ])
        sphere = next(g for g in geoms if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE)
        assert model.geom_size[sphere][0] == pytest.approx(0.02)
    assert case.rgb == (0.22, 0.22, 0.24)
