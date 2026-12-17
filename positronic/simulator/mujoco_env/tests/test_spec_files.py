"""The robot spec files of the repository. Each one runs on the MuJoCo env server with no code of its own."""

from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from positronic import geom
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.ik import _prepare_spec
from positronic.drivers.roboarm.models import GRIPPER_SITE, bundled_franka_model, bundled_yam_model
from positronic.simulator.env_server import dls_ik, mujoco_ik, protocol
from positronic.simulator.mujoco_env import build, env, mujoco_spec, scene
from positronic.simulator.mujoco_env.adapter import MujocoAdapter
from positronic.simulator.mujoco_env.tests.fakes import HOLD, ROTMAT, fake_env, joints_command, reset, token
from positronic.simulator.robot_spec import CommandKind, arm_channels, engine_value, load
from positronic.simulator.robot_spec.spec import DATA_SUFFIX

pytestmark = pytest.mark.usefixtures('fake_renderer')

ROOT = Path(__file__).resolve().parents[4]
_SPECS = sorted((ROOT / 'specs').glob(f'*/*{DATA_SUFFIX}'))
_SPEC_IDS = [path.parent.name for path in _SPECS]


def test_each_spec_gives_its_descriptor_for_the_mujoco_env_server():
    descriptors = {path.parent.name: engine_value(load(path).descriptor, mujoco_spec.ENGINE) for path in _SPECS}

    assert descriptors == {
        'droid': 'remote.mujoco.droid',
        'ur5e': 'remote.mujoco.ur5e',
        'yam': 'remote.mujoco.yam_bimanual',
    }


def _hold_all(served: env.MujocoSpecEnv, grip: float | None = None) -> dict:
    action = {arm.channel(protocol.ROBOT_COMMAND): HOLD for arm in served._scene.arms}
    if grip is not None:
        action.update({arm.channel(protocol.TARGET_GRIP): grip for arm in served._scene.arms})
    return action


def _steps(served: env.MujocoSpecEnv, action: dict, steps: int) -> dict:
    """The frame after ``steps`` steps of ``action``; ``steps`` is at least 1."""
    for _ in range(steps - 1):
        served.step({0: action})
    return protocol.slot_frame(served.step({0: action}), 0)


@pytest.mark.parametrize('path', _SPECS, ids=_SPEC_IDS)
def test_each_spec_starts_at_the_home_keyframe_of_its_arm_model_and_holds_there(path):
    spec = load(path)
    served = fake_env(path)
    start = reset(served)[protocol.FRAME_OBS]
    held = _steps(served, _hold_all(served), 50)[protocol.FRAME_OBS]

    mujoco_entry = mujoco_spec.entry(spec, str(path))
    arm_model = mujoco.MjModel.from_xml_path(str(build.model_path(mujoco_entry.arm, path.parent)))
    home = arm_model.key(build.HOME).qpos
    model = served._scene.model
    for arm, name in zip(served._scene.arms, spec.arms, strict=True):
        joints = (
            model.joint(joint).name.removeprefix(mujoco_spec.prefix(mujoco_entry, name))
            for joint in model.dof_jntid[arm.chain.dof_ids]
        )
        expected = [home[arm_model.joint(joint).qposadr[0]] for joint in joints]
        np.testing.assert_allclose(start[arm.channel(protocol.OBS_JOINT_POS)], expected, atol=1e-6)
        np.testing.assert_allclose(held[arm.channel(protocol.OBS_JOINT_POS)], expected, atol=0.01)


def _spec_of_kind(path: Path, kind: CommandKind, tmp_path: Path) -> env.MujocoSpecEnv:
    """The env of a copy of the spec file at ``path`` where the command of each arm has ``kind``."""
    spec = load(path)
    robot = build.build(spec, str(path), path.parent)
    raw = yaml.safe_load(path.read_text())
    commands = raw['models'][mujoco_spec.ENGINE].setdefault('commands', {})
    for arm in arm_channels(spec):
        raw['commands'][arm.command] = {'kind': str(kind)}
        commands.pop(arm.command, None)
        if kind == CommandKind.JOINTS:
            prefix = mujoco_spec.prefix(robot.entry, arm.name)
            commands[arm.command] = {
                'actuators': [name.removeprefix(prefix) for name in robot.bindings[arm.command].actuators]
            }
    copy = tmp_path / path.name
    copy.write_text(yaml.safe_dump(raw, sort_keys=False))
    return env.MujocoSpecEnv(load(copy), str(copy), path.parent)


def _moved(arm: env._Arm, home: np.ndarray) -> np.ndarray:
    """Joint targets 0.15 rad from ``home``, in the joint limits."""
    return np.clip(home + 0.15, arm.chain.lower + 0.05, arm.chain.upper - 0.05)


@pytest.mark.parametrize('path', _SPECS, ids=_SPEC_IDS)
def test_each_spec_moves_its_joints_to_the_targets_of_a_joints_command(path, tmp_path):
    served = _spec_of_kind(path, CommandKind.JOINTS, tmp_path)
    start = reset(served)[protocol.FRAME_OBS]
    arms = served._scene.arms
    targets = {arm.channels.channel_arm: _moved(arm, start[arm.channel(protocol.OBS_JOINT_POS)]) for arm in arms}

    obs = _steps(
        served,
        {arm.channel(protocol.ROBOT_COMMAND): joints_command(targets[arm.channels.channel_arm]) for arm in arms},
        100,
    )

    for arm in arms:
        # Gravity and joint friction hold the position actuators up to 0.01 rad short of their targets.
        np.testing.assert_allclose(
            obs[protocol.FRAME_OBS][arm.channel(protocol.OBS_JOINT_POS)], targets[arm.channels.channel_arm], atol=0.015
        )


def _observed_pose(obs: dict, arm: env._Arm) -> geom.Transform3D:
    pos, quat = (obs[arm.channel(key)].astype(np.float64) for key in (protocol.OBS_EEF_POS, protocol.OBS_EEF_QUAT))
    return geom.Transform3D(pos, geom.Rotation.from_quat(quat))


def _site_pose(served: env.MujocoSpecEnv, arm: env._Arm, q: np.ndarray) -> geom.Transform3D:
    """The pose of the site of ``arm`` in the rig's world frame when its joints are at ``q``."""
    model = served._scene.model
    data = mujoco.MjData(model)
    data.qpos[arm.chain.qpos_ids] = q
    mujoco.mj_kinematics(model, data)
    rotation = geom.Rotation.from_rotation_matrix(data.site_xmat[arm.chain.site_id].reshape(3, 3))
    return geom.Transform3D(data.site_xpos[arm.chain.site_id].copy(), rotation)


def _angle(first: geom.Rotation, second: geom.Rotation) -> float:
    return float(np.linalg.norm((first.inv * second).as_rotvec))


def _target_q(served: env.MujocoSpecEnv, arm: env._Arm) -> np.ndarray:
    """The joint positions where the position actuators of ``arm`` hold their targets."""
    model, actuators = served._scene.model, arm.actuators
    gain, bias = model.actuator_gainprm[actuators, 0], model.actuator_biasprm[actuators]
    length = -(gain * served._scene.data.ctrl[actuators] + bias[:, 0]) / bias[:, 1]
    return length / model.actuator_gear[actuators, 0]


def _assert_moves_each_site_to_a_pose(served: env.MujocoSpecEnv) -> None:
    """Send a ``cartesian`` command to each arm, and check that its site reaches the pose."""
    start = reset(served)[protocol.FRAME_OBS]
    arms = served._scene.arms
    targets = {
        arm.channels.channel_arm: _site_pose(served, arm, _moved(arm, start[arm.channel(protocol.OBS_JOINT_POS)]))
        for arm in arms
    }
    action = {
        arm.channel(protocol.ROBOT_COMMAND): {
            protocol.COMMAND_TYPE: protocol.CARTESIAN,
            protocol.COMMAND_POSE: targets[arm.channels.channel_arm].as_vector(ROTMAT),
        }
        for arm in arms
    }

    obs = _steps(served, action, 100)[protocol.FRAME_OBS]

    for arm in arms:
        solved, target = _site_pose(served, arm, _target_q(served, arm)), targets[arm.channels.channel_arm]
        assert np.linalg.norm(solved.translation - target.translation) < dls_ik.IK_POSITION_TOLERANCE
        assert _angle(solved.rotation, target.rotation) < dls_ik.IK_ROTATION_TOLERANCE
        reached = _observed_pose(obs, arm)
        # Gravity and joint friction hold the position actuators up to 0.01 rad short of their targets.
        assert np.linalg.norm(reached.translation - target.translation) < 0.01
        assert _angle(reached.rotation, target.rotation) < 0.02


@pytest.mark.parametrize('kind', [CommandKind.JOINTS, CommandKind.POSE])
@pytest.mark.parametrize('path', _SPECS, ids=_SPEC_IDS)
def test_each_spec_moves_its_site_to_the_pose_of_a_pose_command_on_a_joints_or_a_pose_channel(path, kind, tmp_path):
    _assert_moves_each_site_to_a_pose(_spec_of_kind(path, kind, tmp_path))


def test_the_yam_spec_as_written_moves_the_site_of_each_joints_arm_to_the_pose_of_a_pose_command():
    served = fake_env(ROOT / 'specs/yam/yam_bimanual.robot.yaml')

    _assert_moves_each_site_to_a_pose(served)

    assert [arm.kind for arm in served._scene.arms] == [CommandKind.JOINTS, CommandKind.JOINTS]


def test_a_yam_wrist_near_its_limit_turns_back_to_a_pose_from_the_middle_of_the_joint_ranges():
    """At the home joints of the YAM, from a wrist turn of 2.0 rad, the shorter turn of the site to a wrist turn of
    -1.5 rad goes past the limit of 2.09 rad, and the solve from the measured joints does not converge."""
    served = fake_env(ROOT / 'specs/yam/yam_bimanual.robot.yaml')
    reset(served)
    arm, data = served._scene.arms[0], served._scene.data
    start, goal = np.array([0.0, 1.047, 1.047, 0.0, 0.0, 2.0]), np.array([0.0, 1.047, 1.047, 0.0, 0.0, -1.5])
    data.qpos[arm.chain.qpos_ids] = start
    mujoco.mj_forward(served._scene.model, data)
    target = _site_pose(served, arm, goal)
    kinematics = mujoco_ik.kinematics(
        served._scene.model,
        live_qpos=data.qpos,
        site_id=arm.chain.site_id,
        qpos_ids=arm.chain.qpos_ids,
        dof_ids=arm.chain.dof_ids,
    )

    stopped = dls_ik.damped_least_squares_ik(
        kinematics,
        start_q=start,
        lower=arm.chain.lower,
        upper=arm.chain.upper,
        target_pos=target.translation,
        target_rot=target.rotation.as_rotation_matrix,
    )
    solved = arm.chain.solve(served._scene.model, data, target.translation, target.rotation.as_rotation_matrix)

    assert stopped.fit is dls_ik.Fit.MISS
    assert solved is not None
    assert solved[-1] == pytest.approx(-1.5, abs=0.01)


def _solve(served: env.MujocoSpecEnv, arm: env._Arm, pose: geom.Transform3D) -> np.ndarray | None:
    return arm.chain.solve(served._scene.model, served._scene.data, pose.translation, pose.rotation.as_rotation_matrix)


def test_a_yam_arm_with_its_elbow_folded_gets_a_near_solution_of_a_pose_3_mm_out_of_reach():
    """With the elbow almost folded (q2 = 2.85, q3 = 2.82), the right arm reaches no pose 3 mm farther along x."""
    served = fake_env(ROOT / 'specs/yam/yam_bimanual.robot.yaml')
    reset(served)
    arm = next(arm for arm in served._scene.arms if arm.channels.channel_arm == 'right')
    measured = np.array([0.69, 2.85, 2.82, -0.6, -0.04, -1.2])
    served._scene.data.qpos[arm.chain.qpos_ids] = measured
    mujoco.mj_forward(served._scene.model, served._scene.data)
    here = _site_pose(served, arm, measured)
    target = geom.Transform3D(here.translation + [0.003, 0.0, 0.0], here.rotation)

    stepped = _solve(served, arm, target)

    assert stepped is not None
    assert np.all(stepped >= arm.chain.lower) and np.all(stepped <= arm.chain.upper)
    reached = _site_pose(served, arm, stepped).translation
    assert dls_ik.IK_POSITION_TOLERANCE < np.linalg.norm(reached - target.translation) < 0.002


@pytest.mark.parametrize('path', _SPECS, ids=_SPEC_IDS)
def test_each_spec_drives_its_grip_to_1_and_to_0_and_observes_it(path):
    served = fake_env(path)
    reset(served)

    for grip in (1.0, 0.0):
        obs = _steps(served, _hold_all(served, grip), 50)[protocol.FRAME_OBS]
        for arm in served._scene.arms:
            assert obs[arm.channel(protocol.OBS_GRIP)] == pytest.approx(grip, abs=0.05)


class _NoGraspFromAbove(Exception):
    """The env's IK solves no approach pose or grasp pose at any yaw that turns the fingers to a face of the cube."""


# The seeds of ``lift_cube`` that put the cube within 0.23 m of the FR3 base, by spec directory. ``CUBE_REGION`` is the
# same for every robot, and there the FR3 with the 2F-85 has no grasp from above.
_OUT_OF_REACH = {'droid': {11}}
_LIFT_CASES = [
    pytest.param(
        path,
        seed,
        id=f'{name}-{seed}',
        marks=[
            pytest.mark.xfail(
                strict=True,
                raises=_NoGraspFromAbove,
                reason='the cube is within 0.23 m of the FR3 base, where no grasp from above solves',
            )
        ]
        if seed in _OUT_OF_REACH.get(name, set())
        else [],
    )
    for path, name in zip(_SPECS, _SPEC_IDS, strict=True)
    for seed in range(20)
]


_CUBE = scene.CUBE_PREFIX + scene.RED.name


@pytest.mark.parametrize(('path', 'seed'), _LIFT_CASES)
def test_each_spec_lifts_the_cube_of_lift_cube_with_a_scripted_grasp_and_holds_it(path, seed):
    """The arm nearest the cube takes it from above, lifts it 2 cm past the lift height, and holds it for 2 s."""
    served = fake_env(path)
    adapter = MujocoAdapter(load(path))
    obs = reset(served, token('lift_cube', seed))[protocol.FRAME_OBS]
    data = served._scene.data
    cube = data.body(_CUBE).xpos.copy()
    arm = min(served._scene.arms, key=lambda arm: abs(_observed_pose(obs, arm).translation[1] - cube[1]))
    # Turn the fingers to a face of the cube; z of GRIPPER_SITE points down. A square cube has four such yaws.
    w, _, _, z = data.joint(_CUBE).qpos[3:7]
    face = 2 * np.arctan2(z, w)

    def at(height: float, yaw: float) -> geom.Transform3D:
        """The pose of the site above the centre of the cube, ``height`` above where the cube starts."""
        site_rotation = (
            geom.Rotation.from_euler([np.pi, 0.0, yaw]) * adapter.control_frame(arm.channels.channel_arm).rotation
        )
        return geom.Transform3D(cube + [0.0, 0.0, height], site_rotation)

    # At the edge of its reach, the YAM has no IK solution 0.1 m above the cube at any yaw.
    approach, lift = 0.08, scene.LIFT_HEIGHT + 0.02
    yaws = (face + k * np.pi / 2 for k in range(4))
    yaw = next((y for y in yaws if all(_solve(served, arm, at(h, y)) is not None for h in (approach, 0.0))), None)
    if yaw is None:
        raise _NoGraspFromAbove(f'the cube is at {cube}')

    def go(start: geom.Transform3D, end: geom.Transform3D, grip: float, steps: int, hold: int = 0) -> None:
        """Move the site to ``end``: from ``start`` in poses for a ``pose`` arm, from its joints in joints for a
        ``joints`` arm."""
        action = _hold_all(served, grip)
        start_q = data.qpos[arm.chain.qpos_ids].copy()
        end_q = None if arm.kind == CommandKind.POSE else _solve(served, arm, end)
        assert arm.kind == CommandKind.POSE or end_q is not None, f'no IK solution for {end}'
        for k in range(1, steps + 1):
            if end_q is None:
                pose = start.interpolate(end, k / steps).as_vector(ROTMAT)
                command = {protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: pose}
            else:
                command = joints_command(start_q + (end_q - start_q) * k / steps)
            action[arm.channel(protocol.ROBOT_COMMAND)] = command
            _steps(served, action, 2)
        if hold:
            _steps(served, action, hold)

    go(_observed_pose(obs, arm), at(approach, yaw), 0.0, 25, hold=10)
    go(at(approach, yaw), at(0.0, yaw), 0.0, 20, hold=20)
    go(at(0.0, yaw), at(0.0, yaw), 1.0, 1, hold=40)
    # The arm still moves at the end of the lift, so wait 0.5 s before the check of the height.
    go(at(0.0, yaw), at(lift, yaw), 1.0, 20, hold=round(0.5 / served._control_dt()))

    hold_steps = round(2.0 / served._control_dt())
    heights = []
    for _ in range(hold_steps):
        frame = _steps(served, _hold_all(served, 1.0), 1)
        heights.append(data.body(_CUBE).xpos[2] - cube[2])
        assert frame[protocol.FRAME_SUCCESS] and frame[protocol.FRAME_DONE]
    assert min(heights) >= scene.LIFT_HEIGHT


# The model that positronic uses for the arms of each spec, by the directory of the spec file.
_POSITRONIC_MODELS = {'droid': bundled_franka_model, 'yam': bundled_yam_model}
_MODEL_SPECS = [path for path in _SPECS if path.parent.name in _POSITRONIC_MODELS]
_MODEL_SPEC_IDS = [path.parent.name for path in _MODEL_SPECS]


def _positronic_model(path: Path) -> tuple[dict, mujoco.MjModel, mujoco.MjData]:
    """The static meta of the model that positronic uses for the spec at ``path``, that model with ``GRIPPER_SITE``,
    and the data of that model."""
    static_meta = _POSITRONIC_MODELS[path.parent.name]()
    model = _prepare_spec(static_meta[roboarm_keys.URDF], GRIPPER_SITE).compile()
    return static_meta, model, mujoco.MjData(model)


@pytest.mark.parametrize('path', _MODEL_SPECS, ids=_MODEL_SPEC_IDS)
def test_each_spec_puts_gripper_site_where_its_positronic_model_puts_it(path):
    """For the same joints, the observed pose moved to ``GRIPPER_SITE`` is the pose of the model that positronic uses,
    at the mount of the arm, within 1 mm and 0.01 rad."""
    spec = load(path)
    static_meta, urdf, urdf_data = _positronic_model(path)
    urdf_qpos = [urdf.joint(name).qposadr[0] for name in static_meta[roboarm_keys.JOINT_NAMES]]
    served = fake_env(path)
    reset(served)
    adapter = MujocoAdapter(spec)
    root = np.array(spec.root_in_rig_world)
    rng = np.random.default_rng(0)

    for arm, name in zip(served._scene.arms, spec.arms, strict=True):
        base = geom.Transform3D(root + spec.arms[name].mount)
        for _ in range(20):
            q = rng.uniform(arm.chain.lower, arm.chain.upper)
            urdf_data.qpos[urdf_qpos] = q
            mujoco.mj_kinematics(urdf, urdf_data)
            site = urdf_data.site(GRIPPER_SITE)
            expected = base * geom.Transform3D(
                site.xpos.copy(), geom.Rotation.from_rotation_matrix(site.xmat.reshape(3, 3))
            )

            reached = _site_pose(served, arm, q) * adapter.control_frame(arm.channels.channel_arm).inv

            assert np.linalg.norm(reached.translation - expected.translation) < 1e-3
            assert _angle(reached.rotation, expected.rotation) < 0.01


def _subtree(model: mujoco.MjModel, root: int) -> list[int]:
    """The bodies of ``model`` in the subtree of the body ``root``, with ``root``."""

    def under(body: int) -> bool:
        while body not in (0, root):
            body = model.body_parentid[body]
        return body == root

    return [body for body in range(model.nbody) if under(body)]


def _closing_axis(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """The unit x-y direction of the largest move of a body from ``before`` to ``after``, positions in the axes of
    ``GRIPPER_SITE``. z of ``GRIPPER_SITE`` is the approach axis, so the x-y part of a pad move is the closing axis."""
    moves = after - before
    moves[:, 2] = 0.0
    largest = moves[np.argmax(np.linalg.norm(moves, axis=1))]
    return largest / np.linalg.norm(largest)


@pytest.mark.parametrize('path', _MODEL_SPECS, ids=_MODEL_SPEC_IDS)
def test_each_spec_closes_its_pads_along_the_axis_of_its_positronic_model(path):
    """The pads of each arm close along the same axis of ``GRIPPER_SITE`` as on the model that positronic uses, within
    0.05 rad. The sign of the axis is not checked."""
    spec = load(path)
    static_meta, urdf, urdf_data = _positronic_model(path)
    site = urdf_data.site(GRIPPER_SITE)
    bodies = _subtree(urdf, int(urdf.site_bodyid[site.id]))
    grip_joints = [j for j in range(urdf.njnt) if urdf.joint(j).name not in static_meta[roboarm_keys.JOINT_NAMES]]
    ends = []
    for end in (0, 1):
        urdf_data.qpos[urdf.jnt_qposadr[grip_joints]] = urdf.jnt_range[grip_joints, end]
        mujoco.mj_kinematics(urdf, urdf_data)
        ends.append((urdf_data.xpos[bodies] - site.xpos) @ site.xmat.reshape(3, 3))
    expected = _closing_axis(*ends)

    served = fake_env(path)
    reset(served)
    adapter = MujocoAdapter(spec)
    model, data = served._scene.model, served._scene.data
    for arm in served._scene.arms:
        bodies = _subtree(model, int(model.site_bodyid[arm.chain.site_id]))
        to_gripper_site = adapter.control_frame(arm.channels.channel_arm).inv.rotation.as_rotation_matrix
        ends = []
        for grip in (0.0, 1.0):
            _steps(served, _hold_all(served, grip), 50)
            rotation = data.site_xmat[arm.chain.site_id].reshape(3, 3) @ to_gripper_site
            ends.append((data.xpos[bodies] - data.site_xpos[arm.chain.site_id]) @ rotation)

        assert abs(_closing_axis(*ends) @ expected) > np.cos(0.05), arm.channels.channel_arm
