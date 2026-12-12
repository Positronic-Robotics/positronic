import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from positronic import geom, keys
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import protocol, wire_values
from positronic.simulator.env_server.adapter import control_frames
from positronic.simulator.mujoco_env import env, mujoco_spec, scene
from positronic.simulator.mujoco_env.adapter import MujocoAdapter
from positronic.simulator.mujoco_env.tests.fakes import (
    FAKE,
    HOLD,
    ONE_ARM,
    ROTMAT,
    FakeRenderer,
    fake_env,
    joints_command,
    reset,
    token,
)
from positronic.simulator.robot_spec import Intrinsics, SpecError, load

pytestmark = pytest.mark.usefixtures('fake_renderer')

ROOT = Path(__file__).resolve().parents[4]
_LEFT, _RIGHT = 'left', 'right'


def _action(left: dict = HOLD, right: dict = HOLD, grips: dict[str, float] | None = None) -> dict:
    """The action of the fake two-arm spec, with the grip of each arm in ``grips``."""
    action: dict[str, Any] = {
        protocol.arm_channel(protocol.ROBOT_COMMAND, _LEFT): left,
        protocol.arm_channel(protocol.ROBOT_COMMAND, _RIGHT): right,
    }
    action.update({protocol.arm_channel(protocol.TARGET_GRIP, arm): grip for arm, grip in (grips or {}).items()})
    return action


def test_the_same_reset_token_gives_the_same_state():
    actions = [_action(joints_command([0.1 * i, 0.05 * i, -0.05 * i]), grips={_LEFT: 0.3}) for i in range(1, 11)]
    runs = []
    for _ in range(2):
        served = fake_env()
        frames = [reset(served, token('stack_cubes', 5))]
        frames += [protocol.slot_frame(served.step({0: action}), 0) for action in actions]
        runs.append([frame[protocol.FRAME_OBS][env.OBS_SIM_STATE] for frame in frames])
        served.close()

    for first, second in zip(*runs, strict=True):
        np.testing.assert_array_equal(first, second)


def _run(served: env.MujocoSpecEnv, action: dict, steps: int) -> dict:
    """The frame after ``action`` and then ``steps`` steps that hold."""
    frame = protocol.slot_frame(served.step({0: action}), 0)
    for _ in range(steps):
        frame = protocol.slot_frame(served.step({0: _action()}), 0)
    return frame


def test_a_reset_with_the_same_token_restores_the_scene_it_drew():
    served = fake_env()
    first = reset(served, token('stack_cubes', 5))[protocol.FRAME_OBS][env.OBS_SIM_STATE]
    _run(served, _action(joints_command([0.5, 0.5, 0.5])), 20)

    again = reset(served, token('stack_cubes', 5))[protocol.FRAME_OBS][env.OBS_SIM_STATE]

    np.testing.assert_array_equal(first, again)


def test_another_seed_puts_the_cubes_elsewhere():
    served = fake_env()
    cubes = []
    for seed in (1, 2):
        reset(served, token('stack_cubes', seed))
        cubes.append(scene.cube_positions(scene.TASKS['stack_cubes'], served._scene.data))

    assert not np.allclose(cubes[0][scene.RED.name], cubes[1][scene.RED.name])


@pytest.mark.parametrize('task', list(scene.TASKS))
def test_the_cubes_start_at_rest_on_the_table_in_front_of_the_robot(task):
    root = np.array(load(FAKE).root_in_rig_world)
    served = fake_env()
    frame = reset(served, token(task, 9))

    cubes = scene.cube_positions(scene.TASKS[task], served._scene.data)
    assert set(cubes) == {cube.name for cube in scene.TASKS[task].cubes}
    for position in cubes.values():
        assert position[2] == pytest.approx(root[2] + scene.CUBE_HALF)
        for axis, (low, high) in enumerate(scene.CUBE_REGION):
            assert low <= position[axis] - root[axis] <= high
    assert frame[protocol.FRAME_META] == {env.META_TASK: task}


def test_a_reset_to_a_task_that_the_env_does_not_have_fails():
    with pytest.raises(ValueError, match="no task 'pour_water'"):
        fake_env().reset(token('pour_water'))


def test_a_reset_token_with_no_task_is_refused_with_the_fields_of_a_token():
    fields = r"has the field 'task' and, if you set them, 'seed' and 'extras'; this token has no 'task': \['seed'\]"
    with pytest.raises(ValueError, match=fields):
        fake_env().reset({env.TOKEN_SEED: 3})


def _edited_spec(tmp_path: Path, edit=lambda raw: None, arm_model=lambda text: text) -> Path:
    """A copy of the fake spec in ``tmp_path``, with ``edit`` applied to its data and ``arm_model`` to the arm model."""
    shutil.copytree(FAKE.with_name('models'), tmp_path / 'models')
    arm = tmp_path / 'models' / 'fake_arm.xml'
    arm.write_text(arm_model(arm.read_text()))
    raw = yaml.safe_load(FAKE.read_text())
    edit(raw)
    path = tmp_path / 'edited.robot.yaml'
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def test_a_spec_that_the_model_check_refuses_stops_the_env_before_it_serves(tmp_path):
    spec = _edited_spec(tmp_path)
    gripper = tmp_path / 'models' / 'fake_gripper.xml'
    gripper.write_text(gripper.read_text().replace(' ctrlrange="0 255"', ''))

    with pytest.raises(SpecError, match="the actuator 'fingers' has no control range"):
        fake_env(spec)


def test_the_robot_meta_gives_the_mount_of_each_arm_in_the_rig_world_frame():
    spec = load(FAKE)
    frame = reset(fake_env())

    root = np.array(spec.root_in_rig_world)
    assert frame[protocol.FRAME_ROBOT_META][protocol.MOUNTS] == {
        f'robot_state.{arm}.q': (root + np.array(spec.arms[arm].mount)).tolist() for arm in (_LEFT, _RIGHT)
    }


def test_the_robot_meta_gives_the_intrinsics_of_each_camera_and_the_pose_of_each_fixed_camera_as_json():
    spec = load(FAKE)
    exterior, wrist = (spec.cameras[key].wire for key in ('top_cam', 'left_wrist_cam'))

    robot_meta = reset(fake_env())[protocol.FRAME_ROBOT_META]

    assert set(robot_meta) == {
        protocol.MOUNTS,
        exterior + protocol.INTRINSICS_SUFFIX,
        wrist + protocol.INTRINSICS_SUFFIX,
        exterior + protocol.POSE_SUFFIX,
    }
    for camera in spec.cameras.values():
        assert robot_meta[camera.wire + protocol.INTRINSICS_SUFFIX] == camera.intrinsics.model_dump()
    # top_cam is 1 m above root, and turns 180 degrees about x, so it looks along +z of the world. With the turn of
    # the axes from MuJoCo to the wire, its camera axes are the world axes.
    fixed = geom.Transform3D.from_vector(
        np.array(robot_meta[exterior + protocol.POSE_SUFFIX]), geom.Rotation.Representation.QUAT
    )
    assert fixed == geom.Transform3D(np.array([0.3, 0.0, 1.2]), geom.Rotation.identity)
    assert json.loads(json.dumps(robot_meta)) == robot_meta


def test_the_observed_pose_of_an_arm_is_its_site_in_the_rig_world_frame():
    obs = reset(fake_env())[protocol.FRAME_OBS]

    # The root, the mount, the model base, the links of the arm to `tip`, then `pinch` in the gripper.
    expected = (
        np.array([0.3, 0.0, 0.2]) + [0.0, 0.3, 0.0] + [0.0, 0.0, 0.01] + [0.0, 0.0, 0.04 + 0.1 + 0.1 + 0.08 + 0.05]
    )
    np.testing.assert_allclose(obs[protocol.arm_channel(protocol.OBS_EEF_POS, _LEFT)], expected, atol=1e-6)
    np.testing.assert_allclose(obs[protocol.arm_channel(protocol.OBS_EEF_QUAT, _LEFT)], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_array_equal(obs[protocol.arm_channel(protocol.OBS_JOINT_POS, _LEFT)], np.zeros(3))


def test_a_joints_command_moves_the_arm_to_its_targets():
    served = fake_env()
    reset(served)

    obs = _run(served, _action(joints_command([0.4, -0.3, 0.6])), 100)[protocol.FRAME_OBS]

    # Gravity pulls the position actuators a little short of their targets.
    np.testing.assert_allclose(obs[protocol.arm_channel(protocol.OBS_JOINT_POS, _LEFT)], [0.4, -0.3, 0.6], atol=0.03)
    np.testing.assert_allclose(obs[protocol.arm_channel(protocol.OBS_JOINT_POS, _RIGHT)], np.zeros(3), atol=1e-6)


def test_a_joints_command_moves_a_pose_arm_to_its_targets_as_the_hold_of_the_selector_does():
    served = fake_env()
    reset(served)

    obs = _run(served, _action(right=joints_command([0.4, -0.3, 0.6])), 100)[protocol.FRAME_OBS]

    # Gravity pulls the position actuators a little short of their targets.
    np.testing.assert_allclose(obs[protocol.arm_channel(protocol.OBS_JOINT_POS, _RIGHT)], [0.4, -0.3, 0.6], atol=0.03)
    np.testing.assert_allclose(obs[protocol.arm_channel(protocol.OBS_JOINT_POS, _LEFT)], np.zeros(3), atol=1e-6)


def test_a_joints_command_moves_a_geared_joint_to_its_target(tmp_path):
    def geared(text: str) -> str:
        old = '<position name="joint1" joint="joint1" kp="50" kv="5" ctrlrange="-3 3"/>'
        assert old in text
        return text.replace(old, '<position name="joint1" joint="joint1" kp="50" kv="5" ctrlrange="-6 6" gear="2"/>')

    served = fake_env(_edited_spec(tmp_path, arm_model=geared))
    start = reset(served)[protocol.FRAME_OBS]
    held = _run(served, _action(), 50)[protocol.FRAME_OBS]
    obs = _run(served, _action(joints_command([0.4, -0.3, 0.6])), 100)[protocol.FRAME_OBS]

    joints = protocol.arm_channel(protocol.OBS_JOINT_POS, _LEFT)
    np.testing.assert_allclose(held[joints], start[joints], atol=0.03)
    np.testing.assert_allclose(obs[joints], [0.4, -0.3, 0.6], atol=0.03)


# The two arms have the same model, 0.6 m apart in y. So the pose of one arm at some joints, moved to the other arm, is
# a pose that the joints of the other arm reach. The left arm has a `joints` command and the right arm a `pose` command.
_OTHER = {_LEFT: (_RIGHT, 0.6), _RIGHT: (_LEFT, -0.6)}


def _reachable_pose(arm: str) -> geom.Transform3D:
    """A pose that the site of ``arm`` reaches, in the rig's world frame."""
    other, shift = _OTHER[arm]
    served = fake_env()
    reset(served)
    reached = _run(
        served,
        {**_action(), protocol.arm_channel(protocol.ROBOT_COMMAND, other): joints_command([0.3, 0.6, -0.5])},
        100,
    )
    obs = reached[protocol.FRAME_OBS]
    pos, quat = (
        obs[protocol.arm_channel(protocol.OBS_EEF_POS, other)],
        obs[protocol.arm_channel(protocol.OBS_EEF_QUAT, other)],
    )
    return geom.Transform3D(
        pos.astype(np.float64) + [0.0, shift, 0.0], geom.Rotation.from_quat(quat.astype(np.float64))
    )


def _observed_pose(obs: dict, arm: str) -> geom.Transform3D:
    pos, quat = (
        obs[protocol.arm_channel(key, arm)].astype(np.float64) for key in (protocol.OBS_EEF_POS, protocol.OBS_EEF_QUAT)
    )
    return geom.Transform3D(pos, geom.Rotation.from_quat(quat))


@pytest.mark.parametrize('arm', [_LEFT, _RIGHT])
@pytest.mark.parametrize('command_type', [protocol.CARTESIAN, protocol.CARTESIAN_DELTA])
def test_a_pose_or_a_pose_delta_moves_the_site_of_a_joints_arm_or_a_pose_arm_to_the_pose(arm, command_type):
    target = _reachable_pose(arm)
    served = fake_env()
    start = _observed_pose(reset(served)[protocol.FRAME_OBS], arm)
    if command_type == protocol.CARTESIAN:
        command = {protocol.COMMAND_TYPE: command_type, protocol.COMMAND_POSE: target.as_vector(ROTMAT)}
    else:  # the wire delta adds its translation to the measured position, and its rotation turns the measured rotation
        delta = geom.Transform3D(target.translation - start.translation, target.rotation * start.rotation.inv)
        command = {protocol.COMMAND_TYPE: command_type, protocol.COMMAND_DELTA: delta.as_vector(ROTMAT)}

    obs = _run(served, {**_action(), protocol.arm_channel(protocol.ROBOT_COMMAND, arm): command}, 100)[
        protocol.FRAME_OBS
    ]

    np.testing.assert_allclose(obs[protocol.arm_channel(protocol.OBS_EEF_POS, arm)], target.translation, atol=2e-3)
    held = _run(served, _action(), 50)[protocol.FRAME_OBS]
    np.testing.assert_allclose(held[protocol.arm_channel(protocol.OBS_EEF_POS, arm)], target.translation, atol=2e-3)


_JOINT_DELTA = {protocol.COMMAND_TYPE: protocol.JOINT_DELTA, protocol.COMMAND_JOINT_DELTA: np.zeros(3)}


def test_a_joint_delta_on_a_pose_channel_is_refused():
    served = fake_env()
    start = reset(served)[protocol.FRAME_OBS]

    with pytest.raises(ValueError) as error:
        served.step({0: {**_action(right=_JOINT_DELTA), protocol.arm_channel(protocol.TARGET_GRIP, _LEFT): 1.0}})

    assert str(error.value) == (
        'robot_command.right: the spec gives the kind pose, which takes cartesian, cartesian_delta or joint_pos '
        'commands, not joint_vel'
    )
    obs = _run(served, _action(), 20)[protocol.FRAME_OBS]  # the refused action, its grip too, moved nothing
    for arm in (_LEFT, _RIGHT):
        joints = protocol.arm_channel(protocol.OBS_JOINT_POS, arm)
        np.testing.assert_allclose(obs[joints], start[joints], atol=1e-6)
    assert obs[protocol.arm_channel(protocol.OBS_GRIP, _LEFT)] == pytest.approx(0.0, abs=0.02)


def test_a_joint_delta_moves_a_joints_arm_by_the_delta():
    served = fake_env()
    reset(served)
    delta = {protocol.COMMAND_TYPE: protocol.JOINT_DELTA, protocol.COMMAND_JOINT_DELTA: np.array([0.3, -0.2, 0.4])}

    obs = _run(served, _action(delta), 100)[protocol.FRAME_OBS]

    np.testing.assert_allclose(obs[protocol.arm_channel(protocol.OBS_JOINT_POS, _LEFT)], [0.3, -0.2, 0.4], atol=0.03)


_FAR = {
    protocol.COMMAND_TYPE: protocol.CARTESIAN,
    protocol.COMMAND_POSE: geom.Transform3D(np.array([2.0, 0.0, 2.0]), geom.Rotation.identity).as_vector(ROTMAT),
}


@pytest.mark.parametrize('arm', [_LEFT, _RIGHT])
def test_a_pose_that_ik_cannot_solve_leaves_the_actuators_at_their_last_targets_with_one_warning(arm, caplog):
    served = fake_env()
    reset(served)
    command = protocol.arm_channel(protocol.ROBOT_COMMAND, arm)
    _run(served, {**_action(), command: joints_command([0.4, -0.3, 0.6])}, 50)
    actuators = next(
        served_arm.actuators for served_arm in served._scene.arms if served_arm.channels.channel_arm == arm
    )
    targets = served._scene.data.ctrl[actuators].copy()

    for _ in range(19):
        served.step({0: {**_action(), command: _FAR}})
    obs = protocol.slot_frame(served.step({0: {**_action(), command: _FAR}}), 0)[protocol.FRAME_OBS]

    np.testing.assert_array_equal(served._scene.data.ctrl[actuators], targets)
    np.testing.assert_allclose(obs[protocol.arm_channel(protocol.OBS_JOINT_POS, arm)], [0.4, -0.3, 0.6], atol=0.03)
    (record,) = caplog.records
    assert record.getMessage().startswith(
        f'cartesian command not applied, the {arm} arm keeps its last targets: no IK solution'
    )


_POSE_DELTA = {
    protocol.COMMAND_TYPE: protocol.CARTESIAN_DELTA,
    protocol.COMMAND_DELTA: geom.Transform3D.identity.as_vector(ROTMAT),
}


def test_a_refused_pose_warns_again_after_a_command_that_the_env_applies(caplog):
    served = fake_env()
    reset(served)

    for command in (_FAR, _FAR, _POSE_DELTA, _FAR):
        served.step({0: _action(right=command)})

    assert len(caplog.records) == 2


@pytest.mark.parametrize('grip', [0.0, 0.25, 0.5, 1.0])
def test_the_observed_grip_is_the_commanded_grip_on_the_same_scale(grip):
    served = fake_env()
    reset(served)

    obs = _run(served, _action(grips={_LEFT: grip, _RIGHT: grip}), 100)[protocol.FRAME_OBS]

    for arm in (_LEFT, _RIGHT):
        assert obs[protocol.arm_channel(protocol.OBS_GRIP, arm)] == pytest.approx(grip, abs=0.02)


def test_a_grip_of_1_drives_the_actuator_to_closed_and_0_to_the_other_end_of_its_range(tmp_path):
    """The fake gripper opens its finger to 0.04 m at the top of its control range, 255."""

    def closed_at_0(raw):
        raw['models']['mujoco']['commands'][protocol.arm_channel(protocol.TARGET_GRIP, 'right')]['closed'] = 0

    served = fake_env(_edited_spec(tmp_path, closed_at_0))
    reset(served)
    # The left grip has `closed: 255`, and the right grip `closed: 0`.
    data = served._scene.data
    for grip, left_finger, right_finger in ((1.0, 0.04, 0.0), (0.0, 0.0, 0.04)):
        obs = _run(served, _action(grips={_LEFT: grip, _RIGHT: grip}), 100)[protocol.FRAME_OBS]
        assert data.joint('left_gripper/finger').qpos[0] == pytest.approx(left_finger, abs=1e-3)
        assert data.joint('right_gripper/finger').qpos[0] == pytest.approx(right_finger, abs=1e-3)
        assert obs[protocol.arm_channel(protocol.OBS_GRIP, _RIGHT)] == pytest.approx(grip, abs=0.02)


def test_the_home_keyframes_of_the_arm_and_gripper_models_set_where_their_joints_start(tmp_path):
    def with_home(text: str) -> str:
        return text.replace('</actuator>', '</actuator>\n  <keyframe><key name="home" qpos="0.1 0.2 0.3"/></keyframe>')

    spec = _edited_spec(tmp_path, arm_model=with_home)
    gripper = tmp_path / 'models' / 'fake_gripper.xml'
    gripper.write_text(with_home(gripper.read_text()).replace('qpos="0.1 0.2 0.3"', 'qpos="0.02"'))
    served = fake_env(spec)
    start = reset(served)[protocol.FRAME_OBS]
    fingers = [served._scene.data.joint(f'{arm}_gripper/finger').qpos[0] for arm in (_LEFT, _RIGHT)]
    held = _run(served, _action(), 50)[protocol.FRAME_OBS]

    for arm in (_LEFT, _RIGHT):
        np.testing.assert_allclose(start[protocol.arm_channel(protocol.OBS_JOINT_POS, arm)], [0.1, 0.2, 0.3], atol=1e-6)
        np.testing.assert_allclose(held[protocol.arm_channel(protocol.OBS_JOINT_POS, arm)], [0.1, 0.2, 0.3], atol=0.03)
    np.testing.assert_allclose(fingers, [0.02, 0.02], atol=1e-9)


def test_a_filtered_position_actuator_holds_the_home_joints_from_the_first_step(tmp_path):
    def filtered_with_home(text: str) -> str:
        home = '</actuator>\n  <keyframe><key name="home" qpos="0.6 0.5 0.4"/></keyframe>'
        return text.replace('kv="5"', 'kv="5" timeconst="0.2"').replace('</actuator>', home)

    served = fake_env(_edited_spec(tmp_path, arm_model=filtered_with_home))
    reset(served)
    held = _run(served, _action(), 10)[protocol.FRAME_OBS]

    for arm in (_LEFT, _RIGHT):
        np.testing.assert_allclose(held[protocol.arm_channel(protocol.OBS_JOINT_POS, arm)], [0.6, 0.5, 0.4], atol=0.03)


def test_an_action_on_a_channel_that_the_robot_does_not_have_is_refused():
    served = fake_env()
    reset(served)

    with pytest.raises(ValueError, match='robot_command.middle'):
        served.step({0: {**_action(), protocol.arm_channel(protocol.ROBOT_COMMAND, 'middle'): HOLD}})


def test_a_one_arm_robot_uses_the_bare_channels_and_reports_no_grip_without_a_grip_command():
    served = fake_env(ONE_ARM)
    frame = reset(served)
    pose = geom.Transform3D(
        frame[protocol.FRAME_OBS][protocol.OBS_EEF_POS].astype(np.float64),
        geom.Rotation.from_quat(frame[protocol.FRAME_OBS][protocol.OBS_EEF_QUAT].astype(np.float64)),
    )
    cartesian = {protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: pose.as_vector(ROTMAT)}
    frame = protocol.slot_frame(served.step({0: {protocol.ROBOT_COMMAND: cartesian}}), 0)

    obs = frame[protocol.FRAME_OBS]
    assert {protocol.OBS_JOINT_POS, protocol.OBS_EEF_POS, protocol.OBS_EEF_QUAT} <= set(obs)
    assert protocol.OBS_GRIP not in obs
    assert set(reset(served)[protocol.FRAME_ROBOT_META][protocol.MOUNTS]) == {keys.JOINTS}


def test_a_step_reports_neither_done_nor_success_before_the_task_succeeds():
    served = fake_env()
    reset(served)

    frame = protocol.slot_frame(served.step({0: _action()}), 0)

    assert frame[protocol.FRAME_DONE] is False
    assert frame[protocol.FRAME_SUCCESS] is False
    assert frame[protocol.FRAME_CONTROL_DT] == pytest.approx(env.CONTROL_DT)


def test_lift_cube_succeeds_once_the_cube_is_the_lift_height_above_the_table():
    task, table = scene.TASKS['lift_cube'], 0.2
    resting = table + scene.CUBE_HALF
    assert not task.succeeded({scene.RED.name: np.array([0.5, 0.0, resting + scene.LIFT_HEIGHT - 0.001])}, table)
    assert task.succeeded({scene.RED.name: np.array([0.5, 0.0, resting + scene.LIFT_HEIGHT])}, table)


def test_stack_cubes_succeeds_with_the_green_cube_on_the_red_cube_on_the_table():
    task, table = scene.TASKS['stack_cubes'], 0.2
    red = np.array([0.5, 0.0, table + scene.CUBE_HALF])
    on_red = red + [0.005, 0.0, 2 * scene.CUBE_HALF]
    assert task.succeeded({scene.RED.name: red, scene.GREEN.name: on_red}, table)
    assert not task.succeeded({scene.RED.name: red, scene.GREEN.name: red + [0.1, 0.0, 0.0]}, table)
    assert not task.succeeded({scene.RED.name: red, scene.GREEN.name: red + [0.0, 0.0, 0.1]}, table)
    lifted = red + [0.0, 0.0, 0.1]
    assert not task.succeeded(
        {scene.RED.name: lifted, scene.GREEN.name: lifted + [0.0, 0.0, 2 * scene.CUBE_HALF]}, table
    )


def _gt_state(frame: dict) -> dict:
    return frame[protocol.FRAME_OBS][protocol.GT_STATE]


def _progress(condition: scene.Condition) -> str:
    return f'.{protocol.GT_STATE_PROGRESS}.{env.GT_STATE_SUBTASK}.{condition.cube}.0.{condition.name}'


@pytest.mark.parametrize('task', list(scene.TASKS))
def test_gt_state_gives_a_pose_and_a_contact_for_each_cube_and_a_bool_progress_for_each_condition(task):
    served = fake_env()
    start = _gt_state(reset(served, token(task)))
    step = _gt_state(_run(served, _action(), 5))

    cubes = [cube.name for cube in scene.TASKS[task].cubes]
    assert wire_values.gt_state_problems(start, cubes, reset=True) == []
    assert wire_values.gt_state_problems(step, cubes, reset=False) == []
    fields = (protocol.GT_STATE_POSE, protocol.GT_STATE_GRIPPER_CONTACT)
    progress = {_progress(condition) for condition in scene.TASKS[task].conditions}
    assert set(step) == {protocol.object_key(cube, field) for cube in cubes for field in fields} | progress


@pytest.mark.parametrize('task', list(scene.TASKS))
def test_the_gt_state_pose_of_a_cube_is_its_centre_and_its_orientation_in_the_rig_world_frame(task):
    served = fake_env()
    start = _gt_state(reset(served, token(task, 9)))
    model, data, cubes = served._scene.model, served._scene.data, scene.TASKS[task].cubes
    # A cube starts with a turn about z only, from the quaternion of its free joint.
    for cube in cubes:
        address = model.joint(scene.CUBE_PREFIX + cube.name).qposadr[0]
        pose = start[protocol.object_key(cube.name, protocol.GT_STATE_POSE)]
        np.testing.assert_allclose(pose[3:], data.qpos[address + 3 : address + 7], atol=1e-6)
        np.testing.assert_allclose(pose[4:6], 0.0, atol=1e-6)

    settled = _gt_state(_run(served, _action(), 10))

    for name, position in scene.cube_positions(scene.TASKS[task], data).items():
        pose = settled[protocol.object_key(name, protocol.GT_STATE_POSE)]
        np.testing.assert_allclose(pose[:3], position, atol=1e-6)
        np.testing.assert_allclose(pose[3:], data.body(scene.CUBE_PREFIX + name).xquat, atol=1e-6)


def test_the_gripper_contact_of_a_cube_goes_true_when_a_finger_closes_on_it():
    """The cube floats with no gravity beside the open finger of the left gripper, on the side that it closes to."""
    served = fake_env()
    reset(served)
    model, data = served._scene.model, served._scene.data
    model.opt.gravity[:] = 0.0
    _run(served, _action(grips={_LEFT: 0.0}), 50)  # `closed: 255`: grip 0 puts the finger at 0 of its 0.04 m slide
    finger, base = model.body('left_gripper/finger'), model.body('left_gripper/base')
    axes = data.xmat[finger.id].reshape(3, 3)
    # 0.01 m along the slide axis y from the finger face, and 0.02 m along z so that the base does not touch it.
    centre = data.xpos[finger.id] + axes @ [0.0, 0.005 + scene.CUBE_HALF + 0.01, 0.02]
    joint = model.joint(scene.CUBE_PREFIX + scene.RED.name)
    data.qpos[joint.qposadr[0] : joint.qposadr[0] + 7] = (*centre, *data.xquat[finger.id])
    data.qvel[joint.dofadr[0] : joint.dofadr[0] + 6] = 0.0
    assert base.id not in served._scene.moving_gripper_bodies
    contact = protocol.object_key(scene.RED.name, protocol.GT_STATE_GRIPPER_CONTACT)

    apart = _gt_state(_run(served, _action(grips={_LEFT: 0.0}), 0))
    closing = [_gt_state(_run(served, _action(grips={_LEFT: 1.0}), 0))[contact] for _ in range(20)]

    assert apart[contact] is False
    assert True in closing


def test_the_progress_of_a_task_goes_true_with_its_success():
    served = fake_env()
    reset(served, token('lift_cube'))
    model, data = served._scene.model, served._scene.data
    model.opt.gravity[:] = 0.0
    (condition,) = scene.TASKS['lift_cube'].conditions
    resting = _run(served, _action(), 0)
    joint = model.joint(scene.CUBE_PREFIX + scene.RED.name)
    data.qpos[joint.qposadr[0] + 2] += scene.LIFT_HEIGHT + 0.01

    lifted = _run(served, _action(), 0)

    assert (_gt_state(resting)[_progress(condition)], resting[protocol.FRAME_SUCCESS]) == (False, False)
    assert (_gt_state(lifted)[_progress(condition)], lifted[protocol.FRAME_SUCCESS]) == (True, True)


def test_each_camera_sends_its_depth_in_millimeters_when_the_reset_token_names_it():
    wires = [camera.wire for camera in load(FAKE).cameras.values()]
    obs = reset(fake_env(), token(extras=tuple(wire + protocol.DEPTH_SUFFIX for wire in wires)))[protocol.FRAME_OBS]

    for camera in load(FAKE).cameras.values():
        width, height = camera.size
        depth = obs[camera.wire + protocol.DEPTH_SUFFIX]
        assert depth.dtype == np.uint16
        np.testing.assert_array_equal(depth, np.full((height, width), round(FakeRenderer.DEPTH_M * 1000)))


def test_the_pose_of_a_wrist_camera_follows_its_arm_and_the_pose_of_a_fixed_camera_stays():
    served = fake_env()
    pose = load(FAKE).cameras['left_wrist_cam'].wire + protocol.POSE_SUFFIX
    fixed = load(FAKE).cameras['top_cam'].wire + protocol.POSE_SUFFIX
    first = reset(served, token(extras=(pose,)))
    before = first[protocol.FRAME_OBS][pose]

    after = _run(served, _action(left=joints_command([0.5, 0.3, -0.4])), 50)[protocol.FRAME_OBS][pose]

    assert before.dtype == np.float64
    assert before.shape == (7,)
    view_before, view_after = (geom.Rotation.from_quat(pose[3:]).as_rotation_matrix[:, 2] for pose in (before, after))
    assert np.arccos(np.clip(view_before @ view_after, -1.0, 1.0)) > 0.3  # rad: the camera turned with the arm
    again = reset(served, token(extras=(pose,)))
    assert again[protocol.FRAME_ROBOT_META][fixed] == first[protocol.FRAME_ROBOT_META][fixed]


def test_a_camera_renders_and_sends_only_the_extras_that_the_reset_token_names(monkeypatch):
    depth_renders = []
    enable = FakeRenderer.enable_depth_rendering
    monkeypatch.setattr(
        FakeRenderer, 'enable_depth_rendering', lambda renderer: (depth_renders.append(renderer), enable(renderer))
    )
    served = fake_env()
    exterior, wrist = (load(FAKE).cameras[key].wire for key in ('top_cam', 'left_wrist_cam'))

    obs = reset(served)[protocol.FRAME_OBS]
    assert {key for key in obs if key.startswith(protocol.IMAGE_PREFIX)} == {exterior, wrist}
    assert depth_renders == []

    reset(served, token(extras=(exterior + protocol.DEPTH_SUFFIX,)))
    obs = protocol.slot_frame(served.step({0: {}}), 0)[protocol.FRAME_OBS]
    assert {key for key in obs if key.startswith(protocol.IMAGE_PREFIX)} == {
        exterior,
        exterior + protocol.DEPTH_SUFFIX,
        wrist,
    }
    assert len(depth_renders) == 2  # the reset and the step, for one camera


@pytest.mark.parametrize(
    'extra',
    [
        keys.EXTERIOR_IMAGE + protocol.INTRINSICS_SUFFIX,
        keys.EXTERIOR_IMAGE + protocol.POSE_SUFFIX,
        keys.WRIST_RIGHT_IMAGE + protocol.DEPTH_SUFFIX,
    ],
    ids=['intrinsics', 'pose of a fixed camera', 'no such camera'],
)
def test_a_reset_token_that_names_a_key_that_no_camera_sends_each_step_is_refused(extra):
    with pytest.raises(ValueError, match=rf"every camera of fake.two_arm sends no \['{re.escape(extra)}'\] each step"):
        fake_env().reset(token(extras=(extra,)))


def test_the_adapter_takes_the_control_frame_of_each_arm_for_its_engine():
    spec = load(FAKE)

    mujoco_frames = control_frames(spec, mujoco_spec.ENGINE)
    isaac_frames = control_frames(spec, 'isaac')  # the other engine of the fake spec

    assert set(mujoco_frames) == set(isaac_frames) == {_LEFT, _RIGHT}
    np.testing.assert_allclose(mujoco_frames[_LEFT].translation, [0.0, 0.0, 0.01])
    np.testing.assert_allclose(isaac_frames[_LEFT].translation, [0.0, 0.0, 0.0])
    # The right arm gives no control frame, so it is at ``GRIPPER_SITE``.
    np.testing.assert_allclose(mujoco_frames[_RIGHT].as_matrix, np.eye(4))
    adapter = MujocoAdapter(spec)
    np.testing.assert_allclose(adapter.control_frame(_LEFT).translation, [0.0, 0.0, 0.01])
    np.testing.assert_allclose(adapter.control_frame(_RIGHT).as_matrix, np.eye(4))


@pytest.mark.parametrize(
    ('name', 'arms'),
    [(FAKE, "'left', 'right'"), (ONE_ARM, 'None (the arm of a one-arm robot)')],
    ids=['two arms', 'one arm'],
)
def test_the_adapter_refuses_the_control_frame_of_an_arm_that_its_spec_does_not_have(name, arms):
    message = rf"^no arm has the command channel 'robot_command.main'; the arms are {re.escape(arms)}$"
    with pytest.raises(ValueError, match=message):
        MujocoAdapter(load(name)).control_frame('main')


def test_the_adapter_ends_a_trial_with_the_success_that_the_env_reports():
    adapter = MujocoAdapter(load(FAKE))

    assert adapter.terminal({protocol.FRAME_DONE: False, protocol.FRAME_SUCCESS: False}) is None
    assert adapter.terminal({protocol.FRAME_DONE: True, protocol.FRAME_SUCCESS: True}) == {eval_keys.SUCCESS: True}
    params = adapter.task_params(fake_env().tasks({}))
    assert params == [{eval_keys.TASK: name} for name in scene.TASKS]
    assert adapter.reset_token({**params[0], eval_keys.SEED: 4}) == token('lift_cube', 4)


def test_the_adapter_records_gt_state_and_gives_it_to_no_policy():
    adapter = MujocoAdapter(load(FAKE))
    raw = reset(fake_env())[protocol.FRAME_OBS]

    privileged = adapter.privileged(raw)

    assert privileged.keys() == {env.OBS_SIM_STATE, protocol.GT_STATE}
    assert privileged[protocol.GT_STATE] is raw[protocol.GT_STATE]
    assert protocol.GT_STATE not in adapter.observations(raw)


def test_the_adapter_gives_the_image_of_each_camera_of_its_spec():
    spec = load(FAKE)
    raw = reset(fake_env())[protocol.FRAME_OBS]

    obs = MujocoAdapter(spec).observations(raw)

    for camera in spec.cameras.values():
        np.testing.assert_array_equal(obs[camera.wire].array, raw[camera.wire])
        assert obs[camera.wire].array.shape == (camera.size[1], camera.size[0], 3)
    assert [key for key in obs if keys.camera_extra_suffix(key) is not None] == []


def test_the_adapter_names_the_extras_of_the_run_in_each_reset_token():
    extras = (keys.EXTERIOR_IMAGE + protocol.DEPTH_SUFFIX, keys.WRIST_LEFT_IMAGE + protocol.POSE_SUFFIX)
    adapter = MujocoAdapter(load(FAKE), camera_extras=extras)

    assert adapter.camera_extras == extras
    assert adapter.reset_token({eval_keys.TASK: 'lift_cube', eval_keys.SEED: 4}) == token('lift_cube', 4, extras)


@pytest.mark.parametrize(
    'extra',
    [
        keys.WRIST_LEFT_IMAGE + protocol.INTRINSICS_SUFFIX,
        keys.EXTERIOR_IMAGE + protocol.POSE_SUFFIX,
        keys.WRIST_RIGHT_IMAGE + protocol.DEPTH_SUFFIX,
    ],
)
def test_the_adapter_refuses_an_extra_that_no_camera_of_its_spec_sends_each_step(extra):
    with pytest.raises(ValueError, match=rf"every camera of fake.two_arm sends no \['{re.escape(extra)}'\] each step"):
        MujocoAdapter(load(FAKE), camera_extras=(keys.EXTERIOR_IMAGE + protocol.DEPTH_SUFFIX, extra))


def test_the_adapter_gives_the_depth_and_the_pose_that_the_run_asks_for():
    extras = (
        keys.EXTERIOR_IMAGE + protocol.DEPTH_SUFFIX,
        keys.WRIST_LEFT_IMAGE + protocol.DEPTH_SUFFIX,
        keys.WRIST_LEFT_IMAGE + protocol.POSE_SUFFIX,
    )
    adapter = MujocoAdapter(load(FAKE), camera_extras=extras)
    raw = reset(fake_env(), token(extras=extras))[protocol.FRAME_OBS]

    obs = adapter.observations(raw)

    for depth in extras[:2]:
        np.testing.assert_array_equal(obs[depth].array, raw[depth])
    assert obs[extras[2]].dtype == np.float64
    np.testing.assert_array_equal(obs[extras[2]], raw[extras[2]])


# EGL is a Linux library, and CI installs it on Linux only.
_EGL = pytest.mark.skipif(sys.platform == 'darwin', reason='macOS has no EGL')


def _run_with_egl(script: str, *args: str) -> Any:
    """What ``script`` prints as JSON, run with ``args`` in a process that renders with EGL."""
    result = subprocess.run(
        [sys.executable, '-c', script, *args],
        env={**os.environ, 'MUJOCO_GL': 'egl'},
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


# Renders the image of a camera over the table with EGL, in a process of its own: MuJoCo picks its GL backend when the
# process imports it.
_RENDER = """
import json
import sys
from pathlib import Path

import numpy as np

from positronic import keys
from positronic.simulator.env_server import protocol
from positronic.simulator.mujoco_env.tests.fakes import fake_env, reset, token

depth_key = keys.EXTERIOR_IMAGE + protocol.DEPTH_SUFFIX
obs = reset(fake_env(Path(sys.argv[1])), token(extras=(depth_key,)))[protocol.FRAME_OBS]
image, depth = obs[keys.EXTERIOR_IMAGE], obs[depth_key]
red = (image[..., 0].astype(int) - image[..., 1] > 60).sum()
print(json.dumps({
    'shape': image.shape,
    'dtype': str(image.dtype),
    'red': int(red),
    'mean': float(image.mean()),
    'depth_shape': depth.shape,
    'depth_dtype': str(depth.dtype),
    'depth_median': float(np.median(depth)),
}))
"""


@_EGL
def test_a_camera_renders_the_table_and_the_cube_and_their_depth_with_egl(tmp_path):
    def camera_over_the_table(raw):
        raw['cameras']['top_cam'].update(pos=[0.3, 0.0, 1.0], rot_wxyz=[1.0, 0.0, 0.0, 0.0])

    rendered = _run_with_egl(_RENDER, str(_edited_spec(tmp_path, camera_over_the_table)))

    assert rendered['shape'] == [48, 64, 3]
    assert rendered['dtype'] == 'uint8'
    assert rendered['mean'] > 20  # the lit table fills the image
    assert rendered['red'] > 0  # the red cube is in view
    assert rendered['depth_shape'] == [48, 64]
    assert rendered['depth_dtype'] == 'uint16'
    # The camera looks down on the table top from 1 m above it, and the table fills most of the image.
    assert abs(rendered['depth_median'] - 1000.0) <= 2.0


# Renders the depth of a camera that looks along the table from 1 m above it, with EGL. The rows above the middle of
# the image see the sky, and the bottom row sees the floor.
_RENDER_SKY = """
import json
import sys
from pathlib import Path

from positronic import keys
from positronic.simulator.env_server import protocol
from positronic.simulator.mujoco_env.tests.fakes import fake_env, reset, token

depth_key = keys.EXTERIOR_IMAGE + protocol.DEPTH_SUFFIX
depth = reset(fake_env(Path(sys.argv[1])), token(extras=(depth_key,)))[protocol.FRAME_OBS][depth_key]
print(json.dumps({'sky': depth[: depth.shape[0] // 2].tolist(), 'floor': depth[-1].tolist()}))
"""


@_EGL
def test_a_depth_pixel_with_no_surface_reads_0_and_a_pixel_on_a_surface_reads_its_depth_with_egl(tmp_path):
    def camera_along_the_table(raw):
        raw['cameras']['top_cam'].update(pos=[0.3, 0.0, 1.0], rot_wxyz=[0.5, 0.5, -0.5, -0.5])

    rendered = _run_with_egl(_RENDER_SKY, str(_edited_spec(tmp_path, camera_along_the_table)))

    assert np.all(np.array(rendered['sky']) == 0)
    # The bottom row looks down 25 degrees, to the floor 1.75 m below the camera and about 3.7 m ahead.
    floor = np.array(rendered['floor'])
    assert np.all((floor > 3000) & (floor < 5000))


# Back-projects off-center pixels of a camera with the intrinsics of the robot meta and the sent depth, with EGL. For
# each point, it gives how far the point is from the first geom that the renderer draws on the ray from the camera
# through the point.
_BACK_PROJECT = """
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from positronic import keys
from positronic.simulator.env_server import protocol
from positronic.simulator.mujoco_env import build
from positronic.simulator.mujoco_env.tests.fakes import fake_env, token
from positronic.simulator.robot_spec.spec import Intrinsics

served = fake_env(Path(sys.argv[1]))
depth_key = keys.EXTERIOR_IMAGE + protocol.DEPTH_SUFFIX
frame = served.reset(token(extras=(depth_key,)))
depth = protocol.slot_frame(frame, 0)[protocol.FRAME_OBS][depth_key]
k = Intrinsics.model_validate(frame[protocol.FRAME_ROBOT_META][keys.EXTERIOR_IMAGE + protocol.INTRINSICS_SUFFIX])
model, data = served._scene.model, served._scene.data
camera = model.camera(build.CAMERA_PREFIX + 'top_cam').id
origin, rot = data.cam_xpos[camera], data.cam_xmat[camera].reshape(3, 3)
drawn = np.array([1, 1, 1, 0, 0, 0], np.uint8)  # the geom groups that the renderer draws
errors = []
for u, v in [(3, 3), (60, 5), (5, 44), (58, 42), (20, 30), (45, 15)]:
    z = depth[v, u] / 1000.0
    point = origin + rot @ (z * np.array([(u - k.cx) / k.fx, -(v - k.cy) / k.fy, -1.0]))
    reach = np.linalg.norm(point - origin)
    hit = mujoco.mj_ray(model, data, origin, (point - origin) / reach, drawn, 1, -1, np.zeros(1, np.int32))
    errors.append(abs(hit - reach))
print(json.dumps(errors))
"""


@_EGL
def test_a_pixel_back_projected_with_the_intrinsics_and_the_depth_is_on_the_surface_that_the_camera_sees_with_egl(
    tmp_path,
):
    # The camera looks down 40 degrees and rolls 20 degrees, so the depth changes along both axes of the image. Its
    # principal point is off the centre of the image, and fx is not fy. A half-pixel error in cx or cy, or a 2% error in
    # the focal length, moves a point more than 2 mm off the surface.
    def tilted_camera(raw):
        raw['cameras']['top_cam'].update(
            pos=[-0.3, 0.2, 0.6],
            rot_wxyz=[0.742404, 0.242404, -0.346189, -0.519837],
            intrinsics=Intrinsics(fx=55.0, fy=52.0, cx=29.0, cy=25.5).model_dump(),
        )

    assert max(_run_with_egl(_BACK_PROJECT, str(_edited_spec(tmp_path, tilted_camera)))) <= 0.002  # m


# Back-projects pixels of a camera of the YAM spec with the intrinsics, the depth and the pose, with EGL. The pose of a
# fixed camera comes from the robot meta, and the pose of a moving camera from the observation. A joints command moves
# the arm that the last argument names, if any, before the camera looks. For each pixel with a surface, it gives how far
# the point is from where `mj_ray` hits the scene on the ray from the camera through the pixel. The ray takes the axes
# of the MuJoCo camera, not the sent pose.
_POSE_AXES = """
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from positronic import geom
from positronic.simulator.env_server import protocol
from positronic.simulator.mujoco_env import build
from positronic.simulator.mujoco_env.tests.fakes import fake_env, joints_command, token
from positronic.simulator.robot_spec.spec import Intrinsics

name, key, wire, arm = sys.argv[1:5]
served = fake_env(Path(name))
depth_key, pose_key = wire + protocol.DEPTH_SUFFIX, wire + protocol.POSE_SUFFIX
frame = served.reset(token(extras=(depth_key, pose_key) if arm else (depth_key,)))
obs, robot_meta = protocol.slot_frame(frame, 0)[protocol.FRAME_OBS], frame[protocol.FRAME_ROBOT_META]
if arm:
    q = obs[protocol.arm_channel(protocol.OBS_JOINT_POS, arm)] + 0.3 * np.array([1.0, 0.5, 0.5, 0.3, 0.3, 0.3])
    served.step({0: {protocol.arm_channel(protocol.ROBOT_COMMAND, arm): joints_command(q)}})
    for _ in range(50):
        obs = protocol.slot_frame(served.step({0: {}}), 0)[protocol.FRAME_OBS]
depth, k = obs[depth_key], Intrinsics.model_validate(robot_meta[wire + protocol.INTRINSICS_SUFFIX])
pose = geom.Transform3D.from_vector(np.array((obs if arm else robot_meta)[pose_key]), geom.Rotation.Representation.QUAT)
model, data = served._scene.model, served._scene.data
camera = model.camera(build.CAMERA_PREFIX + key).id
origin, rot = data.cam_xpos[camera], data.cam_xmat[camera].reshape(3, 3)
drawn = np.array([1, 1, 1, 0, 0, 0], np.uint8)  # the geom groups that the renderer draws
height, width = depth.shape
errors = []
for u in np.linspace(0.2 * width, 0.8 * width, 7).astype(int):
    for v in np.linspace(0.2 * height, 0.8 * height, 7).astype(int):
        if depth[v, u] == 0:
            continue
        z = depth[v, u] / 1000.0
        point = pose(np.array([z * (u - k.cx) / k.fx, z * (v - k.cy) / k.fy, z]))
        ray = rot @ np.array([(u - k.cx) / k.fx, -(v - k.cy) / k.fy, -1.0])
        ray /= np.linalg.norm(ray)
        hit = mujoco.mj_ray(model, data, origin, ray, drawn, 1, -1, np.zeros(1, np.int32))
        errors.append(float(np.linalg.norm(point - (origin + hit * ray))))
print(json.dumps(errors))
"""


@_EGL
@pytest.mark.parametrize(
    ('key', 'wire', 'arm'),
    [('top_cam', keys.EXTERIOR_IMAGE, ''), ('left_wrist_cam', keys.WRIST_LEFT_IMAGE, _LEFT)],
    ids=['fixed camera', 'moving camera'],
)
def test_a_pixel_back_projected_with_the_pose_is_where_the_ray_through_it_hits_the_scene_with_egl(key, wire, arm):
    errors = _run_with_egl(_POSE_AXES, str(ROOT / 'specs/yam/yam_bimanual.robot.yaml'), key, wire, arm)

    assert len(errors) >= 25  # most of the 49 pixels see a surface
    assert max(errors) <= 0.001  # m
