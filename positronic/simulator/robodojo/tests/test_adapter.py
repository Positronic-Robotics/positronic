"""The client mapping of the RoboDojo env: its task params, its reset token and draw, its observations and its
terminal."""

import numpy as np
from eval_vocabulary.episode import (
    ROBODOJO_LAYOUT,
    ROBODOJO_LAYOUT_ATTEMPT,
    ROBODOJO_LAYOUT_ATTEMPTS,
    ROBODOJO_LAYOUT_SET,
    ROBODOJO_MAX_LAYOUT_ATTEMPTS,
)

import pimm
from positronic import geom, keys
from positronic.drivers.roboarm import command as roboarm_command
from positronic.drivers.roboarm.models import ARX_X5_FLANGE_FRAME
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import protocol
from positronic.simulator.robodojo import keys as robodojo_keys
from positronic.simulator.robodojo.adapter import CAMERAS, RobodojoAdapter


def test_a_task_record_gives_the_task_its_step_limit_its_episode_count_and_its_action_period():
    record = {
        robodojo_keys.RECORD_NAME: 'stack_bowls',
        protocol.TASK_INSTRUCTION: 'Stack the three bowls together.',
        robodojo_keys.RECORD_STEP_LIMIT: 800,
        robodojo_keys.RECORD_EVAL_NUMS: 25,
        robodojo_keys.RECORD_DIMENSION: 'generalization',
        robodojo_keys.RECORD_CONTROL_DT: 0.04,
    }

    (params,) = RobodojoAdapter(CAMERAS).task_params([record])

    assert params == {
        eval_keys.TASK: 'stack_bowls',
        robodojo_keys.STEP_LIMIT: 800,
        robodojo_keys.EVAL_NUMS: 25,
        robodojo_keys.CONTROL_DT: 0.04,
    }


def test_the_reset_token_names_the_task_and_the_layout_set_and_the_draw_names_the_layout_the_seed_and_the_attempts():
    params = {
        eval_keys.TASK: 'stack_bowls',
        robodojo_keys.STEP_LIMIT: 800,
        ROBODOJO_LAYOUT_SET: 1,
        ROBODOJO_LAYOUT: 12,
        eval_keys.SEED: 512,
        ROBODOJO_LAYOUT_ATTEMPT: 2,
    }

    adapter = RobodojoAdapter(CAMERAS)

    assert adapter.reset_token(params) == {robodojo_keys.TOKEN_TASK: 'stack_bowls', robodojo_keys.TOKEN_LAYOUT_SET: 1}
    assert adapter.reset_draw(params) == {
        robodojo_keys.DRAW_LAYOUT: 12,
        robodojo_keys.DRAW_SEED: 512,
        robodojo_keys.DRAW_ATTEMPT: 2,
        robodojo_keys.DRAW_MAX_ATTEMPTS: ROBODOJO_MAX_LAYOUT_ATTEMPTS,
    }


def _raw_obs() -> dict:
    obs = {}
    for index, arm in enumerate(robodojo_keys.ARMS):
        obs.update({
            protocol.arm_channel(protocol.OBS_JOINT_POS, arm): np.full(6, 0.1 * index, dtype=np.float32),
            protocol.arm_channel(protocol.OBS_JOINT_VEL, arm): np.zeros(6, dtype=np.float32),
            protocol.arm_channel(protocol.OBS_EEF_POS, arm): np.array([0.3, 0.1 * index, 0.2], dtype=np.float32),
            protocol.arm_channel(protocol.OBS_EEF_QUAT, arm): np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            protocol.arm_channel(protocol.OBS_GRIP, arm): np.float32(0.5 * index),
        })
    for camera in CAMERAS.values():
        obs[camera] = np.full((480, 640, 3), 7, dtype=np.uint8)
    obs[robodojo_keys.COMMANDED_GRIP] = {'.left': np.float32(1.0), '.right': np.float32(0.25)}
    return obs


def test_the_observations_hold_each_arm_its_grip_its_last_gripper_command_and_each_camera():
    obs = RobodojoAdapter(CAMERAS).observations(_raw_obs())

    left, right = robodojo_keys.ARMS
    np.testing.assert_allclose(obs[keys.arm_channel(keys.ROBOT_STATE, right)].q, np.full(6, 0.1), rtol=1e-6)
    assert obs[keys.arm_channel(keys.GRIP, left)] == 0.0
    assert obs[keys.arm_channel(keys.GRIP, right)] == 0.5
    assert obs[robodojo_keys.COMMANDED_GRIP] == {'.left': 1.0, '.right': 0.25}
    for logical in CAMERAS:
        assert obs[logical].array.shape == (480, 640, 3)


def test_each_arm_reports_its_pose_at_the_gripper_from_link_6_that_the_env_measures():
    obs = RobodojoAdapter(CAMERAS).observations(_raw_obs())

    # The stand-in env measures link 6 of the right arm at [0.3, 0.1, 0.2], with no rotation.
    link6 = geom.Transform3D(np.array([0.3, 0.1, 0.2]))
    ee_pose = obs[keys.arm_channel(keys.ROBOT_STATE, robodojo_keys.ARMS[1])].ee_pose
    np.testing.assert_allclose(ee_pose.as_matrix, (link6 * ARX_X5_FLANGE_FRAME.inv).as_matrix, atol=1e-6)
    # The gripper is 149.3 mm along x of link 6.
    np.testing.assert_allclose(ee_pose.translation, [0.449335, 0.099998, 0.199146], atol=1e-6)


def test_a_pose_command_at_the_gripper_goes_to_the_env_at_link_6():
    adapter = RobodojoAdapter(CAMERAS)
    pose = geom.Transform3D(np.array([0.4, 0.1, 0.3]), geom.Rotation.from_euler([0.1, 0.2, 0.3]))
    channel = keys.arm_channel(keys.ROBOT_COMMAND, robodojo_keys.ARMS[0])

    wired = adapter.action({channel: pimm.Message(roboarm_command.CartesianPosition(pose))})[channel]

    rotation_matrix = geom.Rotation.Representation.ROTATION_MATRIX
    assert wired[protocol.COMMAND_TYPE] == protocol.CARTESIAN
    expected = (pose * ARX_X5_FLANGE_FRAME).as_vector(rotation_matrix)
    np.testing.assert_allclose(wired[protocol.COMMAND_POSE], expected, atol=1e-12)


def test_the_privileged_signals_are_the_object_poses_the_checks_and_the_process_score():
    privileged_fields = {
        robodojo_keys.OBJECT_POSE: {'.bowl0': np.zeros(7, dtype=np.float32)},
        robodojo_keys.CHECKS: {f'.{robodojo_keys.CHECKS_LEFT}': np.int64(2)},
        robodojo_keys.PROCESS_SCORE: np.float32(15.0),
    }
    raw = {**_raw_obs(), **privileged_fields}
    adapter = RobodojoAdapter(CAMERAS)

    privileged = adapter.privileged(raw)

    assert privileged.keys() == privileged_fields.keys()
    assert all(privileged[name] is value for name, value in privileged_fields.items())
    assert not privileged.keys() & adapter.observations(raw).keys()


def test_the_adapter_drives_both_arms_with_a_grip_each():
    adapter = RobodojoAdapter(CAMERAS)

    assert tuple(adapter.arms) == robodojo_keys.ARMS
    assert tuple(adapter.grip_arms) == robodojo_keys.ARMS


def test_a_step_that_goes_on_has_no_terminal():
    result = {protocol.FRAME_DONE: False, protocol.FRAME_SUCCESS: False}

    assert RobodojoAdapter(CAMERAS).terminal(result) is None


def test_the_terminal_is_robodojos_verdict_and_the_attempts_of_the_layout():
    result = {protocol.FRAME_DONE: True, protocol.FRAME_SUCCESS: True, robodojo_keys.LAYOUT_ATTEMPTS: 2}

    assert RobodojoAdapter(CAMERAS).terminal(result) == {eval_keys.SUCCESS: True, ROBODOJO_LAYOUT_ATTEMPTS: 2}


def test_a_fault_ends_the_trial_beside_a_failed_verdict():
    result = {
        protocol.FRAME_DONE: True,
        protocol.FRAME_SUCCESS: False,
        protocol.FRAME_FAULT: robodojo_keys.FAULT_UNSTABLE_LAYOUT,
        robodojo_keys.LAYOUT_ATTEMPTS: 3,
    }

    assert RobodojoAdapter(CAMERAS).terminal(result) == {
        eval_keys.SUCCESS: False,
        eval_keys.FAULT: robodojo_keys.FAULT_UNSTABLE_LAYOUT,
        ROBODOJO_LAYOUT_ATTEMPTS: 3,
    }
