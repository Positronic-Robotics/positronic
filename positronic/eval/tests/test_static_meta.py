import numpy as np
import pytest

from positronic import geom, keys
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.eval import keys as eval_keys
from positronic.eval import mount_pose, mount_vector, robot_static_meta

# The two-arm names are spelled out, so a change of the naming rule fails here.
_GRIPPER_FRAME = {'site': 'gripper', 'offset': [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]}


def test_one_unnamed_arm_states_the_bare_signals():
    poses = [keys.EE_POSE, keys.TARGET_EE_POSE]

    assert robot_static_meta(keys.ONE_ARM) == {
        eval_keys.JOINT_SIGNALS: [keys.JOINTS],
        eval_keys.POSE_SIGNALS: poses,
        EE_FRAMES: dict.fromkeys(poses, _GRIPPER_FRAME),
    }


def test_two_arms_state_the_signals_of_each_arm_left_first_the_measured_poses_before_the_commanded_ones():
    poses = [
        'robot_state.left.ee_pose',
        'robot_state.right.ee_pose',
        'robot_command.left.pose',
        'robot_command.right.pose',
    ]

    assert robot_static_meta(keys.BIMANUAL_ARMS) == {
        eval_keys.JOINT_SIGNALS: ['robot_state.left.q', 'robot_state.right.q'],
        eval_keys.POSE_SIGNALS: poses,
        EE_FRAMES: dict.fromkeys(poses, _GRIPPER_FRAME),
    }


def test_a_mount_reads_back_the_rotation_of_the_arm_base():
    base = geom.Transform3D(np.array([0.3, -0.305, 0.3015]), geom.Rotation.from_euler([0.1, -0.2, np.pi / 2]))

    assert mount_pose(mount_vector(base)) == base


def test_a_mount_of_three_values_is_an_arm_base_with_no_rotation():
    assert mount_pose([0.3, 0.305, 0.3015]) == geom.Transform3D(np.array([0.3, 0.305, 0.3015]))


def test_a_mount_of_another_length_is_refused():
    with pytest.raises(ValueError, match=r'\[0\.0, 0\.0, 0\.0, 0\.0\]'):
        mount_pose([0.0, 0.0, 0.0, 0.0])
