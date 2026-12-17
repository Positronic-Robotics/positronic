from positronic import keys
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.eval import keys as eval_keys
from positronic.eval import robot_static_meta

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
