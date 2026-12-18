import numpy as np
import pytest

from positronic import geom, keys
from positronic.dataset.serializers import Serializers
from positronic.drivers.roboarm import RobotStatus
from positronic.drivers.roboarm.arm_state import SixJointState
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.arm_observations import ArmState, arm_observations

_OFFSET = geom.Transform3D(np.array([0.0, 0.0, 0.1]))


def _measure(env_pose: geom.Transform3D, joints: np.ndarray, arm: str | None) -> geom.Transform3D:
    return env_pose * _OFFSET


def _raw_arm(arm: str | None, joints: int, grip: float) -> dict:
    return {
        keys.arm_channel(protocol.OBS_JOINT_POS, arm): np.arange(joints, dtype=np.float64),
        keys.arm_channel(protocol.OBS_JOINT_VEL, arm): np.full(joints, 0.5),
        keys.arm_channel(protocol.OBS_EEF_POS, arm): np.array([0.1, 0.2, 0.3]),
        keys.arm_channel(protocol.OBS_EEF_QUAT, arm): np.array([1.0, 0.0, 0.0, 0.0]),
        keys.arm_channel(protocol.OBS_GRIP, arm): grip,
    }


def test_each_arm_gets_its_own_state_and_grip_with_its_own_joint_count():
    raw = {**_raw_arm('left', 6, 0.25), **_raw_arm('right', 7, 0.75)}

    obs = arm_observations(raw, keys.BIMANUAL_ARMS, keys.BIMANUAL_ARMS, _measure)

    assert set(obs) == {'robot_state.left', 'grip.left', 'robot_state.right', 'grip.right'}
    left, right = obs['robot_state.left'], obs['robot_state.right']
    np.testing.assert_array_equal(left.q, np.arange(6))
    np.testing.assert_array_equal(right.q, np.arange(7))
    np.testing.assert_array_equal(right.dq, np.full(7, 0.5))
    assert right.status is RobotStatus.AVAILABLE
    assert (obs['grip.left'], obs['grip.right']) == (0.25, 0.75)


def test_a_one_arm_env_reads_and_writes_the_bare_channels():
    obs = arm_observations(_raw_arm(None, 7, 1.0), keys.ONE_ARM, keys.ONE_ARM, _measure)

    assert set(obs) == {keys.ROBOT_STATE, keys.GRIP}
    np.testing.assert_array_equal(obs[keys.ROBOT_STATE].q, np.arange(7))


def test_an_arm_not_in_grip_arms_gets_no_grip_also_when_its_raw_observation_has_one():
    raw = {**_raw_arm('left', 6, 0.25), **_raw_arm('right', 7, 0.75)}

    obs = arm_observations(raw, keys.BIMANUAL_ARMS, ('left',), _measure)

    assert set(obs) == {'robot_state.left', 'grip.left', 'robot_state.right'}


def test_a_grip_arm_whose_raw_observation_has_no_grip_raises():
    raw = {**_raw_arm('left', 6, 0.25), **_raw_arm('right', 7, 0.75)}
    del raw[keys.arm_channel(protocol.OBS_GRIP, 'right')]

    with pytest.raises(KeyError, match='grip.right'):
        arm_observations(raw, keys.BIMANUAL_ARMS, keys.BIMANUAL_ARMS, _measure)


def test_an_arm_whose_env_reports_an_arm_error_is_in_error():
    raw = {**_raw_arm('left', 6, 0.0), **_raw_arm('right', 6, 0.0)}
    raw[keys.arm_channel(protocol.OBS_ARM_ERROR, 'left')] = True

    obs = arm_observations(raw, keys.BIMANUAL_ARMS, keys.BIMANUAL_ARMS, _measure)

    assert obs['robot_state.left'].status is RobotStatus.ERROR
    assert obs['robot_state.right'].status is RobotStatus.AVAILABLE


def test_the_pose_is_the_env_pose_at_the_grip_site_that_measure_gives():
    obs = arm_observations(_raw_arm(None, 6, 0.0), keys.ONE_ARM, keys.ONE_ARM, _measure)

    np.testing.assert_allclose(obs[keys.ROBOT_STATE].ee_pose.translation, [0.1, 0.2, 0.4], atol=1e-6)


def test_measure_gets_the_joints_of_its_arm():
    measured = {}

    def measure(env_pose: geom.Transform3D, joints: np.ndarray, arm: str | None) -> geom.Transform3D:
        measured[arm] = joints
        return env_pose

    arm_observations({**_raw_arm('left', 6, 0.0), **_raw_arm('right', 7, 0.0)}, keys.BIMANUAL_ARMS, (), measure)

    np.testing.assert_array_equal(measured['left'], np.arange(6))
    np.testing.assert_array_equal(measured['right'], np.arange(7))


def test_an_arm_state_of_six_joints_records_as_a_six_joint_state():
    pose = geom.Transform3D(np.array([0.1, 0.2, 0.3]), geom.Rotation.from_euler([0.1, 0.2, 0.3]))
    arm, yam = ArmState(6), SixJointState()
    arm.encode(np.arange(6), np.full(6, 0.5), pose, RobotStatus.AVAILABLE)
    yam.encode(np.arange(6), np.full(6, 0.5), pose, RobotStatus.AVAILABLE, guard=None)

    assert Serializers.robot_state(arm).keys() == Serializers.robot_state(yam).keys()
    for name, value in Serializers.robot_state(arm).items():
        np.testing.assert_array_equal(value, Serializers.robot_state(yam)[name])


def test_an_arm_state_crosses_shared_memory_with_its_joint_count():
    state = ArmState(6)
    state.encode(np.arange(6), np.ones(6), geom.Transform3D(np.array([1.0, 2.0, 3.0])), RobotStatus.ERROR)
    buffer = bytearray(state.buf_size())
    state.set_to_buffer(buffer)

    copy = ArmState(*state.instantiation_params())
    copy.read_from_buffer(bytes(buffer))

    np.testing.assert_array_equal(copy.q, np.arange(6))
    np.testing.assert_array_equal(copy.dq, np.ones(6))
    np.testing.assert_array_equal(copy.ee_pose.translation, [1.0, 2.0, 3.0])
    assert copy.status is RobotStatus.ERROR
