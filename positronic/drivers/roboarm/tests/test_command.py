from typing import NoReturn

import numpy as np
import pytest

from positronic import geom
from positronic.drivers.roboarm import command

# An arm base in the world frame: off the origin, and a quarter turn about z
BASE = geom.Transform3D(np.array([0.3, 0.305, 0.3]), geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.pi / 2])))
# A pose of the end effector in the frame of that base
AT = geom.Transform3D(np.array([0.4, -0.1, 0.2]), geom.Rotation.from_rotvec(np.array([0.3, -0.2, 0.1])))


def _assert_same_pose(actual: geom.Transform3D, expected: geom.Transform3D) -> None:
    np.testing.assert_allclose(actual.translation, expected.translation, atol=1e-9)
    np.testing.assert_allclose(actual.rotation.as_rotation_matrix, expected.rotation.as_rotation_matrix, atol=1e-9)


def test_a_world_pose_in_the_base_frame_is_where_the_base_sees_it():
    pose = BASE * AT
    moved = command.in_base_frame(command.CartesianPosition(pose), BASE)

    assert isinstance(moved, command.CartesianPosition)
    _assert_same_pose(moved.pose, AT)


@pytest.mark.parametrize('frame', [geom.Transform3D.identity, geom.Transform3D(np.array([0.0, 0.0, 0.1]))])
def test_a_world_delta_in_the_base_frame_moves_the_arm_to_the_same_world_pose(frame):
    delta = geom.Transform3D(np.array([0.01, 0.02, -0.03]), geom.Rotation.from_rotvec(np.array([0.0, 0.1, 0.2])))
    world = command.CartesianDelta(delta, frame=frame)
    moved = command.in_base_frame(world, BASE)

    assert isinstance(moved, command.CartesianDelta)
    _assert_same_pose(BASE * moved.apply(AT), world.apply(BASE * AT))


def test_a_joint_command_is_the_same_in_every_frame():
    joints = command.JointPosition(np.zeros(6))
    assert command.in_base_frame(joints, BASE) is joints


START_Q = np.array([0.1, 0.2, 0.3])


def _solve(pose: geom.Transform3D) -> np.ndarray:
    """A stand-in IK of a three-joint arm: its joints are the point of the pose."""
    return pose.translation.copy()


def _joint_target(cmd: command.CommandType) -> np.ndarray:
    return command.joint_target(cmd, 3, start_q=lambda: START_Q, start_pose=lambda: AT, ik=_solve)


def test_a_joint_target_holds_the_joints_and_adds_a_joint_delta_to_the_start():
    np.testing.assert_array_equal(_joint_target(command.JointPosition(np.array([1.0, 2.0, 3.0]))), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(_joint_target(command.JointDelta(np.array([0.1, 0.1, 0.1]))), START_Q + 0.1)


def test_a_joint_target_solves_a_pose_and_a_pose_delta_from_the_start_pose():
    delta = command.CartesianDelta(geom.Transform3D(np.array([0.01, 0.0, 0.0])))

    np.testing.assert_allclose(_joint_target(command.CartesianPosition(BASE)), BASE.translation)
    np.testing.assert_allclose(_joint_target(delta), delta.apply(AT).translation)


@pytest.mark.parametrize('positions', [np.zeros(2), np.array([0.0, np.nan, 0.0])])
def test_a_joint_target_that_is_not_finite_joints_of_the_arm_is_refused(positions: np.ndarray):
    with pytest.raises(ValueError, match='not a finite position of 3 joints'):
        _joint_target(command.JointPosition(positions))


@pytest.mark.parametrize('delta', [np.array(0.1), np.array([0.1]), np.zeros(4)])
def test_a_joint_delta_that_does_not_name_every_joint_is_refused(delta: np.ndarray):
    with pytest.raises(ValueError, match='does not name every joint'):
        _joint_target(command.JointDelta(delta))


def test_an_arm_with_no_joint_start_refuses_a_joint_delta():
    delta = command.JointDelta(np.array([0.1, 0.1, 0.1]))
    with pytest.raises(NotImplementedError):
        command.joint_target(delta, 3, start_q=None, start_pose=lambda: AT, ik=_solve)


def test_a_pose_target_composes_a_delta_on_the_start_and_names_no_pose_for_joints():
    delta = command.CartesianDelta(geom.Transform3D(np.array([0.01, 0.0, 0.0])))

    pose = command.pose_target(delta, lambda: AT)

    assert pose is not None
    _assert_same_pose(pose, delta.apply(AT))
    assert command.pose_target(command.JointPosition(START_Q), lambda: AT) is None


@pytest.mark.parametrize(
    'cmd',
    [
        command.CartesianPosition(geom.Transform3D(np.array([0.1, np.nan, 0.3]))),
        command.CartesianDelta(geom.Transform3D(np.array([np.inf, 0.0, 0.0]))),
    ],
)
def test_a_pose_that_is_not_finite_is_refused_before_the_ik(cmd: command.CommandType):
    def unsolved(pose: geom.Transform3D) -> NoReturn:
        raise AssertionError('the IK ran')

    with pytest.raises(ValueError, match='is not a finite 3D pose'):
        command.joint_target(cmd, 3, start_q=lambda: START_Q, start_pose=lambda: AT, ik=unsolved)


def test_a_joint_target_reads_the_start_only_for_a_delta():
    def unread() -> NoReturn:
        raise AssertionError('the start was read')

    target = command.joint_target(command.JointPosition(START_Q), 3, start_q=unread, start_pose=unread, ik=_solve)

    np.testing.assert_array_equal(target, START_Q)
