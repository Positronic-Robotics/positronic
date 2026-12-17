"""The values that every env server makes by one rule: the channels of an action, the arm fields, the cameras, the
fixed cameras and the extras that the cameras send each step, the camera pose, a depth in millimetres, and the robot
meta. Also the check of the layout of ``gt_state``."""

from pathlib import Path

import numpy as np
import pytest
from eval_vocabulary.episode import (
    GT_STATE_GRIPPER_CONTACT,
    GT_STATE_OBJECTS,
    GT_STATE_POSE,
    GT_STATE_PROGRESS,
    GT_STATE_SIGNAL,
)

from positronic import geom, keys
from positronic.dataset.serializers import expand_suffixed
from positronic.simulator.env_server import protocol, wire_values
from positronic.simulator.robot_spec import load
from positronic.simulator.robot_spec import tests as robot_spec_tests
from positronic.simulator.robot_spec.spec import Intrinsics

FAKE = Path(robot_spec_tests.__file__).with_name('fake.robot.yaml')  # two arms
# One arm that takes poses, with no grip command.
ONE_ARM = FAKE.with_name('fake_one_arm.robot.yaml')
# One arm, with two cameras and one camera set.
ONE_ARM_WITH_CAMERAS = Path(__file__).with_name('one_arm_with_cameras.robot.yaml')
# The engine whose descriptor a message names. The specs give one descriptor for every engine.
ENGINE = 'isaac'
# The body of the top camera of ONE_ARM_WITH_CAMERAS. The wrist camera is on a link of the arm.
STAND = frozenset({'stand'})


_HOLD = {protocol.COMMAND_TYPE: protocol.HOLD}


def test_a_channel_of_no_arm_is_refused():
    spec = load(FAKE)
    wire_values.check_channels(
        spec,
        {
            protocol.arm_channel(protocol.ROBOT_COMMAND, 'left'): _HOLD,
            protocol.arm_channel(protocol.TARGET_GRIP, 'right'): 0.0,
        },
    )
    with pytest.raises(
        ValueError, match=r"this robot has no channels \['robot_command'\]; its channels are \['robot_command.left', "
    ):
        wire_values.check_channels(
            spec, {protocol.arm_channel(protocol.ROBOT_COMMAND, 'left'): {}, protocol.ROBOT_COMMAND: {}}
        )


def test_a_grip_channel_of_an_arm_with_no_grip_command_is_refused():
    with pytest.raises(
        ValueError, match=r"this robot has no channels \['target_grip'\]; its channels are \['robot_command'\]"
    ):
        wire_values.check_channels(load(ONE_ARM), {protocol.TARGET_GRIP: 1.0})


@pytest.mark.parametrize('command_type', [protocol.JOINT_DELTA, 'joint_velocity'])
def test_an_arm_command_of_a_type_that_the_kind_of_its_channel_does_not_take_is_refused(command_type):
    spec = load(ONE_ARM)
    for taken in (protocol.CARTESIAN, protocol.CARTESIAN_DELTA, protocol.JOINT_POS, protocol.HOLD):
        wire_values.check_channels(spec, {protocol.ROBOT_COMMAND: {protocol.COMMAND_TYPE: taken}})
    with pytest.raises(ValueError) as error:
        wire_values.check_channels(spec, {protocol.ROBOT_COMMAND: {protocol.COMMAND_TYPE: command_type}})

    assert str(error.value) == (
        'robot_command: the spec gives the kind pose, which takes cartesian, cartesian_delta or joint_pos commands, '
        f'not {command_type}'
    )


def test_each_arm_sends_its_five_fields_on_its_channels_as_float32_with_a_float_grip():
    left_q, right_q = np.array([0.1, 0.2, 0.3]), np.array([0.4, 0.5, 0.6])
    quat = np.array([0.0, 1.0, 0.0, 0.0])
    readings = {
        'left': wire_values.ArmReading(left_q, -left_q, [0.4, 0.2, 0.5], quat, 0.5),
        'right': wire_values.ArmReading(right_q, -right_q, [0.1, 0.0, 0.3], quat, 0.25),
    }

    fields = wire_values.arm_fields(load(FAKE), readings)

    assert set(fields) == {
        protocol.arm_channel(field, arm)
        for arm in ('left', 'right')
        for field in (
            protocol.OBS_JOINT_POS,
            protocol.OBS_JOINT_VEL,
            protocol.OBS_EEF_POS,
            protocol.OBS_EEF_QUAT,
            protocol.OBS_GRIP,
        )
    }
    np.testing.assert_allclose(fields[protocol.arm_channel(protocol.OBS_EEF_POS, 'left')], [0.4, 0.2, 0.5])
    np.testing.assert_allclose(fields[protocol.arm_channel(protocol.OBS_JOINT_VEL, 'right')], -right_q)
    assert (
        fields[protocol.arm_channel(protocol.OBS_EEF_POS, 'left')].dtype
        == fields[protocol.arm_channel(protocol.OBS_JOINT_POS, 'right')].dtype
        == fields[protocol.arm_channel(protocol.OBS_EEF_QUAT, 'left')].dtype
    )
    assert fields[protocol.arm_channel(protocol.OBS_EEF_POS, 'left')].dtype == np.float32
    np.testing.assert_array_equal(fields[protocol.arm_channel(protocol.OBS_EEF_QUAT, 'right')], quat)
    assert (
        type(fields[protocol.arm_channel(protocol.OBS_GRIP, 'left')]) is float
        and fields[protocol.arm_channel(protocol.OBS_GRIP, 'left')] == 0.5
    )


def test_an_arm_with_no_grip_command_has_no_grip_field_also_when_it_reads_a_grip_and_one_arm_uses_the_bare_channels():
    reading = wire_values.ArmReading(np.zeros(3), np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0]), 0.5)

    fields = wire_values.arm_fields(load(ONE_ARM), {'main': reading})

    assert set(fields) == {protocol.OBS_JOINT_POS, protocol.OBS_JOINT_VEL, protocol.OBS_EEF_POS, protocol.OBS_EEF_QUAT}


def test_an_arm_with_a_grip_command_and_a_reading_with_no_grip_is_refused():
    reading = wire_values.ArmReading(np.zeros(3), np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0]), None)

    with pytest.raises(ValueError, match="the arm 'left' has a grip command, but its reading has no grip"):
        wire_values.arm_fields(load(FAKE), {'left': reading, 'right': reading})


def test_a_camera_set_names_the_cameras_that_the_server_renders():
    spec = load(ONE_ARM_WITH_CAMERAS)

    assert list(wire_values.cameras(spec, 'top')) == ['top_cam']
    assert list(wire_values.cameras(spec, None)) == ['top_cam', 'wrist_cam']
    with pytest.raises(ValueError, match=r"the spec has the camera sets \['top'\], not 'wrists'"):
        wire_values.cameras(spec, 'wrists')


def test_a_camera_on_a_fixed_link_is_fixed_and_a_camera_on_a_link_of_the_arm_is_not():
    spec = load(ONE_ARM_WITH_CAMERAS)

    assert wire_values.fixed_cameras(spec, ENGINE, None, STAND) == [keys.EXTERIOR_IMAGE]
    assert wire_values.fixed_cameras(spec, ENGINE, None, frozenset()) == []
    # The fake two-arm spec puts top_cam on root for each engine, and the wrist camera on a link with another name.
    assert wire_values.fixed_cameras(load(FAKE), 'mujoco', None, {'root'}) == [keys.EXTERIOR_IMAGE]


def test_each_camera_can_send_its_depth_each_step_and_only_a_moving_camera_its_pose():
    spec = load(ONE_ARM_WITH_CAMERAS)

    assert wire_values.camera_extras(spec, ENGINE, None, STAND) == [
        keys.EXTERIOR_IMAGE + protocol.DEPTH_SUFFIX,
        keys.WRIST_IMAGE + protocol.DEPTH_SUFFIX,
        keys.WRIST_IMAGE + protocol.POSE_SUFFIX,
    ]
    assert wire_values.camera_extras(spec, ENGINE, 'top', STAND) == [keys.EXTERIOR_IMAGE + protocol.DEPTH_SUFFIX]


def test_an_extra_that_the_cameras_do_not_send_each_step_names_the_set_and_the_extras_that_they_send():
    spec = load(ONE_ARM_WITH_CAMERAS)

    wire_values.check_extras(
        spec,
        ENGINE,
        None,
        STAND,
        [keys.EXTERIOR_IMAGE + protocol.DEPTH_SUFFIX, keys.WRIST_IMAGE + protocol.POSE_SUFFIX],
    )
    with pytest.raises(
        ValueError, match=r"the camera set 'top' of fake.one_arm_with_cameras sends no \['image.wrist.dep"
    ):
        wire_values.check_extras(spec, ENGINE, 'top', STAND, [keys.WRIST_IMAGE + protocol.DEPTH_SUFFIX])
    with pytest.raises(ValueError, match=r"every camera of fake.one_arm_with_cameras sends no \['image.top.pose'\]"):
        wire_values.check_extras(spec, ENGINE, None, STAND, ['image.top.pose'])


@pytest.mark.parametrize(
    'extra', [keys.EXTERIOR_IMAGE + protocol.INTRINSICS_SUFFIX, keys.EXTERIOR_IMAGE + protocol.POSE_SUFFIX]
)
def test_the_intrinsics_and_the_pose_of_a_fixed_camera_are_no_extras_of_a_step(extra):
    with pytest.raises(ValueError, match=r'each step, and robot_meta holds the intrinsics of each camera and the pose'):
        wire_values.check_extras(load(ONE_ARM_WITH_CAMERAS), ENGINE, None, STAND, [extra])


def test_a_camera_pose_turns_the_spec_axes_to_the_wire_axes_at_its_position():
    turn = geom.Rotation.from_rotation_matrix([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 90 deg about z

    pose = wire_values.camera_pose(turn.as_quat, [0.3, 0.0, 1.2])

    assert pose.dtype == np.float64
    assert pose.shape == (7,)
    sent = geom.Transform3D.from_vector(pose, geom.Rotation.Representation.QUAT)
    np.testing.assert_allclose(sent.translation, [0.3, 0.0, 1.2])
    np.testing.assert_allclose(sent.rotation.as_rotation_matrix, turn.as_rotation_matrix @ np.diag([1.0, -1.0, -1.0]))


def test_a_depth_is_in_millimetres_with_0_where_the_camera_sees_no_surface():
    depth_m = np.array([[0.5, 1.2344, 19.0], [np.inf, np.nan, 0.0], [20.0, 25.0, 66.0]], dtype=np.float32)

    depth = wire_values.depth_mm(depth_m, far_m=20.0)

    assert depth.dtype == np.uint16
    # Not finite, not above 0, at or past the far plane, or past the range of uint16: 0.
    np.testing.assert_array_equal(depth, [[500, 1234, 19000], [0, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(wire_values.depth_mm([[70.0, 65.0]], far_m=100.0), [[0, 65000]])


def test_robot_meta_gives_the_mount_of_each_arm_in_the_rigs_world_frame():
    assert wire_values.robot_meta(load(FAKE), None)[protocol.MOUNTS] == {
        'robot_state.left.q': [0.3, 0.3, 0.2],
        'robot_state.right.q': [0.3, -0.3, 0.2],
    }
    assert wire_values.robot_meta(load(ONE_ARM_WITH_CAMERAS), None)[protocol.MOUNTS] == {keys.JOINTS: [0.3, 0.0, 0.22]}


def test_robot_meta_gives_the_intrinsics_of_each_camera_of_the_camera_set_as_the_spec_gives_them():
    spec = load(ONE_ARM_WITH_CAMERAS)

    every = wire_values.robot_meta(spec, None)
    top = wire_values.robot_meta(spec, 'top')

    assert set(every) == {
        protocol.MOUNTS,
        keys.EXTERIOR_IMAGE + protocol.INTRINSICS_SUFFIX,
        keys.WRIST_IMAGE + protocol.INTRINSICS_SUFFIX,
    }
    assert (
        every[keys.WRIST_IMAGE + protocol.INTRINSICS_SUFFIX]
        == Intrinsics(fx=20.0, fy=20.0, cx=15.5, cy=11.5).model_dump()
    )
    assert set(top) == {protocol.MOUNTS, keys.EXTERIOR_IMAGE + protocol.INTRINSICS_SUFFIX}


_POSE = protocol.object_key('banana', protocol.GT_STATE_POSE)
_CONTACT = protocol.object_key('banana', protocol.GT_STATE_GRIPPER_CONTACT)
_PROGRESS = f'.{protocol.GT_STATE_PROGRESS}.0.banana.0.object_grabbed'
_GT_STATE = {_POSE: np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), _CONTACT: True, _PROGRESS: True}


def test_the_gt_state_names_restate_the_layout_that_a_labeler_reads():
    assert protocol.GT_STATE == GT_STATE_SIGNAL
    assert protocol.GT_STATE_OBJECTS == GT_STATE_OBJECTS
    assert protocol.GT_STATE_POSE == GT_STATE_POSE
    assert protocol.GT_STATE_GRIPPER_CONTACT == GT_STATE_GRIPPER_CONTACT
    assert protocol.GT_STATE_PROGRESS == GT_STATE_PROGRESS
    recorded = dict(expand_suffixed(GT_STATE_SIGNAL, _GT_STATE))
    assert f'{GT_STATE_SIGNAL}.{GT_STATE_OBJECTS}.banana.{GT_STATE_POSE}' in recorded


def test_a_gt_state_with_a_pose_and_a_contact_for_each_object_and_a_bool_progress_has_no_problems():
    assert wire_values.gt_state_problems(_GT_STATE, ['banana'], reset=False) == []
    assert wire_values.gt_state_problems({**_GT_STATE, _CONTACT: False, _PROGRESS: False}, ['banana'], reset=True) == []


@pytest.mark.parametrize(
    ('edit', 'objects', 'problem'),
    [
        ({_POSE: np.zeros(7, dtype=np.float64)}, ['banana'], 'banana: the pose is'),
        ({_POSE: np.zeros(3, dtype=np.float32)}, ['banana'], 'banana: the pose is'),
        ({_POSE: np.zeros(7, dtype=np.float32)}, ['banana'], 'banana: the quaternion'),
        ({_CONTACT: np.bool_(True)}, ['banana'], 'banana: the gripper contact is'),
        ({_PROGRESS: 1}, ['banana'], f'{_PROGRESS}: the progress is'),
        ({'.velocity.banana': True}, ['banana'], '.velocity.banana is not the key of an object or of a progress'),
        ({}, ['banana', 'apple'], 'apple: no pose'),
        ({_POSE.replace('banana', 'apple'): _GT_STATE[_POSE]}, ['banana', 'apple'], 'apple: no gripper contact'),
        ({}, [], f'{_POSE} is not the key of an object or of a progress'),
    ],
    ids=[
        'float64 pose',
        'short pose',
        'no unit quaternion',
        'numpy bool',
        'int progress',
        'other key',
        'absent',
        'absent contact',
        'extra',
    ],
)
def test_gt_state_problems_name_each_value_that_breaks_the_layout(edit, objects, problem):
    problems = wire_values.gt_state_problems({**_GT_STATE, **edit}, objects, reset=False)

    assert any(found.startswith(problem) for found in problems), problems


def test_on_the_frame_of_a_reset_a_contact_or_a_done_progress_is_a_problem():
    assert wire_values.gt_state_problems(_GT_STATE, ['banana'], reset=True) == [
        'banana touches the gripper on the frame of a reset',
        f'{_PROGRESS} is done on the frame of a reset',
    ]
