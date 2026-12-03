import numpy as np
import pytest

from positronic import geom
from positronic.drivers.roboarm.command import CartesianDelta, CartesianPosition, JointDelta, JointPosition
from positronic.keys import ROBOT_COMMAND, TARGET_GRIP
from positronic.policy.blend import mix

LEFT = f'{ROBOT_COMMAND}.left'


def joints(*positions: float) -> JointPosition:
    return JointPosition(np.array(positions))


def test_the_weights_zero_and_one_give_one_child_s_commands_whole():
    base = {ROBOT_COMMAND: joints(0.0, 0.0), TARGET_GRIP: 1.0}
    manager = {ROBOT_COMMAND: joints(1.0, 2.0), LEFT: joints(3.0)}

    assert mix(base, manager, 0.0) == base
    assert mix(base, manager, 1.0) == manager


def test_a_channel_that_both_send_mixes_by_the_manager_weight():
    base = {ROBOT_COMMAND: joints(0.0, 0.0), TARGET_GRIP: 0.0}
    manager = {ROBOT_COMMAND: joints(1.0, 2.0), TARGET_GRIP: 1.0}

    commands = mix(base, manager, 0.25)

    np.testing.assert_allclose(commands[ROBOT_COMMAND].positions, [0.25, 0.5])
    assert commands[TARGET_GRIP] == pytest.approx(0.25)


def test_a_pose_mixes_its_position_on_a_line_and_its_rotation_on_the_shortest_arc():
    base = {ROBOT_COMMAND: CartesianPosition(geom.Transform3D(translation=np.zeros(3)))}
    turned = geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.pi / 2]))
    manager = {ROBOT_COMMAND: CartesianPosition(geom.Transform3D(np.array([0.0, 0.4, 0.0]), turned))}

    pose = mix(base, manager, 0.5)[ROBOT_COMMAND].pose

    np.testing.assert_allclose(pose.translation, [0.0, 0.2, 0.0], atol=1e-12)
    np.testing.assert_allclose(pose.rotation.as_rotvec, [0.0, 0.0, np.pi / 4], atol=1e-12)


def test_between_the_ends_a_channel_that_one_child_sends_keeps_its_command():
    base = {ROBOT_COMMAND: joints(0.0), TARGET_GRIP: 1.0}
    manager = {ROBOT_COMMAND: joints(1.0), LEFT: joints(3.0)}

    commands = mix(base, manager, 0.5)

    assert commands[TARGET_GRIP] == 1.0
    assert commands[LEFT] == manager[LEFT]


@pytest.mark.parametrize('weight', [0.0, 0.5, 1.0])
@pytest.mark.parametrize(
    'delta', [JointDelta(np.array([0.1])), CartesianDelta(geom.Transform3D(translation=np.array([0.0, 0.0, 0.1])))]
)
def test_a_delta_is_refused_at_each_weight(delta, weight):
    with pytest.raises(ValueError, match='delta'):
        mix({ROBOT_COMMAND: joints(0.0)}, {ROBOT_COMMAND: joints(0.0), LEFT: delta}, weight)


@pytest.mark.parametrize('weight', [0.0, 0.5, 1.0])
def test_two_command_types_on_one_channel_are_refused_at_each_weight(weight):
    base = {ROBOT_COMMAND: joints(0.0)}
    manager = {ROBOT_COMMAND: CartesianPosition(geom.Transform3D.identity)}

    with pytest.raises(ValueError, match='two command types'):
        mix(base, manager, weight)


@pytest.mark.parametrize('weight', [-0.1, 1.1])
def test_a_weight_outside_zero_to_one_is_refused(weight):
    with pytest.raises(ValueError, match='not in'):
        mix({}, {}, weight)
