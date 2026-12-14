import numpy as np
import pytest

from positronic import keys
from positronic.cfg import codecs as cfg_codecs
from positronic.drivers.roboarm.command import PositionControl
from positronic.policy.codecs import ACTION, EndCommand, SetControlMode, StateObservationCodec
from positronic.policy.codecs.action import (
    AbsoluteJointsAction,
    AbsolutePositionAction,
    CartesianDeltaAction,
    JointDeltaAction,
    JointPositionAction,
)
from positronic.policy.keys import CALL, END, RESERVED_FIELDS

POSE = np.array([0.1, -0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 0.5])


def _action():
    return AbsolutePositionAction(tgt_ee_pose_key='pose', tgt_grip_key='grip')


@pytest.mark.parametrize(
    'codec',
    [
        _action() & EndCommand(),
        StateObservationCodec(state={}) & _action() & EndCommand(),
        (SetControlMode(PositionControl()) | _action()) & EndCommand(),
    ],
    ids=['action', 'observation_and_action', 'control_mode_then_action'],
)
def test_end_command_in_parallel_with_the_action_codec_carries_end_beside_the_commands(codec):
    plain, ending = codec.decode([{ACTION: POSE}, {ACTION: POSE, END: 'complete'}])
    assert END not in plain and keys.ROBOT_COMMAND in plain
    assert ending[END] == 'complete' and keys.ROBOT_COMMAND in ending


def test_an_action_codec_alone_drops_end():
    assert END not in _action().decode([{ACTION: POSE, END: 'complete'}])[0]


def test_end_command_maps_the_named_model_field_and_passes_nothing_else():
    assert EndCommand('done').decode([{ACTION: POSE, 'done': 'give_up'}, {ACTION: POSE}]) == [{END: 'give_up'}, {}]


def test_an_element_with_only_end_finishes_without_a_motion_command():
    codec = _action() & EndCommand()
    ending = [{END: 'complete'}]
    assert codec.decode(ending) == ending
    assert codec.wrap(lambda obs: ending)({}) == ending


@pytest.mark.parametrize('field', sorted(RESERVED_FIELDS))
def test_an_element_with_only_a_reserved_field_decodes_to_no_motion_command(field):
    assert _action().decode([{field: 'value'}]) == [{}]


@pytest.mark.parametrize(
    'codec',
    [
        JointPositionAction('joints', 'grip'),
        CartesianDeltaAction(),
        _action(),
        AbsoluteJointsAction(),
        JointDeltaAction(),
    ],
    ids=['joint_position', 'cartesian_delta', 'absolute_position', 'absolute_joints', 'joint_delta'],
)
def test_an_element_with_only_a_call_tag_decodes_to_no_motion_command(codec):
    assert codec.decode([{CALL: 'x#1'}]) == [{}]


def test_end_command_composes_with_the_configured_server_codec():
    configured = cfg_codecs.compose_data.override(obs=cfg_codecs.eepose_obs, action=cfg_codecs.absolute_pos_action)
    codec = configured.instantiate()
    [element] = (codec & EndCommand()).decode([{ACTION: POSE, END: 'complete'}])
    assert element[END] == 'complete' and keys.ROBOT_COMMAND in element
