"""One arm's wire command as absolute joint targets, checked without any benchmark runtime."""

from typing import Any

import numpy as np
import pytest

from positronic.simulator.env_server import arm_action, protocol

_JOINTS = 7


def _measured_eef():
    return np.zeros(3), np.eye(3)


def _action(command, current, *, ik=lambda _pos, _rot: np.zeros(_JOINTS), read_eef=_measured_eef) -> np.ndarray:
    target = arm_action.arm_targets(command, current, ik=ik, read_eef=read_eef)
    assert target.refusal is None
    return target.q


def test_wire_command_joint_pos_passthrough():
    current = np.arange(_JOINTS, dtype=np.float32)
    q = np.full(_JOINTS, 0.3, dtype=np.float32)
    out = _action({protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: q}, current)
    assert out.dtype == np.float32 and out.shape == (_JOINTS,)
    assert np.array_equal(out, q)


def test_wire_command_joint_delta_adds_to_measured():
    current = np.arange(_JOINTS, dtype=np.float32)
    dq = np.full(_JOINTS, 0.1, dtype=np.float32)
    out = _action({protocol.COMMAND_TYPE: protocol.JOINT_DELTA, protocol.COMMAND_JOINT_DELTA: dq}, current)
    assert np.allclose(out, current + dq)


def test_wire_command_hold_recommands_measured():
    current = np.linspace(-1.0, 1.0, _JOINTS, dtype=np.float32)
    out = _action({protocol.COMMAND_TYPE: protocol.HOLD}, current)
    assert np.array_equal(out, current)


def test_unpack_wire_pose_round_trips_translation_and_rotation():
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # +90 deg about z
    pos, out = arm_action.unpack_wire_pose(np.concatenate([[1.0, 2.0, 3.0], rot.reshape(-1)]))
    assert np.array_equal(pos, [1.0, 2.0, 3.0])
    assert np.array_equal(out, rot)


def test_unpack_wire_pose_rejects_wrong_width():
    with pytest.raises(ValueError):
        arm_action.unpack_wire_pose(np.zeros(7))


def test_compose_reference_delta_adds_translation_and_left_multiplies_rotation():
    cur_rot = np.eye(3)
    delta_rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    pos, rot = arm_action.compose_reference_delta([1.0, 0.0, 0.0], cur_rot, [0.0, 2.0, 0.0], delta_rot)
    assert np.allclose(pos, [1.0, 2.0, 0.0])
    assert np.allclose(rot, delta_rot)


def test_cartesian_command_resolves_through_the_supplied_ik():
    solved = np.arange(_JOINTS, dtype=np.float64)
    seen = {}

    def ik(pos, rot):
        seen['pos'], seen['rot'] = pos, rot
        return solved

    rot = np.eye(3)
    cmd = {
        protocol.COMMAND_TYPE: protocol.CARTESIAN,
        protocol.COMMAND_POSE: np.concatenate([[0.4, 0.1, 0.3], rot.reshape(-1)]),
    }
    out = _action(cmd, np.zeros(_JOINTS), ik=ik)
    assert out.dtype == np.float32 and np.allclose(out, solved)
    assert np.allclose(seen['pos'], [0.4, 0.1, 0.3]) and np.allclose(seen['rot'], rot)


def test_cartesian_delta_composes_onto_the_measured_eef_before_solving():
    seen = {}

    def ik(pos, rot):
        seen['pos'], seen['rot'] = pos, rot
        return np.zeros(_JOINTS)

    cmd = {
        protocol.COMMAND_TYPE: protocol.CARTESIAN_DELTA,
        protocol.COMMAND_DELTA: np.concatenate([[0.0, 0.1, 0.0], np.eye(3).reshape(-1)]),
    }
    _action(cmd, np.zeros(_JOINTS), ik=ik, read_eef=lambda: (np.array([0.5, 0.0, 0.2]), np.eye(3)))
    assert np.allclose(seen['pos'], [0.5, 0.1, 0.2])


def test_unknown_command_names_the_canonical_contract():
    with pytest.raises(ValueError, match='cartesian'):
        _action({protocol.COMMAND_TYPE: 'wrench'}, np.zeros(_JOINTS))


_POSE = np.concatenate([np.zeros(3), np.eye(3).reshape(-1)])

_WELL_FORMED = {
    protocol.JOINT_POS: {protocol.COMMAND_JOINT_POS: np.zeros(_JOINTS)},
    protocol.JOINT_DELTA: {protocol.COMMAND_JOINT_DELTA: np.zeros(_JOINTS)},
    protocol.HOLD: {},
    protocol.CARTESIAN: {protocol.COMMAND_POSE: _POSE},
    protocol.CARTESIAN_DELTA: {protocol.COMMAND_DELTA: _POSE},
}


@pytest.mark.parametrize('command_type', protocol.CANONICAL_COMMAND_TYPES)
def test_every_canonical_command_type_converts_to_joint_targets(command_type):
    payload = _WELL_FORMED[command_type]

    target = _action(
        {protocol.COMMAND_TYPE: command_type, **payload},
        np.zeros(_JOINTS),
        ik=lambda _pos, _rot: np.zeros(_JOINTS),
        read_eef=_measured_eef if command_type == protocol.CARTESIAN_DELTA else lambda: pytest.fail('read the eef'),
    )

    assert target.shape == (_JOINTS,)


@pytest.mark.parametrize(
    ('command', 'refusal'),
    [
        (
            {protocol.COMMAND_TYPE: protocol.JOINT_DELTA, protocol.COMMAND_JOINT_DELTA: np.zeros(_JOINTS + 1)},
            f'width {_JOINTS + 1} for {_JOINTS} joints',
        ),
        (
            {protocol.COMMAND_TYPE: protocol.JOINT_DELTA, protocol.COMMAND_JOINT_DELTA: np.zeros(1)},
            f'width 1 for {_JOINTS} joints',
        ),
        (
            {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: np.zeros(_JOINTS - 1)},
            f'width {_JOINTS - 1} for {_JOINTS} joints',
        ),
        (
            {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: np.full(_JOINTS, np.nan)},
            'not finite',
        ),
        ({protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: _POSE}, 'no IK solution'),
        ({protocol.COMMAND_TYPE: protocol.CARTESIAN_DELTA, protocol.COMMAND_DELTA: _POSE}, 'no IK solution'),
        ({protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: np.full(12, np.nan)}, 'not finite'),
        ({protocol.COMMAND_TYPE: protocol.CARTESIAN_DELTA, protocol.COMMAND_DELTA: np.full(12, np.inf)}, 'not finite'),
    ],
    ids=[
        'delta too wide',
        'delta too narrow',
        'target too narrow',
        'target not finite',
        'pose with no IK solution',
        'pose delta with no IK solution',
        'pose not finite',
        'pose delta not finite',
    ],
)
def test_a_command_the_env_refuses_holds_the_measured_joints_and_gives_the_reason(command, refusal):
    measured = np.arange(_JOINTS, dtype=np.float32)

    target = arm_action.arm_targets(command, measured, ik=lambda *_: None, read_eef=_measured_eef)

    np.testing.assert_array_equal(target.q, measured)
    assert refusal in target.refusal


def test_a_command_the_env_accepts_passes_through_with_no_refusal():
    q = np.full(_JOINTS, 0.3, dtype=np.float32)
    command = {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: q}

    target = arm_action.arm_targets(command, np.zeros(_JOINTS), ik=lambda *_: None, read_eef=_measured_eef)

    np.testing.assert_array_equal(target.q, q)
    assert target.refusal is None


def test_pose_target_gives_the_pose_of_a_cartesian_command_and_the_composed_pose_of_a_delta():
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # +90 deg about z
    wire = np.concatenate([[0.0, 0.1, 0.0], turn.reshape(-1)])
    measured = (np.array([0.5, 0.0, 0.2]), np.eye(3))

    pose = arm_action.pose_target(
        {protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: wire}, _measured_eef
    )
    delta = arm_action.pose_target(
        {protocol.COMMAND_TYPE: protocol.CARTESIAN_DELTA, protocol.COMMAND_DELTA: wire}, lambda: measured
    )

    np.testing.assert_allclose(pose[0], [0.0, 0.1, 0.0])
    np.testing.assert_allclose(pose[1], turn)
    np.testing.assert_allclose(delta[0], [0.5, 0.1, 0.2])
    np.testing.assert_allclose(delta[1], turn)


def test_pose_target_refuses_a_pose_that_is_not_finite():
    command = {protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: np.full(12, np.nan)}

    with pytest.raises(arm_action.Refused, match='not finite'):
        arm_action.pose_target(command, _measured_eef)


def test_pose_target_rejects_a_joint_command():
    command = {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: np.zeros(_JOINTS)}

    with pytest.raises(ValueError, match='not a Cartesian command type'):
        arm_action.pose_target(command, _measured_eef)


@pytest.mark.parametrize('command_type', protocol.CANONICAL_COMMAND_TYPES)
def test_an_env_refuses_no_well_formed_command(command_type: str):
    assert arm_action.refusal({protocol.COMMAND_TYPE: command_type, **_WELL_FORMED[command_type]}, _JOINTS) is None


@pytest.mark.parametrize(
    'command',
    [
        {protocol.COMMAND_TYPE: protocol.JOINT_DELTA, protocol.COMMAND_JOINT_DELTA: np.zeros(1)},
        {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: np.zeros(_JOINTS + 1)},
        {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: np.full(_JOINTS, np.nan)},
        {protocol.COMMAND_TYPE: protocol.JOINT_DELTA, protocol.COMMAND_JOINT_DELTA: np.full(_JOINTS, np.inf)},
        {protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: np.full(12, np.nan)},
        {protocol.COMMAND_TYPE: protocol.CARTESIAN_DELTA, protocol.COMMAND_DELTA: np.full(12, np.inf)},
    ],
    ids=[
        'delta too narrow',
        'target too wide',
        'target not finite',
        'delta not finite',
        'pose not finite',
        'pose delta not finite',
    ],
)
def test_an_env_that_drives_its_own_controller_refuses_what_the_joint_target_envs_refuse(command: dict[str, Any]):
    """LIBERO maps a command to its controller with no joint targets, and refuses the commands that ``arm_targets``
    refuses."""
    reason = arm_action.refusal(command, _JOINTS)

    assert reason is not None
    assert (
        reason == arm_action.arm_targets(command, np.zeros(_JOINTS), ik=lambda *_: None, read_eef=_measured_eef).refusal
    )


@pytest.mark.parametrize('grip', [0.0, 0.4, 1.0])
def test_an_env_applies_a_finite_wire_grip(grip: float):
    assert arm_action.applied_grip(np.float32(grip), 0.7) == pytest.approx(grip)


@pytest.mark.parametrize('grip', [np.nan, np.inf, -np.inf])
def test_an_arm_keeps_its_last_grip_on_a_wire_grip_that_is_not_finite(grip: float):
    assert arm_action.applied_grip(grip, 0.7) == 0.7
