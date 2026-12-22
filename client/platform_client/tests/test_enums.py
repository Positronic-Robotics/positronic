"""The persisted enum values are pinned.

The platform stores these integers, so this test is the ratchet: adding a member is expected and
updates the map below; changing or reusing a value silently re-reads every existing row as
something else, and that is what must fail. A value moves only beside the migration that moves the
rows it is stored in.
"""

from __future__ import annotations

from enum import IntEnum

import pytest
from platform_client.enums import (
    TERMINAL_STATUSES,
    BillingMode,
    BillingRole,
    BillingState,
    BoardVisibility,
    CameraVantage,
    EndpointKind,
    ErrorCode,
    Executor,
    KeyStatus,
    OnExhausted,
    Placement,
    QuotaSubject,
    ReasonCode,
    RequestType,
    RigShape,
    StartPose,
    SubmissionStatus,
    TeleopOperator,
    Wire,
)
from positronic_evals.slug import members_by_slug
from positronic_wire import registry

ERROR_CODE_VALUES = {
    'INVALID': 0,
    'bad_request': 1,
    'unauthorized': 2,
    'forbidden': 3,
    'not_found': 4,
    'quota_exceeded': 5,
    'transaction_conflict': 6,
    'registry_unreachable': 7,
    'upstream_unavailable': 8,
    'eval_unavailable': 9,
    'internal_error': 10,
    'insufficient_credits': 11,
}

REASON_CODE_VALUES = {
    'INVALID': 0,
    'image_unpullable': 1,
    'image_too_large': 2,
    'invalid_flags': 3,
    'policy_setup_crash': 4,
    'policy_inference_crash': 5,
    'policy_oom': 6,
    'latency_budget_exceeded': 7,
    'wall_clock_exceeded': 8,
    'internal_error': 9,
    'quota_exceeded': 10,
    'provision_wedged': 11,
    'runner_unresponsive': 12,
    'not_runnable': 13,
    'not_served': 14,
}

SUBMISSION_STATUS_VALUES = {
    'INVALID': 0,
    'pending': 1,
    'running': 2,
    'finished': 3,
    'errored': 4,
    'cancelled': 5,
    'blocked': 6,
}

KEY_STATUS_VALUES = {'INVALID': 0, 'created': 1, 'existing': 2, 'rotated': 3}

ON_EXHAUSTED_VALUES = {'INVALID': 0, 'block': 1, 'meter': 2}

QUOTA_SUBJECT_VALUES = {'INVALID': 0, 'user': 1, 'tenant': 2}

BOARD_VISIBILITY_VALUES = {'INVALID': 0, 'public': 1, 'tenant': 2}

ENDPOINT_KIND_VALUES = {'INVALID': 0, 'remote': 1, 'served': 2, 'image': 3}

WIRE_VALUES = {
    'INVALID': 0,
    'websocket': 1,
    'websocket_tls': 2,
    'websocket_unix': 3,
    'grpc': 4,
    'grpc_tls': 5,
    'roboarena': 6,
    'modal_websocket_tls': 7,
}

PLACEMENT_VALUES = {'INVALID': 0, 'left': 1, 'right': 2, 'random': 3, 'none': 4}

CAMERA_VANTAGE_VALUES = {'INVALID': 0, 'droid': 1, 'phail': 2}

REQUEST_TYPE_VALUES = {'INVALID': 0, 'nebius_competition': 1, 'private_eval': 2}

EXECUTOR_VALUES = {'INVALID': 0, 'sim': 1, 'rig': 2}

RIG_SHAPE_VALUES = {
    'INVALID': 0,
    'franka': 1,
    'yam': 2,
    'molmospaces': 4,
    'robolab': 5,
    'abc': 6,
    'trossen': 7,
    'yam_d405': 8,
}

START_POSE_VALUES = {
    'INVALID': 0,
    'nominal': 1,
    'droid_reset': 2,
    'abc_init': 3,
    'yam_near_raised': 4,
    'yam_far_low': 5,
    'yam_near_high': 6,
    'yam_mid_low': 7,
    'yam_far_raised': 8,
    'trossen_staged': 9,
}

TELEOP_OPERATOR_VALUES = {'INVALID': 0, 'rig_operator': 1, 'remote': 2}

PERSISTED_ENUMS: list[tuple[type[IntEnum], dict[str, int]]] = [
    (BillingMode, {'INVALID': 0, 'packaged': 1, 'pay_as_you_go': 2}),
    (BillingRole, {'INVALID': 0, 'none': 1, 'spender': 2}),
    (BillingState, {'INVALID': 0, 'held': 1, 'settled': 2, 'review': 3}),
    (ErrorCode, ERROR_CODE_VALUES),
    (ReasonCode, REASON_CODE_VALUES),
    (SubmissionStatus, SUBMISSION_STATUS_VALUES),
    (KeyStatus, KEY_STATUS_VALUES),
    (OnExhausted, ON_EXHAUSTED_VALUES),
    (QuotaSubject, QUOTA_SUBJECT_VALUES),
    (BoardVisibility, BOARD_VISIBILITY_VALUES),
    (EndpointKind, ENDPOINT_KIND_VALUES),
    (Wire, WIRE_VALUES),
    (Placement, PLACEMENT_VALUES),
    (CameraVantage, CAMERA_VANTAGE_VALUES),
    (RequestType, REQUEST_TYPE_VALUES),
    (Executor, EXECUTOR_VALUES),
    (RigShape, RIG_SHAPE_VALUES),
    (StartPose, START_POSE_VALUES),
    (TeleopOperator, TELEOP_OPERATOR_VALUES),
]


@pytest.mark.parametrize(('enum_cls', 'expected'), PERSISTED_ENUMS, ids=lambda p: getattr(p, '__name__', ''))
def test_the_name_to_value_mapping_is_pinned(enum_cls: type[IntEnum], expected: dict[str, int]):
    assert {m.name: m.value for m in enum_cls} == expected


@pytest.mark.parametrize(('enum_cls', 'expected'), PERSISTED_ENUMS, ids=lambda p: getattr(p, '__name__', ''))
def test_zero_is_the_unset_sentinel(enum_cls: type[IntEnum], expected: dict[str, int]):
    assert enum_cls(0).name == 'INVALID'


@pytest.mark.parametrize(('enum_cls', 'expected'), PERSISTED_ENUMS, ids=lambda p: getattr(p, '__name__', ''))
def test_no_value_is_reused(enum_cls: type[IntEnum], expected: dict[str, int]):
    assert len(set(expected.values())) == len(expected)


def test_every_status_is_terminal_or_still_in_flight():
    # `blocked` is in flight too: it is undecided, and a later report moves it on. Naming the
    # in-flight ones here fails when a status arrives that belongs to neither camp.
    in_flight = {SubmissionStatus.pending, SubmissionStatus.running, SubmissionStatus.blocked}
    assert in_flight & TERMINAL_STATUSES == frozenset()
    assert in_flight | TERMINAL_STATUSES == set(SubmissionStatus) - {SubmissionStatus.INVALID}


def test_the_platform_only_states_are_absent():
    """A state no caller is shown is the platform's own, and it keeps those in a field of its own."""
    assert {m.name for m in SubmissionStatus}.isdisjoint({'submitting', 'mirroring'})


def test_the_wires_a_record_names_are_the_wires_the_registry_dials():
    # A name the client takes and the registry lacks is a record no dial can open, and a registry wire
    # the client lacks is one no record can name.
    assert set(members_by_slug(Wire)) == set(registry.CLIENT_WIRES)


def test_billing_modes_keep_the_stored_numbers_and_publish_unambiguous_names():
    assert BillingMode(1) is BillingMode.packaged
    assert BillingMode(2) is BillingMode.pay_as_you_go
    assert members_by_slug(BillingMode) == {
        'packaged': BillingMode.packaged,
        'pay_as_you_go': BillingMode.pay_as_you_go,
    }


def test_rig_shapes_keep_their_stored_numbers_and_leave_the_retired_number_unread():
    assert RigShape(1) is RigShape.franka
    assert RigShape(2) is RigShape.yam
    with pytest.raises(ValueError, match='3 is not a valid RigShape'):
        RigShape(3)
    assert set(members_by_slug(RigShape)) == {'franka', 'yam', 'molmospaces', 'robolab', 'abc', 'trossen', 'yam_d405'}


def test_a_real_robot_is_every_rig_shape_but_a_simulator_and_the_unread_shape():
    assert {shape for shape in RigShape if shape.is_real_robot} == {
        RigShape.franka,
        RigShape.yam,
        RigShape.trossen,
        RigShape.yam_d405,
    }


def test_the_d405_yam_has_the_arms_of_the_yam_and_each_other_shape_its_own():
    assert RigShape.yam_d405.arms is RigShape.yam
    assert {shape: shape.arms for shape in RigShape if shape is not RigShape.yam_d405} == {
        shape: shape for shape in RigShape if shape is not RigShape.yam_d405
    }
