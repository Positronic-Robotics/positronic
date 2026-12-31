"""The closed sets a caller sees: error codes, terminal reason codes, submission and key status.

`INVALID = 0` is the unset/parse-failure sentinel. The wire form is the slug
(`positronic_evals.slug`). `RigShape` is the one open set: the platform adds to it with no client release.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum, unique
from typing import ClassVar, get_type_hints

from positronic_evals.slug import Name


@unique
class ErrorCode(IntEnum):
    """The `code` in an error envelope — the outcome of a REQUEST.

    A run that fails is reported through submission status plus a `ReasonCode`, never one of these.
    """

    INVALID = 0
    bad_request = 1
    unauthorized = 2
    forbidden = 3
    not_found = 4
    quota_exceeded = 5
    transaction_conflict = 6  # one transaction key, two different submissions
    registry_unreachable = 7  # retryable: no submission row, no quota event
    # Retryable 503: an upstream dependency (the identity provider, the orchestrator) timed out,
    # 5xx'd or rate-limited — distinct from a real auth failure, which is a 401.
    upstream_unavailable = 8
    # The eval exists but is not accepting submissions; one that does not exist is a not_found,
    # whose details carry the evals this platform does offer.
    eval_unavailable = 9
    internal_error = 10
    insufficient_credits = 11


@unique
class BillingMode(IntEnum):
    INVALID = 0
    packaged = 1
    pay_as_you_go = 2


@unique
class BillingRole(IntEnum):
    INVALID = 0
    none = 1
    spender = 2


@unique
class BillingState(IntEnum):
    INVALID = 0
    held = 1
    settled = 2
    review = 3


@unique
class ReasonCode(IntEnum):
    """Closed terminal-failure taxonomy for a submission.

    Split by fault: a platform fault refunds the caller's quota, a caller fault charges it.
    """

    INVALID = 0

    # caller faults (charged)
    image_unpullable = 1
    image_too_large = 2
    invalid_flags = 3
    policy_setup_crash = 4
    policy_inference_crash = 5
    policy_oom = 6
    latency_budget_exceeded = 7
    wall_clock_exceeded = 8
    # The platform refused the submission, and no machine runs it as it is written. Change the submission.
    not_runnable = 13

    # platform / provider faults (refunded)
    internal_error = 9
    quota_exceeded = 10
    provision_wedged = 11
    runner_unresponsive = 12
    # The platform refused the submission, because none of its machines serves it now. The same submission can
    # run when one does.
    not_served = 14

    @property
    def is_platform_fault(self) -> bool:
        """Whether the platform or its provider caused the failure. `INVALID`, an unread reason, is not."""
        return self in _PLATFORM_FAULT_REASONS


_PLATFORM_FAULT_REASONS = frozenset({
    ReasonCode.internal_error,
    ReasonCode.quota_exceeded,
    ReasonCode.provision_wedged,
    ReasonCode.runner_unresponsive,
    ReasonCode.not_served,
})


@unique
class SubmissionStatus(IntEnum):
    """The lifecycle a caller sees: pending -> running -> finished|errored|cancelled.

    `blocked` interrupts it at any point before an end state, and a later report moves it on.
    """

    INVALID = 0
    pending = 1
    running = 2
    finished = 3
    errored = 4
    cancelled = 5
    # It waits on what `reason` names, and a later report moves it on.
    blocked = 6


@unique
class KeyStatus(IntEnum):
    """What `users.register` did with the caller's API key.

    `existing` carries no key: the plaintext is unreconstructable, so a re-register without
    `rotate` returns none.
    """

    INVALID = 0
    created = 1
    existing = 2
    rotated = 3


@unique
class OnExhausted(IntEnum):
    """What a quota rule does once its limit is spent: refuse the request, or admit it and bill it."""

    INVALID = 0
    block = 1
    meter = 2


@unique
class QuotaSubject(IntEnum):
    """Whose allowance a quota rule draws on."""

    INVALID = 0
    user = 1
    tenant = 2


@unique
class BoardVisibility(IntEnum):
    """Who may read a board: anyone, or the members of the tenant that owns it."""

    INVALID = 0
    public = 1
    tenant = 2


# Decided and immutable.
TERMINAL_STATUSES: frozenset[SubmissionStatus] = frozenset({
    SubmissionStatus.finished,
    SubmissionStatus.errored,
    SubmissionStatus.cancelled,
})

# Decided, and there will never be a result to read. Derived, so a fourth terminal status joins it
# by being terminal rather than by every caller remembering to name it.
NO_RESULT_STATUSES: frozenset[SubmissionStatus] = TERMINAL_STATUSES - {SubmissionStatus.finished}


@unique
class RequestType(IntEnum):
    """Which rules, approvals and board a plan runs under. The executor follows from the plan content."""

    INVALID = 0
    nebius_competition = 1
    private_eval = 2


@unique
class Executor(IntEnum):
    """What runs a submission: the simulator or a lab rig."""

    INVALID = 0
    sim = 1
    rig = 2


class ListOrder(StrEnum):
    """The order of a list that the platform answers page by page."""

    oldest_first = 'oldest_first'
    newest_first = 'newest_first'


@unique
class EndpointKind(IntEnum):
    """Where a policy comes from: an address the caller provides (`remote`), a checkpoint the
    platform serves (`served`), or a container image the platform runs (`image`)."""

    INVALID = 0
    remote = 1
    served = 2
    image = 3


@unique
class Wire(IntEnum):
    """The transport a session with a policy runs over, by the name `positronic_wire.registry` gives it."""

    INVALID = 0
    websocket = 1
    websocket_tls = 2
    websocket_unix = 3
    grpc = 4
    grpc_tls = 5
    roboarena = 6
    modal_websocket_tls = 7


@unique
class Placement(IntEnum):
    """Which side of the rig a piece of the scene sits on.

    `random` draws a side once per plan; `none` states the piece is absent.
    """

    INVALID = 0
    left = 1
    right = 2
    random = 3
    none = 4


@unique
class CameraVantage(IntEnum):
    """How steeply the external camera looks down: each value names the dataset whose geometry the rig matches."""

    INVALID = 0
    droid = 1
    phail = 2


class RigShape(Name, described_as='a rig shape'):
    """The embodiment a rig plan runs on: a real robot or a simulator, as a validated `str`.

    The platform owns the list of rig shapes, so a name unknown to this client still reaches the server. The class
    names the shapes that this release knows, and each of these names always reads as its one constant.
    """

    __slots__ = ()

    franka: ClassVar[RigShape]
    yam: ClassVar[RigShape]
    yam_d405: ClassVar[RigShape]
    trossen: ClassVar[RigShape]
    molmospaces: ClassVar[RigShape]
    robolab: ClassVar[RigShape]
    abc: ClassVar[RigShape]
    robodojo: ClassVar[RigShape]

    _constants: ClassVar[dict[str, RigShape]] = {}

    def __new__(cls, value: str) -> RigShape:
        return cls._constants.get(value) or super().__new__(cls, value)

    @property
    def name(self) -> str:
        """The name as plain text, for a caller that reads `name` of each enum of this module."""
        return str(self)


for _name, _hint in get_type_hints(RigShape).items():
    if _hint == ClassVar[RigShape]:
        RigShape._constants[_name] = RigShape(_name)
        setattr(RigShape, _name, RigShape(_name))


class StationName(Name, described_as='a station name'):
    """One robot of a rig shape. The platform owns the list, so a name unknown to this client still reaches it."""

    __slots__ = ()


@unique
class StartPose(IntEnum):
    """Where the arm starts each episode.

    `nominal` is the rig's own pose. `droid_reset` is the reset pose of the DROID data collection, a
    Franka pose. `abc_init` is the start pose of the ABC sim, a two-arm YAM pose. Each `yam_<reach>_<height>`
    is a two-arm YAM pose, named by how far forward and how high the grippers sit. `trossen_staged` is the staged
    pose of the Trossen WidowX AI follower, a two-arm Trossen pose.
    """

    INVALID = 0
    nominal = 1
    droid_reset = 2
    abc_init = 3
    yam_near_raised = 4
    yam_far_low = 5
    yam_near_high = 6
    yam_mid_low = 7
    yam_far_raised = 8
    trossen_staged = 9


@unique
class OwnTaskState(IntEnum):
    """Where one version of an own task is. A new plan can name an `approved` one. `refused` and `withdrawn` end it."""

    INVALID = 0
    # The staff of the platform check it.
    waiting = 1
    approved = 2
    refused = 3
    # The staff changed its text, and the organization has not accepted the new text.
    changed = 4
    withdrawn = 5


@unique
class TeleopOperator(IntEnum):
    """Who wears the headset and drives the arm through a teleop server.

    `rig_operator` is the operator at the rig, with the rig's headset. `remote` is a person away from the rig,
    with a headset of their own.
    """

    INVALID = 0
    rig_operator = 1
    remote = 2


@unique
class ShareKind(IntEnum):
    """What a share link opens: one report, a replay, or one episode of a replay."""

    INVALID = 0
    report = 1
    replay = 2
    episode = 3


@unique
class ShareState(IntEnum):
    """Where a share link is. A `pending` link has no address yet. A `revoking` link can still open."""

    INVALID = 0
    pending = 1
    live = 2
    revoking = 3
    revoked = 4
    ended = 5
