"""What a caller sends: the POST bodies, and the query models the GET endpoints take.

Unknown fields are rejected, so a typo'd field is a 422 rather than a silently dropped input that
would change what the submission means. `submissions.create` takes an `EvalPlan`, which lives in
`eval_plan` with the cascade it carries.
"""

from __future__ import annotations

import unicodedata
from typing import Annotated
from uuid import uuid4

from platform_client.boards import BoardRef
from platform_client.enums import Executor, ListOrder, ShareKind, StationName, SubmissionStatus
from platform_client.ids import (
    CouponCode,
    LeaderboardVersionId,
    OrgSlug,
    PackageId,
    PurchaseId,
    ReportVersionId,
    ShareId,
    SubmissionId,
    TransactionKey,
)
from platform_client.leaderboards import LeaderboardRef, LeaderboardTag, LeaderboardTaskId
from platform_client.model_config import INPUT_MODEL_CONFIG
from positronic_evals.evals import EvalRef
from positronic_evals.slug import Slugged
from pydantic import AfterValidator, AwareDatetime, BaseModel, Field

TEAM_NAME_MAX_CHARACTERS = 64
TEAM_NAME_RULE = (
    f'a team name has 1 to {TEAM_NAME_MAX_CHARACTERS} characters after the spaces at its ends are removed, '
    'and no control or text-direction characters'
)
# The Unicode Bidi_Control property. Other format characters (Cf) stay: emoji and some scripts need the
# zero-width joiners.
_BIDI_CONTROLS = frozenset('\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069')


def team_name(alias: str) -> str:
    """The alias without the spaces at its ends. Raise `ValueError` on one that breaks `TEAM_NAME_RULE`."""
    name = alias.strip()
    if not 1 <= len(name) <= TEAM_NAME_MAX_CHARACTERS or any(
        unicodedata.category(character) == 'Cc' or character in _BIDI_CONTROLS for character in name
    ):
        raise ValueError(TEAM_NAME_RULE)
    return name


class RegisterRequest(BaseModel):
    """`users.register` — create-or-return, keyed on the external identity behind `credential`."""

    model_config = INPUT_MODEL_CONFIG

    credential: str
    alias: Annotated[str, AfterValidator(team_name)] | None = None
    rotate: bool = False


class CancelRequest(BaseModel):
    """`submissions.cancel`."""

    model_config = INPUT_MODEL_CONFIG

    id: SubmissionId


class StationRequest(BaseModel):
    """`submissions.station` — the station that runs the rest of a rig plan."""

    model_config = INPUT_MODEL_CONFIG

    id: SubmissionId
    station: StationName


class SubmissionGetQuery(BaseModel):
    """`submissions.get` — the id travels in the query string, in its hex wire form."""

    model_config = INPUT_MODEL_CONFIG

    id: SubmissionId


class SubmissionArtifactsQuery(BaseModel):
    """`submissions.artifacts` — one page of the objects a finished submission wrote.

    `prefix` keeps the page to the keys under it, and is read relative to the submission's own
    prefix: `episodes/` lists the episodes alone. `after` is the key the page before it ended on.
    A `limit` above the gateway's cap is clamped to it. `eval` names the eval of the submission whose records
    to list; None lists those of its first eval. A platform that sends no `evals` on a view ignores it.
    `partial` also lists a rig plan that did not finish: the recordings of its episodes so far.
    """

    model_config = INPUT_MODEL_CONFIG

    id: SubmissionId
    eval: EvalRef | None = None
    prefix: str | None = None
    after: str | None = None
    limit: int | None = Field(default=None, gt=0)
    partial: bool = False


class SubmissionReportQuery(BaseModel):
    """`submissions.report` — one delivered report of a run, by the `id` of its entry in `report_versions`."""

    model_config = INPUT_MODEL_CONFIG

    id: SubmissionId
    version: ReportVersionId = Field(min_length=1)


class SubmissionInterimReportQuery(BaseModel):
    """`submissions.interim_report` — the report of a rig plan now. `dark` asks for the dark palette alone."""

    model_config = INPUT_MODEL_CONFIG

    id: SubmissionId
    dark: bool = False


class SubmissionReplayQuery(BaseModel):
    """`submissions.replay` — the private replay of a run, or of one `episode` of it, by its `number`. `eval` names an
    eval of a submission of several; None names the first."""

    model_config = INPUT_MODEL_CONFIG

    id: SubmissionId
    eval: EvalRef | None = None
    episode: int | None = Field(default=None, gt=0)


def new_transaction_key() -> TransactionKey:
    return TransactionKey(str(uuid4()))


class ShareCreateRequest(BaseModel):
    """`shares.create` — a link to the report `report_version`, to a replay, or to the `episode` of a replay.

    `eval` names an eval of a submission of several, for a replay and for an episode. With no `ends_at`, the platform
    gives the end. Each request makes its own `transaction_key`. Send the same request again after a 502, a 503 or no
    answer: the platform then answers the link that it made first.
    """

    model_config = INPUT_MODEL_CONFIG

    transaction_key: TransactionKey = Field(default_factory=new_transaction_key, min_length=1)
    submission_id: SubmissionId
    kind: Slugged[ShareKind]
    report_version: ReportVersionId | None = None
    eval: EvalRef | None = None
    episode: int | None = Field(default=None, gt=0)
    ends_at: AwareDatetime | None = None


class ShareListQuery(BaseModel):
    """`shares.list` — the links after the link `after`, newest first, of one submission or of each."""

    model_config = INPUT_MODEL_CONFIG

    submission_id: SubmissionId | None = None
    after: ShareId | None = None
    limit: int | None = Field(default=None, gt=0)


class ShareRevokeRequest(BaseModel):
    """`shares.revoke`."""

    model_config = INPUT_MODEL_CONFIG

    id: ShareId


class RankingsQuery(BaseModel):
    """`rankings.get` — one board by slug."""

    model_config = INPUT_MODEL_CONFIG

    board: BoardRef


class LeaderboardListQuery(BaseModel):
    """`leaderboards.list` — the leaderboards of one tag."""

    model_config = INPUT_MODEL_CONFIG

    tag: LeaderboardTag


class LeaderboardQuery(BaseModel):
    """`leaderboards.get` — one leaderboard by slug."""

    model_config = INPUT_MODEL_CONFIG

    leaderboard: LeaderboardRef


class LeaderboardPartQuery(BaseModel):
    """`leaderboards.episodes` and `leaderboards.progress` — one part of a leaderboard at `version`.

    With no `version`, the platform answers from the published version.
    """

    model_config = INPUT_MODEL_CONFIG

    leaderboard: LeaderboardRef
    version: LeaderboardVersionId | None = None


class LeaderboardChartsQuery(LeaderboardPartQuery):
    """`leaderboards.charts` — the charts over one `task`, or over every task where it is None."""

    task: LeaderboardTaskId | None = None


class SubmissionListQuery(BaseModel):
    """`submissions.list` — the page after the last id seen. A `limit` above the gateway's cap is clamped to it.

    `search` keeps the runs whose eval or alias holds the text, without regard to case. `status` keeps the runs of each
    status that it names, and `kind` the runs of the simulator or of the rig. Each run of the answer matches all three.
    """

    model_config = INPUT_MODEL_CONFIG

    after: SubmissionId | None = None
    limit: int | None = Field(default=None, gt=0)
    order: ListOrder | None = None
    search: str | None = None
    status: list[Slugged[SubmissionStatus]] | None = None
    kind: Slugged[Executor] | None = None


class BillingOrgQuery(BaseModel):
    model_config = INPUT_MODEL_CONFIG

    org: OrgSlug = Field(min_length=1)


DEFAULT_PURCHASE_PAGE_SIZE = 50
PurchasePageLimit = Annotated[int, Field(strict=True, gt=0)]


class BillingPurchaseListQuery(BaseModel):
    model_config = INPUT_MODEL_CONFIG

    org: OrgSlug = Field(min_length=1)
    after: PurchaseId | None = Field(default=None, min_length=1)
    limit: PurchasePageLimit = DEFAULT_PURCHASE_PAGE_SIZE
    order: ListOrder | None = None


class BillingLedgerListQuery(BaseModel):
    """`billing.ledger.list` — the entries before the entry `before`, newest first. A `limit` above the cap of the
    platform is clamped to it."""

    model_config = INPUT_MODEL_CONFIG

    org: OrgSlug = Field(min_length=1)
    before: int | None = Field(default=None, gt=0)
    limit: int | None = Field(default=None, gt=0)


class BillingPurchaseGetQuery(BaseModel):
    model_config = INPUT_MODEL_CONFIG

    id: PurchaseId = Field(min_length=1)


class CouponRedeemRequest(BaseModel):
    """`billing.coupons.redeem`. `code` is the coupon code as the mail of the coupon gives it."""

    model_config = INPUT_MODEL_CONFIG

    code: CouponCode = Field(min_length=1)


class BillingPurchaseCreateRequest(BaseModel):
    model_config = INPUT_MODEL_CONFIG

    org: OrgSlug = Field(min_length=1)
    package_id: PackageId = Field(min_length=1)
    transaction_key: TransactionKey = Field(min_length=1)
