"""What every gateway endpoint answers with — the typed shape both sides bind to.

Timestamps are aware UTC, ids are hex strings (`platform_client.ids`), closed sets are slugs
(`positronic_evals.slug`), and locations are opaque. `submissions.get` answers one variant per status,
discriminated on the status slug.
"""

from __future__ import annotations

from collections import Counter
from typing import Annotated, Any, Self

from platform_client.billing import Charge, CreditQuote, RequestBilling
from platform_client.boards import BoardRef
from platform_client.enums import (
    BoardVisibility,
    CameraVantage,
    EndpointKind,
    Executor,
    KeyStatus,
    OnExhausted,
    Placement,
    QuotaSubject,
    ReasonCode,
    RigShape,
    StartPose,
    StationName,
    SubmissionStatus,
    TeleopOperator,
    Wire,
)
from platform_client.eval_plan import Clutter, EndpointAddress, SessionQuery
from platform_client.ids import ApiKey, OrgSlug, ReportVersionId, SubmissionId, UserId
from platform_client.tasks import TaskRef
from positronic_evals.evals import EvalRef
from positronic_evals.slug import Slugged, slug_of
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    SecretStr,
    SerializerFunctionWrapHandler,
    Tag,
    model_serializer,
    model_validator,
)


class Scores(BaseModel):
    """A run's published score. `primary` is its value under the eval's primary metric."""

    primary: float | None = None


# The rule keys a caller matches on: a 429 names one in its `details`, and `quota_for` takes one.
# A key absent from this list is a plan declaring its own rule, not an error.
QUOTA_SUBMISSIONS_DAY = 'submissions.day'
QUOTA_SUBMISSIONS_CONCURRENT = 'submissions.concurrent'


class QuotaLimit(BaseModel):
    """One rule of the caller's plan, and what is left of it at the moment of the read."""

    key: str  # the rule's identity, one of the published keys above — what a 429 names
    meter: str  # open set: a plan may declare one. 'submissions' | 'credits'
    unit: str  # the display unit, open for the same reason
    scale: int = Field(gt=0)  # meter units per display unit (credits: 6, submissions: 1), always positive
    window: str  # a display label: 'day', '24 Jul – 23 Aug', 'concurrent'
    subject: Slugged[QuotaSubject]
    scope: list[str] = Field(default_factory=list)  # tags this rule counts; empty counts the whole meter
    limit: int  # meter units
    used: int  # meter units; may exceed limit under on_exhausted=meter
    resets_at: AwareDatetime | None
    on_exhausted: Slugged[OnExhausted]

    @property
    def remaining(self) -> int:
        """Meter units left, clamped at 0."""
        return max(self.limit - self.used, 0)


class ArtifactRefs(BaseModel):
    """Where one submission's outputs are readable.

    `diagnostics` is why a failed run's policy failed. It is absent on a run that succeeded, and on
    a failed run whose record was not written.

    `policy_log` is what the submitter's own policy container printed to stdout and stderr while it
    served the run. It leaves out lines from a time when the container served a run of another
    account, and it is absent where the log is empty (docs/submit-a-policy-image.md §What
    `policy_log` holds).
    """

    result: str
    diagnostics: str | None = None
    policy_log: str | None = None


class ArtifactEntry(BaseModel):
    """One object a finished run wrote.

    `key` names it under the submission's own prefix, so `episodes/0000/meta.json` reads the same
    whichever bucket holds the run. `url` is a signed URL, because the submitter holds no
    credential for the bucket, and it expires — mint a fresh page to fetch again.
    """

    key: str
    size: int = Field(ge=0)
    url: str


class ArtifactListResponse(BaseModel):
    """`submissions.artifacts` — one page of objects, in key order.

    `next` is the LAST key this page returned, which is what the next page passes as its `after`.
    It is absent on the last page. A first-unseen key here would skip one object per boundary,
    because `after` is exclusive.

    `complete` is false while the run still goes on, also on the last page. A list is whole only where each of
    its pages is complete. A platform that does not send it lists only runs that ended.
    """

    artifacts: list[ArtifactEntry] = Field(default_factory=list)
    next: str | None = None
    complete: bool = True


class EpisodeCounts(BaseModel):
    """What a run asked for and where it stands.

    `total` is fixed when the plan is filed; the other two move as episodes land.
    """

    total: int = Field(default=0, ge=0)
    done: int = Field(default=0, ge=0)
    outstanding: int = Field(default=0, ge=0)


class RunSummary(BaseModel):
    """One launch that served the plan.

    `started_at` is when the operator pressed Start; `ended_at` is unset while it runs. `episodes`
    counts what the launch took on: `done` moves as the rig records each episode, and once it ends it
    is what the bucket holds.
    """

    run_tag: str
    started_at: AwareDatetime | None = None
    ended_at: AwareDatetime | None = None
    episodes: EpisodeCounts | None = None


class ReplayLink(BaseModel):
    """A page that plays back a run's recorded episodes. `expires_at` is unset on a link that does not expire."""

    url: str
    expires_at: AwareDatetime | None = None


# rules-allow: earn-its-place — the type names what the link opens: a report, which is not a replay
class ReportLink(BaseModel):
    """A page that shows the results of a run's episodes. `expires_at` is unset on a link that does not expire."""

    url: str
    expires_at: AwareDatetime | None = None


class EndpointOutcome(BaseModel):
    """One endpoint's recorded episodes.

    `kept` leaves out an episode a reviewer ruled out. `judged` counts the kept episodes that have a
    verdict, and `succeeded` the judged ones whose verdict is a success. `items_succeeded` sums the items that
    the kept episodes with an item count succeeded on, and `items_total` sums all the items their tasks give.
    Both are absent where no kept episode has an item count.
    """

    endpoint: str
    kept: int = Field(ge=0)
    judged: int = Field(ge=0)
    succeeded: int = Field(ge=0)
    items_succeeded: int | None = Field(default=None, ge=0)
    items_total: int | None = Field(default=None, ge=0)

    @model_validator(mode='after')
    def _items_succeeded_are_of_the_items_total(self) -> Self:
        if (self.items_succeeded is None) != (self.items_total is None):
            raise ValueError('items_succeeded and items_total are both set or both absent')
        if (
            self.items_succeeded is not None
            and self.items_total is not None
            and self.items_succeeded > self.items_total
        ):
            raise ValueError(f'{self.items_succeeded} items succeeded is above the {self.items_total} items in total')
        return self


class PlanOutcome(BaseModel):
    """What a rig plan recorded, per endpoint, in the order the plan names them."""

    endpoints: list[EndpointOutcome] = Field(default_factory=list)

    @property
    def kept(self) -> int:
        return sum(entry.kept for entry in self.endpoints)

    @property
    def judged(self) -> int:
        return sum(entry.judged for entry in self.endpoints)

    @property
    def succeeded(self) -> int:
        return sum(entry.succeeded for entry in self.endpoints)


class ResolvedEndpoint(BaseModel):
    """One endpoint of a resolved task: where its policy comes from, the episodes it takes there, and the
    window and the preset it states for itself."""

    name: str
    kind: Slugged[EndpointKind]
    wire: Slugged[Wire]
    # Set on a remote endpoint, which the caller dials; None on a served or image endpoint the platform serves itself.
    address: EndpointAddress | None = None
    # Set on a served endpoint, which names what starts it; None on a remote or image endpoint.
    provider: str | None = None
    # The checkpoint a served endpoint runs; None on a remote or image endpoint.
    spec: str | None = None
    # The session params of an image endpoint; None where it states none, and on every other kind.
    query: SessionQuery | None = None
    # The policy spec a remote endpoint's server serves; None where it states none, and on every other kind.
    policy_spec: str | None = None
    episodes: int = Field(ge=1)
    # None where the endpoint states no value of its own: its episodes run with the task's (`ResolvedTask.cap_of`).
    cap_per_episode_sec: int | None = Field(default=None, ge=1)
    policy_preset: str | None = Field(default=None, min_length=1)


# The sides a resolution may not carry: a draw is made before the plan is answered.
_UNRESOLVED_SIDES = frozenset({Placement.random, Placement.INVALID})


def _require_a_side(side: Placement, what: str) -> None:
    if side in _UNRESOLVED_SIDES:
        raise ValueError(f'{what} resolves to {slug_of(side)}, which names no side')


class ResolvedTask(BaseModel):
    """One task of a plan as the rig runs it: every property with its final value.

    The nearest level that states a value gives it; where none does, the task's catalogue entry gives
    it, and where that gives none, the platform draws it (`README.md` §Eval plans). An endpoint that
    states its own window or preset carries it, and `cap_of` and `preset_of` give the value an episode
    on an endpoint runs with. `ResolvedPlan.tasks` lists the tasks in the plan's order.
    """

    task_id: TaskRef
    endpoints: list[ResolvedEndpoint] = Field(min_length=1)
    # The task's episode window and preset. An endpoint that states its own runs with that one instead.
    cap_per_episode_sec: int = Field(ge=1)
    policy_preset: str = Field(min_length=1)
    # `none` where the task has no tote.
    tote_placement: Slugged[Placement]
    start_pose: Slugged[StartPose]
    # None where no external camera watches the task.
    camera_vantage: Slugged[CameraVantage] | None = None
    # Per external camera, keyed by its mount name.
    external_cameras: dict[str, Slugged[Placement]] = Field(default_factory=dict)
    # The bounds of the clutter draw, or None where the task is laid out with nothing else.
    clutter: Clutter | None = None
    # The kit objects the draw puts on the table beside the task's own.
    clutter_objects: list[str] = Field(default_factory=list)
    # The endpoint name each episode runs against, in the order the episodes run.
    episode_order: list[str] = Field(default_factory=list)
    # The instruction the policy gets in each episode: the `prompt` the plan's task states, else the catalogue task's.
    # None from a platform that does not state it.
    instruction: str | None = None

    @property
    def episodes(self) -> int:
        """Every episode this task takes, over all of its endpoints."""
        return sum(endpoint.episodes for endpoint in self.endpoints)

    def cap_of(self, endpoint: str) -> int:
        """The episode window of an episode on the endpoint named `endpoint`: its own, else the task's."""
        own = self._endpoint(endpoint).cap_per_episode_sec
        return own if own is not None else self.cap_per_episode_sec

    def preset_of(self, endpoint: str) -> str:
        """The preset of an episode on the endpoint named `endpoint`: its own, else the task's."""
        own = self._endpoint(endpoint).policy_preset
        return own if own is not None else self.policy_preset

    def _endpoint(self, name: str) -> ResolvedEndpoint:
        """The endpoint of this task named `name`. Raises `KeyError` where the task runs none of that name."""
        return {endpoint.name: endpoint for endpoint in self.endpoints}[name]

    @model_validator(mode='after')
    def _every_side_is_drawn(self) -> Self:
        _require_a_side(self.tote_placement, f'task {self.task_id!r} tote_placement')
        for mount, side in self.external_cameras.items():
            _require_a_side(side, f'task {self.task_id!r} external camera {mount!r}')
        return self

    @model_validator(mode='after')
    def _the_order_serves_each_count(self) -> Self:
        declared = {endpoint.name: endpoint.episodes for endpoint in self.endpoints}
        if Counter(self.episode_order) != Counter(declared):
            raise ValueError(f'task {self.task_id!r} orders {len(self.episode_order)} episodes against {declared}')
        return self


class ResolvedPlan(BaseModel):
    """A rig plan as it runs: the episode total, and each task with every value resolved."""

    episodes_total: int = Field(ge=1)
    tasks: list[ResolvedTask] = Field(min_length=1)
    rig_shape: RigShape
    credit_quote: CreditQuote | None = None
    dagger: bool = False
    dagger_operator: Slugged[TeleopOperator] | None = None

    @model_validator(mode='after')
    def _only_corrections_have_an_operator(self) -> Self:
        if self.dagger_operator is not None and not self.dagger:
            raise ValueError('dagger_operator requires dagger: true')
        return self

    @model_serializer(mode='wrap')
    def _without_unstated_operator(self, handler: SerializerFunctionWrapHandler):
        serialized: dict[str, object] = handler(self)
        if self.dagger_operator is None:
            serialized.pop('dagger_operator', None)
        return serialized

    @model_validator(mode='after')
    def _the_total_is_the_sum(self) -> Self:
        if self.episodes_total != sum(task.episodes for task in self.tasks):
            raise ValueError(f'episodes_total states {self.episodes_total}, and the tasks sum to another count')
        return self


# The outcomes that mint a key. `existing` is the one that does not.
_MINTING_OUTCOMES = frozenset({KeyStatus.created, KeyStatus.rotated})


class RegisterResponse(BaseModel):
    """`users.register`. `api_key` is present exactly when a key was minted: `created` or `rotated`."""

    user_id: UserId
    artifact_location: str
    api_key: ApiKey | None = None
    key_status: Slugged[KeyStatus]

    @model_validator(mode='after')
    def _the_key_and_the_outcome_agree(self) -> Self:
        # The outcome and the key are one fact, held together here rather than inferred apart. A
        # blank key is no key: caught here it reads as a malformed response, and caught at the
        # record it is a traceback out of a command that has already spent its one mint.
        minted = self.key_status in _MINTING_OUTCOMES
        if minted and not (self.api_key or '').strip():
            raise ValueError(f'key_status is {self.key_status.name} but no api_key came with it')
        if not minted and self.api_key is not None:
            raise ValueError(f'key_status is {self.key_status.name}, which mints no key, yet an api_key is present')
        return self


class WorkOSSettings(BaseModel):
    """The WorkOS client a CLI signs in through, and the AuthKit domain that serves its sign-in pages."""

    client_id: str
    authkit_domain: str
    # The gateway's deadline for the WorkOS checks of one `users.register`. Bounded, so it makes a valid timeout.
    register_deadline_s: Annotated[float, Field(gt=0, le=24 * 60 * 60, allow_inf_nan=False)]


class AuthConfig(BaseModel):
    """`auth.config`: the sign-ins the platform takes. The gateway declares this type; this is a copy of it.

    `workos` is set when the platform takes a WorkOS sign-in. `github_registration` says whether
    `users.register` takes a GitHub token.
    """

    github_registration: bool
    workos: WorkOSSettings | None


class MeResponse(BaseModel):
    """`users.me`. `client` names the client of the caller's customer grant, unset without one."""

    user_id: UserId
    alias: str | None = None
    tenant: str
    plan: str
    quota: list[QuotaLimit]
    client: str | None = None
    organizations: list[Annotated[OrgSlug, Field(min_length=1)]] = Field(default_factory=list)

    def quota_for(self, key: str) -> QuotaLimit | None:
        """The limit under a rule key (`QUOTA_SUBMISSIONS_DAY` and friends), or None where the plan
        carries no such rule."""
        return next((limit for limit in self.quota if limit.key == key), None)


class UserSettings(BaseModel):
    """The settings of the caller: the answer of `users.settings.get`, and the body and the answer of
    `users.settings.set`. `run_emails` says whether the caller gets the emails about the runs that they filed."""

    run_emails: bool


class _ReasonBearing(BaseModel):
    """A flat submission row whose `reason_code` is absent unless `status` is `errored`."""

    status: Slugged[SubmissionStatus]
    reason_code: Slugged[ReasonCode] | None = None

    @model_validator(mode='after')
    def _a_reason_means_it_errored(self) -> Self:
        if self.reason_code is not None and self.status is not SubmissionStatus.errored:
            raise ValueError(f'reason_code {self.reason_code.name} on a {self.status.name} submission')
        return self


class SubmissionCreateResponse(_ReasonBearing):
    """`submissions.create` — covers a fresh create, an idempotent replay, and an unpullable image.

    An unpullable image is a caller fault: the submission is terminal and charged, so it comes
    back `errored` with a `reason_code` rather than as an error envelope. `console_url` is the address of
    the run on the console, and is absent where the platform gives none.
    """

    submission_id: SubmissionId
    policy_image_digest: str | None = None
    # A rig plan as it will run. None on a plan the simulator runs, which names an eval.
    resolved: ResolvedPlan | None = None
    billing: RequestBilling | None = None
    console_url: str | None = None


class Success(BaseModel):
    """The episodes that a verdict decided, and the ones that it calls a success. `provisional` is true for a run
    that is not done: more verdicts come, and a label can change one."""

    succeeded: int = Field(ge=0)
    judged: int = Field(ge=0)
    provisional: bool

    @property
    def rate(self) -> float | None:
        return self.succeeded / self.judged if self.judged else None


class Change(BaseModel):
    """The success rate of a run minus the success rate of `reference`, in percentage points. `reference` is the
    newest earlier plan that the current report of the run compares with, and that has a judged episode. `alias`
    and `received_at` name it as its submitter knows it."""

    reference: SubmissionId
    alias: str | None
    received_at: AwareDatetime
    points: float


class ReportVersion(BaseModel):
    """One delivered report of a rig plan: the first report, or a correction. `current` marks the report that the
    `report` link of the row opens.

    `id` is the `version` that `submissions.report` takes. `console_url` is the address of the report on the console.
    `link` opens the page of this one report, and is absent once the page expired. `what_changed` says what a
    correction changed against the report before it, and is absent on the first report. A platform that does not send
    these fields leaves each one absent.
    """

    id: ReportVersionId | None = None
    delivered_at: AwareDatetime
    current: bool
    console_url: str | None = None
    link: ReportLink | None = None
    what_changed: str | None = None


class Phase(BaseModel):
    """What a run does now, or what it waits for.

    `name` is `preparing`, `queued`, `starting`, `running`, `waiting_to_resume`, `awaiting_labels`, `scoring`,
    `awaiting_report` or `done`. A platform can add a name. `queue_position` is the place in the queue of a run that
    waits for one. `awaiting_label` counts the episodes that wait for their label.
    """

    name: str
    queue_position: int | None = None
    awaiting_label: int | None = None


class SubmissionListRow(_ReasonBearing):
    """One row of `submissions.list`. `user_id` attributes it — an admin listing spans users.

    `eval` is the name the catalogue expanded, and is absent on a run that stated its own tasks.
    `estimated_end_at` is the platform's estimate of `ended_at`; each time is absent until it is known.

    `kind` names what runs it. `reason` is the text that names why a run failed or what a blocked run waits on.
    `success` is absent until a verdict can decide an episode. `change` is absent where the run has no report, or its
    report compares with no plan. `report` and `replay` are the links of a finished run. `report_versions` lists the
    delivered reports of a rig plan, oldest first. `console_url` is the address of the run on the console. `phase` is
    absent on a failed, cancelled or blocked run. `filed_by` is the name of the person who filed the run. `charge` is
    absent on a run that the credit ledger does not hold. A platform that does not send these fields leaves each one
    absent.
    """

    id: SubmissionId
    user_id: UserId
    alias: str | None = None
    eval: EvalRef | None = None
    episodes: EpisodeCounts = Field(default_factory=EpisodeCounts)
    received_at: AwareDatetime
    started_at: AwareDatetime | None = None
    ended_at: AwareDatetime | None = None
    estimated_end_at: AwareDatetime | None = None
    kind: Slugged[Executor] | None = None
    reason: str | None = None
    success: Success | None = None
    change: Change | None = None
    report: ReportLink | None = None
    replay: ReplayLink | None = None
    report_versions: list[ReportVersion] = Field(default_factory=list)
    console_url: str | None = None
    phase: Phase | None = None
    filed_by: str | None = None
    charge: Charge | None = None


class SubmissionListResponse(BaseModel):
    """`submissions.list` — one page, oldest first.

    `next` is the cursor for the page after it, and is absent on the last page.
    """

    submissions: list[SubmissionListRow] = Field(default_factory=list)
    next: SubmissionId | None = None


# The field the view union discriminates on, named so a rename moves the discriminator with it.
STATUS_FIELD = 'status'

# The field every view identifies a submission by, named for the same reason: a renderer that
# excludes it by a stale literal prints it twice.
ID_FIELD = 'id'


class EvalView(BaseModel):
    """What a submission shows for one of its evals. A submission of one eval has one; a submission of a composite
    eval has one per part, in the part order of the composite. `eval` is absent for a rig plan, and in a payload from
    a platform that sends no list.

    `episodes` counts what the run asked for and what it has landed, and `runs` lists the launches that served it.
    A run the platform executes itself reports one launch; a plan the lab rig serves reports one per start.
    """

    eval: EvalRef | None = None
    status: Slugged[SubmissionStatus]
    scores: Scores | None = None
    # The scores over this run and each run it resumes, as one run of the whole eval. None on a run that resumes none.
    combined_scores: Scores | None = None
    artifacts: ArtifactRefs | None = None
    episodes: EpisodeCounts = Field(default_factory=EpisodeCounts)
    runs: list[RunSummary] = Field(default_factory=list)


# The list of a view's evals, and the field of an entry that names its eval, named for the same reason.
EVALS_FIELD, EVAL_FIELD = 'evals', 'eval'
# The fields of a finished view that hold its results, named for the same reason.
OUTCOME_FIELD, REPORT_FIELD, REPLAY_FIELD = 'outcome', 'report', 'replay'
# The field of every view that holds its row of `submissions.list`, named for the same reason.
SUMMARY_FIELD = 'summary'
# The fields of an `EvalView` that a platform with no `evals` sends on the view itself.
_PER_EVAL_FIELDS = frozenset(EvalView.model_fields) - {EVAL_FIELD, STATUS_FIELD}


class _TaggedView(BaseModel):
    """One `submissions.get` variant. The union selects it by its `status` default, so a payload
    carrying any other status belongs to a different variant and is refused rather than validated
    into this one.

    `evals` holds what the submission shows for each of its evals, and always has an entry. `episodes` and `runs`
    read the first entry, and so do `scores` and `artifacts` where a variant has them. They are not serialized. A
    payload with no `evals` comes from an older platform: its `episodes`, `runs`, `scores` and `artifacts` make the
    one entry.

    `summary` is the row of the submission that `submissions.list` gives. It is absent in a payload from a platform
    that does not send it.
    """

    status: Slugged[SubmissionStatus]
    evals: list[EvalView] = Field(default_factory=list)
    # A rig plan as it runs; `submissions.create` answered with the same. None on a simulator run.
    resolved: ResolvedPlan | None = None
    # The failed run whose remaining trials this run takes (`EvalPlan.resumes`).
    resumes: SubmissionId | None = None
    # The one station that runs the plan. None where the platform names no one station for this run.
    station: StationName | None = None
    summary: SubmissionListRow | None = None

    @model_validator(mode='before')
    @classmethod
    def _one_eval_from_an_older_platform(cls, data: Any) -> Any:
        if not isinstance(data, dict) or data.get(EVALS_FIELD):
            return data
        single = {name: data[name] for name in _PER_EVAL_FIELDS if name in data}
        rest = {name: value for name, value in data.items() if name not in _PER_EVAL_FIELDS}
        status = data.get(STATUS_FIELD, cls.model_fields[STATUS_FIELD].default)
        return {**rest, EVALS_FIELD: [{STATUS_FIELD: status, **single}]}

    @model_validator(mode='after')
    def _the_status_is_this_variants_tag(self) -> Self:
        tag = type(self).model_fields[STATUS_FIELD].default
        if self.status is not tag:
            raise ValueError(f'{type(self).__name__} carries status {self.status.name}, not {tag.name}')
        return self

    @property
    def episodes(self) -> EpisodeCounts:
        return self.evals[0].episodes

    @property
    def runs(self) -> list[RunSummary]:
        return self.evals[0].runs


class PendingSubmissionView(_TaggedView):
    """Queued, not yet running. `queue_position` is 1-based by arrival and computed on read."""

    id: SubmissionId
    alias: str | None = None
    received_at: AwareDatetime
    queued_at: AwareDatetime
    queue_position: int = Field(gt=0)
    status: Slugged[SubmissionStatus] = SubmissionStatus.pending


class RunningSubmissionView(_TaggedView):
    """Executing. `stage` names the orchestrator stage; `stage_detail` decorates it for display."""

    id: SubmissionId
    running_since: AwareDatetime
    stage: str | None = None
    stage_detail: str | None = None
    status: Slugged[SubmissionStatus] = SubmissionStatus.running


class ErroredSubmissionView(_TaggedView):
    """Terminal failure. `reason_code` is the machine-readable taxonomy; `reason` is for humans.

    `artifacts` reads the run's own records. It is absent where the run wrote none. `scores` covers the
    episodes that closed before the run failed, and is absent where the run published no episode.
    `episodes` then counts the closed episodes against the episodes that the run asked for.
    """

    id: SubmissionId
    reason_code: Slugged[ReasonCode] | None = None
    reason: str | None = None
    # When the run started. None where the platform recorded no start.
    started_at: AwareDatetime | None = None
    status: Slugged[SubmissionStatus] = SubmissionStatus.errored

    @property
    def artifacts(self) -> ArtifactRefs | None:
        return self.evals[0].artifacts

    @property
    def scores(self) -> Scores | None:
        return self.evals[0].scores


class FinishedSubmissionView(_TaggedView):
    """Terminal success. The first entry of `evals` carries `artifacts`.

    `replay` plays the recorded episodes back, `report` shows their results, and `outcome` counts them per endpoint.
    """

    id: SubmissionId
    replay: ReplayLink | None = None
    report: ReportLink | None = None
    outcome: PlanOutcome | None = None
    # When the run started. None where the platform recorded no start.
    started_at: AwareDatetime | None = None
    status: Slugged[SubmissionStatus] = SubmissionStatus.finished

    @model_validator(mode='after')
    def _the_first_eval_carries_artifacts(self) -> Self:
        if self.evals[0].artifacts is None:
            raise ValueError('a finished submission carries the artifacts of its first eval')
        return self

    @property
    def artifacts(self) -> ArtifactRefs:
        artifacts = self.evals[0].artifacts
        assert artifacts is not None, 'the validator requires them'
        return artifacts

    @property
    def scores(self) -> Scores:
        return self.evals[0].scores or Scores()


class CancelledSubmissionView(_TaggedView):
    """Terminal, cancelled by the caller."""

    id: SubmissionId
    cancelled_at: AwareDatetime | None = None
    # When the run started. None where the platform recorded no start.
    started_at: AwareDatetime | None = None
    status: Slugged[SubmissionStatus] = SubmissionStatus.cancelled


class BlockedSubmissionView(_TaggedView):
    """A blocked run, and the `reason` it waits on."""

    id: SubmissionId
    reason: str | None = None
    status: Slugged[SubmissionStatus] = SubmissionStatus.blocked


def _status_tag(value: Any) -> str | None:
    """The status slug a `submissions.get` payload selects its variant by.

    Reads the raw input, so it runs before validation and must handle both a decoded JSON mapping
    and an already-built model.
    """
    raw = value.get(STATUS_FIELD) if isinstance(value, dict) else getattr(value, STATUS_FIELD, None)
    if isinstance(raw, SubmissionStatus):
        return slug_of(raw)
    return raw if isinstance(raw, str) else None


# Each tag is the slug of the status its variant declares, taken from the enum rather than spelled:
# the wire vocabulary is the enum's, so a member renamed there renames the discriminator with it.
SubmissionView = Annotated[
    Annotated[PendingSubmissionView, Tag(slug_of(SubmissionStatus.pending))]
    | Annotated[RunningSubmissionView, Tag(slug_of(SubmissionStatus.running))]
    | Annotated[ErroredSubmissionView, Tag(slug_of(SubmissionStatus.errored))]
    | Annotated[FinishedSubmissionView, Tag(slug_of(SubmissionStatus.finished))]
    | Annotated[CancelledSubmissionView, Tag(slug_of(SubmissionStatus.cancelled))]
    | Annotated[BlockedSubmissionView, Tag(slug_of(SubmissionStatus.blocked))],
    Discriminator(_status_tag),
]


class SubmissionEpisode(BaseModel):
    """One episode of a run. `number` is its place from 1 in its `eval`, or in the rig plan, where `eval` is None.

    `outcome` is `success`, `failure`, `timeout` or `safety` where the episode judges the policy, `error` for a fault of
    the system, `discarded` where its setup or its task was invalid, and `unlabeled` while it waits for its label. It is
    None for an episode that did not run, or whose attempt does not count. A platform can add an outcome. `replay` is
    the page of this one episode, and `console_url` is the address of the episode on the console.
    """

    eval: EvalRef | None = None
    number: int = Field(ge=1)
    task: str
    endpoint: str
    outcome: str | None = None
    duration_s: float | None = None
    replay: ReplayLink | None = None
    console_url: str | None = None


class SubmissionEpisodesResponse(BaseModel):
    """`submissions.episodes` — every episode of a run, in the order of the plan."""

    episodes: list[SubmissionEpisode] = Field(default_factory=list)


class ReplayGrant(BaseModel):
    """`submissions.replay` — the address of a private replay page, and the grant that opens each file of that replay
    until `grant_expires_at`. The grant is a credential: no dump, repr or validation error shows it."""

    model_config = ConfigDict(hide_input_in_errors=True)

    url: str
    grant: SecretStr
    grant_expires_at: AwareDatetime


class CancelResponse(BaseModel):
    """`submissions.cancel`. `refunded` is false once the run started — started work is charged."""

    status: Slugged[SubmissionStatus]
    refunded: bool


class StationResponse(BaseModel):  # NOLINT(dup_struct): an answer can gain a field, and StationRequest refuses one
    """`submissions.station` — the station that the plan is set to after the call."""

    id: SubmissionId
    station: StationName


class DataBackedReplayLink(BaseModel):
    """A replay page that does not expire. `data_url` names the JSON object the page renders from."""

    url: str
    data_url: str


class BaselineMark(BaseModel):
    """The mark of a reference model on a board. `publisher` names the organization that released the model."""

    publisher: str = Field(min_length=1)


class RankingRow(BaseModel):
    """One row of a board: a user's best submission on it.

    `display_name` is what the board shows — the user's alias, or a placeholder where a board is
    anonymous or the user set none. It is NOT an identifier: aliases are not unique, so two rows may
    carry the same one. `tag` is what tells them apart, and is what lets a user find their own row;
    it is stable for a user across boards. Render them together (`ateam#0ddba7`).

    The value the board ranks on is `scores.primary`. `replay` plays back the camera video of the
    submission's episodes, and it is absent until the platform has built the page.

    A `baseline` row is a reference model, and it has no `rank`.
    """

    rank: int | None
    display_name: str
    tag: str
    scores: Scores = Field(default_factory=Scores)
    submission_id: SubmissionId
    submitted_at: AwareDatetime
    replay: DataBackedReplayLink | None = None
    baseline: BaselineMark | None = None

    @model_validator(mode='after')
    def _ranked_exactly_when_not_a_baseline(self) -> Self:
        if (self.rank is None) != (self.baseline is not None):
            raise ValueError('a row has a rank when it is not a baseline, and only then')
        return self


class BoardSummary(BaseModel):
    """One board of `rankings.list`. `board` is the slug `rankings.get` takes."""

    board: BoardRef
    title: str
    eval: EvalRef
    primary_metric: str
    visibility: Slugged[BoardVisibility]


class BoardListResponse(BaseModel):
    """`rankings.list` — the boards the caller can see. A board they cannot see is absent, not refused."""

    boards: list[BoardSummary] = Field(default_factory=list)


class RankingsResponse(BaseModel):
    """`rankings.get` for one board.

    `primary_metric` NAMES the metric the board sorts on — `scores.primary`, whatever the eval calls
    it. It is a label for a reader, never a key: nothing looks a value up by it, and it is not
    guaranteed to name a field of `Scores`.
    """

    board: BoardRef
    eval: EvalRef
    primary_metric: str
    rankings: list[RankingRow] = Field(default_factory=list)
