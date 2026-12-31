"""`PlatformClient` — one method per gateway endpoint, request model in, response model out.

    with PlatformClient() as client:
        # keeps the key it returns; the timeout covers the gateway's check of the credential
        client.register(RegisterRequest(credential=..., alias=...), timeout=client.register_timeout())
        plan = EvalPlan(request_type=PrivateEval(org=...), tasks=..., endpoints=..., episodes_per_endpoint=...)
        client.create_submission(plan)

The platform is `base_url`, else `POSITRONIC_PLATFORM_URL`, else production; the key is `api_key`,
else `POSITRONIC_PLATFORM_API_KEY`, else whatever `register` came back with. A non-2xx raises
`PlatformError` carrying the error envelope.
"""

from __future__ import annotations

import os
from enum import Enum, auto
from importlib.metadata import version
from types import TracebackType
from typing import Any, ClassVar, Self, TypeVar

import httpx
from packaging.version import InvalidVersion, Version
from platform_client import routes
from platform_client.billing import (
    BillingAccount,
    CouponRedemption,
    CreditExpiry,
    LedgerListResponse,
    Pricing,
    PurchaseListResponse,
    PurchaseView,
)
from platform_client.boards import BoardRef
from platform_client.catalog import EmbodimentListResponse, EvalListResponse, TaskListResponse
from platform_client.enums import Executor, ListOrder, StationName, SubmissionStatus
from platform_client.errors import PlatformError
from platform_client.eval_plan import REVEAL_SECRETS, EvalPlan
from platform_client.identity_providers import longest_register_timeout
from platform_client.ids import (
    ApiKey,
    CouponCode,
    LeaderboardVersionId,
    OrgSlug,
    PurchaseId,
    ReportVersionId,
    ShareId,
    SubmissionId,
)
from platform_client.leaderboards import (
    LeaderboardChartsResponse,
    LeaderboardEpisodesResponse,
    LeaderboardEvalListResponse,
    LeaderboardListResponse,
    LeaderboardModelsResponse,
    LeaderboardProgressResponse,
    LeaderboardRef,
    LeaderboardResponse,
    LeaderboardTag,
    LeaderboardTaskId,
)
from platform_client.own_tasks import (
    OwnTaskAcceptRequest,
    OwnTaskFileRequest,
    OwnTaskGetQuery,
    OwnTaskListQuery,
    OwnTaskListResponse,
    OwnTaskTextInput,
    OwnTaskView,
    OwnTaskWithdrawRequest,
)
from platform_client.requests import (
    DEFAULT_PURCHASE_PAGE_SIZE,
    BillingLedgerListQuery,
    BillingOrgQuery,
    BillingPurchaseCreateRequest,
    BillingPurchaseGetQuery,
    BillingPurchaseListQuery,
    CancelRequest,
    CouponRedeemRequest,
    LeaderboardChartsQuery,
    LeaderboardListQuery,
    LeaderboardPartQuery,
    LeaderboardQuery,
    RankingsQuery,
    RegisterRequest,
    ShareCreateRequest,
    ShareListQuery,
    ShareRevokeRequest,
    StationRequest,
    SubmissionArtifactsQuery,
    SubmissionGetQuery,
    SubmissionInterimReportQuery,
    SubmissionListQuery,
    SubmissionReplayQuery,
    SubmissionReportQuery,
)
from platform_client.responses import (
    ArtifactListResponse,
    AuthConfig,
    BoardListResponse,
    CancelResponse,
    MeResponse,
    RankingsResponse,
    RegisterResponse,
    ReplayGrant,
    ResolvedPlan,
    StationResponse,
    SubmissionCreateResponse,
    SubmissionEpisodesResponse,
    SubmissionListResponse,
    SubmissionView,
    UserSettings,
)
from platform_client.shares import ShareListResponse, ShareView
from platform_client.tasks import TaskRef
from platform_client.terms import (
    AcceptTermsRequest,
    Program,
    ProgramEntry,
    ProgramEntryResponse,
    ProgramQuery,
    Terms,
    TermsResponse,
)
from positronic_evals.evals import EvalRef
from pydantic import BaseModel, TypeAdapter

M = TypeVar('M', bound=BaseModel)

DEFAULT_TIMEOUT_S = 30.0

# The platform a caller reaches with no configuration at all.
DEFAULT_PLATFORM_URL = 'https://platform.positronic.ro'

# What an authenticated call sends, what `users.register` must not, and what a caller's own client
# may therefore not default — three places that have to agree.
AUTH_HEADER = 'Authorization'

# The header every request carries, naming this client's version.
CLIENT_VERSION_HEADER = 'X-Positronic-Client-Version'
# The header an answer names its platform's contract version under: the version of this package it is built against.
PLATFORM_VERSION_HEADER = 'X-Positronic-Platform-Version'
CLIENT_VERSION = Version(version('positronic-platform-client'))
# The oldest contract this client reads.
MIN_PLATFORM_VERSION = Version('0.40.0')

API_URL_ENV = 'POSITRONIC_PLATFORM_URL'
API_KEY_ENV = 'POSITRONIC_PLATFORM_API_KEY'
CREDENTIAL_ENV = 'POSITRONIC_PLATFORM_CREDENTIAL'


def resolve_api_key(api_key: ApiKey | None = None) -> ApiKey | None:
    """The key to authenticate with: what the caller passed, else the environment, else none."""
    if api_key is not None:
        return api_key
    from_env = os.environ.get(API_KEY_ENV)
    return ApiKey(from_env) if from_env else None


def require_absolute_url(url: str | httpx.URL, source: str) -> None:
    """Refuse a base URL that does not parse or names no host, naming the value and what it has to be.

    Every endpoint sends a path relative to the client's base URL, so one that names no host — empty,
    or a bare path — resolves against nothing and the request never leaves for a platform.
    """
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise ValueError(f'{source} is {str(url)!r}, which does not parse as a URL: {exc}') from exc
    if parsed.is_absolute_url:
        return
    raise ValueError(
        f'{source} is {str(url)!r}, which names no host: give an absolute URL, scheme and host, naming the platform'
    )


def resolve_base_url(base_url: str | None = None) -> str:
    """The platform to talk to: what the caller passed, else the environment, else the default."""
    for value, source in ((base_url, 'base_url'), (os.environ.get(API_URL_ENV), API_URL_ENV)):
        if value is None:
            continue
        # Empty is a misconfiguration, not a request for the default: `--platform-url=` reads as a
        # platform the caller named, and falling through would send that run to the production one.
        if not value.strip():
            raise ValueError(f'{source} is empty; name a platform, or leave it unset for {DEFAULT_PLATFORM_URL}')
        require_absolute_url(value, source)
        return value
    return DEFAULT_PLATFORM_URL


class Auth(Enum):
    """What an endpoint does with the client's API key."""

    REQUIRED = auto()
    # Sent when one is set: a public board answers either way, a tenant's board only with a key.
    OPTIONAL = auto()
    NONE = auto()


class PlatformClient:
    """A caller's handle on one platform.

    Pass an `httpx.Client` instead of a `base_url` when the transport matters (an in-process ASGI
    transport, a proxy, a retry policy); it carries its own base URL, so the two are exclusive.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: ApiKey | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        client: httpx.Client | None = None,
    ) -> None:
        self._owns_client = client is None
        if client is None:
            url = resolve_base_url(base_url)
            # An environment proxy would carry a plain-http key or token off the machine.
            client = httpx.Client(base_url=url, timeout=timeout, trust_env=httpx.URL(url).scheme == 'https')
        else:
            if base_url is not None:
                raise ValueError('a client of your own already carries its base URL; pass one or the other')
            require_absolute_url(client.base_url, "the supplied client's base_url")
            if AUTH_HEADER in client.headers:
                # httpx MERGES client-level headers into every request, so a default here would reach
                # `users.register`, which this module declares unauthenticated and the gateway reads
                # as a registration by whoever that credential names.
                raise ValueError(f'the supplied client carries a default {AUTH_HEADER} header; pass the key as api_key')
            if client.auth is not None:
                # An auth flow reaches the same requests by another route: httpx runs it on every
                # one, so it would sign `users.register` too.
                raise ValueError(
                    f'the supplied client carries an auth flow, which sets {AUTH_HEADER} on every '
                    f'request including `users.register`; pass the key as api_key'
                )
        self._client = client
        self.api_key = resolve_api_key(api_key)
        self._platform_version_checked = False

    @property
    def base_url(self) -> str:
        """The platform URL this client resolved and reaches."""
        return str(self._client.base_url)

    # --- endpoints ---------------------------------------------------------------------------

    def auth_config(self) -> AuthConfig:
        """The sign-ins this platform takes."""
        return self._get(routes.AUTH_CONFIG, AuthConfig, auth=Auth.NONE)

    def register_timeout(self) -> httpx.Timeout:
        """The bound on `users.register` for a credential of any sign-in this platform takes, from `auth.config`.

        The gateway checks the credential with the identity provider inside the call, and a caller that gives
        up first leaves a key behind that it can never read.
        """
        return longest_register_timeout(self.auth_config())

    # `users.register` checks the credential with its identity provider before it answers.
    DEFAULT_REGISTER_TIMEOUT: ClassVar[httpx.Timeout] = httpx.Timeout(90.0)

    def register(
        self, request: RegisterRequest, *, timeout: httpx.Timeout = DEFAULT_REGISTER_TIMEOUT
    ) -> RegisterResponse:
        """Create-or-return a user, KEEPING any key it returns — the next call is authenticated.

        A key comes back only on a first registration or a `rotate`; a repeat registration answers
        `existing` with none, and the client goes on holding whatever it already had. Without `timeout`
        it waits `DEFAULT_REGISTER_TIMEOUT`; `register_timeout()` gives the bound `auth.config` implies.
        """
        response = self._post(routes.USERS_REGISTER, request, RegisterResponse, auth=Auth.NONE, timeout=timeout)
        if response.api_key is not None:
            self.api_key = response.api_key
        return response

    def me(self) -> MeResponse:
        return self._get(routes.USERS_ME, MeResponse)

    def user_settings(self) -> UserSettings:
        return self._get(routes.USERS_SETTINGS_GET, UserSettings)

    def set_user_settings(self, settings: UserSettings) -> UserSettings:
        """Change the settings of the caller, and answer the settings that the platform holds then."""
        return self._post(routes.USERS_SETTINGS_SET, settings, UserSettings)

    def program_terms(self, program: Program) -> Terms | None:
        """The current terms of `program`, or None where it has none. It sends no key."""
        return self._get(routes.TERMS_GET, TermsResponse, query=ProgramQuery(program=program), auth=Auth.NONE).terms

    def program_entry(self, program: Program) -> ProgramEntry | None:
        """The caller's entry in `program`, which holds the terms version it accepted last."""
        return self._get(routes.PROGRAMS_ENTRY, ProgramEntryResponse, query=ProgramQuery(program=program)).entry

    def accept_platform_terms(self, version: str) -> ProgramEntry:
        """Record that the person accepted the platform terms of `version`. A repeat keeps the time of the first
        acceptance."""
        return self._post(routes.PLATFORM_ACCEPT_TERMS, AcceptTermsRequest(terms_version=version), ProgramEntry)

    def billing_account(self, org: OrgSlug) -> BillingAccount:
        return self._get(routes.BILLING_ACCOUNT, BillingAccount, query=BillingOrgQuery(org=org))

    def pricing(self) -> Pricing:
        """The public price list. It sends no key."""
        return self._get(routes.PRICING_GET, Pricing, auth=Auth.NONE)

    def create_purchase(self, request: BillingPurchaseCreateRequest) -> PurchaseView:
        return self._post(routes.BILLING_PURCHASES_CREATE, request, PurchaseView)

    def get_purchase(self, purchase_id: PurchaseId) -> PurchaseView:
        return self._get(routes.BILLING_PURCHASES_GET, PurchaseView, query=BillingPurchaseGetQuery(id=purchase_id))

    def list_purchases(
        self,
        org: OrgSlug,
        *,
        after: PurchaseId | None = None,
        limit: int = DEFAULT_PURCHASE_PAGE_SIZE,
        order: ListOrder | None = None,
    ) -> PurchaseListResponse:
        """Read one history page, oldest first. Pass its `next` as `after` until `next` is None. A platform older than
        `order` ignores it."""
        query = BillingPurchaseListQuery(org=org, after=after, limit=limit, order=order)
        return self._get(routes.BILLING_PURCHASES_LIST, PurchaseListResponse, query=query)

    def list_ledger(self, org: OrgSlug, *, before: int | None = None, limit: int | None = None) -> LedgerListResponse:
        """One page of the credit ledger of `org`, newest first. Pass its `next` as `before` until `next` is None."""
        query = BillingLedgerListQuery(org=org, before=before, limit=limit)
        return self._get(routes.BILLING_LEDGER_LIST, LedgerListResponse, query=query)

    def credit_expiry(self, org: OrgSlug) -> CreditExpiry:
        """The available credits of `org`, and the time at which they expire."""
        return self._get(routes.BILLING_CREDITS_EXPIRY, CreditExpiry, query=BillingOrgQuery(org=org))

    def redeem_coupon(self, code: CouponCode) -> CouponRedemption:
        """Add the credits of a coupon to the caller's personal organization. The platform refuses a code that is
        unknown, used, expired or revoked."""
        return self._post(routes.BILLING_COUPONS_REDEEM, CouponRedeemRequest(code=code), CouponRedemption)

    def create_submission(self, plan: EvalPlan) -> SubmissionCreateResponse:
        """Run one plan. A plan that states its own tasks runs for an organization of the caller. The
        caller's personal organization runs one with no customer grant."""
        return self._post(routes.SUBMISSIONS_CREATE, plan, SubmissionCreateResponse)

    def resolve_plan(self, plan: EvalPlan) -> ResolvedPlan:
        """The plan as it would run, with nothing filed."""
        return self._post(routes.SUBMISSIONS_RESOLVE, plan, ResolvedPlan)

    def list_submissions(
        self,
        *,
        after: SubmissionId | None = None,
        limit: int | None = None,
        order: ListOrder | None = None,
        search: str | None = None,
        status: list[SubmissionStatus] | None = None,
        kind: Executor | None = None,
    ) -> SubmissionListResponse:
        """One page of the caller's submissions, oldest first — or every user's, for an admin or
        service principal. Pass a page's `next` as `after` for the page after it.

        `search`, `status` and `kind` keep the runs that match each of them (`SubmissionListQuery`). A platform older
        than a filter or than `order` ignores it.
        """
        query = SubmissionListQuery(after=after, limit=limit, order=order, search=search, status=status, kind=kind)
        return self._get(routes.SUBMISSIONS_LIST, SubmissionListResponse, query=query)

    # The view is a discriminated union rather than a model, so it validates through an adapter.
    # Built once, because building one costs more than the validation it then does.
    _SUBMISSION_VIEW: ClassVar[TypeAdapter[SubmissionView]] = TypeAdapter(SubmissionView)

    def get_submission(self, submission_id: SubmissionId) -> SubmissionView:
        query = SubmissionGetQuery(id=submission_id)
        return self._SUBMISSION_VIEW.validate_json(self._send('GET', routes.SUBMISSIONS_GET, query=query).content)

    def list_artifacts(
        self,
        submission_id: SubmissionId,
        *,
        eval: EvalRef | None = None,
        prefix: str | None = None,
        after: str | None = None,
        limit: int | None = None,
    ) -> ArtifactListResponse:
        """One page of the objects a finished submission wrote, in key order.

        `prefix` keeps the page to one directory under the submission, and a page's `next` is the
        `after` of the page behind it. A failed submission that carries `scores` lists too. Any other
        submission short of finished is refused `bad_request`. `eval` picks one eval of a submission of several;
        None lists the records of its first eval. An eval the submission does not run is refused `bad_request`. A
        platform that sends no `evals` on a view ignores `eval`.
        """
        query = SubmissionArtifactsQuery(id=submission_id, eval=eval, prefix=prefix, after=after, limit=limit)
        return self._get(routes.SUBMISSIONS_ARTIFACTS, ArtifactListResponse, query=query)

    def get_report(self, submission_id: SubmissionId, version: ReportVersionId) -> str:
        """The HTML document of one delivered report of a rig plan. `version` is the `id` of an entry of
        `report_versions`, and the last entry is the latest report. An unknown `version` is refused `not_found`."""
        query = SubmissionReportQuery(id=submission_id, version=version)
        return self._send('GET', routes.SUBMISSIONS_REPORT, query=query).text

    def get_interim_report(self, submission_id: SubmissionId, *, dark: bool = False) -> str:
        """The HTML report of a rig plan from the results that it has now. `dark` gives the dark palette alone, for a
        page with a dark ground."""
        query = SubmissionInterimReportQuery(id=submission_id, dark=dark)
        return self._send('GET', routes.SUBMISSIONS_INTERIM_REPORT, query=query).text

    def list_episodes(self, submission_id: SubmissionId) -> SubmissionEpisodesResponse:
        """Every episode of a run, each with its outcome, its duration and its pages."""
        query = SubmissionGetQuery(id=submission_id)
        return self._get(routes.SUBMISSIONS_EPISODES, SubmissionEpisodesResponse, query=query)

    def get_replay_grant(
        self, submission_id: SubmissionId, *, eval: EvalRef | None = None, episode: int | None = None
    ) -> ReplayGrant:
        """The address of the private replay of a run, or of one `episode` of it, and a grant that `read_replay` takes.

        A 404 says that the caller has no private replay of this run: the replay is public, ended or not built, or the
        platform has no private replays. A 503 says that the platform is not configured for them. `replay` of the run
        and of its episodes links a public replay. Call this again when the grant expires.
        """
        query = SubmissionReplayQuery(id=submission_id, eval=eval, episode=episode)
        return self._get(routes.SUBMISSIONS_REPLAY, ReplayGrant, query=query)

    def read_replay(self, grant: ReplayGrant, address: str | None = None) -> bytes:
        """One file of a private replay: the page at `grant.url`, or the file at `address`, as the page names it.

        The grant goes in a header, over TLS, and to the host of `grant.url` alone. The API key does not go there.
        """
        page = httpx.URL(grant.url)
        file = page if address is None else page.join(address)
        if (file.scheme, file.host, file.port) != ('https', page.host, page.port):
            raise ValueError(f'a grant for {page.host} goes to https://{page.netloc.decode()} alone, not to {file}')
        headers = {AUTH_HEADER: f'Bearer {grant.grant.get_secret_value()}'}
        response = self._client.get(file, headers=headers, follow_redirects=False)
        if not response.is_success:
            raise PlatformError.synthesized(
                response.status_code, f'{file.host} answered HTTP {response.status_code} for a file of the replay'
            )
        return response.content

    def create_share(self, request: ShareCreateRequest) -> ShareView:
        """Make a link that opens a page of a run for a person with no account. The caller is a member of the
        organization of the run. After a 502, a 503 or no answer, send the same `request` again."""
        return self._post(routes.SHARES_CREATE, request, ShareView)

    def list_shares(
        self, submission_id: SubmissionId | None = None, *, after: ShareId | None = None, limit: int | None = None
    ) -> ShareListResponse:
        """One page of the share links of the caller's organizations, newest first, or of one submission. Pass its
        `next` as `after` until `next` is None."""
        query = ShareListQuery(submission_id=submission_id, after=after, limit=limit)
        return self._get(routes.SHARES_LIST, ShareListResponse, query=query)

    def revoke_share(self, share: ShareId) -> ShareView:
        """Close a share link. The answer is `revoked` after the platform confirms that the link opens nothing. After a
        502 or a 503 the link can still open: call this again."""
        return self._post(routes.SHARES_REVOKE, ShareRevokeRequest(id=share), ShareView)

    def cancel_submission(self, request: CancelRequest) -> CancelResponse:
        return self._post(routes.SUBMISSIONS_CANCEL, request, CancelResponse)

    def set_station(self, submission_id: SubmissionId, station: StationName) -> StationResponse:
        """Set the station that runs the rest of a rig plan that has not ended. Recorded episodes stay. The same call
        again changes nothing, so repeat it after a 503 or no answer."""
        request = StationRequest(id=submission_id, station=station)
        return self._post(routes.SUBMISSIONS_STATION, request, StationResponse)

    def rankings(self, *, board: BoardRef) -> RankingsResponse:
        """One board by slug."""
        query = RankingsQuery(board=board)
        return self._get(routes.RANKINGS_GET, RankingsResponse, query=query, auth=Auth.OPTIONAL)

    def list_boards(self) -> BoardListResponse:
        """The boards this caller can read: the public ones, plus their tenant's once a key is set."""
        return self._get(routes.RANKINGS_LIST, BoardListResponse, auth=Auth.OPTIONAL)

    def list_leaderboards(self, tag: LeaderboardTag) -> LeaderboardListResponse:
        """The leaderboards of one tag, in the order of their positions in it."""
        query = LeaderboardListQuery(tag=tag)
        return self._get(routes.LEADERBOARDS_LIST, LeaderboardListResponse, query=query, auth=Auth.NONE)

    def list_leaderboard_evals(self, tag: LeaderboardTag) -> LeaderboardEvalListResponse:
        """The leaderboards of one tag, read for the slug and the eval of each alone."""
        query = LeaderboardListQuery(tag=tag)
        return self._get(routes.LEADERBOARDS_LIST, LeaderboardEvalListResponse, query=query, auth=Auth.NONE)

    def get_leaderboard(self, leaderboard: LeaderboardRef) -> LeaderboardResponse:
        """One leaderboard and its rows. The parts of the same version take the `version` it answers."""
        query = LeaderboardQuery(leaderboard=leaderboard)
        return self._get(routes.LEADERBOARDS_GET, LeaderboardResponse, query=query, auth=Auth.NONE)

    def leaderboard_charts(
        self,
        leaderboard: LeaderboardRef,
        *,
        version: LeaderboardVersionId | None = None,
        task: LeaderboardTaskId | None = None,
    ) -> LeaderboardChartsResponse:
        """The charts over one task, or over every task."""
        query = LeaderboardChartsQuery(leaderboard=leaderboard, version=version, task=task)
        return self._get(routes.LEADERBOARDS_CHARTS, LeaderboardChartsResponse, query=query, auth=Auth.NONE)

    def leaderboard_episodes(
        self, leaderboard: LeaderboardRef, *, version: LeaderboardVersionId | None = None
    ) -> LeaderboardEpisodesResponse:
        """Every episode that the leaderboard lists."""
        query = LeaderboardPartQuery(leaderboard=leaderboard, version=version)
        return self._get(routes.LEADERBOARDS_EPISODES, LeaderboardEpisodesResponse, query=query, auth=Auth.NONE)

    def leaderboard_progress(
        self, leaderboard: LeaderboardRef, *, version: LeaderboardVersionId | None = None
    ) -> LeaderboardProgressResponse:
        """The progress panels of each row."""
        query = LeaderboardPartQuery(leaderboard=leaderboard, version=version)
        return self._get(routes.LEADERBOARDS_PROGRESS, LeaderboardProgressResponse, query=query, auth=Auth.NONE)

    def leaderboard_models(self) -> LeaderboardModelsResponse:
        """The model families that a leaderboard row can name."""
        return self._get(routes.LEADERBOARDS_MODELS, LeaderboardModelsResponse, auth=Auth.NONE)

    def catalog_evals(self) -> EvalListResponse:
        """The evals a plan of this key may name. The catalogue expands one into its tasks."""
        return self._get(routes.CATALOG_EVALS, EvalListResponse)

    def catalog_tasks(self) -> TaskListResponse:
        """The tasks a plan may compose, for each organization of this key. A key in no organization is refused
        `forbidden`."""
        return self._get(routes.CATALOG_TASKS, TaskListResponse)

    def catalog_embodiments(self) -> EmbodimentListResponse:
        """The real robots that a new plan can name now, for the organizations of this key. The list changes, and it
        holds no simulator."""
        return self._get(routes.CATALOG_EMBODIMENTS, EmbodimentListResponse)

    def file_own_task(self, org: OrgSlug, text: OwnTaskTextInput, *, replaces: TaskRef | None = None) -> OwnTaskView:
        """File a task that `org` writes for itself, or the next version of its own task `replaces`. The task then waits
        for the check of the staff. An organization that the platform did not invite is refused `forbidden`. After no
        answer, read `own_tasks` before you file the text again: a second call files a second task."""
        request = OwnTaskFileRequest(org=org, text=text, replaces=replaces)
        return self._post(routes.OWN_TASKS_FILE, request, OwnTaskView)

    def own_tasks(self, org: OrgSlug) -> OwnTaskListResponse:
        """Every version of the own tasks of `org`, newest first."""
        return self._get(routes.OWN_TASKS_LIST, OwnTaskListResponse, query=OwnTaskListQuery(org=org))

    def own_task(self, task_id: TaskRef) -> OwnTaskView:
        """One version of an own task. The task of an organization that the caller is not in is refused `not_found`."""
        return self._get(routes.OWN_TASKS_GET, OwnTaskView, query=OwnTaskGetQuery(id=task_id))

    def accept_own_task(self, task_id: TaskRef, change: int) -> OwnTaskView:
        """Accept, for the organization, the text that the staff changed, which approves the task. `change` is the
        `change` of the view that the person read. The platform answers 409 where the task has a newer step."""
        return self._post(routes.OWN_TASKS_ACCEPT, OwnTaskAcceptRequest(id=task_id, change=change), OwnTaskView)

    def withdraw_own_task(self, task_id: TaskRef, reason: str) -> OwnTaskView:
        """Take an own task from new plans. A filed plan keeps it."""
        return self._post(routes.OWN_TASKS_WITHDRAW, OwnTaskWithdrawRequest(id=task_id, reason=reason), OwnTaskView)

    # --- plumbing ----------------------------------------------------------------------------

    # Validated from the raw bytes, never from a decoded object: an id is hex text on the wire and
    # only the JSON schema enforces that, so decoding first would take a number as well.
    def _get(self, path: str, model: type[M], *, query: BaseModel | None = None, auth: Auth = Auth.REQUIRED) -> M:
        return model.model_validate_json(self._send('GET', path, query=query, auth=auth).content)

    def _post(
        self,
        path: str,
        request: BaseModel,
        model: type[M],
        *,
        auth: Auth = Auth.REQUIRED,
        timeout: httpx.Timeout | None = None,
    ) -> M:
        # A write is applied before its answer names the platform's version, so the version is read first.
        if not self._platform_version_checked:
            self.auth_config()
        # This dump reveals the secrets a request carries. Every other dump masks them.
        body = request.model_dump(mode='json', context={REVEAL_SECRETS: True})
        # None keeps the client's own timeout.
        sent = self._send(
            'POST', path, json=body, auth=auth, timeout=httpx.USE_CLIENT_DEFAULT if timeout is None else timeout
        )
        return model.model_validate_json(sent.content)

    @staticmethod
    def _require_platform_version(response: httpx.Response) -> None:
        """Refuse an answer from a platform that serves a contract older than `MIN_PLATFORM_VERSION`."""
        named = response.headers.get(PLATFORM_VERSION_HEADER)
        try:
            served = Version(named) if named is not None else None
        except InvalidVersion:
            served = None
        if served is not None and served >= MIN_PLATFORM_VERSION:
            return
        if named is None:
            serves = 'a contract too old to name its version'
        elif served is None:
            serves = f'a contract it names as {named!r}, which is not a version'
        else:
            serves = f'contract {served}'
        raise PlatformError.synthesized(
            response.status_code,
            f'{response.request.url.host} serves {serves}; positronic-platform-client {CLIENT_VERSION} '
            f'needs {MIN_PLATFORM_VERSION} or later. Use a client older than {MIN_PLATFORM_VERSION}, or ask the '
            'platform operator to upgrade the platform',
        )

    def _send(
        self, method: str, path: str, *, query: BaseModel | None = None, auth: Auth = Auth.REQUIRED, **kwargs: Any
    ) -> httpx.Response:
        # `exclude_none` is what makes an unset parameter absent from the URL rather than an empty
        # value, which the gateway would have to tell apart from a caller that meant the empty string.
        if query is not None:
            kwargs['params'] = query.model_dump(mode='json', exclude_none=True)
        headers: dict[str, str] = {CLIENT_VERSION_HEADER: str(CLIENT_VERSION)}
        if auth is Auth.REQUIRED and self.api_key is None:
            raise ValueError(f'{path} needs an API key: pass api_key=, set {API_KEY_ENV}, or call register() first')
        if auth is not Auth.NONE and self.api_key is not None:
            headers[AUTH_HEADER] = f'Bearer {self.api_key}'
        response = self._client.request(method, path, headers=headers, **kwargs)
        # Not `>= 400`: httpx follows no redirect by default, so a 3xx arrives here with a body that
        # is not an envelope and would surface as a parse error instead of the promised PlatformError.
        if not 200 <= response.status_code < 300:
            try:
                payload: object = response.json()
            except ValueError:
                # A failure need not carry an envelope at all: a proxy's HTML 502 arrives here too.
                payload = response.text
            raise PlatformError.from_payload(response.status_code, payload)
        # Only a 2xx: a proxy's error page names no version, and calling it an old platform would hide the fault.
        self._require_platform_version(response)
        self._platform_version_checked = True
        return response

    def close(self) -> None:
        """Close the underlying transport, unless the caller supplied its own client."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()
