"""PlatformClient: one method per endpoint, over a stub transport."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
import pytest
from platform_client import routes
from platform_client.billing import CREDIT_SCALE, BillingAccount, PurchaseListResponse, PurchaseView, Tariff
from platform_client.boards import BoardRef
from platform_client.catalog import EmbodimentSummary, StationSummary
from platform_client.client import (
    API_KEY_ENV,
    API_URL_ENV,
    AUTH_HEADER,
    CLIENT_VERSION,
    CLIENT_VERSION_HEADER,
    DEFAULT_PLATFORM_URL,
    MIN_PLATFORM_VERSION,
    PLATFORM_VERSION_HEADER,
    PlatformClient,
    resolve_api_key,
    resolve_base_url,
)
from platform_client.enums import (
    BoardVisibility,
    ErrorCode,
    Executor,
    KeyStatus,
    ListOrder,
    OnExhausted,
    OwnTaskState,
    QuotaSubject,
    ReasonCode,
    RigShape,
    ShareKind,
    ShareState,
    StationName,
    SubmissionStatus,
    Wire,
)
from platform_client.errors import (
    EMBODIMENTS_DETAIL,
    EVALS_DETAIL,
    REASON_CODE_DETAIL,
    STATIONS_DETAIL,
    TASKS_DETAIL,
    PlatformError,
)
from platform_client.eval_plan import (
    REVEAL_SECRETS,
    Endpoint,
    EvalPlan,
    HostPortAddress,
    PrivateEval,
    Sample,
    TaskNode,
    credential_from_file,
    plan_of_image,
)
from platform_client.identity_providers import GITHUB_REGISTER_TIMEOUT, timeout_after_deadline
from platform_client.ids import (
    ApiKey,
    LeaderboardVersionId,
    OrgSlug,
    PackageId,
    PurchaseId,
    ReportVersionId,
    ShareId,
    SubmissionId,
    TransactionKey,
)
from platform_client.leaderboards import (
    PRIMARY_METRIC,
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
from platform_client.own_tasks import OwnTaskTextInput
from platform_client.policy_images import PolicyImage
from platform_client.requests import BillingPurchaseCreateRequest, CancelRequest, RegisterRequest, ShareCreateRequest
from platform_client.responses import (
    QUOTA_SUBMISSIONS_DAY,
    ArtifactListResponse,
    AuthConfig,
    BoardListResponse,
    CancelResponse,
    MeResponse,
    PendingSubmissionView,
    RankingsResponse,
    RegisterResponse,
    ReplayGrant,
    ResolvedPlan,
    StationResponse,
    SubmissionCreateResponse,
    SubmissionListResponse,
    UserSettings,
)
from platform_client.tasks import TaskRef
from positronic_evals.evals import EvalRef
from pydantic import SecretStr, ValidationError

BASE = 'http://gateway.test'
KEY = ApiKey('pk_live_secret')
AT = '2026-03-04T05:06:07Z'
# What a platform built against this client names in every answer.
SERVES_THIS_CLIENT = {PLATFORM_VERSION_HEADER: str(CLIENT_VERSION)}


GITHUB_ONLY_AUTH_CONFIG = {'github_registration': True, 'workos': None}


class Gateway:
    """Records the requests it was handed and answers a canned payload.

    `auth.config`, which the client reads before its first write, answers `auth_config`; None answers it the
    canned payload too, for a test of that route.
    """

    def __init__(
        self,
        status: int,
        payload: object,
        *,
        headers: dict[str, str] = SERVES_THIS_CLIENT,
        auth_config: object | None = GITHUB_ONLY_AUTH_CONFIG,
    ) -> None:
        self.status = status
        self.payload = payload
        self.headers = headers
        self.auth_config = auth_config
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == routes.AUTH_CONFIG and self.auth_config is not None:
            return httpx.Response(200, json=self.auth_config, headers=self.headers)
        return httpx.Response(self.status, json=self.payload, headers=self.headers)

    def request(self) -> httpx.Request:
        assert self.requests, 'no request reached the gateway'
        return self.requests[-1]

    def body(self) -> dict:
        return json.loads(self.request().content)


def make_client(gateway: Gateway, *, api_key: ApiKey | None = KEY) -> PlatformClient:
    transport = httpx.MockTransport(gateway)
    return PlatformClient(client=httpx.Client(base_url=BASE, transport=transport), api_key=api_key)


PURCHASE_PACKAGE = {'id': 'configured-package', 'credit_units': CREDIT_SCALE, 'amount_minor': 17, 'currency': 'jpy'}
PURCHASE_BODY = {
    'id': 'opaque-purchase-id',
    'package': PURCHASE_PACKAGE,
    'initiated_by': 'a0',
    'created_at': AT,
    'checkout_url': 'https://checkout.stripe.com/accepted',
}


def test_billing_account_reads_the_member_role_balance_and_explicit_package_money():
    gateway = Gateway(
        200,
        {
            'org': 'acme',
            'mode': 'pay_as_you_go',
            'billing_role': 'none',
            'balance': {'posted_units': 60, 'reserved_units': 12},
            'tariff': Tariff.for_rates(CREDIT_SCALE // 6, CREDIT_SCALE, duration_rounding_sec=30).model_dump(
                mode='json'
            ),
            'packages': [PURCHASE_PACKAGE],
        },
    )
    response = make_client(gateway).billing_account(OrgSlug('acme'))
    assert isinstance(response, BillingAccount)
    assert response.balance.available_units == 48
    assert gateway.request().method == 'GET'
    assert gateway.request().url.path == routes.BILLING_ACCOUNT
    assert dict(gateway.request().url.params) == {'org': 'acme'}
    assert gateway.request().headers[AUTH_HEADER] == f'Bearer {KEY}'


def test_a_credit_purchase_posts_only_organization_package_and_transaction_identity():
    gateway = Gateway(200, PURCHASE_BODY)
    request = BillingPurchaseCreateRequest(
        org=OrgSlug('acme'),
        package_id=PackageId('configured-package'),
        transaction_key=TransactionKey('frozen-retry-key'),
    )
    response = make_client(gateway).create_purchase(request)
    assert isinstance(response, PurchaseView)
    assert gateway.request().method == 'POST'
    assert gateway.request().url.path == routes.BILLING_PURCHASES_CREATE
    assert gateway.body() == {'org': 'acme', 'package_id': 'configured-package', 'transaction_key': 'frozen-retry-key'}


def test_reading_a_purchase_keeps_its_opaque_identifier_in_the_query():
    gateway = Gateway(200, PURCHASE_BODY)
    response = make_client(gateway).get_purchase(PurchaseId('opaque-purchase-id'))
    assert response.id == 'opaque-purchase-id'
    assert gateway.request().method == 'GET'
    assert gateway.request().url.path == routes.BILLING_PURCHASES_GET
    assert dict(gateway.request().url.params) == {'id': 'opaque-purchase-id'}


def test_purchase_history_defaults_to_a_bounded_page_and_keeps_its_continuation():
    gateway = Gateway(200, {'purchases': [PURCHASE_BODY], 'next': 'opaque-purchase-id'})
    response = make_client(gateway).list_purchases(OrgSlug('acme'))
    assert isinstance(response, PurchaseListResponse)
    assert response.purchases[0].package.amount_minor == 17
    assert gateway.request().method == 'GET'
    assert gateway.request().url.path == routes.BILLING_PURCHASES_LIST
    assert dict(gateway.request().url.params) == {'org': 'acme', 'limit': '50'}
    assert response.next == 'opaque-purchase-id'


def test_purchase_history_sends_the_previous_page_cursor_and_requested_limit():
    gateway = Gateway(200, {'purchases': [], 'next': None})
    response = make_client(gateway).list_purchases(OrgSlug('acme'), after=PurchaseId('last-seen'), limit=200)
    assert dict(gateway.request().url.params) == {'org': 'acme', 'after': 'last-seen', 'limit': '200'}
    assert response.purchases == [] and response.next is None


def test_the_client_refuses_a_payable_link_after_a_purchase_enters_review():
    gateway = Gateway(200, {**PURCHASE_BODY, 'review_reason': 'payment identity conflict'})
    with pytest.raises(ValidationError, match='payable link'):
        make_client(gateway).get_purchase(PurchaseId('opaque-purchase-id'))


def test_register_posts_the_body_unauthenticated_and_parses_the_response():
    gateway = Gateway(200, {'user_id': 'a0', 'artifact_location': 's3://b/users/a0/', 'key_status': 'existing'})
    client = make_client(gateway, api_key=None)

    response = client.register(RegisterRequest(credential='token', alias='demo'))

    assert isinstance(response, RegisterResponse)
    assert response.user_id == 0xA0
    assert response.key_status is KeyStatus.existing
    assert response.api_key is None
    assert gateway.request().url.path == routes.USERS_REGISTER
    assert gateway.request().method == 'POST'
    assert 'authorization' not in gateway.request().headers
    assert gateway.body() == {'credential': 'token', 'alias': 'demo', 'rotate': False}


def test_register_without_a_timeout_sends_one_request_that_outwaits_the_clients_own_timeout():
    """One method per endpoint: the caller reads the bound `auth.config` implies through `register_timeout()`."""
    body = {'user_id': 'a0', 'artifact_location': 's3://b/users/a0/', 'key_status': 'existing'}
    gateway = Gateway(200, body)
    client = PlatformClient(client=httpx.Client(base_url=BASE, transport=httpx.MockTransport(gateway), timeout=30.0))

    client.register(RegisterRequest(credential='token'))

    assert gateway.request().url.path == routes.USERS_REGISTER
    assert gateway.request().extensions['timeout'] == httpx.Timeout(90.0).as_dict()


def test_a_platform_without_auth_config_is_refused():
    with pytest.raises(PlatformError):
        make_client(Gateway(404, {'detail': 'Not Found'}, auth_config=None)).auth_config()


@pytest.mark.parametrize('deadline', [0, -1, float('inf'), float('nan'), 10**9])
def test_a_workos_deadline_that_makes_no_timeout_is_refused(deadline: float):
    workos = {'client_id': 'c', 'authkit_domain': 'a.authkit.app', 'register_deadline_s': deadline}

    with pytest.raises(ValidationError):
        AuthConfig.model_validate({'github_registration': False, 'workos': workos})


def test_register_waits_the_timeout_it_is_given():
    body = {'user_id': 'a0', 'artifact_location': 's3://b/users/a0/', 'key_status': 'existing'}
    gateway = Gateway(200, body)

    make_client(gateway, api_key=None).register(
        RegisterRequest(credential='token'), timeout=timeout_after_deadline(75.0)
    )

    assert gateway.request().extensions['timeout'] == timeout_after_deadline(75.0).as_dict()


@pytest.mark.parametrize(
    ('status', 'config', 'expected'),
    [
        (200, {'github_registration': True, 'workos': None}, GITHUB_REGISTER_TIMEOUT),
        (
            200,
            {
                'github_registration': False,
                'workos': {'client_id': 'c', 'authkit_domain': 'a.authkit.app', 'register_deadline_s': 200.0},
            },
            timeout_after_deadline(200.0),
        ),
        (
            200,
            {
                'github_registration': True,
                'workos': {'client_id': 'c', 'authkit_domain': 'a.authkit.app', 'register_deadline_s': 1.0},
            },
            GITHUB_REGISTER_TIMEOUT,
        ),
        (
            200,
            {
                'github_registration': False,
                'workos': {'client_id': 'c', 'authkit_domain': 'a.authkit.app', 'register_deadline_s': 1.0},
            },
            timeout_after_deadline(1.0),
        ),
    ],
    ids=['GitHub only', 'a slow WorkOS check', 'a fast WorkOS check beside GitHub', 'WorkOS only'],
)
def test_the_register_timeout_covers_the_longest_check_the_platform_names(status, config, expected):
    """The gateway owns its WorkOS deadline and states it in `auth.config`; GitHub keeps its own figure."""
    assert make_client(Gateway(status, config, auth_config=None)).register_timeout() == expected


def test_a_failing_auth_config_is_no_reason_to_guess_a_register_timeout():
    with pytest.raises(PlatformError):
        make_client(Gateway(500, {'detail': 'boom'}, auth_config=None)).register_timeout()


def test_auth_config_reads_the_sign_ins_without_a_key():
    workos = {'client_id': 'client_01', 'authkit_domain': 'a.authkit.app', 'register_deadline_s': 75.0}
    config = {'github_registration': False, 'workos': workos}
    gateway = Gateway(200, config, auth_config=None)

    answer = make_client(gateway).auth_config()

    assert isinstance(answer, AuthConfig)
    assert answer.workos is not None and answer.workos.client_id == 'client_01'
    assert gateway.request().url.path == routes.AUTH_CONFIG
    assert gateway.request().method == 'GET'
    assert 'authorization' not in gateway.request().headers


@pytest.mark.parametrize(('url', 'trusts_env'), [('http://127.0.0.1:8080', False), ('https://gateway.example', True)])
def test_a_plain_http_platform_ignores_an_environment_proxy(url: str, trusts_env: bool, monkeypatch):
    """`HTTP_PROXY` with no matching `NO_PROXY` would carry a plain-http key or token off the machine."""
    built: list[dict[str, Any]] = []
    real_client = httpx.Client

    def record(**kwargs: Any) -> httpx.Client:
        built.append(kwargs)
        return real_client(**kwargs)

    monkeypatch.setattr(httpx, 'Client', record)
    with PlatformClient(url):
        pass

    assert built[0]['trust_env'] is trusts_env


def test_register_sends_no_key_even_when_the_client_holds_one():
    gateway = Gateway(200, {'user_id': 'a0', 'artifact_location': 's3://b/users/a0/', 'key_status': 'existing'})
    make_client(gateway).register(RegisterRequest(credential='token'))
    assert 'authorization' not in gateway.request().headers


def test_register_carries_back_a_minted_key():
    gateway = Gateway(
        200,
        {'user_id': 'a0', 'artifact_location': 's3://b/users/a0/', 'api_key': 'pk_live_new', 'key_status': 'created'},
    )
    response = make_client(gateway, api_key=None).register(RegisterRequest(credential='token'))
    assert response.api_key == 'pk_live_new'
    assert response.key_status is KeyStatus.created


def test_a_minted_key_that_is_blank_is_a_malformed_response():
    # The record refuses a blank key too, but a command builds that record after the request has
    # returned, where the refusal is a traceback out of a mint already spent. One owner, here.
    gateway = Gateway(
        200, {'user_id': 'a0', 'artifact_location': 's3://b/users/a0/', 'api_key': '  ', 'key_status': 'created'}
    )
    with pytest.raises(ValidationError, match='no api_key came with it'):
        make_client(gateway, api_key=None).register(RegisterRequest(credential='token'))


def test_register_keeps_the_key_it_is_given_so_the_next_call_is_authenticated():
    gateway = Gateway(
        200,
        {'user_id': 'a0', 'artifact_location': 's3://b/users/a0/', 'api_key': 'pk_live_new', 'key_status': 'created'},
    )
    client = make_client(gateway, api_key=None)

    client.register(RegisterRequest(credential='token'))

    assert client.api_key == 'pk_live_new'


def test_a_registration_that_carries_no_key_leaves_the_one_already_held():
    # A repeat registration answers `existing` with no key: the caller's working key is not a thing
    # to clear, and clearing it would break the very next authenticated call.
    gateway = Gateway(200, {'user_id': 'a0', 'artifact_location': 's3://b/users/a0/', 'key_status': 'existing'})
    client = make_client(gateway)

    client.register(RegisterRequest(credential='token'))

    assert client.api_key == KEY


def test_me_sends_the_bearer_token_and_parses_every_limit():
    gateway = Gateway(
        200,
        {
            'user_id': 'a0',
            'alias': 'demo',
            'tenant': 'nebius-2026',
            'plan': 'nebius_competition_2026',
            'quota': [
                {
                    'key': QUOTA_SUBMISSIONS_DAY,
                    'meter': 'submissions',
                    'unit': 'submission',
                    'scale': 1,
                    'window': 'day',
                    'subject': 'user',
                    'scope': [],
                    'limit': 2,
                    'used': 1,
                    'resets_at': AT,
                    'on_exhausted': 'block',
                }
            ],
        },
    )
    response = make_client(gateway).me()

    assert isinstance(response, MeResponse)
    assert response.tenant == 'nebius-2026'
    limit = response.quota_for(QUOTA_SUBMISSIONS_DAY)
    assert limit is not None
    assert (limit.remaining, limit.subject, limit.on_exhausted) == (1, QuotaSubject.user, OnExhausted.block)
    assert gateway.request().url.path == routes.USERS_ME
    assert gateway.request().headers['authorization'] == f'Bearer {KEY}'


@pytest.mark.parametrize('pay_as_you_go', [False, True])
def test_create_submission_sends_the_run_defining_fields(pay_as_you_go):
    body: dict[str, object] = {'submission_id': '1f', 'status': 'pending', 'policy_image_digest': 'sha256:abc'}
    quote = {
        'terms': Tariff.for_rates(1, CREDIT_SCALE, duration_rounding_sec=0).model_dump(),
        'lines': [{'task_pos': 0, 'endpoint': 'candidate', 'count': 1, 'cap_ns': 1, 'max_units': 2}],
        'total_units': 2,
    }
    if pay_as_you_go:
        body['billing'] = {'mode': 'pay_as_you_go', 'state': 'held', 'quote': quote}
    gateway = Gateway(200, body)
    client = make_client(gateway)

    response = client.create_submission(plan_of_image(PolicyImage('org/policy:v1'), EvalRef('fake.smoke')))

    assert isinstance(response, SubmissionCreateResponse)
    assert response.submission_id == 0x1F
    assert response.status is SubmissionStatus.pending
    if pay_as_you_go:
        assert response.billing is not None and response.billing.quote is not None
        assert response.billing.quote.total_units == 2
    else:
        assert response.billing is None
    assert gateway.request().url.path == routes.SUBMISSIONS_CREATE
    assert gateway.body()['endpoints'][0]['image'] == 'org/policy:v1'
    assert gateway.body()['eval'] == 'fake.smoke'
    assert gateway.body()['transaction_key'] is None
    assert 'sample' not in gateway.body()


@pytest.mark.parametrize('sample', [Sample(count=5, seed=7), Sample(percent=10, seed=7)])
def test_create_submission_sends_the_requested_trial_sample(sample):
    gateway = Gateway(200, {'submission_id': '1f', 'status': 'pending'})
    plan = plan_of_image(PolicyImage('org/policy:v1'), EvalRef('fake.smoke'), sample=sample)

    make_client(gateway).create_submission(plan)

    assert gateway.body()['sample'] == sample.model_dump(mode='json')


def test_create_submission_sends_a_registry_password_the_platform_can_use(tmp_path):
    """The request carries the password as plaintext: a masked password opens no registry."""
    gateway = Gateway(200, {'submission_id': '1f', 'status': 'pending'})
    password_file = tmp_path / 'registry-password'
    password_file.write_text('the-registry-password\n')
    plan = plan_of_image(
        PolicyImage('org/policy:v1'), EvalRef('fake.smoke'), credential=credential_from_file('a-reader', password_file)
    )

    make_client(gateway).create_submission(plan)

    assert gateway.body()['endpoints'][0]['image_credential'] == {
        'username': 'a-reader',
        'password': 'the-registry-password',
    }


@pytest.mark.parametrize('pay_as_you_go', [False, True])
def test_resolve_plan_posts_the_plan_and_reads_the_resolved_plan_back(pay_as_you_go):
    resolved = {
        'rig_shape': 'franka',
        'episodes_total': 2,
        'tasks': [
            {
                'task_id': 'stack-the-cubes',
                'endpoints': [
                    {
                        'name': 'a',
                        'kind': 'remote',
                        'wire': 'websocket_tls',
                        'address': {'host': 'a.example', 'port': 443, 'path': '/api/v1/session'},
                        'episodes': 2,
                    }
                ],
                'cap_per_episode_sec': 90,
                'policy_preset': 'example_preset',
                'tote_placement': 'none',
                'start_pose': 'nominal',
                'episode_order': ['a', 'a'],
            }
        ],
    }
    if pay_as_you_go:
        resolved['credit_quote'] = {
            'terms': Tariff.for_rates(1, CREDIT_SCALE, duration_rounding_sec=0).model_dump(),
            'lines': [{'task_pos': 0, 'endpoint': 'a', 'count': 2, 'cap_ns': 1, 'max_units': 4}],
            'total_units': 4,
        }
    gateway = Gateway(200, resolved)
    plan = EvalPlan(
        request_type=PrivateEval(org=OrgSlug('acme')),
        tasks=[TaskNode(task_id=TaskRef('stack-the-cubes'))],
        endpoints=[
            Endpoint(
                name='a',
                wire=Wire.websocket_tls,
                address=HostPortAddress(host='a.example', port=443, path='/api/v1/session'),
            )
        ],
        episodes_per_endpoint=2,
    )

    response = make_client(gateway).resolve_plan(plan)

    assert isinstance(response, ResolvedPlan) and response.episodes_total == 2
    assert response.rig_shape is RigShape.franka
    if pay_as_you_go:
        assert response.credit_quote is not None and response.credit_quote.total_units == 4
    else:
        assert response.credit_quote is None
    assert gateway.request().url.path == routes.SUBMISSIONS_RESOLVE
    assert gateway.body()['episodes_per_endpoint'] == 2


def test_create_submission_reports_a_terminal_unpullable_image_as_a_response():
    gateway = Gateway(200, {'submission_id': '1f', 'status': 'errored', 'reason_code': 'image_unpullable'})
    response = make_client(gateway).create_submission(plan_of_image(PolicyImage('nope'), EvalRef('fake.smoke')))
    assert response.status is SubmissionStatus.errored
    assert response.reason_code is ReasonCode.image_unpullable


def test_list_submissions_parses_every_row():
    gateway = Gateway(
        200,
        {
            'submissions': [
                {
                    'id': '1f',
                    'user_id': 'a0',
                    'alias': None,
                    'status': 'finished',
                    'eval': 'fake.smoke',
                    'received_at': AT,
                    'reason_code': None,
                }
            ]
        },
    )
    response = make_client(gateway).list_submissions()

    assert isinstance(response, SubmissionListResponse)
    assert response.submissions[0].status is SubmissionStatus.finished
    assert gateway.request().url.path == routes.SUBMISSIONS_LIST


def test_get_submission_sends_the_hex_id_and_resolves_the_variant():
    gateway = Gateway(200, {'id': '1f', 'received_at': AT, 'queued_at': AT, 'queue_position': 2, 'status': 'pending'})
    view = make_client(gateway).get_submission(SubmissionId(0x1F))

    assert isinstance(view, PendingSubmissionView)
    assert view.queue_position == 2
    assert gateway.request().url.path == routes.SUBMISSIONS_GET
    assert dict(gateway.request().url.params) == {'id': '1f'}


EPISODE_KEY = 'episodes/0000/meta.json'


def test_list_artifacts_parses_every_entry_and_its_cursor():
    # The cursor is the LAST key of the page, not the first key of the one after it: `after` is
    # exclusive, so a first-unseen cursor would skip one object at every page boundary.
    later_key = f'{EPISODE_KEY}.later'
    gateway = Gateway(
        200,
        {
            'artifacts': [
                {'key': EPISODE_KEY, 'size': 812, 'url': f'{BASE}/signed?sig=beef'},
                {'key': later_key, 'size': 96, 'url': f'{BASE}/signed?sig=feed'},
            ],
            'next': later_key,
        },
    )
    response = make_client(gateway).list_artifacts(SubmissionId(0x1F))

    assert isinstance(response, ArtifactListResponse)
    assert response.artifacts[0].key == EPISODE_KEY
    assert response.artifacts[0].size == 812
    assert response.next == response.artifacts[-1].key
    assert gateway.request().url.path == routes.SUBMISSIONS_ARTIFACTS
    assert dict(gateway.request().url.params) == {'id': '1f'}


def test_list_artifacts_sends_only_the_narrowing_the_caller_named():
    # An unset narrowing is absent rather than empty: a blank `prefix` would list nothing.
    gateway = Gateway(200, {'artifacts': [], 'next': None})
    make_client(gateway).list_artifacts(SubmissionId(0x1F), prefix='episodes/', limit=2)

    assert dict(gateway.request().url.params) == {'id': '1f', 'prefix': 'episodes/', 'limit': '2'}


def test_list_artifacts_names_the_eval_whose_records_it_lists():
    gateway = Gateway(200, {'artifacts': [], 'next': None})
    make_client(gateway).list_artifacts(SubmissionId(0x1F), eval=EvalRef('example.part_b'))

    assert dict(gateway.request().url.params) == {'id': '1f', 'eval': 'example.part_b'}


REPORT_VERSION = ReportVersionId('00000000-0000-4000-8000-000000000001')


def test_get_report_names_the_version_and_answers_the_document_as_it_is():
    document = '<!doctype html><title>Überblick</title>'
    asked: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(200, html=document, headers=SERVES_THIS_CLIENT)

    http = httpx.Client(base_url=BASE, transport=httpx.MockTransport(answer))
    report = PlatformClient(client=http, api_key=KEY).get_report(SubmissionId(0x1F), REPORT_VERSION)

    assert report == document
    (request,) = asked
    assert (request.method, request.url.path) == ('GET', routes.SUBMISSIONS_REPORT)
    assert dict(request.url.params) == {'id': '1f', 'version': REPORT_VERSION}
    assert request.headers[AUTH_HEADER] == f'Bearer {KEY}'


def test_get_report_refuses_an_empty_version_before_the_request():
    gateway = Gateway(200, {})
    with pytest.raises(ValidationError):
        make_client(gateway).get_report(SubmissionId(0x1F), ReportVersionId(''))
    assert gateway.requests == []


def test_a_platform_that_serves_no_report_raises_its_refusal():
    gateway = Gateway(404, {'error': {'code': 'not_found', 'message': f'no route {routes.SUBMISSIONS_REPORT}'}})
    with pytest.raises(PlatformError) as refused:
        make_client(gateway).get_report(SubmissionId(0x1F), REPORT_VERSION)
    assert (refused.value.http_status, refused.value.code) == (404, ErrorCode.not_found)


def test_the_lists_send_the_order_and_each_filter():
    gateway = Gateway(200, {'submissions': [], 'next': None})
    make_client(gateway).list_submissions(
        order=ListOrder.newest_first,
        search='demo',
        status=[SubmissionStatus.running, SubmissionStatus.blocked],
        kind=Executor.rig,
    )
    assert sorted(gateway.request().url.params.multi_items()) == [
        ('kind', 'rig'),
        ('order', 'newest_first'),
        ('search', 'demo'),
        ('status', 'blocked'),
        ('status', 'running'),
    ]

    gateway = Gateway(200, {'purchases': [], 'next': None})
    make_client(gateway).list_purchases(OrgSlug('acme'), order=ListOrder.newest_first)
    assert gateway.request().url.params['order'] == 'newest_first'


def test_a_listed_run_carries_its_phase_its_filer_and_its_charge():
    row = {
        'id': '1f',
        'user_id': 'a0',
        'status': 'running',
        'received_at': AT,
        'phase': {'name': 'a phase of a newer platform', 'queue_position': None, 'awaiting_label': 4},
        'filed_by': 'A Person',
        'charge': {'held_units': 0, 'charged_units': 90_000_000_000},
    }
    (listed,) = make_client(Gateway(200, {'submissions': [row], 'next': None})).list_submissions().submissions
    assert listed.phase is not None and (listed.phase.name, listed.phase.awaiting_label) == (row['phase']['name'], 4)
    assert listed.charge is not None and listed.charge.charged_units == 90_000_000_000
    assert listed.filed_by == 'A Person'


def test_the_price_list_needs_no_key():
    gateway = Gateway(
        200, {'units_per_credit': 60_000_000_000, 'credit_price': None, 'rig': None, 'sim': [], 'sim_examples': []}
    )
    http = httpx.Client(base_url=BASE, transport=httpx.MockTransport(gateway))
    assert PlatformClient(client=http).pricing().units_per_credit == 60_000_000_000
    assert AUTH_HEADER not in gateway.request().headers


LEDGER_CHARGE = {
    'id': 41,
    'created_at': AT,
    'kind': 'a kind of a newer platform',
    'posted_delta': -90_000_000_000,
    'reserved_delta': -120_000_000_000,
    'submission': '1f',
}


def test_list_ledger_reads_a_charge_and_the_page_before_an_entry():
    gateway = Gateway(200, {'entries': [LEDGER_CHARGE], 'next': 41})

    page = make_client(gateway).list_ledger(OrgSlug('acme'), before=60, limit=1)

    assert gateway.request().url.path == routes.BILLING_LEDGER_LIST
    assert dict(gateway.request().url.params) == {'org': 'acme', 'before': '60', 'limit': '1'}
    (entry,) = page.entries
    assert (entry.kind, entry.posted_delta, entry.submission) == (LEDGER_CHARGE['kind'], -90_000_000_000, 0x1F)
    assert page.next == 41


@pytest.mark.parametrize(
    ('answer', 'units'), [({'at': AT, 'units': 60_000_000_000}, 60_000_000_000), (None, None)], ids=['credits', 'none']
)
def test_credit_expiry_reads_the_credits_that_expire(answer: dict[str, object] | None, units: int | None):
    gateway = Gateway(200, {'expiring': answer})
    expiring = make_client(gateway).credit_expiry(OrgSlug('acme')).expiring
    assert dict(gateway.request().url.params) == {'org': 'acme'}
    assert (expiring.units if expiring is not None else None) == units


def test_the_settings_of_a_user_are_read_and_changed():
    gateway = Gateway(200, {'run_emails': False})
    client = make_client(gateway)

    assert client.user_settings() == UserSettings(run_emails=False)
    assert gateway.request().url.path == routes.USERS_SETTINGS_GET

    assert client.set_user_settings(UserSettings(run_emails=False)) == UserSettings(run_emails=False)
    assert gateway.request().url.path == routes.USERS_SETTINGS_SET
    assert json.loads(gateway.request().content) == {'run_emails': False}


@pytest.mark.parametrize(('dark', 'sent'), [(False, 'false'), (True, 'true')])
def test_get_interim_report_answers_the_document_in_the_palette_asked_for(dark: bool, sent: str):
    asked: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(200, html='<p>Interim</p>', headers=SERVES_THIS_CLIENT)

    http = httpx.Client(base_url=BASE, transport=httpx.MockTransport(answer))
    report = PlatformClient(client=http, api_key=KEY).get_interim_report(SubmissionId(0x1F), dark=dark)

    assert report == '<p>Interim</p>'
    assert asked[0].url.path == routes.SUBMISSIONS_INTERIM_REPORT
    assert dict(asked[0].url.params) == {'id': '1f', 'dark': sent}


def test_list_episodes_reads_an_episode_with_a_result_and_one_with_none():
    page = 'https://replays.example/r/token/episode/0'
    gateway = Gateway(
        200,
        {
            'episodes': [
                {
                    'eval': None,
                    'number': 1,
                    'task': 'stack-the-cubes',
                    'endpoint': 'baseline',
                    'outcome': 'an outcome of a newer platform',
                    'duration_s': 12.5,
                    'replay': {'url': page, 'expires_at': AT},
                    'console_url': 'https://console.example/requests/1f/episodes/1',
                },
                {
                    'eval': 'fake.smoke',
                    'number': 2,
                    'task': 'stack-the-cubes',
                    'endpoint': 'baseline',
                    'outcome': None,
                    'duration_s': None,
                    'replay': None,
                },
            ]
        },
    )

    first, second = make_client(gateway).list_episodes(SubmissionId(0x1F)).episodes

    assert dict(gateway.request().url.params) == {'id': '1f'}
    assert (first.number, first.outcome, first.duration_s) == (1, 'an outcome of a newer platform', 12.5)
    assert first.replay is not None and first.replay.url == page
    assert (second.eval, second.outcome, second.replay, second.console_url) == ('fake.smoke', None, None, None)


REPLAY_PAGE = 'https://pages.example/p/30d/token/episode/2'
GRANT = 'eyJhbGciOiJFZERTQSJ9.placeholder.signature'
GRANT_ANSWER = {'url': REPLAY_PAGE, 'grant': GRANT, 'grant_expires_at': AT}


def test_a_replay_grant_names_the_episode_and_hides_the_grant():
    gateway = Gateway(200, GRANT_ANSWER)

    grant = make_client(gateway).get_replay_grant(SubmissionId(0x1F), eval=EvalRef('fake.smoke'), episode=3)

    assert dict(gateway.request().url.params) == {'id': '1f', 'eval': 'fake.smoke', 'episode': '3'}
    assert (grant.url, grant.grant.get_secret_value()) == (REPLAY_PAGE, GRANT)
    assert all(GRANT not in shown for shown in (repr(grant), str(grant), grant.model_dump_json()))


def test_a_replay_grant_that_cannot_be_read_does_not_show_the_grant():
    with pytest.raises(ValidationError) as refused:
        make_client(Gateway(200, {'grant': GRANT})).get_replay_grant(SubmissionId(0x1F))
    assert GRANT not in str(refused.value)


@pytest.mark.parametrize(('status', 'code'), [(404, 'not_found'), (503, 'upstream_unavailable')])
def test_a_run_with_no_private_replay_raises_the_refusal_of_the_platform(status: int, code: str):
    gateway = Gateway(status, {'error': {'code': code, 'message': 'refused'}})
    with pytest.raises(PlatformError) as refused:
        make_client(gateway).get_replay_grant(SubmissionId(0x1F))
    assert (refused.value.http_status, refused.value.code.name) == (status, code)


SHARE_LINK = 'https://share.example/s/placeholder-secret/'
SHARE = {
    'id': '2a',
    'submission_id': '1f',
    'kind': 'episode',
    'report_version': None,
    'eval': 'fake.smoke',
    'episode': 3,
    'state': 'live',
    'url': SHARE_LINK,
    'created_by': 'a0',
    'created_by_name': 'Ada',
    'created_at': AT,
    'ends_at': AT,
    'revoked_at': None,
}


def test_a_share_request_keeps_its_transaction_key_when_it_is_sent_again():
    gateway = Gateway(200, SHARE)
    client = make_client(gateway)
    request = ShareCreateRequest(submission_id=SubmissionId(0x1F), kind=ShareKind.episode, episode=3)

    client.create_share(request)
    first = gateway.body()
    client.create_share(request)

    assert gateway.body() == first
    assert (first['submission_id'], first['kind'], first['episode']) == ('1f', 'episode', 3)
    other = ShareCreateRequest(submission_id=SubmissionId(0x1F), kind=ShareKind.replay)
    assert other.transaction_key != request.transaction_key


def test_a_share_shows_its_link_only_in_a_dump_that_asks_for_it():
    gateway = Gateway(200, {'shares': [SHARE], 'next': '2a'})

    page = make_client(gateway).list_shares(SubmissionId(0x1F), after=ShareId(0x2B), limit=1)

    assert dict(gateway.request().url.params) == {'submission_id': '1f', 'after': '2b', 'limit': '1'}
    (share,) = page.shares
    assert share.url is not None and share.url.get_secret_value() == SHARE_LINK
    assert all(SHARE_LINK not in shown for shown in (repr(page), str(share), page.model_dump_json()))
    assert SHARE_LINK in page.model_dump_json(context={REVEAL_SECRETS: True})


@pytest.mark.parametrize(
    ('sent', 'read'), [({'is_rebuilding': True}, True), ({'is_rebuilding': False}, False), ({}, False)]
)
def test_a_share_says_that_its_replay_is_built_again(sent: dict[str, bool], read: bool):
    page = make_client(Gateway(200, {'shares': [SHARE | sent], 'next': None})).list_shares()
    assert page.shares[0].is_rebuilding is read


def test_a_share_that_cannot_be_read_does_not_show_its_link():
    with pytest.raises(ValidationError) as refused:
        make_client(Gateway(200, {'shares': [{'url': SHARE_LINK}], 'next': None})).list_shares()
    assert SHARE_LINK not in str(refused.value)


def test_a_revoked_share_has_no_link():
    gateway = Gateway(200, SHARE | {'state': 'revoked', 'url': None, 'revoked_at': AT})
    share = make_client(gateway).revoke_share(ShareId(0x2A))
    assert gateway.body() == {'id': '2a'}
    assert (share.state, share.url) == (ShareState.revoked, None)


def _pages_client(status: int, asked: list[httpx.Request]) -> PlatformClient:
    """A client of a pages host that answers `status` to each read."""

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(status, content=b'recording', headers={'location': 'https://other.example/'})

    http = httpx.Client(base_url=BASE, transport=httpx.MockTransport(answer), follow_redirects=True)
    return PlatformClient(client=http, api_key=KEY)


@pytest.mark.parametrize(
    ('address', 'read'),
    [
        (None, REPLAY_PAGE),
        ('/p/30d/token/episodes/2.rrd', 'https://pages.example/p/30d/token/episodes/2.rrd'),
        ('https://pages.example/p/30d/token/', 'https://pages.example/p/30d/token/'),
    ],
)
def test_read_replay_sends_the_grant_and_not_the_key_to_the_host_of_the_replay(address: str | None, read: str):
    asked: list[httpx.Request] = []

    content = _pages_client(200, asked).read_replay(ReplayGrant.model_validate(GRANT_ANSWER), address)

    assert content == b'recording'
    (request,) = asked
    assert str(request.url) == read
    assert request.headers[AUTH_HEADER] == f'Bearer {GRANT}'
    assert not [value for value in request.headers.values() if KEY in value]


@pytest.mark.parametrize(
    ('url', 'address'),
    [
        (REPLAY_PAGE, 'https://other.example/p/30d/token/'),
        (REPLAY_PAGE, '//other.example/p/30d/token/'),
        (REPLAY_PAGE, 'https://pages.example:8443/p/30d/token/'),
        (REPLAY_PAGE, 'http://pages.example/p/30d/token/'),
        ('http://pages.example/p/30d/token/', None),
    ],
)
def test_read_replay_sends_the_grant_to_no_other_host_and_not_in_clear(url: str, address: str | None):
    asked: list[httpx.Request] = []
    grant = ReplayGrant.model_validate({**GRANT_ANSWER, 'url': url})
    with pytest.raises(ValueError, match='https') as refused:
        _pages_client(200, asked).read_replay(grant, address)
    assert asked == [] and GRANT not in str(refused.value)


@pytest.mark.parametrize('status', [302, 403])
def test_a_replay_file_that_the_host_does_not_give_is_a_failure_without_the_grant(status: int):
    asked: list[httpx.Request] = []
    with pytest.raises(PlatformError, match=f'pages.example answered HTTP {status}') as refused:
        _pages_client(status, asked).read_replay(ReplayGrant.model_validate(GRANT_ANSWER))
    assert refused.value.http_status == status
    assert GRANT not in str(refused.value)
    assert len(asked) == 1


def test_a_redirect_is_a_failure_rather_than_a_body_to_parse():
    # httpx follows no redirect by default, so a 3xx arrives here with a body that is not an envelope.
    gateway = Gateway(302, {'error': {'code': 'not_found', 'message': 'moved'}})
    with pytest.raises(PlatformError) as raised:
        make_client(gateway).me()
    assert raised.value.http_status == 302


def test_every_call_names_the_client_version_whatever_key_its_route_takes():
    # One route of each `Auth` kind: a key required, a key sent when set, and no key at all.
    calls = [
        (Gateway(200, {'tasks': []}), lambda client: client.catalog_tasks()),
        (Gateway(200, {'boards': []}), lambda client: client.list_boards()),
        (Gateway(200, {'github_registration': True, 'workos': None}), lambda client: client.auth_config()),
    ]
    for gateway, call in calls:
        call(make_client(gateway))
        assert gateway.request().headers[CLIENT_VERSION_HEADER] == str(CLIENT_VERSION)


@pytest.mark.parametrize('served', [{}, {PLATFORM_VERSION_HEADER: '0.39.1'}, {PLATFORM_VERSION_HEADER: 'latest'}])
def test_an_answer_from_a_platform_older_than_the_client_reads_is_refused(served: dict[str, str]):
    gateway = Gateway(200, {'boards': []}, headers=served)
    with pytest.raises(PlatformError, match=f'needs {MIN_PLATFORM_VERSION} or later') as raised:
        make_client(gateway).list_boards()
    assert raised.value.synthesized_envelope


def test_a_write_to_a_platform_older_than_the_client_reads_is_refused_before_it_is_sent():
    gateway = Gateway(200, {'submission_id': 'a0', 'status': 'pending'}, headers={})
    with pytest.raises(PlatformError, match='too old to name its version'):
        make_client(gateway).create_submission(plan_of_image(PolicyImage('org/policy:v1'), EvalRef('fake.smoke')))
    assert [request.url.path for request in gateway.requests] == [routes.AUTH_CONFIG]


def test_the_platform_version_is_read_once_before_the_first_write():
    gateway = Gateway(200, {'status': 'cancelled', 'refunded': True})
    client = make_client(gateway)
    client.cancel_submission(CancelRequest(id=SubmissionId(0x1F)))
    client.cancel_submission(CancelRequest(id=SubmissionId(0x1F)))
    paths = [request.url.path for request in gateway.requests]
    assert paths == [routes.AUTH_CONFIG, routes.SUBMISSIONS_CANCEL, routes.SUBMISSIONS_CANCEL]


@pytest.mark.parametrize(
    ('served', 'named'),
    [({}, 'too old to name its version'), ({PLATFORM_VERSION_HEADER: 'latest'}, "'latest', which is not a version")],
)
def test_the_refusal_tells_a_platform_that_names_no_version_from_one_that_names_a_bad_one(
    served: dict[str, str], named: str
):
    with pytest.raises(PlatformError, match=named):
        make_client(Gateway(200, {'boards': []}, headers=served)).list_boards()


def test_an_answer_from_a_platform_at_the_oldest_contract_the_client_reads_is_taken():
    gateway = Gateway(200, {'boards': []}, headers={PLATFORM_VERSION_HEADER: str(MIN_PLATFORM_VERSION)})
    assert make_client(gateway).list_boards().boards == []


def test_a_refusal_that_names_no_platform_version_raises_its_own_envelope():
    # A proxy's error page names no version either; calling it an old platform would hide the fault.
    gateway = Gateway(403, {'error': {'code': 'forbidden', 'message': 'this key belongs to no org'}}, headers={})
    with pytest.raises(PlatformError) as raised:
        make_client(gateway).catalog_tasks()
    assert raised.value.code is ErrorCode.forbidden
    assert not raised.value.synthesized_envelope


def test_a_numeric_id_is_refused_at_the_boundary():
    # The wire contract is hex text. Decoding the body first would have taken the number.
    gateway = Gateway(200, {'submission_id': 31, 'status': 'pending'})
    with pytest.raises(ValidationError):
        make_client(gateway).create_submission(plan_of_image(PolicyImage('org/policy:v1'), EvalRef('fake.smoke')))


def test_cancel_submission_posts_the_id():
    gateway = Gateway(200, {'status': 'cancelled', 'refunded': True})
    response = make_client(gateway).cancel_submission(CancelRequest(id=SubmissionId(0x1F)))

    assert isinstance(response, CancelResponse)
    assert response.refunded is True
    assert gateway.body() == {'id': '1f'}


def test_set_station_posts_the_id_and_a_name_this_client_has_never_seen():
    gateway = Gateway(200, {'id': '1f', 'station': 'bench-b'})
    response = make_client(gateway).set_station(SubmissionId(0x1F), StationName('bench-b'))

    assert gateway.request().url.path == routes.SUBMISSIONS_STATION
    assert gateway.body() == {'id': '1f', 'station': 'bench-b'}
    assert response == StationResponse(id=SubmissionId(0x1F), station=StationName('bench-b'))


@pytest.mark.parametrize(
    ('stated', 'read'), [({}, None), ({'station': None}, None), ({'station': 'bench-b'}, 'bench-b')]
)
def test_a_run_reads_its_station_where_the_platform_sends_it(stated: dict[str, object], read: str | None):
    wire = {'id': '1f', 'status': 'blocked', 'reason': 'the rig is not ready', **stated}
    assert make_client(Gateway(200, wire)).get_submission(SubmissionId(0x1F)).station == read


OWN_TASK_TEXT = {
    'name': 'sponge-in-bowl',
    'task': 'Put the sponge in the bowl',
    'setup': 'Lay the sponge to the left of the bowl',
    'success': 'The sponge is in the bowl',
    'objects': ['sponge', 'bowl'],
    'object_counts': {'sponge': 2},
    'total_items': 2,
    'rig_shapes': ['franka'],
    'dangers': 'Nothing in the scene can hurt a person or the rig',
}
OWN_TASK_ID = TaskRef('own3f9a1c-sponge-in-bowl-v1')
OWN_TASK = {
    'id': OWN_TASK_ID,
    'org': 'acme',
    'version': 1,
    'state': 'changed',
    'text': OWN_TASK_TEXT | {'setup': 'Lay the sponge 10 cm to the left of the bowl'},
    'filed_text': OWN_TASK_TEXT,
    'reason': 'The setup gives no distance',
    'change': 7,
    'filed_by': 'Ada',
    'filed_at': AT,
    'changed_at': AT,
}


@pytest.mark.parametrize('replaces', [None, OWN_TASK_ID])
def test_file_own_task_posts_the_organization_the_text_and_the_version_it_replaces(replaces: TaskRef | None):
    gateway = Gateway(200, OWN_TASK)
    text = OwnTaskTextInput.model_validate(OWN_TASK_TEXT)
    filed = make_client(gateway).file_own_task(OrgSlug('acme'), text, replaces=replaces)

    assert gateway.request().url.path == routes.OWN_TASKS_FILE
    assert gateway.body() == {'org': 'acme', 'text': OWN_TASK_TEXT, 'replaces': replaces}
    assert (filed.id, filed.state) == (OWN_TASK_ID, OwnTaskState.changed)


def test_an_own_task_text_refuses_a_field_it_does_not_know_only_where_a_caller_sends_it():
    with pytest.raises(ValidationError, match='object_count'):
        OwnTaskTextInput.model_validate(OWN_TASK_TEXT | {'object_count': {'sponge': 2}})

    newer = OWN_TASK | {'text': OWN_TASK_TEXT | {'lighting': 'dim'}, 'photo': '/v1/photo'}
    assert make_client(Gateway(200, newer)).own_task(OWN_TASK_ID).text.name == 'sponge-in-bowl'


def test_own_tasks_reads_the_text_in_force_and_the_text_that_the_organization_filed():
    gateway = Gateway(200, {'tasks': [OWN_TASK, OWN_TASK | {'state': 'waiting', 'filed_text': None, 'reason': None}]})
    changed, waiting = make_client(gateway).own_tasks(OrgSlug('acme')).tasks

    assert gateway.request().url.path == routes.OWN_TASKS_LIST
    assert dict(gateway.request().url.params) == {'org': 'acme'}
    assert changed.text.setup == 'Lay the sponge 10 cm to the left of the bowl'
    assert changed.filed_text is not None and changed.filed_text.setup == OWN_TASK_TEXT['setup']
    assert (waiting.state, waiting.filed_text, waiting.reason) == (OwnTaskState.waiting, None, None)


def test_own_task_asks_by_id():
    gateway = Gateway(200, OWN_TASK)
    assert make_client(gateway).own_task(OWN_TASK_ID).change == 7
    assert gateway.request().url.path == routes.OWN_TASKS_GET
    assert dict(gateway.request().url.params) == {'id': OWN_TASK_ID}


def test_accept_own_task_names_the_change_that_the_person_read():
    gateway = Gateway(200, OWN_TASK | {'state': 'approved', 'change': 8})
    assert make_client(gateway).accept_own_task(OWN_TASK_ID, 7).state is OwnTaskState.approved
    assert gateway.request().url.path == routes.OWN_TASKS_ACCEPT
    assert gateway.body() == {'id': OWN_TASK_ID, 'change': 7}


def test_withdraw_own_task_states_a_reason():
    gateway = Gateway(200, OWN_TASK | {'state': 'withdrawn'})
    client = make_client(gateway)
    assert client.withdraw_own_task(OWN_TASK_ID, 'The bowl broke').state is OwnTaskState.withdrawn
    assert gateway.request().url.path == routes.OWN_TASKS_WITHDRAW
    assert gateway.body() == {'id': OWN_TASK_ID, 'reason': 'The bowl broke'}
    with pytest.raises(ValidationError, match='reason'):
        client.withdraw_own_task(OWN_TASK_ID, '')


def rankings_gateway() -> Gateway:
    return Gateway(
        200,
        {
            'board': 'smoke',
            'eval': 'fake.smoke',
            'primary_metric': 'success_rate',
            'rankings': [
                {
                    'rank': 1,
                    'display_name': 'demo',
                    'tag': '0ddba7',
                    'scores': {'primary': 0.75},
                    'submission_id': '1f',
                    'submitted_at': AT,
                }
            ],
        },
    )


def test_rankings_names_the_board_in_the_query_string():
    gateway = rankings_gateway()

    response = make_client(gateway, api_key=None).rankings(board=BoardRef('smoke'))

    assert isinstance(response, RankingsResponse)
    assert response.board == 'smoke'
    assert response.rankings[0].scores.primary == 0.75
    assert dict(gateway.request().url.params) == {'board': 'smoke'}
    assert 'authorization' not in gateway.request().headers


def test_a_board_read_sends_the_key_when_one_is_set():
    gateway = rankings_gateway()
    make_client(gateway).rankings(board=BoardRef('nebius-2026/robolab/public_subset'))
    assert gateway.request().headers['authorization'] == f'Bearer {KEY}'


def test_list_boards_asks_without_a_key_and_parses_every_board():
    gateway = Gateway(
        200,
        {
            'boards': [
                {
                    'board': 'smoke',
                    'title': 'Smoke',
                    'eval': 'fake.smoke',
                    'primary_metric': 'success_rate',
                    'visibility': 'public',
                }
            ]
        },
    )

    response = make_client(gateway, api_key=None).list_boards()

    assert isinstance(response, BoardListResponse)
    assert response.boards[0].visibility is BoardVisibility.public
    assert gateway.request().url.path == routes.RANKINGS_LIST
    assert 'authorization' not in gateway.request().headers


LEADERBOARD_DESCRIPTOR = {
    'metrics': [{'key': 'primary', 'name': 'success_rate', 'decimals': 2}],
    'ranked_by': 'primary',
}


def test_list_leaderboards_names_the_tag_and_parses_each_leaderboard():
    gateway = Gateway(
        200,
        {
            'tag': 'example.site',
            'leaderboards': [
                {
                    'leaderboard': 'example-board',
                    'title': 'Example',
                    'method': 'example_method',
                    'tags': [{'tag': 'example.site', 'position': 0}],
                    'descriptor': {**LEADERBOARD_DESCRIPTOR, 'eval': 'fake.smoke'},
                }
            ],
        },
    )

    response = make_client(gateway, api_key=None).list_leaderboards(LeaderboardTag('example.site'))

    assert isinstance(response, LeaderboardListResponse)
    assert response.leaderboards[0].descriptor.eval == EvalRef('fake.smoke')
    assert gateway.request().url.path == routes.LEADERBOARDS_LIST
    assert dict(gateway.request().url.params) == {'tag': 'example.site'}


def test_list_leaderboard_evals_names_the_tag_and_reads_the_eval_of_each_leaderboard():
    gateway = Gateway(
        200,
        {
            'tag': 'example.site',
            'leaderboards': [
                {'leaderboard': 'example-board', 'descriptor': {**LEADERBOARD_DESCRIPTOR, 'eval': 'fake.smoke'}},
                {'leaderboard': 'example-rig', 'descriptor': LEADERBOARD_DESCRIPTOR},
            ],
        },
    )

    response = make_client(gateway, api_key=None).list_leaderboard_evals(LeaderboardTag('example.site'))

    assert isinstance(response, LeaderboardEvalListResponse)
    assert [entry.descriptor.eval for entry in response.leaderboards] == [EvalRef('fake.smoke'), None]
    assert gateway.request().url.path == routes.LEADERBOARDS_LIST
    assert dict(gateway.request().url.params) == {'tag': 'example.site'}


def test_get_leaderboard_names_the_slug_and_parses_the_rows():
    gateway = Gateway(
        200,
        {
            'leaderboard': 'example-org/example-board',
            'title': 'Example',
            'method': 'example_method',
            'descriptor': LEADERBOARD_DESCRIPTOR,
            'computed_at': AT,
            'rows': [
                {
                    'key': 'team-1f',
                    'user_tag': '0ddba7',
                    'display_name': 'demo',
                    'rank': {'best': 1, 'worst': 1},
                    'metrics': {'primary': {'value': 0.75, 'low': 0.75, 'high': 0.75}},
                    'submission': {'id': '1f', 'submitted_at': AT},
                }
            ],
        },
    )

    response = make_client(gateway).get_leaderboard(LeaderboardRef('example-org/example-board'))

    assert isinstance(response, LeaderboardResponse)
    assert response.rows[0].metrics[PRIMARY_METRIC].value == 0.75
    assert response.rows[0].submission is not None
    assert response.rows[0].submission.id == SubmissionId(0x1F)
    assert response.version is None
    assert gateway.request().url.path == routes.LEADERBOARDS_GET
    assert dict(gateway.request().url.params) == {'leaderboard': 'example-org/example-board'}


LEADERBOARD_PART = {'leaderboard': 'example-board', 'version': '2a'}


def test_the_charts_of_a_task_name_the_version_and_the_task():
    gateway = Gateway(200, {**LEADERBOARD_PART, 'task': 'stack-the-cubes', 'windows': [0.0, 1.0]})

    response = make_client(gateway).leaderboard_charts(
        LeaderboardRef('example-board'), version=LeaderboardVersionId(0x2A), task=LeaderboardTaskId('stack-the-cubes')
    )

    assert isinstance(response, LeaderboardChartsResponse)
    assert response.version == LeaderboardVersionId(0x2A)
    assert gateway.request().url.path == routes.LEADERBOARDS_CHARTS
    assert dict(gateway.request().url.params) == {
        'leaderboard': 'example-board',
        'version': '2a',
        'task': 'stack-the-cubes',
    }


def test_a_part_asked_with_no_version_or_task_sends_neither():
    gateway = Gateway(200, {**LEADERBOARD_PART, 'windows': []})
    make_client(gateway).leaderboard_charts(LeaderboardRef('example-board'))
    assert dict(gateway.request().url.params) == {'leaderboard': 'example-board'}


EPISODE_COLUMN = {'name': 'Result'}


def test_the_episodes_and_the_progress_name_the_version():
    episodes = Gateway(200, {**LEADERBOARD_PART, 'result': EPISODE_COLUMN, 'pace': EPISODE_COLUMN})
    progress = Gateway(200, LEADERBOARD_PART)
    version = LeaderboardVersionId(0x2A)

    listed = make_client(episodes).leaderboard_episodes(LeaderboardRef('example-board'), version=version)
    panels = make_client(progress).leaderboard_progress(LeaderboardRef('example-board'), version=version)

    assert isinstance(listed, LeaderboardEpisodesResponse)
    assert isinstance(panels, LeaderboardProgressResponse)
    assert [gateway.request().url.path for gateway in (episodes, progress)] == [
        routes.LEADERBOARDS_EPISODES,
        routes.LEADERBOARDS_PROGRESS,
    ]
    for gateway in (episodes, progress):
        assert dict(gateway.request().url.params) == {'leaderboard': 'example-board', 'version': '2a'}


def test_leaderboard_models_parses_each_family():
    gateway = Gateway(200, {'models': [{'id': 'model-a', 'display_name': 'Model A', 'short_name': 'A'}]})

    response = make_client(gateway).leaderboard_models()

    assert isinstance(response, LeaderboardModelsResponse)
    assert response.models[0].id == 'model-a'
    assert gateway.request().url.path == routes.LEADERBOARDS_MODELS


@pytest.mark.parametrize(
    ('payload', 'call'),
    [
        ({'tag': 'example.site'}, lambda client: client.list_leaderboards(LeaderboardTag('example.site'))),
        ({'tag': 'example.site'}, lambda client: client.list_leaderboard_evals(LeaderboardTag('example.site'))),
        (
            {
                'leaderboard': 'example-board',
                'title': 'Example',
                'method': 'example_method',
                'descriptor': LEADERBOARD_DESCRIPTOR,
                'computed_at': AT,
            },
            lambda client: client.get_leaderboard(LeaderboardRef('example-board')),
        ),
        (
            {**LEADERBOARD_PART, 'windows': []},
            lambda client: client.leaderboard_charts(LeaderboardRef('example-board')),
        ),
        (
            {**LEADERBOARD_PART, 'result': EPISODE_COLUMN, 'pace': EPISODE_COLUMN},
            lambda client: client.leaderboard_episodes(LeaderboardRef('example-board')),
        ),
        (LEADERBOARD_PART, lambda client: client.leaderboard_progress(LeaderboardRef('example-board'))),
        ({'models': []}, lambda client: client.leaderboard_models()),
    ],
    ids=['list', 'list-evals', 'get', 'charts', 'episodes', 'progress', 'models'],
)
def test_a_leaderboard_read_sends_no_key_even_when_the_client_holds_one(payload: dict, call):
    gateway = Gateway(200, payload)
    call(make_client(gateway, api_key=KEY))
    assert 'authorization' not in gateway.request().headers


def test_an_error_envelope_becomes_the_typed_exception():
    gateway = Gateway(
        400,
        {
            'error': {
                'code': 'bad_request',
                'message': 'image not pullable',
                'details': {REASON_CODE_DETAIL: 'image_unpullable'},
            }
        },
    )
    with pytest.raises(PlatformError) as raised:
        make_client(gateway).create_submission(plan_of_image(PolicyImage('nope'), EvalRef('fake.smoke')))

    assert raised.value.code is ErrorCode.bad_request
    assert raised.value.reason_code is ReasonCode.image_unpullable
    assert raised.value.http_status == 400


def test_an_authenticated_call_without_a_key_fails_before_the_request():
    gateway = Gateway(200, {})
    with pytest.raises(ValueError, match='API key'):
        make_client(gateway, api_key=None).me()
    assert not gateway.requests


def test_a_client_given_nothing_reaches_the_default_platform(monkeypatch):
    # A user should never have to know a URL, so an unconfigured client is the ordinary case.
    monkeypatch.delenv(API_URL_ENV, raising=False)
    assert str(PlatformClient()._client.base_url) == DEFAULT_PLATFORM_URL


def test_the_url_precedence_is_argument_then_environment_then_the_default(monkeypatch):
    monkeypatch.setenv(API_URL_ENV, 'http://from.env')
    assert resolve_base_url('http://from.argument') == 'http://from.argument'
    assert resolve_base_url() == 'http://from.env'
    monkeypatch.delenv(API_URL_ENV)
    assert resolve_base_url() == DEFAULT_PLATFORM_URL


def test_the_key_precedence_is_argument_then_environment_then_none(monkeypatch):
    # Same shape as the URL above: a caller that exported the key its registration printed is
    # configured, and passing it a second time through every construction site is not the contract.
    monkeypatch.setenv(API_KEY_ENV, 'pk_live_env')
    assert resolve_api_key(ApiKey('pk_live_argument')) == 'pk_live_argument'
    assert resolve_api_key() == 'pk_live_env'
    monkeypatch.delenv(API_KEY_ENV)
    assert resolve_api_key() is None


@pytest.mark.parametrize('empty', ['', '   '])
def test_a_url_supplied_but_empty_is_refused_rather_than_read_as_unset(monkeypatch, empty):
    # `--platform-url=` names a platform, so falling through would send that run to the default —
    # the production platform — which is the one place it was least meant to go.
    monkeypatch.setenv(API_URL_ENV, 'http://from.env')
    with pytest.raises(ValueError, match='base_url is empty'):
        resolve_base_url(empty)
    with pytest.raises(ValueError, match='base_url is empty'):
        PlatformClient(empty)

    monkeypatch.setenv(API_URL_ENV, empty)
    with pytest.raises(ValueError, match=f'{API_URL_ENV} is empty'):
        resolve_base_url()


def test_a_client_of_your_own_carries_its_own_base_url():
    with pytest.raises(ValueError, match='one or the other'):
        PlatformClient(BASE, client=httpx.Client())


@pytest.mark.parametrize('base_url', ['', '/gateway', '//gateway/api'])
def test_a_supplied_client_whose_base_url_names_no_host_is_refused(base_url: str):
    # Every endpoint sends a path relative to it, so a base URL that names no host — unset, or a
    # bare path — resolves against nothing and the request reaches no platform at all.
    with pytest.raises(ValueError, match='absolute URL'):
        PlatformClient(client=httpx.Client(base_url=base_url))


@pytest.mark.parametrize('base_url', ['/gateway', '//gateway/api'])
def test_a_base_url_that_names_no_host_is_refused_however_it_arrives(monkeypatch, base_url: str):
    # httpx takes a relative base URL, so the client the caller does not supply is built from one
    # just as happily — the same dead request, reached through the argument or the environment.
    monkeypatch.delenv(API_URL_ENV, raising=False)
    with pytest.raises(ValueError, match='absolute URL'):
        PlatformClient(base_url)

    monkeypatch.setenv(API_URL_ENV, base_url)
    with pytest.raises(ValueError, match='absolute URL'):
        PlatformClient()


@pytest.mark.parametrize('base_url', ['http://gateway:bad', 'http://[::1'])
def test_a_base_url_that_does_not_parse_is_refused_naming_it(monkeypatch, base_url: str):
    monkeypatch.delenv(API_URL_ENV, raising=False)
    with pytest.raises(ValueError, match=re.escape(base_url)):
        PlatformClient(base_url)


def test_closing_leaves_a_caller_supplied_client_open():
    supplied = httpx.Client(base_url=BASE, transport=httpx.MockTransport(Gateway(200, {})))
    PlatformClient(client=supplied).close()
    assert not supplied.is_closed

    owned = PlatformClient(BASE)
    owned.close()
    assert owned._client.is_closed


def test_every_endpoint_has_exactly_one_method():
    # A route is a path under the prefix, which `routes` also holds query-parameter names beside.
    declared = {
        name
        for name, value in vars(routes).items()
        if name != 'API_PREFIX' and isinstance(value, str) and value.startswith(routes.API_PREFIX)
    }
    methods = {
        'auth_config',
        'register',
        'me',
        'create_submission',
        'resolve_plan',
        'list_submissions',
        'get_submission',
        'list_artifacts',
        'cancel_submission',
        'set_station',
        'rankings',
        'list_boards',
        'list_leaderboards',
        'get_leaderboard',
        'leaderboard_charts',
        'leaderboard_episodes',
        'leaderboard_progress',
        'leaderboard_models',
        'catalog_evals',
        'catalog_tasks',
        'catalog_embodiments',
        'get_report',
        'get_interim_report',
        'list_episodes',
        'get_replay_grant',
        'create_share',
        'list_shares',
        'revoke_share',
        'billing_account',
        'create_purchase',
        'get_purchase',
        'list_purchases',
        'list_ledger',
        'pricing',
        'credit_expiry',
        'user_settings',
        'set_user_settings',
        'program_terms',
        'program_entry',
        'accept_platform_terms',
        'redeem_coupon',
        'file_own_task',
        'own_tasks',
        'own_task',
        'accept_own_task',
        'withdraw_own_task',
    }
    assert len(declared) == len(methods)
    assert methods <= set(vars(PlatformClient))


def test_an_unknown_eval_comes_back_carrying_the_ones_on_offer():
    # The platform owns the set, so a caller who names one it does not have learns the real names
    # from the refusal rather than from a list this client would have to keep current.
    gateway = Gateway(
        404,
        {
            'error': {
                'code': 'not_found',
                'message': "unknown eval 'fake.smokey'",
                'details': {EVALS_DETAIL: ['fake.smoke', 'robolab.public_subset']},
            }
        },
    )
    with pytest.raises(PlatformError) as caught:
        make_client(gateway).create_submission(plan_of_image(PolicyImage('org/policy:v1'), EvalRef('fake.smokey')))
    assert caught.value.evals == ['fake.smoke', 'robolab.public_subset']


def test_a_failure_that_names_no_evals_is_told_apart_from_one_that_names_none():
    gateway = Gateway(403, {'error': {'code': 'forbidden', 'message': 'no', 'details': {}}})
    with pytest.raises(PlatformError) as caught:
        make_client(gateway).list_submissions()
    assert caught.value.evals is None


def test_a_supplied_client_carrying_an_authorization_default_is_refused():
    # httpx merges client-level headers into every request, so a default here would reach
    # `users.register` — which this module declares unauthenticated.
    with pytest.raises(ValueError, match=AUTH_HEADER):
        PlatformClient(client=httpx.Client(base_url=BASE, headers={AUTH_HEADER: 'Bearer leaked'}))


def test_a_supplied_client_carrying_an_auth_flow_is_refused():
    # The same header by another route: httpx runs a client-level `auth` on every request, so an
    # unauthenticated `users.register` would go out signed by whoever that flow names.
    with pytest.raises(ValueError, match='auth flow'):
        PlatformClient(client=httpx.Client(base_url=BASE, auth=('user', 'password')))


def test_a_malformed_eval_list_raises_rather_than_reading_as_no_list():
    # A short list is worse than none: a caller would pick from it believing it whole.
    gateway = Gateway(404, {'error': {'code': 'not_found', 'message': 'x', 'details': {EVALS_DETAIL: 'fake.smoke'}}})
    with pytest.raises(PlatformError) as caught:
        make_client(gateway).list_submissions()
    with pytest.raises(ValidationError):
        _ = caught.value.evals


def test_the_catalogue_reads_back_as_task_ids_and_a_malformed_one_raises():
    gateway = Gateway(400, {'error': {'code': 'bad_request', 'message': 'x', 'details': {TASKS_DETAIL: ['a-task']}}})
    with pytest.raises(PlatformError) as caught:
        make_client(gateway).list_submissions()
    tasks = caught.value.tasks
    assert tasks is not None and tasks == ['a-task'] and all(isinstance(task_id, TaskRef) for task_id in tasks)

    gateway = Gateway(400, {'error': {'code': 'bad_request', 'message': 'x', 'details': {TASKS_DETAIL: ['Not A Key']}}})
    with pytest.raises(PlatformError) as caught:
        make_client(gateway).list_submissions()
    with pytest.raises(ValidationError):
        _ = caught.value.tasks


# One robot that no constant of `RigShape` names, with a field that this client does not read.
HEXAPOD_WIRE = {
    'id': 'hexapod_d405',
    'arms': 'hexapod',
    'title': 'Hexapod',
    'description': 'Six 3-joint legs',
    'payload_kg': 3,
}


def test_catalog_embodiments_reads_a_robot_this_client_has_never_seen():
    gateway = Gateway(200, {'embodiments': [HEXAPOD_WIRE]})
    listed = make_client(gateway).catalog_embodiments().embodiments

    assert gateway.request().url.path == routes.CATALOG_EMBODIMENTS
    assert listed == [
        EmbodimentSummary(
            id=RigShape('hexapod_d405'), arms=RigShape('hexapod'), title='Hexapod', description='Six 3-joint legs'
        )
    ]


def _stations_read_from(wire: dict[str, object]) -> list[StationSummary] | None:
    [robot] = make_client(Gateway(200, {'embodiments': [{**HEXAPOD_WIRE, **wire}]})).catalog_embodiments().embodiments
    return robot.stations


def test_catalog_embodiments_reads_the_stations_of_a_robot():
    least = {'id': 'bench-a', 'title': 'Bench A', 'description': 'By the door'}
    seen = {'paused': True, 'images': ['image.wrist'], 'images_at': '2026-03-04T05:06:07Z', 'a_later_field': 1}
    stations = _stations_read_from({'stations': [least, {**least, 'id': 'bench-b', **seen}]})

    assert stations is not None
    assert [station.id for station in stations] == [StationName('bench-a'), StationName('bench-b')]
    assert (stations[0].paused, stations[0].images, stations[0].images_at) == (None, None, None)
    assert (stations[1].paused, stations[1].images) == (True, ['image.wrist'])


@pytest.mark.parametrize(('wire', 'read'), [({}, None), ({'stations': None}, None), ({'stations': []}, [])])
def test_a_platform_that_lists_no_stations_is_told_apart_from_a_robot_with_none(
    wire: dict[str, object], read: list[StationSummary] | None
):
    assert _stations_read_from(wire) == read


@pytest.mark.parametrize('field', sorted(HEXAPOD_WIRE.keys() - {'payload_kg'}))
def test_an_embodiment_that_leaves_out_a_field_is_refused(field: str):
    entry = {name: value for name, value in HEXAPOD_WIRE.items() if name != field}
    with pytest.raises(ValidationError, match=f'embodiments.0.{field}'):
        make_client(Gateway(200, {'embodiments': [entry]})).catalog_embodiments()


def test_a_plan_for_a_shape_not_on_the_list_comes_back_carrying_the_shapes_on_offer():
    error = {'code': 'bad_request', 'message': 'x', 'details': {EMBODIMENTS_DETAIL: ['franka', 'hexapod']}}
    with pytest.raises(PlatformError) as caught:
        make_client(Gateway(400, {'error': error})).create_submission(PLAN)
    assert caught.value.embodiments == [RigShape.franka, RigShape('hexapod')]
    assert caught.value.tasks is None


def test_a_refused_station_comes_back_carrying_the_stations_on_offer():
    error = {'code': 'bad_request', 'message': 'x', 'details': {STATIONS_DETAIL: ['bench-a']}}
    with pytest.raises(PlatformError) as caught:
        make_client(Gateway(400, {'error': error})).set_station(SubmissionId(0x1F), StationName('bench-b'))
    assert caught.value.stations == [StationName('bench-a')]
    assert caught.value.embodiments is None


def test_a_malformed_embodiment_detail_raises():
    error = {'code': 'bad_request', 'message': 'x', 'details': {EMBODIMENTS_DETAIL: 'franka'}}
    with pytest.raises(PlatformError) as caught:
        make_client(Gateway(400, {'error': error})).create_submission(PLAN)
    with pytest.raises(ValidationError):
        _ = caught.value.embodiments


def test_a_malformed_quota_detail_raises_rather_than_reading_as_no_rule():
    gateway = Gateway(429, {'error': {'code': 'quota_exceeded', 'message': 'x', 'details': {'quota': 'all of it'}}})
    with pytest.raises(PlatformError) as caught:
        make_client(gateway).list_submissions()
    with pytest.raises(ValidationError):
        _ = caught.value.quota


# --- eval plans ---------------------------------------------------------------------------------

PLAN = EvalPlan(
    request_type=PrivateEval(org=OrgSlug('acme')),
    tasks=[TaskNode(task_id=TaskRef('eight-spoons-into-grey-tote'))],
    endpoints=[
        Endpoint(
            name='baseline',
            wire=Wire.websocket_tls,
            address=HostPortAddress(host='baseline.example', port=443, path='/api/v1/session'),
        )
    ],
    episodes_per_endpoint=10,
)


def test_create_submission_posts_a_whole_plan_and_parses_the_id():
    gateway = Gateway(200, {'submission_id': '2a', 'status': 'pending'})
    response = make_client(gateway).create_submission(PLAN)

    assert isinstance(response, SubmissionCreateResponse)
    assert response.submission_id == SubmissionId(0x2A) and response.status is SubmissionStatus.pending
    assert gateway.request().url.path == routes.SUBMISSIONS_CREATE
    assert gateway.request().headers['authorization'] == f'Bearer {KEY}'
    body = gateway.body()
    assert body['tasks'][0]['task_id'] == 'eight-spoons-into-grey-tote'
    assert body['endpoints'][0] == {
        'name': 'baseline',
        'kind': 'remote',
        'wire': 'websocket_tls',
        'address': {'host': 'baseline.example', 'port': 443, 'path': '/api/v1/session', 'query': ''},
        'provider': None,
        'spec': None,
        'image': None,
        'image_credential': None,
        'episodes_per_endpoint': None,
        'cap_per_episode_sec': None,
        'policy_preset': None,
        'tote_placement': None,
        'camera_vantage': None,
        'external_cameras': {},
        'clutter': None,
        'start_pose': None,
    }
    assert body['episodes_per_endpoint'] == 10 and body['transaction_key'] is None


def test_create_submission_sends_the_session_limit_a_remote_endpoint_states():
    gateway = Gateway(200, {'submission_id': '2a', 'status': 'pending'})
    plan = EvalPlan.model_validate({
        **PLAN.model_dump(),
        'endpoints': [{**PLAN.endpoints[0].model_dump(), 'max_concurrent_sessions': 1}],
    })
    make_client(gateway).create_submission(plan)

    assert gateway.body()['endpoints'][0]['max_concurrent_sessions'] == 1


def test_create_submission_sends_a_token_to_the_endpoint_that_states_it_alone():
    """The request carries the token as plaintext: a masked token opens no endpoint."""
    gateway = Gateway(200, {'submission_id': '2a', 'status': 'pending'})
    candidate = PLAN.endpoints[0].model_copy()
    candidate.name = 'candidate'
    stated = PLAN.endpoints[0].model_copy()
    stated.auth_token = SecretStr('the-endpoint-token')
    plan = PLAN.model_copy()
    plan.endpoints = [stated, candidate]

    make_client(gateway).create_submission(plan)

    sent = gateway.request().content.decode()
    assert sent.count('the-endpoint-token') == 1
    first, second = gateway.body()['endpoints']
    assert first['auth_token'] == 'the-endpoint-token'
    assert 'auth_token' not in second


def test_create_submission_sends_the_scene_seed_a_plan_states():
    gateway = Gateway(200, {'submission_id': '2c', 'status': 'pending'})
    plan = EvalPlan.model_validate({**PLAN.model_dump(), 'scene_seed': 'scene-a'})
    make_client(gateway).create_submission(plan)

    assert gateway.body()['scene_seed'] == 'scene-a'


def test_create_submission_sends_no_scene_seed_for_a_plan_that_states_none():
    gateway = Gateway(200, {'submission_id': '2d', 'status': 'pending'})
    make_client(gateway).create_submission(PLAN)

    body = gateway.body()
    assert 'scene_seed' not in body and 'scene_seed' not in body['tasks'][0]


def test_create_submission_sends_the_memory_need_an_image_endpoint_states():
    gateway = Gateway(200, {'submission_id': '2b', 'status': 'pending'})
    image = {'name': 'policy', 'kind': 'image', 'image': 'org/p:v1', 'wire': 'websocket', 'min_vram_gb': 40}
    plan = EvalPlan.model_validate({**PLAN.model_dump(), 'endpoints': [image]})
    make_client(gateway).create_submission(plan)

    assert gateway.body()['endpoints'][0]['min_vram_gb'] == 40


def test_a_run_carries_its_episode_counts_into_the_view():
    gateway = Gateway(
        200,
        {
            'id': '2a',
            'status': 'running',
            'running_since': '2026-03-04T05:06:07Z',
            'episodes': {'total': 10, 'done': 3, 'outstanding': 7},
        },
    )
    view = make_client(gateway).get_submission(SubmissionId(0x2A))

    assert view.status is SubmissionStatus.running and view.episodes.outstanding == 7
    assert gateway.request().url.path == routes.SUBMISSIONS_GET
    assert dict(gateway.request().url.params) == {'id': '2a'}


SUBMISSION_ROW = {
    'id': '2a',
    'user_id': 'a0',
    'status': 'running',
    'episodes': {'total': 10, 'done': 0, 'outstanding': 10},
    'received_at': '2026-03-04T05:06:07Z',
}


def test_list_submissions_sends_the_cursor_and_parses_the_next():
    gateway = Gateway(200, {'submissions': [SUBMISSION_ROW], 'next': '2a'})
    page = make_client(gateway).list_submissions(after=SubmissionId(0x1F), limit=1)

    assert isinstance(page, SubmissionListResponse)
    assert [row.id for row in page.submissions] == [SubmissionId(0x2A)] and page.next == SubmissionId(0x2A)
    assert page.submissions[0].episodes.total == 10
    assert gateway.request().url.path == routes.SUBMISSIONS_LIST
    assert dict(gateway.request().url.params) == {'after': '1f', 'limit': '1'}


def test_list_submissions_asks_for_the_first_page_with_nothing_in_the_query():
    gateway = Gateway(200, {'submissions': []})
    page = make_client(gateway).list_submissions()
    assert page.submissions == [] and page.next is None
    assert dict(gateway.request().url.params) == {}


def test_an_unknown_task_comes_back_carrying_the_catalogue():
    gateway = Gateway(
        400,
        {
            'error': {
                'code': 'bad_request',
                'message': "unknown task 'nope'",
                'details': {TASKS_DETAIL: ['eight-spoons-into-grey-tote', 'stack-the-cubes']},
            }
        },
    )
    with pytest.raises(PlatformError) as caught:
        make_client(gateway).create_submission(PLAN)
    assert caught.value.tasks == ['eight-spoons-into-grey-tote', 'stack-the-cubes']
    assert caught.value.evals is None


def test_purchase_history_requires_an_explicit_continuation_field():
    gateway = Gateway(200, {'purchases': []})
    client = make_client(gateway)
    with pytest.raises(ValidationError):
        client.list_purchases(OrgSlug('acme'))
    assert gateway.request().url.params['limit'] == '50'
