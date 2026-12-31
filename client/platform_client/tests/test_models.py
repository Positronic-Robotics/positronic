"""Every request and response model survives its own JSON form, and the status union routes."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import get_args

import pytest
from platform_client import config, eval_plan, requests
from platform_client.billing import (
    CREDIT_SCALE,
    INT64_MAX,
    BillingAccount,
    CreditBalance,
    CreditPackage,
    CreditQuote,
    PurchaseView,
    QuoteLine,
    RequestBilling,
    Tariff,
)
from platform_client.boards import BoardRef
from platform_client.catalog import EmbodimentListResponse, EmbodimentSummary, TaskSummary
from platform_client.enums import (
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
    RigShape,
    StartPose,
    StationName,
    SubmissionStatus,
    TeleopOperator,
    Wire,
)
from platform_client.errors import QUOTA_DETAIL, REASON_CODE_DETAIL, ApiErrorBody, ErrorEnvelope, PlatformError
from platform_client.eval_plan import (
    Clutter,
    Endpoint,
    EvalPlan,
    HostPortAddress,
    PrivateEval,
    RoboarenaAddress,
    TaskNode,
    plan_of_image,
)
from platform_client.ids import (
    ApiKey,
    OrgSlug,
    PackageId,
    PurchaseId,
    ReportVersionId,
    SubmissionId,
    TransactionKey,
    UserId,
)
from platform_client.model_config import INPUT_MODEL_CONFIG
from platform_client.policy_images import PolicyImage
from platform_client.requests import (
    TEAM_NAME_RULE,
    BillingOrgQuery,
    BillingPurchaseCreateRequest,
    BillingPurchaseGetQuery,
    CancelRequest,
    RankingsQuery,
    RegisterRequest,
    SubmissionArtifactsQuery,
    SubmissionGetQuery,
    SubmissionListQuery,
)
from platform_client.responses import (
    EVAL_FIELD,
    EVALS_FIELD,
    ID_FIELD,
    OUTCOME_FIELD,
    QUOTA_SUBMISSIONS_CONCURRENT,
    QUOTA_SUBMISSIONS_DAY,
    REPLAY_FIELD,
    REPORT_FIELD,
    STATUS_FIELD,
    SUMMARY_FIELD,
    ArtifactEntry,
    ArtifactListResponse,
    ArtifactRefs,
    AuthConfig,
    BaselineMark,
    BlockedSubmissionView,
    BoardListResponse,
    BoardSummary,
    CancelledSubmissionView,
    CancelResponse,
    Change,
    DataBackedReplayLink,
    EndpointOutcome,
    EpisodeCounts,
    ErroredSubmissionView,
    EvalView,
    FinishedSubmissionView,
    MeResponse,
    PendingSubmissionView,
    PlanOutcome,
    QuotaLimit,
    RankingRow,
    RankingsResponse,
    RegisterResponse,
    ReplayLink,
    ReportLink,
    ReportVersion,
    ResolvedEndpoint,
    ResolvedPlan,
    ResolvedTask,
    RunningSubmissionView,
    RunSummary,
    Scores,
    SubmissionCreateResponse,
    SubmissionListResponse,
    SubmissionListRow,
    SubmissionView,
    Success,
    WorkOSSettings,
)
from platform_client.tasks import TaskRef
from positronic_evals import scoring
from positronic_evals.evals import EvalRef
from positronic_evals.slug import members_by_slug, slug_of
from pydantic import BaseModel, Tag, TypeAdapter, ValidationError

AT = datetime(2026, 3, 4, 5, 6, 7, tzinfo=UTC)
SUB = SubmissionId(0x1F)
USER = UserId(0xA0)

SCORES = Scores(primary=0.75)

RESULT_URL = 'https://pp-artifacts.example/users/a0/submissions/1f/result.json?X-Amz-Signature=beef'
DIAGNOSTICS_URL = 'https://pp-artifacts.example/users/a0/submissions/1f/diagnostics.json?X-Amz-Signature=cafe'
POLICY_LOG_URL = 'https://pp-artifacts.example/users/a0/submissions/1f/policy.log?X-Amz-Signature=f00d'
EPISODE_URL = 'https://pp-artifacts.example/users/a0/submissions/1f/episodes/0000/meta.json?X-Amz-Signature=d00d'
EPISODE_KEY = 'episodes/0000/meta.json'
REPLAY_URL = 'https://replays.example/r/token/index.html'
REPLAY_DATA_URL = 'https://replays.example/r/token/replay.json'
REPORT_URL = 'https://reports.example/r/token/report.html'

DAILY = QuotaLimit(
    key=QUOTA_SUBMISSIONS_DAY,
    meter='submissions',
    unit='submission',
    scale=1,
    window='day',
    subject=QuotaSubject.user,
    limit=2,
    used=1,
    resets_at=AT,
    on_exhausted=OnExhausted.block,
)

CREDITS = QuotaLimit(
    key='credits.period',
    meter='credits',
    unit='credit',
    scale=6,
    window='24 Jul – 23 Aug',
    subject=QuotaSubject.tenant,
    scope=['real'],
    limit=600,
    used=630,
    resets_at=None,
    on_exhausted=OnExhausted.meter,
)

ASK = EvalPlan.model_validate({
    'request_type': {'type': 'private_eval', 'org': 'acme'},
    'tasks': [
        'eight-spoons-into-grey-tote',
        {
            'task_id': 'stack-the-cubes',
            'episodes_per_endpoint': 2,
            'cap_per_episode_sec': 90,
            'policy_preset': 'other',
            'tote_placement': 'random',
            'camera_vantage': 'phail',
            'external_cameras': {'side': 'left'},
            'start_pose': 'droid_reset',
            'endpoints': [
                'baseline',
                {
                    'name': 'ours',
                    'wire': 'grpc_tls',
                    'address': {'host': 'ours.example', 'port': 443, 'path': '/api/v1/session'},
                },
            ],
        },
    ],
    'endpoints': [
        {
            'name': 'baseline',
            'wire': 'websocket_tls',
            'address': {'host': 'baseline.example', 'port': 443, 'path': '/api/v1/session', 'query': 'mode=native'},
        },
        {'name': 'pi05', 'kind': 'served', 'provider': 'droid_cohost', 'spec': 'pi05', 'wire': 'websocket_unix'},
    ],
    'episodes_per_endpoint': 10,
    'cap_per_episode_sec': 180,
    'max_cap_per_episode_sec': 300,
    'policy_preset': 'example_candidate',
    'tote_placement': 'left',
    'clutter': {'count_min': 2, 'count_max': 6},
    'transaction_key': 'round-1',
})

PLAN_OF_AN_IMAGE = plan_of_image(
    PolicyImage('org/policy@sha256:abc'), EvalRef('fake.smoke'), alias='demo', transaction_key=TransactionKey('key-1')
)

SUBMISSION_VIEWS = TypeAdapter(SubmissionView)

RESOLVED_TASK = ResolvedTask(
    task_id=TaskRef('stack-the-cubes'),
    endpoints=[
        ResolvedEndpoint(
            name='baseline',
            kind=EndpointKind.remote,
            wire=Wire.websocket_tls,
            address=HostPortAddress(host='baseline.example', port=443, path='/api/v1/session', query='mode=native'),
            episodes=2,
        ),
        ResolvedEndpoint(
            name='pi05',
            kind=EndpointKind.served,
            wire=Wire.websocket_unix,
            provider='droid_cohost',
            spec='pi05',
            episodes=1,
        ),
    ],
    cap_per_episode_sec=90,
    policy_preset='example_candidate',
    tote_placement=Placement.left,
    start_pose=StartPose.droid_reset,
    camera_vantage=CameraVantage.phail,
    external_cameras={'side': Placement.right},
    clutter=Clutter(count_min=2, count_max=6),
    clutter_objects=['cup', 'sponge'],
    episode_order=['pi05', 'baseline', 'baseline'],
)
RESOLVED = ResolvedPlan(rig_shape=RigShape.franka, episodes_total=3, tasks=[RESOLVED_TASK])


REPORT_VERSION = ReportVersionId('00000000-0000-4000-8000-000000000001')
CONSOLE_URL = 'https://console.example/requests/1f'

# A finished rig plan whose report compares it with an earlier plan.
REPORTED_ROW = SubmissionListRow(
    id=SUB,
    user_id=USER,
    status=SubmissionStatus.finished,
    received_at=AT,
    kind=Executor.rig,
    success=Success(succeeded=3, judged=4, provisional=False),
    change=Change(reference=SubmissionId(0x0E), alias='base', received_at=AT, points=8.5),
    report=ReportLink(url='https://reports.example/r/token/report.html'),
    replay=ReplayLink(url='https://replays.example/r/token/'),
    report_versions=[
        ReportVersion(id=REPORT_VERSION, delivered_at=AT, current=False, console_url=f'{CONSOLE_URL}/report/a'),
        ReportVersion(
            delivered_at=AT,
            current=True,
            link=ReportLink(url='https://reports.example/r/token/report.html', expires_at=AT),
            what_changed='The verdict of 1 episode changed.',
        ),
    ],
    console_url=CONSOLE_URL,
)

MODELS: list[BaseModel] = [
    Scores(),
    SCORES,
    DAILY,
    CREDITS,
    ArtifactRefs(result='s3://pp-artifacts/users/a0/submissions/1f/result.json'),
    ArtifactRefs(result=RESULT_URL, diagnostics=DIAGNOSTICS_URL),
    ArtifactRefs(result=RESULT_URL, diagnostics=DIAGNOSTICS_URL, policy_log=POLICY_LOG_URL),
    RegisterRequest(credential='token', alias='demo', rotate=True),
    TaskSummary(
        id=TaskRef('stack-the-cubes'),
        embodiments=[RigShape.franka, RigShape.yam],
        task='Stack the cubes',
        start_pose=StartPose.droid_reset,
    ),
    EmbodimentListResponse(
        embodiments=[
            EmbodimentSummary(
                id=RigShape.yam_d405, arms=RigShape.yam, title='Bimanual YAM', description='Two 6-joint arms'
            )
        ]
    ),
    PLAN_OF_AN_IMAGE,
    CancelRequest(id=SUB),
    SubmissionGetQuery(id=SUB),
    SubmissionArtifactsQuery(id=SUB),
    SubmissionArtifactsQuery(id=SUB, prefix='episodes/', after=EPISODE_KEY, limit=50),
    ArtifactEntry(key=EPISODE_KEY, size=812, url=EPISODE_URL),
    ArtifactListResponse(),
    ArtifactListResponse(artifacts=[ArtifactEntry(key=EPISODE_KEY, size=812, url=EPISODE_URL)], next=EPISODE_KEY),
    RankingsQuery(board=BoardRef('smoke')),
    RegisterResponse(
        user_id=USER,
        artifact_location='s3://pp-artifacts/users/a0/',
        api_key=ApiKey('pk_live_secret'),
        key_status=KeyStatus.created,
    ),
    RegisterResponse(user_id=USER, artifact_location='s3://pp-artifacts/users/a0/', key_status=KeyStatus.existing),
    MeResponse(user_id=USER, alias='demo', tenant='nebius-2026', plan='nebius_competition_2026', quota=[DAILY]),
    MeResponse(user_id=USER, tenant='t', plan='p', quota=[DAILY], client='acme'),
    MeResponse(user_id=USER, tenant='t', plan='p', quota=[DAILY], organizations=[OrgSlug('user-a0')]),
    SubmissionCreateResponse(submission_id=SUB, status=SubmissionStatus.pending, policy_image_digest='sha256:abc'),
    SubmissionCreateResponse(
        submission_id=SUB, status=SubmissionStatus.errored, reason_code=ReasonCode.image_unpullable
    ),
    SubmissionCreateResponse(submission_id=SUB, status=SubmissionStatus.pending, resolved=RESOLVED),
    SubmissionCreateResponse(submission_id=SUB, status=SubmissionStatus.pending, console_url=CONSOLE_URL),
    SubmissionListResponse(),
    SubmissionListResponse(
        submissions=[
            SubmissionListRow(
                id=SUB,
                user_id=USER,
                alias='demo',
                status=SubmissionStatus.running,
                eval=EvalRef('fake.smoke'),
                received_at=AT,
                started_at=AT,
                estimated_end_at=AT,
            ),
            SubmissionListRow(
                id=SUB, user_id=USER, status=SubmissionStatus.finished, received_at=AT, started_at=AT, ended_at=AT
            ),
            REPORTED_ROW,
        ]
    ),
    PendingSubmissionView(id=SUB, alias='demo', received_at=AT, queued_at=AT, queue_position=1),
    PendingSubmissionView(
        id=SUB,
        received_at=AT,
        queued_at=AT,
        queue_position=1,
        summary=SubmissionListRow(id=SUB, user_id=USER, status=SubmissionStatus.pending, received_at=AT),
    ),
    FinishedSubmissionView(
        id=SUB,
        evals=[EvalView(status=SubmissionStatus.finished, artifacts=ArtifactRefs(result=RESULT_URL))],
        summary=REPORTED_ROW,
    ),
    PendingSubmissionView(id=SUB, received_at=AT, queued_at=AT, queue_position=1, resolved=RESOLVED),
    RunningSubmissionView(id=SUB, running_since=AT, stage='evaluating', stage_detail='task 2/10'),
    ErroredSubmissionView(id=SUB, reason_code=ReasonCode.policy_oom, reason='policy ran out of memory'),
    ErroredSubmissionView(
        id=SUB,
        reason_code=ReasonCode.policy_oom,
        reason='policy ran out of memory',
        evals=[
            EvalView(
                status=SubmissionStatus.errored, artifacts=ArtifactRefs(result=RESULT_URL, diagnostics=DIAGNOSTICS_URL)
            )
        ],
    ),
    ErroredSubmissionView(
        id=SUB,
        reason_code=ReasonCode.policy_inference_crash,
        evals=[
            EvalView(
                status=SubmissionStatus.errored,
                artifacts=ArtifactRefs(result=RESULT_URL),
                scores=SCORES,
                episodes=EpisodeCounts(total=12, done=6, outstanding=6),
            )
        ],
    ),
    FinishedSubmissionView(
        id=SUB,
        resumes=SubmissionId(0x2A),
        station=StationName('bench-b'),
        evals=[
            EvalView(
                status=SubmissionStatus.finished,
                scores=SCORES,
                combined_scores=Scores(primary=0.5),
                artifacts=ArtifactRefs(result='s3://b/result.json'),
            )
        ],
    ),
    FinishedSubmissionView(
        id=SUB,
        evals=[
            EvalView(
                status=SubmissionStatus.finished, scores=SCORES, artifacts=ArtifactRefs(result='s3://b/result.json')
            )
        ],
    ),
    FinishedSubmissionView(
        id=SUB,
        replay=ReplayLink(url='https://viewer.example/v/token/', expires_at=AT),
        report=ReportLink(url=REPORT_URL, expires_at=AT),
        outcome=PlanOutcome(
            endpoints=[
                EndpointOutcome(endpoint='a', kept=9, judged=4, succeeded=3, items_succeeded=7, items_total=8),
                EndpointOutcome(endpoint='b', kept=1, judged=1, succeeded=1),
            ]
        ),
        evals=[
            EvalView(
                status=SubmissionStatus.finished,
                artifacts=ArtifactRefs(result='s3://b/episodes/'),
                runs=[
                    RunSummary(
                        run_tag='blind_20260904-160621',
                        started_at=AT,
                        ended_at=AT,
                        episodes=EpisodeCounts(total=10, done=9, outstanding=1),
                    )
                ],
            )
        ],
    ),
    CancelledSubmissionView(id=SUB, cancelled_at=AT),
    CancelledSubmissionView(id=SUB, cancelled_at=AT, started_at=AT),
    CancelResponse(status=SubmissionStatus.cancelled, refunded=True),
    RankingsResponse(
        board=BoardRef('smoke'),
        eval=EvalRef('fake.smoke'),
        primary_metric='success_rate',
        rankings=[
            RankingRow(rank=1, display_name='demo', tag='0ddba7', scores=SCORES, submission_id=SUB, submitted_at=AT),
            RankingRow(
                rank=None,
                display_name='reference',
                tag='9c41de',
                scores=SCORES,
                submission_id=SUB,
                submitted_at=AT,
                baseline=BaselineMark(publisher='Example Labs'),
            ),
            RankingRow(
                rank=2,
                display_name='demo',
                tag='3fa2c1',
                submission_id=SUB,
                submitted_at=AT,
                replay=DataBackedReplayLink(url=REPLAY_URL, data_url=REPLAY_DATA_URL),
            ),
        ],
    ),
    BoardListResponse(),
    BoardListResponse(
        boards=[
            BoardSummary(
                board=BoardRef('smoke'),
                title='Smoke',
                eval=EvalRef('fake.smoke'),
                primary_metric='success_rate',
                visibility=BoardVisibility.public,
            )
        ]
    ),
    ErrorEnvelope(error=ApiErrorBody(code=ErrorCode.quota_exceeded, message='daily quota spent')),
    ASK,
    EvalPlan(
        request_type=PrivateEval(org=OrgSlug('acme')),
        tasks=[TaskNode(task_id=TaskRef('stack-the-cubes'))],
        endpoints=[Endpoint(name='a', wire=Wire.roboarena, address=RoboarenaAddress(host='a.example', port=8000))],
        episodes_per_endpoint=1,
    ),
    SubmissionListQuery(after=SUB, limit=50),
    SubmissionListQuery(),
    BlockedSubmissionView(
        id=SUB,
        evals=[
            EvalView(
                status=SubmissionStatus.blocked,
                episodes=EpisodeCounts(total=24, done=3, outstanding=21),
                runs=[
                    RunSummary(run_tag='blind_20260904-160621', started_at=AT),
                    RunSummary(run_tag='blind_20260904-170000'),
                ],
            )
        ],
        reason='the rig is not ready',
    ),
]


@pytest.mark.parametrize('model', MODELS, ids=lambda m: type(m).__name__)
def test_a_model_round_trips_through_its_json_form(model: BaseModel):
    assert type(model).model_validate(model.model_dump(mode='json')) == model


@pytest.mark.parametrize('model', MODELS, ids=lambda m: type(m).__name__)
def test_a_model_round_trips_through_a_real_json_string(model: BaseModel):
    assert type(model).model_validate_json(model.model_dump_json()) == model


REFUSED_TEAM_NAMES = {
    'longer than 64 characters': 'x' * 65,
    'empty after the trim': ' \t ',
    'a control character': 'Rocket\x07Team',
    'a newline': 'Rocket\nTeam',
    'a right-to-left override': 'Rocket\u202eTeam',
    'a right-to-left mark': 'Rocket\u200f',
    'a first-strong isolate': '\u2068Rocket',
}


@pytest.mark.parametrize('name', REFUSED_TEAM_NAMES.values(), ids=REFUSED_TEAM_NAMES.keys())
def test_a_registration_refuses_an_alias_that_breaks_the_team_name_rule(name: str):
    with pytest.raises(ValidationError) as raised:
        RegisterRequest(credential='token', alias=name)

    assert TEAM_NAME_RULE in str(raised.value)


@pytest.mark.parametrize('name', ['x' * 64, 'Équipe Ünïcode 東京 🤖'])
def test_a_registration_keeps_an_alias_inside_the_team_name_rule_without_the_spaces_at_its_ends(name: str):
    assert RegisterRequest(credential='token', alias=f' {name}\t').alias == name


def test_the_published_scores_are_a_subset_of_the_record():
    record = scoring.Scores(primary=0.25, episodes=20, unscored=0).model_dump(mode='json')
    assert set(Scores.model_fields) < set(scoring.Scores.model_fields)
    published = Scores.model_validate(record).model_dump(mode='json')
    assert published == {name: record[name] for name in Scores.model_fields}


# One `catalog.tasks` entry as the wire carries it, with no optional field stated.
TASK_SUMMARY_WIRE = {'id': 'fold-the-towel', 'embodiments': ['yam'], 'task': 'Fold the towel'}


def test_a_task_summary_that_states_no_start_pose_reads_the_nominal():
    assert TaskSummary.model_validate(TASK_SUMMARY_WIRE).start_pose is StartPose.nominal


def test_a_task_summary_reads_the_embodiments_the_task_runs_on():
    assert TaskSummary.model_validate(TASK_SUMMARY_WIRE).embodiments == [RigShape.yam]


def test_a_task_summary_that_does_not_say_whose_task_it_is_reads_a_task_of_the_catalogue():
    assert TaskSummary.model_validate(TASK_SUMMARY_WIRE).own is False
    assert TaskSummary.model_validate({**TASK_SUMMARY_WIRE, 'own': True}).own is True


def test_a_task_summary_that_names_one_embodiment_and_no_list_is_refused():
    with pytest.raises(ValidationError, match='embodiments'):
        TaskSummary.model_validate({'id': 'fold-the-towel', 'embodiment': 'yam', 'task': 'Fold the towel'})


def test_a_task_summary_reads_an_embodiment_this_client_has_never_seen():
    task = TaskSummary.model_validate({**TASK_SUMMARY_WIRE, 'embodiments': ['yam', 'hexapod']})
    assert task.embodiments == [RigShape.yam, RigShape('hexapod')]


def test_ids_and_statuses_leave_as_wire_values():
    payload = SubmissionListResponse(
        submissions=[
            SubmissionListRow(
                id=SUB,
                user_id=USER,
                status=SubmissionStatus.errored,
                eval=EvalRef('fake.smoke'),
                received_at=AT,
                reason_code=ReasonCode.image_unpullable,
            )
        ]
    ).model_dump(mode='json')
    row = payload['submissions'][0]
    assert row['id'] == '1f'
    assert row['user_id'] == 'a0'
    assert row['status'] == 'errored'
    assert row['reason_code'] == 'image_unpullable'
    assert row['received_at'].startswith('2026-03-04T05:06:07')


def test_every_model_built_from_input_declares_its_fields_and_hides_them_from_its_errors():
    """A model added to one of these modules is held to `INPUT_MODEL_CONFIG` without an edit here."""
    for module in (eval_plan, requests, config):
        declared = [
            member
            for member in vars(module).values()
            if isinstance(member, type) and issubclass(member, BaseModel) and member.__module__ == module.__name__
        ]
        assert declared, module.__name__
        for model in declared:
            assert model.model_config == INPUT_MODEL_CONFIG, f'{module.__name__}.{model.__name__}'


def test_a_request_rejects_an_unknown_field():
    with pytest.raises(ValidationError):
        EvalPlan.model_validate({
            'request_type': {'type': 'private_eval', 'org': 'acme'},
            'eval': 'fake.smoke',
            'evals': 'fake.smoke',  # a plausible typo of eval
        })


def test_a_policy_image_the_registry_could_never_resolve_is_refused_here():
    with pytest.raises(ValidationError):
        EvalPlan.model_validate({
            'request_type': {'type': 'private_eval', 'org': 'acme'},
            'eval': 'fake.smoke',
            # a digest separator with nothing behind it
            'endpoints': [{'name': 'policy', 'kind': 'image', 'image': 'org/policy@'}],
        })


def test_a_digest_pinned_image_is_taken_whole_and_parsed():
    image = PLAN_OF_AN_IMAGE.endpoints[0].image
    assert isinstance(image, PolicyImage)
    assert image.name == 'org/policy'
    assert image.digest == 'sha256:abc'


def test_a_reason_code_is_refused_on_a_status_that_did_not_fail():
    # `ReasonCode` says why a run FAILED. A pending payload carrying one is a malformed response,
    # and validating it would report a submission as accepted while naming the reason it was not.
    with pytest.raises(ValidationError):
        SubmissionCreateResponse.model_validate({
            'submission_id': '1f',
            'status': 'pending',
            'reason_code': 'image_unpullable',
        })


def test_a_listed_row_reads_its_run_times_from_the_wire():
    row = SubmissionListRow.model_validate({
        'id': '1f',
        'user_id': 'a0',
        'status': 'running',
        'received_at': '2026-08-13T10:00:00Z',
        'started_at': '2026-08-13T10:01:00Z',
        'estimated_end_at': '2026-08-13T11:50:00Z',
    })
    assert row.started_at == datetime(2026, 8, 13, 10, 1, tzinfo=UTC)
    assert row.estimated_end_at == datetime(2026, 8, 13, 11, 50, tzinfo=UTC)
    assert row.ended_at is None


def test_a_listed_row_reads_what_runs_it_its_success_and_its_change_from_the_wire():
    row = SubmissionListRow.model_validate({
        'id': '1f',
        'user_id': 'a0',
        'status': 'running',
        'received_at': '2026-08-13T10:00:00Z',
        'kind': 'rig',
        'success': {'succeeded': 3, 'judged': 4, 'provisional': True},
        'change': {'reference': '0e', 'alias': None, 'received_at': '2026-08-12T10:00:00Z', 'points': -12.5},
        'report_versions': [{'delivered_at': '2026-08-13T12:00:00Z', 'current': True}],
    })
    assert row.kind is Executor.rig
    assert row.success == Success(succeeded=3, judged=4, provisional=True)
    assert row.change == Change(
        reference=SubmissionId(0x0E), alias=None, received_at=datetime(2026, 8, 12, 10, tzinfo=UTC), points=-12.5
    )
    assert row.report_versions == [ReportVersion(delivered_at=datetime(2026, 8, 13, 12, tzinfo=UTC), current=True)]


def test_a_listed_row_reads_its_address_and_each_version_of_its_report_from_the_wire():
    row = SubmissionListRow.model_validate({
        'id': '1f',
        'user_id': 'a0',
        'status': 'finished',
        'received_at': '2026-08-13T10:00:00Z',
        'console_url': CONSOLE_URL,
        'report_versions': [
            {
                'id': REPORT_VERSION,
                'delivered_at': '2026-08-13T12:00:00Z',
                'current': False,
                'console_url': f'{CONSOLE_URL}/report/{REPORT_VERSION}',
                'link': None,
                'what_changed': 'The verdict of 1 episode changed.',
            }
        ],
    })
    assert row.console_url == CONSOLE_URL
    (version,) = row.report_versions
    assert (version.id, version.link) == (REPORT_VERSION, None)
    assert version.console_url == f'{CONSOLE_URL}/report/{REPORT_VERSION}'
    assert version.what_changed == 'The verdict of 1 episode changed.'


def test_a_listed_row_from_a_platform_that_sends_no_address_has_none():
    row = SubmissionListRow.model_validate({
        'id': '1f',
        'user_id': 'a0',
        'status': 'finished',
        'received_at': '2026-08-13T10:00:00Z',
        'report_versions': [{'delivered_at': '2026-08-13T12:00:00Z', 'current': True}],
    })
    assert row.console_url is None
    (version,) = row.report_versions
    assert (version.id, version.console_url, version.link, version.what_changed) == (None,) * 4


def test_a_listed_row_from_a_platform_that_sends_no_success_has_none():
    row = SubmissionListRow.model_validate({
        'id': '1f',
        'user_id': 'a0',
        'status': 'finished',
        'received_at': '2026-08-13T10:00:00Z',
    })
    assert (row.kind, row.reason, row.success, row.change, row.report, row.replay) == (None,) * 6
    assert row.report_versions == []


def test_a_success_rate_is_the_share_of_the_judged_episodes_and_absent_with_none():
    assert Success(succeeded=3, judged=4, provisional=False).rate == 0.75
    assert Success(succeeded=0, judged=0, provisional=True).rate is None


def test_a_view_reads_its_row_of_the_list_from_the_wire():
    view = SUBMISSION_VIEWS.validate_python({
        'id': '1f',
        'status': 'blocked',
        'reason': 'the rig is not ready',
        'summary': {
            'id': '1f',
            'user_id': 'a0',
            'status': 'blocked',
            'received_at': '2026-08-13T10:00:00Z',
            'kind': 'rig',
            'reason': 'the rig is not ready',
        },
    })
    assert view.summary is not None
    assert (view.summary.kind, view.summary.reason) == (Executor.rig, 'the rig is not ready')


def test_a_view_from_a_platform_that_sends_no_summary_has_none():
    view = SUBMISSION_VIEWS.validate_python({'id': '1f', 'status': 'blocked'})
    assert view.summary is None


def test_a_listed_row_that_has_not_started_has_no_run_times():
    row = SubmissionListRow.model_validate({
        'id': '1f',
        'user_id': 'a0',
        'status': 'pending',
        'received_at': '2026-08-13T10:00:00Z',
    })
    assert (row.started_at, row.ended_at, row.estimated_end_at) == (None, None, None)


def test_a_listed_row_refuses_the_same_pairing():
    with pytest.raises(ValidationError):
        SubmissionListRow.model_validate({
            'id': '1f',
            'user_id': 'a0',
            'status': 'finished',
            'eval': 'fake.smoke',
            'received_at': '2026-08-13T10:00:00Z',
            'reason_code': 'policy_oom',
        })


def test_an_errored_row_keeps_its_reason_and_a_clean_one_needs_none():
    # The boundary of the rule above: it constrains the PAIRING, not either field on its own.
    errored = SubmissionCreateResponse.model_validate({
        'submission_id': '1f',
        'status': 'errored',
        'reason_code': 'image_unpullable',
    })
    assert errored.reason_code is ReasonCode.image_unpullable
    assert SubmissionCreateResponse.model_validate({'submission_id': '1f', 'status': 'pending'}).reason_code is None
    # An errored submission need not say why — the taxonomy is optional, the pairing is not.
    assert SubmissionCreateResponse.model_validate({'submission_id': '1f', 'status': 'errored'}).reason_code is None


def test_a_board_slug_that_could_never_be_one_is_refused():
    with pytest.raises(ValidationError):
        RankingsQuery.model_validate({'board': '   '})
    with pytest.raises(ValidationError):
        RankingsQuery.model_validate({'board': ''})


def test_a_board_slug_arrives_as_its_own_type_on_both_sides():
    assert isinstance(RankingsQuery(board=BoardRef('smoke')).board, BoardRef)
    listed = BoardListResponse.model_validate({
        'boards': [
            {
                'board': 'smoke',
                'title': 'Smoke',
                'eval': 'fake.smoke',
                'primary_metric': 'success_rate',
                'visibility': 'public',
            }
        ]
    })
    assert isinstance(listed.boards[0].board, BoardRef)


def test_a_board_row_reads_the_link_to_its_replay_and_the_object_the_page_renders_from():
    row = {'rank': 1, 'display_name': 'demo', 'tag': '0ddba7', 'submission_id': '1f', 'submitted_at': AT.isoformat()}
    built = RankingRow.model_validate({**row, 'replay': {'url': REPLAY_URL, 'data_url': REPLAY_DATA_URL}})
    assert built.replay == DataBackedReplayLink(url=REPLAY_URL, data_url=REPLAY_DATA_URL)
    assert RankingRow.model_validate(row).replay is None
    with pytest.raises(ValidationError, match='data_url'):
        RankingRow.model_validate({**row, 'replay': {'url': REPLAY_URL}})


def test_a_board_row_has_a_rank_exactly_when_it_is_not_a_baseline():
    row = {'display_name': 'demo', 'tag': '0ddba7', 'submission_id': '1f', 'submitted_at': AT.isoformat()}
    mark = {'publisher': 'Example Labs'}
    assert RankingRow.model_validate({**row, 'rank': None, 'baseline': mark}).baseline == BaselineMark(
        publisher='Example Labs'
    )
    assert RankingRow.model_validate({**row, 'rank': 3}).baseline is None
    for refused in ({'rank': None}, {'rank': 1, 'baseline': mark}, {'rank': None, 'baseline': {'publisher': ''}}):
        with pytest.raises(ValidationError):
            RankingRow.model_validate({**row, **refused})
    with pytest.raises(ValidationError, match='rank'):
        RankingRow.model_validate(row)


def test_a_finished_run_replay_carries_no_data_object():
    view = FinishedSubmissionView(
        id=SUB,
        evals=[EvalView(status=SubmissionStatus.finished, artifacts=ArtifactRefs(result=RESULT_URL))],
        replay=ReplayLink(url=REPLAY_URL),
    )
    assert view.model_dump(mode='json')['replay'] == {'url': REPLAY_URL, 'expires_at': None}


def test_a_finished_run_reads_the_link_to_its_report():
    payload = {'id': '1f', 'status': 'finished', 'artifacts': {'result': RESULT_URL}}
    expiring = {'url': REPORT_URL, 'expires_at': AT.isoformat()}
    assert FinishedSubmissionView.model_validate({**payload, 'report': expiring}).report == ReportLink(
        url=REPORT_URL, expires_at=AT
    )
    lasting = FinishedSubmissionView.model_validate({**payload, 'report': {'url': REPORT_URL}})
    assert lasting.report == ReportLink(url=REPORT_URL)
    assert lasting.model_dump(mode='json')['report'] == {'url': REPORT_URL, 'expires_at': None}


def test_a_finished_run_reads_when_it_started_from_the_wire():
    payload = {'id': '1f', 'status': 'finished', 'artifacts': {'result': RESULT_URL}}
    view = FinishedSubmissionView.model_validate({**payload, 'started_at': '2026-08-13T10:01:00Z'})
    assert view.started_at == datetime(2026, 8, 13, 10, 1, tzinfo=UTC)
    assert FinishedSubmissionView.model_validate(payload).started_at is None


@pytest.mark.parametrize(
    'payload',
    [
        {'id': '1f', 'status': 'errored', 'reason': 'the image did not pull'},
        {'id': '1f', 'status': 'cancelled', 'cancelled_at': AT.isoformat()},
    ],
)
def test_a_run_that_ended_before_it_started_has_no_start(payload: dict):
    view = SUBMISSION_VIEWS.validate_python(payload)
    assert isinstance(view, ErroredSubmissionView | CancelledSubmissionView)
    assert view.started_at is None


def test_an_id_reaches_the_query_string_in_its_hex_wire_form():
    assert SubmissionGetQuery(id=SUB).model_dump(mode='json') == {'id': SUB.to_str()}


def test_an_empty_transaction_key_is_a_client_bug_not_an_absent_one():
    with pytest.raises(ValidationError):
        EvalPlan.model_validate({
            'request_type': {'type': 'nebius_competition'},
            'eval': 'fake.smoke',
            'transaction_key': '',
        })


@pytest.mark.parametrize(
    ('payload', 'expected'),
    [
        (
            {'id': '1f', 'received_at': AT, 'queued_at': AT, 'queue_position': 3, 'status': 'pending'},
            PendingSubmissionView,
        ),
        ({'id': '1f', 'running_since': AT, 'stage': 'evaluating', 'status': 'running'}, RunningSubmissionView),
        ({'id': '1f', 'reason_code': 'policy_oom', 'reason': 'oom', 'status': 'errored'}, ErroredSubmissionView),
        (
            {'id': '1f', 'reason_code': 'policy_oom', 'artifacts': {'result': RESULT_URL}, 'status': 'errored'},
            ErroredSubmissionView,
        ),
        (
            {'id': '1f', 'scores': {}, 'artifacts': {'result': 's3://b/result.json'}, 'status': 'finished'},
            FinishedSubmissionView,
        ),
        ({'id': '1f', 'cancelled_at': AT, 'status': 'cancelled'}, CancelledSubmissionView),
    ],
    ids=['pending', 'running', 'errored', 'errored-with-artifacts', 'finished', 'cancelled'],
)
def test_the_status_slug_selects_the_view_variant(payload: dict, expected: type[BaseModel]):
    assert type(SUBMISSION_VIEWS.validate_python(payload)) is expected


@pytest.mark.parametrize(
    'variant',
    [
        PendingSubmissionView,
        RunningSubmissionView,
        ErroredSubmissionView,
        FinishedSubmissionView,
        CancelledSubmissionView,
    ],
)
def test_the_published_field_names_are_ones_every_variant_declares(variant: type[BaseModel]):
    # `positronic eval status` prints these two on its header line and excludes them from the body
    # by these names, so a name that outlived its field would print it twice. It prints the one entry
    # of `evals` in place of the list, by the names of the list and of the entry's eval. It prints the success and
    # the change of `summary` as plain lines, so it excludes that field by its name too.
    assert {ID_FIELD, STATUS_FIELD, EVALS_FIELD, SUMMARY_FIELD} <= set(variant.model_fields)
    assert {EVAL_FIELD, STATUS_FIELD} <= set(EvalView.model_fields)


def test_the_published_plain_line_field_names_are_ones_a_finished_view_declares():
    assert {OUTCOME_FIELD, REPORT_FIELD, REPLAY_FIELD} <= set(FinishedSubmissionView.model_fields)


def test_a_view_refuses_a_status_that_is_not_its_own_tag():
    with pytest.raises(ValidationError):
        PendingSubmissionView(id=SUB, received_at=AT, queued_at=AT, queue_position=1, status=SubmissionStatus.running)


def test_a_view_keeps_its_own_tag():
    view = PendingSubmissionView(id=SUB, received_at=AT, queued_at=AT, queue_position=1)
    assert view.status is SubmissionStatus.pending


def test_every_variant_is_tagged_with_the_slug_of_the_status_it_declares():
    # The discriminator computes a tag from the payload's slug, so a tag spelled any other way names
    # a wire value nothing produces and the variant becomes unreachable.
    variants = get_args(get_args(SubmissionView)[0])
    for variant in variants:
        model, tag = get_args(variant)
        assert isinstance(tag, Tag)
        assert tag.tag == slug_of(model.model_fields[STATUS_FIELD].default)
    # Every status carries a variant. This catches one added without one; INVALID is the unset
    # sentinel and has no wire form.
    assert {get_args(variant)[1].tag for variant in variants} == {
        slug_of(status) for status in SubmissionStatus if status is not SubmissionStatus.INVALID
    }


def test_a_failed_run_carries_a_link_to_each_of_its_records():
    payload = {
        'id': '1f',
        'reason_code': 'policy_setup_crash',
        'reason': 'the container exited',
        'artifacts': {'result': RESULT_URL, 'diagnostics': DIAGNOSTICS_URL},
        'status': 'errored',
    }
    view = SUBMISSION_VIEWS.validate_python(payload)
    assert isinstance(view, ErroredSubmissionView)
    assert view.artifacts is not None
    assert view.artifacts.result == RESULT_URL
    assert view.artifacts.diagnostics == DIAGNOSTICS_URL


def test_a_failed_run_that_wrote_no_record_carries_no_link():
    # A plan the lab rig never ran wrote nothing to link to. Absence is None.
    view = ErroredSubmissionView(id=SUB, reason='the rig is not ready')
    assert view.artifacts is None
    assert 'artifacts' in view.model_dump(mode='json')['evals'][0]


def test_a_failed_run_carries_the_score_of_the_episodes_that_closed():
    payload = {
        'id': '1f',
        'reason_code': 'policy_inference_crash',
        'artifacts': {'result': RESULT_URL},
        'scores': {'primary': 0.5},
        'episodes': {'total': 12, 'done': 6, 'outstanding': 6},
        'status': 'errored',
    }
    view = SUBMISSION_VIEWS.validate_python(payload)
    assert isinstance(view, ErroredSubmissionView)
    assert view.scores == Scores(primary=0.5)
    assert view.episodes == EpisodeCounts(total=12, done=6, outstanding=6)


def test_a_failed_run_that_published_no_episodes_carries_no_score():
    view = SUBMISSION_VIEWS.validate_python({'id': '1f', 'reason_code': 'policy_oom', 'status': 'errored'})
    assert isinstance(view, ErroredSubmissionView)
    assert view.scores is None


def test_a_failed_run_whose_diagnostics_were_not_written_still_links_its_result():
    # The two records are written apart, and the second write may be refused, so the pair is not
    # all-or-nothing.
    view = ErroredSubmissionView(
        id=SUB,
        reason_code=ReasonCode.internal_error,
        evals=[EvalView(status=SubmissionStatus.errored, artifacts=ArtifactRefs(result=RESULT_URL))],
    )
    assert view.artifacts is not None
    assert view.artifacts.diagnostics is None


def test_artifact_refs_never_come_without_a_result():
    with pytest.raises(ValidationError):
        ArtifactRefs.model_validate({'diagnostics': DIAGNOSTICS_URL})


def test_a_finished_run_links_the_log_its_policy_printed():
    payload = {
        'id': '1f',
        'scores': {'primary': 0.75},
        'artifacts': {'result': RESULT_URL, 'policy_log': POLICY_LOG_URL},
        'status': 'finished',
    }
    view = SUBMISSION_VIEWS.validate_python(payload)
    assert isinstance(view, FinishedSubmissionView)
    assert view.artifacts.policy_log == POLICY_LOG_URL


def test_a_failed_run_links_its_record_and_its_log_together():
    view = ErroredSubmissionView(
        id=SUB,
        reason_code=ReasonCode.policy_setup_crash,
        evals=[
            EvalView(
                status=SubmissionStatus.errored,
                artifacts=ArtifactRefs(result=RESULT_URL, diagnostics=DIAGNOSTICS_URL, policy_log=POLICY_LOG_URL),
            )
        ],
    )
    assert view.artifacts is not None
    assert view.artifacts.diagnostics == DIAGNOSTICS_URL
    assert view.artifacts.policy_log == POLICY_LOG_URL


def test_a_run_whose_container_printed_nothing_links_no_log():
    refs = ArtifactRefs(result=RESULT_URL)
    assert refs.policy_log is None
    assert 'policy_log' in refs.model_dump(mode='json')


def test_a_minted_outcome_without_its_key_is_refused():
    with pytest.raises(ValidationError):
        RegisterResponse(user_id=USER, artifact_location='s3://b/', key_status=KeyStatus.created)


def test_an_existing_registration_carrying_a_key_is_refused():
    with pytest.raises(ValidationError):
        RegisterResponse(user_id=USER, artifact_location='s3://b/', api_key=ApiKey('pk'), key_status=KeyStatus.existing)


def test_each_outcome_paired_with_its_own_key_state_is_kept():
    minted = RegisterResponse(
        user_id=USER, artifact_location='s3://b/', api_key=ApiKey('pk'), key_status=KeyStatus.rotated
    )
    existing = RegisterResponse(user_id=USER, artifact_location='s3://b/', key_status=KeyStatus.existing)
    assert minted.api_key is not None and existing.api_key is None


def test_an_unknown_status_does_not_resolve_to_a_variant():
    with pytest.raises(ValidationError):
        SUBMISSION_VIEWS.validate_python({'id': '1f', 'status': 'submitting'})


def test_a_view_round_trips_back_to_its_own_variant():
    view = RunningSubmissionView(id=SUB, running_since=AT, stage='scoring')
    assert SUBMISSION_VIEWS.validate_python(SUBMISSION_VIEWS.dump_python(view, mode='json')) == view


def test_every_reason_code_is_on_one_side_of_the_fault_split():
    # A new member fails the first assertion until it is put on one side.
    caller = {
        ReasonCode.INVALID,
        ReasonCode.image_unpullable,
        ReasonCode.image_too_large,
        ReasonCode.invalid_flags,
        ReasonCode.policy_setup_crash,
        ReasonCode.policy_inference_crash,
        ReasonCode.policy_oom,
        ReasonCode.latency_budget_exceeded,
        ReasonCode.wall_clock_exceeded,
        ReasonCode.not_runnable,
    }
    platform = {
        ReasonCode.internal_error,
        ReasonCode.quota_exceeded,
        ReasonCode.provision_wedged,
        ReasonCode.runner_unresponsive,
        ReasonCode.not_served,
    }
    assert caller | platform == set(ReasonCode)
    assert {reason for reason in ReasonCode if reason.is_platform_fault} == platform


def test_the_error_exception_exposes_the_envelope_and_the_reason_code():
    payload = {
        'error': {
            'code': 'bad_request',
            'message': 'image not pullable',
            'details': {REASON_CODE_DETAIL: 'image_unpullable'},
        }
    }
    err = PlatformError.from_payload(400, payload)
    assert err.code is ErrorCode.bad_request
    assert err.message == 'image not pullable'
    assert err.reason_code is ReasonCode.image_unpullable
    assert err.http_status == 400
    assert not err.synthesized_envelope


def test_an_unparseable_error_body_still_raises_the_same_exception():
    err = PlatformError.from_payload(502, '<html>bad gateway</html>')
    assert err.code is ErrorCode.internal_error
    assert err.http_status == 502
    assert err.details['body'] == '<html>bad gateway</html>'
    assert err.synthesized_envelope


def test_a_reason_code_this_client_cannot_read_is_invalid_rather_than_absent():
    err = PlatformError.from_payload(
        400,
        {'error': {'code': 'bad_request', 'message': 'm', 'details': {REASON_CODE_DETAIL: 'from_a_newer_taxonomy'}}},
    )
    assert err.reason_code is ReasonCode.INVALID


def test_a_failure_carrying_no_reason_reports_none():
    err = PlatformError.from_payload(400, {'error': {'code': 'bad_request', 'message': 'm'}})
    assert err.reason_code is None


def test_a_defect_inside_validation_surfaces_instead_of_becoming_an_unparseable_body(monkeypatch):
    def boom(_payload: object) -> ErrorEnvelope:
        raise RuntimeError('a validator bug, not a malformed payload')

    monkeypatch.setattr(ErrorEnvelope, 'model_validate', staticmethod(boom))
    with pytest.raises(RuntimeError):
        PlatformError.from_payload(500, {'error': {'code': 'internal_error', 'message': 'm'}})


def test_a_queue_position_below_one_is_refused():
    with pytest.raises(ValidationError):
        PendingSubmissionView(id=SUB, received_at=AT, queued_at=AT, queue_position=0)


def test_the_first_place_in_the_queue_is_kept():
    assert PendingSubmissionView(id=SUB, received_at=AT, queued_at=AT, queue_position=1).queue_position == 1


def test_an_error_without_a_reason_code_reports_none():
    err = PlatformError.from_payload(429, {'error': {'code': 'quota_exceeded', 'message': 'spent'}})
    assert err.reason_code is None


def test_a_quota_limit_leaves_with_its_slugs_and_an_empty_scope():
    payload = DAILY.model_dump(mode='json')
    assert payload['on_exhausted'] == 'block'
    assert payload['subject'] == 'user'
    assert payload['scope'] == []
    assert CREDITS.model_dump(mode='json')['scope'] == ['real']


def test_remaining_is_computed_and_never_negative():
    assert DAILY.remaining == 1
    assert CREDITS.remaining == 0
    assert 'remaining' not in DAILY.model_dump(mode='json')


def test_the_published_keys_are_the_ones_a_caller_looks_up():
    me = MeResponse(user_id=USER, tenant='t', plan='p', quota=[DAILY])
    assert me.quota_for(QUOTA_SUBMISSIONS_DAY) is DAILY
    assert me.quota_for(QUOTA_SUBMISSIONS_CONCURRENT) is None  # a plan need not declare every rule


def test_a_limit_is_found_by_its_rule_key():
    me = MeResponse(user_id=USER, tenant='nebius-2026', plan='nebius_competition_2026', quota=[DAILY, CREDITS])
    assert me.quota_for('credits.period') is CREDITS
    assert me.quota_for(QUOTA_SUBMISSIONS_CONCURRENT) is None


def test_identity_lists_shared_and_personal_organizations():
    answer = {'user_id': USER.to_str(), 'tenant': 't', 'plan': 'p', 'quota': [], 'organizations': ['acme', 'user-a']}
    me = MeResponse.model_validate(answer)
    assert me.organizations == [OrgSlug('acme'), OrgSlug('user-a')]
    assert MeResponse.model_validate_json(me.model_dump_json()) == me


def test_identity_ignores_a_personal_org_field_from_an_older_platform():
    answer = {'user_id': USER.to_str(), 'tenant': 't', 'plan': 'p', 'quota': [], 'personal_org': 'user-a'}
    me = MeResponse.model_validate(answer)
    assert me.organizations == []
    assert 'personal_org' not in me.model_dump()


def test_auth_config_has_the_fields_the_gateway_declares():
    """The gateway declares `auth.config` and pins the same names on its side; this copy cannot import it."""
    assert set(AuthConfig.model_fields) == {'github_registration', 'workos'}
    assert set(WorkOSSettings.model_fields) == {'client_id', 'authkit_domain', 'register_deadline_s'}


@pytest.mark.parametrize(
    'body',
    [
        '{"github_registration": false, "workos": {"client_id": "client_01", "authkit_domain": "a.authkit.app", '
        '"register_deadline_s": 75.0}}',
        '{"github_registration": true, "workos": null}',
        '{"github_registration": false, "workos": null}',
    ],
    ids=['WorkOS', 'GitHub', 'dev'],
)
def test_auth_config_reads_every_answer_the_gateway_gives(body: str):
    assert AuthConfig.model_validate_json(body).model_dump_json() == body.replace(' ', '')


def test_auth_config_needs_both_fields():
    """`workos` is null rather than absent when the platform takes no WorkOS sign-in."""
    with pytest.raises(ValidationError, match='workos'):
        AuthConfig.model_validate_json('{"github_registration": true}')


def test_identity_from_an_older_platform_has_an_independent_empty_list():
    answer = {'user_id': USER.to_str(), 'tenant': 't', 'plan': 'p', 'quota': []}
    first = MeResponse.model_validate(answer)
    first.organizations.append(OrgSlug('acme'))
    assert MeResponse.model_validate(answer).organizations == []


@pytest.mark.parametrize('organizations', [None, 'acme', [1], ['']])
def test_identity_refuses_malformed_organization_memberships(organizations):
    answer = {'user_id': USER.to_str(), 'tenant': 't', 'plan': 'p', 'quota': []}
    with pytest.raises(ValidationError):
        MeResponse.model_validate({**answer, 'organizations': organizations})


def test_a_quota_refusal_carries_the_whole_rule_that_refused_it():
    err = PlatformError.from_payload(
        429,
        {
            'error': {
                'code': 'quota_exceeded',
                'message': 'daily submission quota exhausted',
                'details': {
                    QUOTA_DETAIL: {
                        'key': QUOTA_SUBMISSIONS_DAY,
                        'meter': 'submissions',
                        'unit': 'submission',
                        'scale': 1,
                        'window': 'day',
                        'subject': 'user',
                        'scope': [],
                        'limit': 2,
                        'used': 2,
                        'resets_at': '2026-08-12T00:00:00Z',
                        'on_exhausted': 'block',
                    }
                },
            }
        },
    )
    assert err.quota is not None
    assert err.quota.key == QUOTA_SUBMISSIONS_DAY
    assert err.quota.remaining == 0
    assert err.quota.on_exhausted is OnExhausted.block
    assert err.quota.resets_at == datetime(2026, 8, 12, tzinfo=UTC)


def test_an_error_without_a_quota_detail_reports_none():
    err = PlatformError.from_payload(400, {'error': {'code': 'bad_request', 'message': 'nope'}})
    assert err.quota is None


def test_a_scale_of_zero_is_refused_at_the_boundary():
    # Consumers divide by it, so a zero would validate here and raise ZeroDivisionError there.
    payload = DAILY.model_dump(mode='json') | {'scale': 0}
    with pytest.raises(ValidationError):
        QuotaLimit.model_validate(payload)


@pytest.mark.parametrize('status', ['mirroring', 'submitting'])
@pytest.mark.parametrize(
    'model, field', [(SubmissionCreateResponse, {'submission_id': 'ff'}), (CancelResponse, {'refunded': False})]
)
def test_a_platform_only_status_is_refused(model: type[BaseModel], field: dict, status: str):
    # These are the platform's own states, spelled here because `SubmissionStatus` carries neither.
    # `Slugged` reads its vocabulary off the members, so neither slug names a wire value.
    with pytest.raises(ValidationError):
        model.model_validate(field | {'status': status})


@pytest.mark.parametrize('status', ['pending', 'running', 'finished', 'errored', 'cancelled'])
def test_every_status_a_caller_can_see_is_kept(status: str):
    assert SubmissionCreateResponse.model_validate({'submission_id': 'ff', 'status': status}).status.name == status


def test_only_the_blocked_view_says_what_a_run_waits_on():
    # `reason` lives on the one variant it can be true of. A response model IGNORES a field it does
    # not declare, so another variant does not refuse a stray `reason`, it drops it — which is what
    # lets a newer gateway add a field without breaking this client.
    blocked = {'id': '2a', 'status': 'blocked', 'reason': 'the rig is not ready'}
    assert SUBMISSION_VIEWS.validate_python(blocked).reason == 'the rig is not ready'
    running = SUBMISSION_VIEWS.validate_python({
        'id': '2a',
        'status': 'running',
        'running_since': AT,
        'reason': 'the rig is not ready',
    })
    assert isinstance(running, RunningSubmissionView)
    assert not hasattr(running, 'reason')


def test_a_limit_below_one_is_refused():
    with pytest.raises(ValidationError):
        SubmissionListQuery(limit=0)
    with pytest.raises(ValidationError):
        SubmissionArtifactsQuery(id=SUB, limit=0)


def test_an_artifact_page_names_each_key_under_the_submissions_own_prefix():
    payload = ArtifactListResponse(artifacts=[ArtifactEntry(key=EPISODE_KEY, size=812, url=EPISODE_URL)]).model_dump(
        mode='json'
    )
    entry = payload['artifacts'][0]
    assert entry['key'] == EPISODE_KEY
    assert entry['size'] == 812
    assert entry['url'] == EPISODE_URL


def test_the_last_page_of_artifacts_carries_no_cursor():
    assert ArtifactListResponse(artifacts=[ArtifactEntry(key=EPISODE_KEY, size=812, url=EPISODE_URL)]).next is None


def test_a_page_with_more_behind_it_carries_the_key_the_next_one_starts_from():
    page = ArtifactListResponse(artifacts=[ArtifactEntry(key=EPISODE_KEY, size=812, url=EPISODE_URL)], next=EPISODE_KEY)
    assert SubmissionArtifactsQuery(id=SUB, after=page.next).after == EPISODE_KEY


def test_a_submission_with_no_artifacts_reads_as_an_empty_page():
    assert ArtifactListResponse().artifacts == []


def test_an_artifact_of_no_bytes_is_kept_and_a_negative_size_is_refused():
    # An empty object is a real key the run wrote, so a page reports it; a negative size is a
    # malformed response.
    assert ArtifactEntry(key=EPISODE_KEY, size=0, url=EPISODE_URL).size == 0
    with pytest.raises(ValidationError):
        ArtifactEntry(key=EPISODE_KEY, size=-1, url=EPISODE_URL)


def test_an_artifacts_query_refuses_a_field_it_does_not_declare():
    # A typo'd narrowing would otherwise be dropped and list the whole submission.
    with pytest.raises(ValidationError):
        SubmissionArtifactsQuery.model_validate({'id': '1f', 'prefixx': 'episodes/'})


def test_a_resolved_side_is_never_a_draw():
    with pytest.raises(ValidationError, match='names no side'):
        ResolvedTask.model_validate({**RESOLVED_TASK.model_dump(mode='json'), 'tote_placement': 'random'})
    with pytest.raises(ValidationError, match='names no side'):
        ResolvedTask.model_validate({**RESOLVED_TASK.model_dump(mode='json'), 'external_cameras': {'side': 'random'}})


def test_a_resolved_side_may_state_the_piece_is_absent():
    task = ResolvedTask.model_validate({**RESOLVED_TASK.model_dump(mode='json'), 'tote_placement': 'none'})
    assert task.tote_placement is Placement.none


def test_a_resolved_task_reads_back_the_instruction_its_policy_gets():
    assert RESOLVED_TASK.instruction is None
    stated = RESOLVED_TASK.model_copy()
    stated.instruction = 'Stack the red cube on the blue cube'
    assert ResolvedTask.model_validate(stated.model_dump(mode='json')) == stated


def test_the_episode_order_serves_each_endpoint_its_count():
    with pytest.raises(ValidationError, match='orders 2 episodes'):
        ResolvedTask.model_validate({**RESOLVED_TASK.model_dump(mode='json'), 'episode_order': ['pi05', 'baseline']})


def test_an_episode_runs_with_the_window_and_preset_its_endpoint_states():
    own = ResolvedEndpoint(
        name='pi05',
        kind=EndpointKind.served,
        wire=Wire.websocket_unix,
        provider='droid_cohost',
        spec='pi05',
        episodes=1,
        cap_per_episode_sec=480,
        policy_preset='long',
    )
    task = RESOLVED_TASK.model_copy()
    task.endpoints = [RESOLVED_TASK.endpoints[0], own]
    assert (task.cap_of('pi05'), task.preset_of('pi05')) == (480, 'long')


def test_a_resolved_image_endpoint_carries_its_session_params():
    image = ResolvedEndpoint(
        name='policy', kind=EndpointKind.image, wire=Wire.websocket, episodes=1, query='horizon_sec=0.5'
    )
    assert ResolvedEndpoint.model_validate(image.model_dump(mode='json')).query == 'horizon_sec=0.5'
    # An answer from a platform that names no query on an endpoint.
    unstated = image.model_dump(mode='json')
    del unstated['query']
    assert ResolvedEndpoint.model_validate(unstated).query is None


def test_a_resolved_remote_endpoint_carries_the_policy_its_server_serves():
    address = RoboarenaAddress(host='baseline.example', port=8000)
    remote = ResolvedEndpoint(
        name='baseline', kind=EndpointKind.remote, wire=Wire.roboarena, address=address, episodes=1, policy_spec='pi05'
    )
    assert ResolvedEndpoint.model_validate(remote.model_dump(mode='json')).policy_spec == 'pi05'
    # An answer from a platform that names no policy spec on an endpoint.
    unstated = remote.model_dump(mode='json')
    del unstated['policy_spec']
    assert ResolvedEndpoint.model_validate(unstated).policy_spec is None


def test_an_endpoint_that_states_no_window_or_preset_runs_with_the_task_s():
    assert (RESOLVED_TASK.cap_of('baseline'), RESOLVED_TASK.preset_of('baseline')) == (90, 'example_candidate')


def test_an_answer_with_no_endpoint_window_reads_the_task_s():
    # An answer from a platform that names no window on an endpoint.
    payload = RESOLVED_TASK.model_dump(mode='json')
    for endpoint in payload['endpoints']:
        del endpoint['cap_per_episode_sec'], endpoint['policy_preset']
    assert ResolvedTask.model_validate(payload).cap_of('pi05') == 90


def test_the_window_of_an_endpoint_the_task_does_not_run_is_refused():
    with pytest.raises(KeyError):
        RESOLVED_TASK.cap_of('phantom')


def test_a_resolved_endpoint_names_a_wire():
    # A resolved endpoint is concrete: every kind names the wire its session runs over.
    payload = RESOLVED_TASK.endpoints[0].model_dump(mode='json')
    del payload['wire']
    with pytest.raises(ValidationError):
        ResolvedEndpoint.model_validate(payload)


def test_the_resolved_total_is_the_sum_over_the_tasks():
    assert RESOLVED.tasks[0].episodes == 3
    with pytest.raises(ValidationError, match='episodes_total states 4'):
        ResolvedPlan(rig_shape=RigShape.franka, episodes_total=4, tasks=[RESOLVED_TASK])


@pytest.mark.parametrize('shape', ['yam_d405', 'hexapod'])
def test_a_resolved_plan_carries_the_name_of_its_rig_shape(shape: str):
    plan = ResolvedPlan(episodes_total=3, tasks=[RESOLVED_TASK], rig_shape=RigShape(shape))

    assert plan.model_dump(mode='json')['rig_shape'] == shape
    assert ResolvedPlan.model_validate_json(plan.model_dump_json()) == plan


@pytest.mark.parametrize('mode', ['validation', 'serialization'])
def test_a_resolved_plan_schema_includes_the_optional_operator(mode):
    schema = ResolvedPlan.model_json_schema(mode=mode)
    assert 'dagger_operator' in schema['properties']
    assert 'dagger_operator' not in schema['required']


@pytest.mark.parametrize('operator', [None, *members_by_slug(TeleopOperator)])
def test_a_filed_plan_keeps_an_explicit_headset_wearer_and_omits_an_unstated_one(operator):
    plan = RESOLVED.model_dump(mode='json') | {'dagger': True}
    assert 'dagger_operator' not in plan
    if operator is not None:
        plan['dagger_operator'] = operator
    filed = SubmissionCreateResponse.model_validate({'submission_id': '2a', 'status': 'pending', 'resolved': plan})
    assert filed.model_dump(mode='json')['resolved'] == plan
    assert SubmissionCreateResponse.model_validate_json(filed.model_dump_json()) == filed


def test_a_resolved_plan_without_corrections_refuses_a_correction_operator():
    with pytest.raises(ValidationError, match='dagger_operator requires'):
        ResolvedPlan.model_validate(RESOLVED.model_dump(mode='json') | {'dagger_operator': 'remote'})


def test_a_resolved_plan_refuses_an_absent_rig_shape():
    with pytest.raises(ValidationError, match='rig_shape'):
        ResolvedPlan.model_validate({'episodes_total': 3, 'tasks': [RESOLVED_TASK.model_dump(mode='json')]})


@pytest.mark.parametrize('shape', ['', 'two words', 1])
def test_a_resolved_plan_refuses_an_invalid_rig_shape(shape: object):
    with pytest.raises(ValidationError, match='rig_shape'):
        ResolvedPlan.model_validate({**RESOLVED.model_dump(mode='json'), 'rig_shape': shape})


def test_a_plan_outcome_totals_its_endpoints():
    outcome = PlanOutcome(
        endpoints=[
            EndpointOutcome(endpoint='a', kept=9, judged=4, succeeded=3),
            EndpointOutcome(endpoint='b', kept=10, judged=10, succeeded=6),
        ]
    )
    assert (outcome.kept, outcome.judged, outcome.succeeded) == (19, 14, 9)


def test_an_endpoint_outcome_from_a_gateway_that_sends_no_item_count_reads_none():
    entry = EndpointOutcome.model_validate({'endpoint': 'a', 'kept': 1, 'judged': 1, 'succeeded': 0})
    assert (entry.items_succeeded, entry.items_total) == (None, None)


@pytest.mark.parametrize(('succeeded', 'total'), [(7, None), (None, 8), (9, 8)])
def test_an_endpoint_outcome_refuses_an_item_count_without_its_total_or_above_it(succeeded, total):
    with pytest.raises(ValidationError):
        EndpointOutcome(endpoint='a', kept=1, judged=1, succeeded=0, items_succeeded=succeeded, items_total=total)


def test_a_view_from_a_gateway_that_sends_no_outcome_reads_as_none():
    """The fields are additive: a payload that carries none of them still validates."""
    view = FinishedSubmissionView.model_validate({'id': '1f', 'status': 'finished', 'artifacts': {'result': 's3://b/'}})
    assert view.replay is None and view.report is None and view.outcome is None


@pytest.mark.parametrize(
    ('duration_ns', 'seconds'), [(0, 0), (1, 30), (29_999_999_999, 30), (30_000_000_000, 30), (30_000_000_001, 60)]
)
def test_thirty_second_tariffs_round_each_episode_up(duration_ns, seconds):
    terms = Tariff.for_rates(7, CREDIT_SCALE, duration_rounding_sec=30)
    assert terms.charge_units(duration_ns) == 7 + seconds * 1_000_000_000


def test_configured_rounding_binds_the_hash_and_the_reserved_maximum():
    terms = Tariff.for_rates(7, CREDIT_SCALE, duration_rounding_sec=10)
    assert terms.version == hashlib.sha256(b'v2:60000000000:7:60000000000:10').hexdigest()
    assert terms.version != Tariff.for_rates(7, CREDIT_SCALE, duration_rounding_sec=30).version
    line = QuoteLine(task_pos=0, endpoint='a', count=2, cap_ns=31_000_000_000, max_units=80_000_000_014)
    quote = CreditQuote(terms=terms, lines=(line,), total_units=line.max_units)
    assert CreditQuote.model_validate_json(quote.model_dump_json()) == quote
    with pytest.raises(ValidationError, match='tariff'):
        CreditQuote(
            terms=Tariff.for_rates(7, CREDIT_SCALE, duration_rounding_sec=30), lines=(line,), total_units=line.max_units
        )


def test_a_stored_tariff_without_rounding_retains_its_hash_and_exact_duration_charge():
    version = hashlib.sha256(f'v1:{CREDIT_SCALE}:7:{CREDIT_SCALE}'.encode()).hexdigest()
    terms = Tariff.model_validate({'version': version, 'episode_units': 7, 'minute_units': CREDIT_SCALE})
    assert terms.duration_rounding_sec == 0
    assert terms.charge_units(1) == 8
    assert Tariff.model_validate_json(terms.model_dump_json()) == terms


@pytest.mark.parametrize('step', [-1, True, 1.5, '30', INT64_MAX // 1_000_000_000 + 1])
def test_rounding_refuses_inexact_or_unbounded_intervals(step):
    with pytest.raises(ValidationError):
        Tariff.for_rates(0, 0, duration_rounding_sec=step)


@pytest.mark.parametrize('duration', [-1, True, 1.5, '30', INT64_MAX + 1])
def test_duration_refuses_inexact_or_unbounded_nanoseconds(duration):
    with pytest.raises(ValueError, match='duration'):
        Tariff.for_rates(0, 0, duration_rounding_sec=30).charge_units(duration)


def test_rounded_charge_refuses_integer_storage_overflow():
    with pytest.raises(ValueError, match='storage limit'):
        Tariff.for_rates(INT64_MAX, CREDIT_SCALE, duration_rounding_sec=30).charge_units(1)


def test_billing_terms_round_trip_with_exact_integer_units():
    terms = Tariff.for_rates(CREDIT_SCALE // 6, CREDIT_SCALE, duration_rounding_sec=0)
    line = QuoteLine(task_pos=0, endpoint='candidate', count=2, cap_ns=1, max_units=2 * (CREDIT_SCALE // 6 + 1))
    quote = CreditQuote(terms=terms, lines=(line,), total_units=line.max_units)
    accepted = RequestBilling(mode=BillingMode.pay_as_you_go, quote=quote, state=BillingState.held)
    assert RequestBilling.model_validate_json(accepted.model_dump_json()) == accepted
    balance = CreditBalance(posted_units=12, reserved_units=10)
    assert balance.model_dump()['available_units'] == 2


def test_billing_account_and_purchase_keep_exact_package_and_member_identity():
    package = CreditPackage(
        id=PackageId('operator-package'), credit_units=CREDIT_SCALE // 6, amount_minor=17, currency='jpy'
    )
    account = BillingAccount(
        org=OrgSlug('acme'),
        mode=BillingMode.pay_as_you_go,
        billing_role=BillingRole.none,
        balance=CreditBalance(posted_units=CREDIT_SCALE, reserved_units=CREDIT_SCALE // 6),
        tariff=Tariff.for_rates(CREDIT_SCALE // 6, CREDIT_SCALE, duration_rounding_sec=30),
        packages=(package,),
    )
    assert BillingAccount.model_validate_json(account.model_dump_json()) == account
    purchase = PurchaseView(
        id=PurchaseId('opaque-purchase-id'),
        package=package,
        initiated_by=USER,
        created_at=AT,
        checkout_url='https://checkout.stripe.com/accepted',
    )
    assert PurchaseView.model_validate_json(purchase.model_dump_json()) == purchase
    assert purchase.model_dump(mode='json')['initiated_by'] == USER.to_str()


@pytest.mark.parametrize('field', ['credit_units', 'amount_minor'])
@pytest.mark.parametrize('value', [0, -1, 1.5, True, INT64_MAX + 1])
def test_purchase_package_refuses_inexact_or_unbounded_credits_and_money(field, value):
    data = {'id': 'operator-package', 'credit_units': CREDIT_SCALE, 'amount_minor': 17, 'currency': 'jpy'}
    data[field] = value
    with pytest.raises(ValidationError):
        CreditPackage.model_validate(data)


@pytest.mark.parametrize('lifecycle', [{'review_reason': 'identity conflict'}, {'granted_at': AT}])
def test_a_reviewed_or_credited_purchase_cannot_publish_a_payable_link(lifecycle):
    with pytest.raises(ValidationError):
        PurchaseView(
            id=PurchaseId('opaque-purchase-id'),
            package=CreditPackage(id=PackageId('package'), credit_units=1, amount_minor=17, currency='jpy'),
            initiated_by=USER,
            created_at=AT,
            checkout_url='https://checkout.stripe.com/accepted',
            **lifecycle,
        )


def test_billing_queries_and_create_request_share_the_input_boundary():
    models = (
        BillingOrgQuery(org=OrgSlug('acme')),
        BillingPurchaseGetQuery(id=PurchaseId('opaque-purchase-id')),
        BillingPurchaseCreateRequest(
            org=OrgSlug('acme'), package_id=PackageId('package'), transaction_key=TransactionKey('retry-key')
        ),
    )
    for model in models:
        assert model.model_config == INPUT_MODEL_CONFIG
        assert type(model).model_validate_json(model.model_dump_json()) == model
        with pytest.raises(ValidationError):
            type(model).model_validate({**model.model_dump(), 'unknown_option': True})


def test_billing_terms_reject_wrong_versions_and_inconsistent_quotes():
    with pytest.raises(ValidationError, match='version'):
        Tariff(version='incorrect', episode_units=1, minute_units=1)
    terms = Tariff.for_rates(CREDIT_SCALE, CREDIT_SCALE, duration_rounding_sec=30)
    line = QuoteLine(task_pos=0, endpoint='candidate', count=1, cap_ns=CREDIT_SCALE, max_units=2 * CREDIT_SCALE)
    with pytest.raises(ValidationError, match='total'):
        CreditQuote(terms=terms, lines=(line,), total_units=1)
    with pytest.raises(ValidationError, match='repeats'):
        CreditQuote(terms=terms, lines=(line, line), total_units=4 * CREDIT_SCALE)
    with pytest.raises(ValidationError, match='tariff'):
        CreditQuote(terms=Tariff.for_rates(0, 0, duration_rounding_sec=30), lines=(line,), total_units=line.max_units)


@pytest.mark.parametrize('units', [True, 1.0, '1', -1, INT64_MAX + 1])
def test_billing_units_reject_coercion_and_overflow(units):
    with pytest.raises(ValidationError):
        Tariff.for_rates(units, 0, duration_rounding_sec=30)


def test_billing_task_positions_reject_storage_overflow():
    with pytest.raises(ValidationError, match='task_pos'):
        QuoteLine(task_pos=INT64_MAX + 1, endpoint='candidate', count=1, cap_ns=1, max_units=0)


def test_billing_modes_require_the_matching_hold_state():
    with pytest.raises(ValidationError, match='quote'):
        RequestBilling(mode=BillingMode.pay_as_you_go, state=BillingState.held)
    with pytest.raises(ValidationError, match='holds no credits'):
        RequestBilling(mode=BillingMode.packaged, state=BillingState.held)


def test_a_credit_balance_refuses_reserved_credits_above_posted_credits():
    with pytest.raises(ValidationError, match='exceed'):
        CreditBalance(posted_units=10, reserved_units=11)


_PART_A, _PART_B = EvalRef('example.part_a'), EvalRef('example.part_b')
_FINISHED_TWO_EVALS = {
    'status': 'finished',
    'id': SUB.to_str(),
    'evals': [
        {
            'eval': _PART_A,
            'status': 'finished',
            'scores': {'primary': 0.6},
            'artifacts': {'result': RESULT_URL},
            'episodes': {'total': 3, 'done': 3},
        },
        {'eval': _PART_B, 'status': 'errored', 'episodes': {'total': 2, 'done': 1, 'outstanding': 1}},
    ],
}


def test_the_single_accessors_of_a_view_of_several_evals_read_its_first_eval():
    view = SUBMISSION_VIEWS.validate_python(_FINISHED_TWO_EVALS)
    assert isinstance(view, FinishedSubmissionView)
    assert [entry.eval for entry in view.evals] == [_PART_A, _PART_B]
    assert view.scores == Scores(primary=0.6) and view.episodes == EpisodeCounts(total=3, done=3)
    assert view.artifacts.result == RESULT_URL


def test_a_dump_states_the_list_and_no_single_field():
    dumped = SUBMISSION_VIEWS.dump_python(SUBMISSION_VIEWS.validate_python(_FINISHED_TWO_EVALS), mode='json')
    assert len(dumped['evals']) == 2
    assert {'scores', 'artifacts', 'episodes', 'runs'}.isdisjoint(dumped)


def test_a_payload_with_the_list_ignores_single_fields_that_disagree_with_it():
    view = SUBMISSION_VIEWS.validate_python({**_FINISHED_TWO_EVALS, 'scores': {'primary': 0.9}})
    assert view.evals[0].scores == Scores(primary=0.6)
    assert isinstance(view, FinishedSubmissionView) and view.scores == Scores(primary=0.6)


def test_a_copy_with_a_new_list_reads_the_new_first_eval():
    view = FinishedSubmissionView.model_validate(_FINISHED_TWO_EVALS)
    first = EvalView(status=SubmissionStatus.finished, scores=SCORES, artifacts=ArtifactRefs(result=RESULT_URL))
    copy = view.model_copy()
    copy.evals = [first]
    assert copy.scores == SCORES


def test_a_single_accessor_refuses_assignment():
    view = FinishedSubmissionView.model_validate(_FINISHED_TWO_EVALS)
    with pytest.raises(AttributeError):
        view.scores = SCORES  # pyright: ignore[reportAttributeAccessIssue]


def test_a_view_refuses_a_list_of_evals_that_is_not_a_list():
    with pytest.raises(ValidationError):
        SUBMISSION_VIEWS.validate_python({**_FINISHED_TWO_EVALS, 'evals': 'not a list'})


def test_a_view_from_a_platform_that_sends_no_list_reads_as_one_eval():
    view = SUBMISSION_VIEWS.validate_python({
        'status': 'errored',
        'id': SUB.to_str(),
        'scores': {'primary': 0.2},
        'episodes': {'total': 4, 'done': 2},
    })
    assert isinstance(view, ErroredSubmissionView)
    assert len(view.evals) == 1 and view.evals[0].eval is None and view.scores == Scores(primary=0.2)


def test_a_finished_view_whose_first_eval_names_no_artifacts_is_refused():
    payload = {'status': 'finished', 'id': SUB.to_str(), 'evals': [{'eval': _PART_A, 'status': 'finished'}]}
    with pytest.raises(ValidationError, match='artifacts'):
        SUBMISSION_VIEWS.validate_python(payload)
