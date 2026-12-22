"""`positronic eval share create|list|revoke`: links that open a page of a run for a person with no account."""

import json
from collections.abc import Callable

import httpx
import pytest
from platform_client import routes
from platform_client.enums import ErrorCode, ShareKind, ShareState, SubmissionStatus
from platform_client.eval_plan import REVEAL_SECRETS
from platform_client.ids import ReportVersionId, ShareId
from platform_client.responses import BlockedSubmissionView, ReportVersion, SubmissionListRow
from platform_client.shares import ShareListResponse, ShareView
from positronic_evals.evals import EvalRef
from pydantic import SecretStr

from positronic.cli.account.gateway import CommandFailed, Fault
from positronic.cli.conftest import ID, SUBMISSION, USER, WHEN, StubPlatform, refusal
from positronic.cli.eval import commands
from positronic.cli.eval.share import create, list_shares, revoke

RunCommand = Callable[..., object]
Capture = pytest.CaptureFixture[str]

LINK = 'https://share.example/s/placeholder-secret/'
LIVE = ShareView(
    id=ShareId(0x2A),
    submission_id=SUBMISSION,
    kind=ShareKind.episode,
    eval=EvalRef('fake.smoke'),
    episode=3,
    state=ShareState.live,
    url=SecretStr(LINK),
    created_by=USER,
    created_by_name='Ada',
    created_at=WHEN,
    ends_at=WHEN,
)


def _sent(answer: ShareView | ShareListResponse) -> object:
    """`answer` as the platform sends it, with each link."""
    return answer.model_dump(mode='json', context={REVEAL_SECRETS: True})


def test_create_prints_the_link_and_its_end(platform: StubPlatform, run_command: RunCommand, capsys: Capture):
    platform.answer_by_route({routes.SHARES_CREATE: (_sent(LIVE), 200)})

    run_command(create, id=ID, episode=3, eval='fake.smoke', ends_at='2026-03-04T05:06:07', transaction_key='k-1')

    assert platform.body_to(routes.SHARES_CREATE) == {
        'transaction_key': 'k-1',
        'submission_id': ID,
        'kind': 'episode',
        'report_version': None,
        'eval': 'fake.smoke',
        'episode': 3,
        'ends_at': '2026-03-04T05:06:07Z',
    }
    assert capsys.readouterr().out.splitlines() == [
        f'share 2a live: episode 3 of fake.smoke of run {ID}, by Ada, ends 2026-03-04 05:06',
        f'  {LINK}',
    ]


def test_create_json_holds_the_link(platform: StubPlatform, run_command: RunCommand, capsys: Capture):
    platform.answer_by_route({routes.SHARES_CREATE: (_sent(LIVE), 200)})
    run_command(create, id=ID, replay=True, json=True)
    assert platform.body_to(routes.SHARES_CREATE)['kind'] == 'replay'
    assert json.loads(capsys.readouterr().out)['url'] == LINK


FIRST_ID = ReportVersionId('00000000-0000-4000-8000-000000000001')
LAST_ID = ReportVersionId('00000000-0000-4000-8000-000000000002')


def _run_with_reports(*ids: ReportVersionId | None) -> tuple[object, int]:
    """What `submissions.get` answers for a run with these reports."""
    versions = [ReportVersion(id=each, delivered_at=WHEN, current=True) for each in ids]
    row = SubmissionListRow(
        id=SUBMISSION, user_id=USER, status=SubmissionStatus.blocked, received_at=WHEN, report_versions=versions
    )
    return BlockedSubmissionView(id=SUBMISSION, summary=row), 200


@pytest.mark.parametrize(('flag', 'sent'), [(True, LAST_ID), (FIRST_ID, FIRST_ID)])
def test_create_shares_the_latest_or_the_named_report(
    platform: StubPlatform, run_command: RunCommand, flag: object, sent: ReportVersionId
):
    platform.answer_by_route({
        routes.SUBMISSIONS_GET: _run_with_reports(FIRST_ID, LAST_ID),
        routes.SHARES_CREATE: (_sent(LIVE), 200),
    })
    run_command(create, id=ID, report=flag)
    body = platform.body_to(routes.SHARES_CREATE)
    assert (body['kind'], body['report_version'], body['ends_at']) == ('report', sent, None)


def test_a_repeat_of_a_latest_report_names_the_report_that_it_shared(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture
):
    platform.answer_by_route({
        routes.SUBMISSIONS_GET: _run_with_reports(FIRST_ID, LAST_ID),
        routes.SHARES_CREATE: (refusal(ErrorCode.upstream_unavailable), 502),
    })
    with pytest.raises(CommandFailed):
        run_command(create, id=ID, report=True, transaction_key='k-1')
    assert f'--report={LAST_ID} --transaction-key=k-1' in capsys.readouterr().err


def test_create_refuses_a_report_that_an_older_platform_gives_no_id(platform: StubPlatform, run_command: RunCommand):
    platform.answer_by_route({routes.SUBMISSIONS_GET: _run_with_reports(None)})
    with pytest.raises(CommandFailed, match='share: not available: this platform does not') as refused:
        run_command(create, id=ID, report=True)
    assert refused.value.fault is Fault.PLATFORM


@pytest.mark.parametrize(
    ('flags', 'message'),
    [
        ({}, 'pass one of'),
        ({'report': True, 'replay': True}, 'pass one of'),
        ({'replay': 'no'}, '--replay takes no value'),
        ({'report': 7}, 'no report id'),
        ({'episode': 'two'}, '--episode is a whole number'),
        ({'replay': True, 'eval': 7}, 'no eval name'),
        ({'replay': True, 'eval': 'Not An Eval'}, 'Not An Eval'),
        ({'report': True, 'eval': 'fake.smoke'}, '--eval goes with'),
        ({'replay': True, 'ends_at': 'tomorrow'}, '--ends-at is a date or a time'),
        ({'replay': True, 'ends_at': 20260318}, '--ends-at is a date or a time'),
        ({'replay': True, 'transaction_key': 7}, '--transaction-key is text'),
        ({'replay': True, 'transaction_key': ''}, '--transaction-key is text'),
        ({'replay': True, 'id': 'request'}, 'not an id'),
    ],
)
def test_create_refuses_an_argument_that_it_cannot_read_before_any_call(
    platform: StubPlatform, run_command: RunCommand, flags: dict[str, object], message: str
):
    with pytest.raises(CommandFailed, match=message) as refused:
        run_command(create, **{'id': ID, **flags})
    assert refused.value.fault is Fault.USAGE
    assert platform.sent == []


REVOKED = LIVE.model_copy()
REVOKED.state, REVOKED.url, REVOKED.revoked_at = ShareState.revoked, None, WHEN


def test_list_shows_what_each_link_opens_and_who_made_it(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture
):
    nameless = REVOKED.model_copy()
    nameless.kind, nameless.report_version = ShareKind.report, FIRST_ID
    nameless.eval = nameless.episode = nameless.created_by_name = None
    page = ShareListResponse(shares=[LIVE, nameless], next=ShareId(0x2A))
    platform.answer_by_route({routes.SHARES_LIST: (_sent(page), 200)})

    run_command(list_shares, id=ID, after='2b', limit=2)

    assert dict(platform.request.url.params) == {'submission_id': ID, 'after': '2b', 'limit': '2'}
    assert capsys.readouterr().out.splitlines() == [
        f'share 2a live: episode 3 of fake.smoke of run {ID}, by Ada, ends 2026-03-04 05:06',
        f'  {LINK}',
        f'share 2a revoked: report {FIRST_ID} of run {ID}, by user a0, ends 2026-03-04 05:06',
        'older links: --after=2a',
    ]

    run_command(list_shares, json=True)
    assert json.loads(capsys.readouterr().out)['shares'][0]['url'] == LINK


def test_list_says_why_a_live_link_shows_no_replay(platform: StubPlatform, run_command: RunCommand, capsys: Capture):
    rebuilding = LIVE.model_dump(mode='json', context={REVEAL_SECRETS: True}) | {'is_rebuilding': True}
    platform.answer({'shares': [rebuilding], 'next': None})
    run_command(list_shares)
    line, link = capsys.readouterr().out.splitlines()
    assert line.startswith('share 2a live (its replay is being built again): episode 3 of fake.smoke of run')
    assert link == f'  {LINK}'


def test_list_says_that_there_are_no_links(platform: StubPlatform, run_command: RunCommand, capsys: Capture):
    platform.answer(ShareListResponse(shares=[], next=None))
    run_command(list_shares)
    assert capsys.readouterr().out == 'no share links\n'


@pytest.mark.parametrize('flags', [{'id': 7}, {'after': 'last'}, {'limit': 0}])
def test_list_refuses_an_argument_that_it_cannot_read_before_any_call(
    platform: StubPlatform, run_command: RunCommand, flags: dict[str, object]
):
    with pytest.raises(CommandFailed) as refused:
        run_command(list_shares, **flags)
    assert refused.value.fault is Fault.USAGE
    assert platform.sent == []


def test_revoke_says_that_the_link_is_closed_when_the_platform_confirms_it(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture
):
    platform.answer_by_route({routes.SHARES_REVOKE: (_sent(REVOKED), 200)})
    run_command(revoke, id='2a')
    assert platform.body_to(routes.SHARES_REVOKE) == {'id': '2a'}
    assert capsys.readouterr().out == 'share 2a is closed: the link opens nothing\n'


def test_revoke_does_not_say_closed_for_a_link_that_can_still_open(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture
):
    revoking = LIVE.model_copy()
    revoking.state, revoking.url = ShareState.revoking, None
    platform.answer_by_route({routes.SHARES_REVOKE: (_sent(revoking), 200)})
    with pytest.raises(CommandFailed, match='can still open: its state is revoking') as refused:
        run_command(revoke, id='2a')
    assert refused.value.fault is Fault.PLATFORM
    assert capsys.readouterr().out == ''


CREATE = (create, routes.SHARES_CREATE, {'id': ID, 'replay': True, 'transaction_key': 'k-1'})
LIST = (list_shares, routes.SHARES_LIST, {'id': ID})
REVOKE = (revoke, routes.SHARES_REVOKE, {'id': '2a'})


@pytest.mark.parametrize(('command', 'route', 'flags'), [CREATE, LIST, REVOKE])
def test_an_older_platform_is_named_as_the_reason(
    platform: StubPlatform, run_command: RunCommand, command: object, route: str, flags: dict[str, object]
):
    platform.answer(refusal(ErrorCode.not_found, 'no route'), status=404)
    with pytest.raises(CommandFailed, match='share: not available: this platform does not make share links') as refused:
        run_command(command, **flags)
    assert refused.value.fault is Fault.PLATFORM


@pytest.mark.parametrize(
    ('case', 'status', 'code', 'hint', 'fault'),
    [
        (CREATE, 404, ErrorCode.not_found, 'needs a private replay', Fault.CALLER),
        (REVOKE, 404, ErrorCode.not_found, 'No such share', Fault.CALLER),
        (LIST, 404, ErrorCode.not_found, 'No such run or share', Fault.CALLER),
        (CREATE, 409, ErrorCode.transaction_conflict, '', Fault.CALLER),
        (CREATE, 429, ErrorCode.quota_exceeded, '', Fault.CALLER),
        (CREATE, 502, ErrorCode.upstream_unavailable, '--transaction-key=k-1', Fault.PLATFORM),
        (CREATE, 503, ErrorCode.upstream_unavailable, '--transaction-key=k-1', Fault.PLATFORM),
        (REVOKE, 502, ErrorCode.upstream_unavailable, 'can still open', Fault.PLATFORM),
        (LIST, 503, ErrorCode.upstream_unavailable, '', Fault.PLATFORM),
    ],
)
def test_a_refusal_keeps_the_words_of_the_platform_and_says_what_to_do(
    platform: StubPlatform,
    run_command: RunCommand,
    capsys: Capture,
    case: tuple[object, str, dict[str, object]],
    status: int,
    code: ErrorCode,
    hint: str,
    fault: Fault,
):
    command, route, flags = case
    platform.answer(ShareListResponse(shares=[], next=None))
    platform.answer_in_turn(route, [(refusal(code, 'the words of the platform'), status)])
    with pytest.raises(CommandFailed, match=f'{code.name}: the words of the platform') as refused:
        run_command(command, **flags)
    assert refused.value.fault is fault
    shown = capsys.readouterr().err
    assert hint in shown if hint else shown == ''


def test_create_with_no_answer_names_the_key_that_it_sent(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture
):
    platform.no_answer, platform.no_answer_on = httpx.ReadTimeout('no answer'), routes.SHARES_CREATE
    with pytest.raises(CommandFailed) as refused:
        run_command(create, id=ID, replay=True)
    assert refused.value.fault is Fault.PLATFORM
    key = platform.body_to(routes.SHARES_CREATE)['transaction_key']
    assert key and f'--transaction-key={key}' in capsys.readouterr().err


def test_the_commands_are_in_the_eval_tree():
    assert commands['share'] == {'create': create, 'list': list_shares, 'revoke': revoke}
