"""`positronic eval status|list|cancel|station|catalog|download`: a run on the platform, over a stub transport.

The gateway plumbing every command shares — the key, the URL, a refusal — is checked here, on the
commands that require a key.
"""

import json
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from platform_client import routes
from platform_client.billing import CREDIT_SCALE, Charge
from platform_client.catalog import (
    EmbodimentListResponse,
    EmbodimentSummary,
    EvalListResponse,
    EvalSummary,
    StationSummary,
    TaskListResponse,
    TaskSummary,
)
from platform_client.client import PlatformClient
from platform_client.enums import ErrorCode, Executor, ReasonCode, RigShape, StationName, SubmissionStatus
from platform_client.ids import SubmissionId
from platform_client.requests import CancelRequest, StationRequest
from platform_client.responses import (
    SUMMARY_FIELD,
    ArtifactEntry,
    ArtifactListResponse,
    ArtifactRefs,
    BlockedSubmissionView,
    CancelResponse,
    Change,
    EndpointOutcome,
    EpisodeCounts,
    ErroredSubmissionView,
    EvalView,
    FinishedSubmissionView,
    PendingSubmissionView,
    Phase,
    PlanOutcome,
    ReplayLink,
    ReportLink,
    RunningSubmissionView,
    Scores,
    StationResponse,
    SubmissionListResponse,
    SubmissionListRow,
    SubmissionView,
    Success,
)
from platform_client.tasks import TaskRef
from positronic_evals.evals import EvalRef
from pydantic import TypeAdapter

from positronic.cli import _internal_main
from positronic.cli.account import gateway as gateway_module
from positronic.cli.account.gateway import CommandFailed, Fault
from positronic.cli.conftest import BASE, ID, KEY, SUBMISSION, USER, WHEN, StubPlatform, refusal
from positronic.cli.eval.submissions import (
    LINKS_FILE,
    CatalogView,
    cancel,
    catalog,
    download,
    list_submissions,
    set_station,
    status,
)

PENDING = PendingSubmissionView(id=SUBMISSION, received_at=WHEN, queued_at=WHEN, queue_position=3)
PARTIAL = ErroredSubmissionView(
    id=SUBMISSION,
    reason_code=ReasonCode.policy_inference_crash,
    reason='the policy session dropped; 6 of 12 episodes were published and scored',
    evals=[
        EvalView(
            status=SubmissionStatus.errored,
            scores=Scores(primary=0.5),
            episodes=EpisodeCounts(total=12, done=6, outstanding=6),
        )
    ],
)


def test_status_prints_the_fields_of_the_variant_it_got(platform, run_command, capsys):
    platform.answer(PENDING)

    run_command(status, id=ID)

    assert platform.request.url.path == routes.SUBMISSIONS_GET
    assert platform.request.url.params['id'] == ID
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f'submission {ID} pending'
    assert '  queue_position: 3' in out
    # The header carries the id and the status, so the body below it repeats neither.
    assert [line for line in out[1:] if line.startswith(('  id:', '  status:'))] == []


def test_status_prints_the_station_of_a_plan(
    platform: StubPlatform, run_command: Callable[..., object], capsys: pytest.CaptureFixture[str]
):
    platform.answer(BlockedSubmissionView(id=SUBMISSION, reason='the rig is not ready', station=StationName('bench-b')))

    run_command(status, id=ID)

    assert '  station: bench-b' in capsys.readouterr().out.splitlines()


def test_status_prints_the_score_of_a_failed_run_over_the_episodes_that_closed(platform, run_command, capsys):
    platform.answer(PARTIAL)

    run_command(status, id=ID)

    out = capsys.readouterr().out.splitlines()
    assert out[0] == f'submission {ID} errored'
    assert "  scores: {'primary': 0.5}" in out
    assert "  episodes: {'total': 12, 'done': 6, 'outstanding': 6}" in out


def test_status_prints_no_score_for_a_failed_run_that_published_no_episodes(platform, run_command, capsys):
    platform.answer(ErroredSubmissionView(id=SUBMISSION, reason_code=ReasonCode.policy_oom, reason='out of memory'))

    run_command(status, id=ID)

    assert capsys.readouterr().out.splitlines() == [
        f'submission {ID} errored',
        '  resolved: None',
        '  resumes: None',
        '  station: None',
        '  reason_code: policy_oom',
        '  reason: out of memory',
        '  started_at: None',
        '  scores: None',
        '  combined_scores: None',
        '  artifacts: None',
        "  episodes: {'total': 0, 'done': 0, 'outstanding': 0}",
        '  runs: []',
    ]


def test_status_lists_each_eval_of_a_submission_of_several(platform, run_command, capsys):
    entries = [
        EvalView(eval=EvalRef('example.part_a'), status=SubmissionStatus.errored),
        EvalView(eval=EvalRef('example.part_b'), status=SubmissionStatus.running),
    ]
    platform.answer(ErroredSubmissionView(id=SUBMISSION, reason='part a failed', evals=entries))

    run_command(status, id=ID)

    evals = next(line for line in capsys.readouterr().out.splitlines() if line.startswith('  evals: '))
    assert 'example.part_a' in evals and 'example.part_b' in evals


NO_SUBMISSION = (refusal(ErrorCode.not_found, 'no such submission'), 404)


def _row(id: str = ID, **fields) -> SubmissionListRow:
    """One running row of `submissions.list`, with `fields` added."""
    return SubmissionListRow(
        id=SubmissionId.parse(id), user_id=USER, status=SubmissionStatus.running, received_at=WHEN, **fields
    )


@pytest.mark.parametrize(
    ('phase', 'text'),
    [
        (Phase(name='queued', queue_position=3), 'queued, 3 in the queue'),
        (Phase(name='awaiting_labels', awaiting_label=4), 'awaiting_labels, 4 episodes wait for a label'),
        (Phase(name='scoring'), 'scoring'),
    ],
)
def test_status_prints_the_phase_the_filer_and_the_credits(
    platform: StubPlatform,
    run_command: Callable[..., object],
    capsys: pytest.CaptureFixture[str],
    phase: Phase,
    text: str,
):
    charge = Charge(held_units=2 * CREDIT_SCALE, charged_units=3 * CREDIT_SCALE // 2)
    summary = _row(phase=phase, filed_by='A Person', charge=charge)
    platform.answer(PENDING.model_copy(update={SUMMARY_FIELD: summary}))
    run_command(status, id=ID)
    out = capsys.readouterr().out.splitlines()
    assert out[-3:] == [f'  Phase: {text}', '  Filed by: A Person', '  Credits: 1.50 charged, 2.00 on hold']


def test_list_asks_for_each_filter_and_the_order_on_every_page(
    platform: StubPlatform, run_command: Callable[..., object], capsys: pytest.CaptureFixture[str]
):
    newer, older = _row('2f', alias='Demo 2', kind=Executor.rig), _row('1f', alias='my demo', kind=Executor.rig)
    platform.answer_in_turn(
        routes.SUBMISSIONS_LIST,
        [
            (SubmissionListResponse(submissions=[newer], next=newer.id), 200),
            (SubmissionListResponse(submissions=[older]), 200),
        ],
    )

    run_command(list_submissions, search='demo', status=('running', 'blocked'), kind='rig', newest_first=True)

    asked = [
        ('order', 'newest_first'),
        ('search', 'demo'),
        ('status', 'running'),
        ('status', 'blocked'),
        ('kind', 'rig'),
    ]
    for sent in platform.sent:
        assert sorted(item for item in sent.url.params.multi_items() if item[0] != 'after') == sorted(asked)
    printed = capsys.readouterr()
    assert (len(printed.out.splitlines()), printed.err) == (2, '')


@pytest.mark.parametrize('flags', [{'status': 'blocked'}, {'kind': 'sim'}, {'newest_first': True}])
def test_list_refuses_a_platform_that_ignores_what_it_asks_for(
    platform: StubPlatform, run_command: Callable[..., object], flags: dict[str, object]
):
    later = _row('2f')
    later.received_at = WHEN + timedelta(days=1)
    platform.answer(SubmissionListResponse(submissions=[_row('1f'), later]))
    with pytest.raises(CommandFailed, match='not available: this platform does not') as refused:
        run_command(list_submissions, **flags)
    assert refused.value.fault is Fault.PLATFORM


def test_list_notes_a_run_that_does_not_show_the_text_of_the_search(
    platform: StubPlatform, run_command: Callable[..., object], capsys: pytest.CaptureFixture[str]
):
    platform.answer(SubmissionListResponse(submissions=[_row(alias='other')]))
    run_command(list_submissions, search='demo')
    printed = capsys.readouterr()
    assert len(printed.out.splitlines()) == 1
    assert 'too old to search' in printed.err


@pytest.mark.parametrize(
    'flags', [{'search': 2026}, {'status': 'done'}, {'status': 7}, {'kind': 'robot'}, {'newest_first': 'no'}]
)
def test_list_refuses_a_filter_that_it_cannot_read_before_any_call(
    platform: StubPlatform, run_command: Callable[..., object], flags: dict[str, object]
):
    with pytest.raises(CommandFailed, match=next(iter(flags)).replace('_', '-')) as refused:
        run_command(list_submissions, **flags)
    assert refused.value.fault is Fault.USAGE
    assert platform.sent == []


def test_status_prints_what_a_blocked_run_waits_on(platform, run_command, capsys):
    platform.answer(BlockedSubmissionView(id=SUBMISSION, reason='the rig is not ready'))

    run_command(status, id=ID)

    out = capsys.readouterr().out.splitlines()
    assert out[0] == f'submission {ID} blocked'
    assert '  reason: the rig is not ready' in out


def test_status_prints_the_replay_and_the_report_of_a_finished_run(platform, run_command, capsys):
    replay, report = 'https://replays.example/r/token/', 'https://reports.example/r/token/report.html'
    platform.answer(
        FinishedSubmissionView(
            id=SUBMISSION,
            evals=[EvalView(status=SubmissionStatus.finished, artifacts=ArtifactRefs(result='s3://b/episodes/'))],
            replay=ReplayLink(url=replay, expires_at=WHEN),
            report=ReportLink(url=report, expires_at=WHEN),
        )
    )

    run_command(status, id=ID)

    out = capsys.readouterr().out.splitlines()
    assert out[-2:] == [f'  Report: {report}', f'  Replay: {replay}']
    assert [line for line in out if line.startswith(('  replay:', '  report:', '  outcome:'))] == []


def test_status_prints_the_items_each_policy_succeeded_on_of_the_items_total(platform, run_command, capsys):
    platform.answer(
        FinishedSubmissionView(
            id=SUBMISSION,
            evals=[EvalView(status=SubmissionStatus.finished, artifacts=ArtifactRefs(result='s3://b/episodes/'))],
            outcome=PlanOutcome(
                endpoints=[
                    EndpointOutcome(endpoint='carry', kept=1, judged=1, succeeded=0, items_succeeded=7, items_total=8),
                    EndpointOutcome(endpoint='pick', kept=2, judged=2, succeeded=1),
                ]
            ),
        )
    )

    run_command(status, id=ID)

    out = capsys.readouterr().out.splitlines()
    assert out[-2:] == [
        '  carry: 7 of 8 items succeeded, 0 of 1 judged episodes succeeded, 1 episodes kept',
        '  pick: 1 of 2 judged episodes succeeded, 2 episodes kept',
    ]


def test_list_prints_one_labelled_line_per_run(platform, run_command, capsys):
    # One row of each kind: the platform-run row and the rig row that carries a count.
    platform.answer(
        SubmissionListResponse(
            submissions=[
                _row(alias='demo', eval=EvalRef('fake.smoke')),
                _row('1a', episodes=EpisodeCounts(total=20, done=0, outstanding=20)),
            ]
        )
    )

    run_command(list_submissions)

    assert platform.request.url.path == routes.SUBMISSIONS_LIST
    out = capsys.readouterr().out.splitlines()
    assert out == [
        f'submission {ID} 2026-03-04 05:06 running fake.smoke demo',
        'submission 1a 2026-03-04 05:06 running 0/20 episodes',
    ]


REFERENCE = SubmissionId.parse('3c')


def test_list_prints_the_success_of_a_run_and_its_change(
    platform: StubPlatform, run_command: Callable[..., object], capsys: pytest.CaptureFixture[str]
):
    platform.answer(
        SubmissionListResponse(
            submissions=[
                _row(success=Success(succeeded=3, judged=4, provisional=True)),
                _row(
                    '1a',
                    success=Success(succeeded=1, judged=4, provisional=False),
                    change=Change(reference=REFERENCE, alias='base', received_at=WHEN, points=-12.5),
                ),
                _row(
                    '2b',
                    success=Success(succeeded=0, judged=0, provisional=False),
                    change=Change(reference=REFERENCE, alias=None, received_at=WHEN, points=8.0),
                ),
            ]
        )
    )

    run_command(list_submissions)

    assert capsys.readouterr().out.splitlines() == [
        f'submission {ID} 2026-03-04 05:06 running 3/4 succeeded (75%) so far',
        'submission 1a 2026-03-04 05:06 running 1/4 succeeded (25%), -12.5 points against base',
        'submission 2b 2026-03-04 05:06 running 0/0 succeeded, +8.0 points against 3c',
    ]


CONSOLE_URL = f'https://console.example/requests/{ID}'


def test_list_and_status_print_the_console_address_of_a_run(
    platform: StubPlatform, run_command: Callable[..., object], capsys: pytest.CaptureFixture[str]
):
    row = _row(console_url=CONSOLE_URL)
    platform.answer_by_route({
        routes.SUBMISSIONS_LIST: (SubmissionListResponse(submissions=[row]), 200),
        routes.SUBMISSIONS_GET: (BlockedSubmissionView(id=SUBMISSION, summary=row), 200),
    })

    run_command(list_submissions)
    assert capsys.readouterr().out.splitlines() == [f'submission {ID} 2026-03-04 05:06 running {CONSOLE_URL}']

    run_command(status, id=ID)
    assert capsys.readouterr().out.splitlines()[-1] == f'  Console: {CONSOLE_URL}'


def test_status_prints_the_success_and_the_change_of_its_row_in_the_list(
    platform: StubPlatform, run_command: Callable[..., object], capsys: pytest.CaptureFixture[str]
):
    summary = _row(
        success=Success(succeeded=3, judged=4, provisional=False),
        change=Change(reference=REFERENCE, alias='base', received_at=WHEN, points=8.5),
    )
    platform.answer(
        PendingSubmissionView(id=SUBMISSION, received_at=WHEN, queued_at=WHEN, queue_position=3, summary=summary)
    )

    run_command(status, id=ID)

    out = capsys.readouterr().out.splitlines()
    assert out[-2:] == ['  Success: 3/4 succeeded (75%)', '  Change: +8.5 points against base']
    assert [line for line in out if line.startswith('  summary:')] == []


FIRST_PAGE = SubmissionListResponse(submissions=[_row('1a')], next=SubmissionId.parse('1a'))
LAST_PAGE = SubmissionListResponse(submissions=[_row('2b')])


def test_list_reads_every_page(platform, run_command, capsys):
    platform.answer_in_turn(routes.SUBMISSIONS_LIST, [(FIRST_PAGE, 200), (LAST_PAGE, 200)])

    run_command(list_submissions)

    assert platform.paths.count(routes.SUBMISSIONS_LIST) == 2
    assert platform.request.url.params['after'] == '1a'
    assert capsys.readouterr().out.splitlines() == [
        'submission 1a 2026-03-04 05:06 running',
        'submission 2b 2026-03-04 05:06 running',
    ]


def test_a_response_the_client_cannot_read_is_a_refusal_without_the_body(platform, run_command):
    # rules-allow: unchecked-field-name — the fixture sends bad wire data on purpose: the name is the wire contract
    platform.answer_by_route({routes.SUBMISSIONS_LIST: ({'submissions': 'not a list', 'secret': 'x'}, 200)})
    with pytest.raises(CommandFailed, match='cannot read: list_type') as caught:
        run_command(list_submissions)
    assert 'secret' not in str(caught.value)
    assert caught.value.fault is Fault.PLATFORM


EVAL = EvalSummary(id=EvalRef('fake.smoke'), embodiment='franka', tasks=['a'], composable=True)
TASK = TaskSummary(id=TaskRef('eight-spoons-into-grey-tote'), embodiments=[RigShape.franka], task='spoons')
EVALS_ANSWER = (EvalListResponse(evals=[EVAL]), 200)
TASKS_ANSWER = (TaskListResponse(tasks=[TASK]), 200)
STATION = StationSummary(id=StationName('bench-b'), title='Bench B', description='By the window', paused=False)
EMBODIMENT = EmbodimentSummary(
    id=RigShape.yam_d405, arms=RigShape.yam, title='Bimanual YAM', description='Two 6-joint arms', stations=[STATION]
)
EMBODIMENTS_ANSWER = (EmbodimentListResponse(embodiments=[EMBODIMENT]), 200)
IN_NO_ORG = (refusal(ErrorCode.forbidden, 'this key belongs to no org'), 403)
CATALOG_ANSWERS = {
    routes.CATALOG_EVALS: EVALS_ANSWER,
    routes.CATALOG_TASKS: TASKS_ANSWER,
    routes.CATALOG_EMBODIMENTS: EMBODIMENTS_ANSWER,
}
CATALOG_IN_NO_ORG = {**CATALOG_ANSWERS, routes.CATALOG_TASKS: IN_NO_ORG, routes.CATALOG_EMBODIMENTS: IN_NO_ORG}
IN_NO_ORG_LINES = ['tasks: forbidden: this key belongs to no org', 'embodiments: forbidden: this key belongs to no org']


def test_catalog_prints_the_evals_where_the_key_belongs_to_no_org(
    platform: StubPlatform, run_command: Callable[..., object], capsys: pytest.CaptureFixture[str]
):
    platform.answer_by_route(CATALOG_IN_NO_ORG)

    run_command(catalog)

    out, err = capsys.readouterr()
    assert EvalListResponse.model_validate_json(out).evals == [EVAL]
    assert err.splitlines() == IN_NO_ORG_LINES


def test_catalog_prints_what_the_key_may_name(
    platform: StubPlatform, run_command: Callable[..., object], capsys: pytest.CaptureFixture[str]
):
    two_arm = TaskSummary(id=TaskRef('fold-the-towel'), embodiments=[RigShape.yam], task='towel')
    tasks = TaskListResponse(tasks=[TASK, two_arm])
    platform.answer_by_route({**CATALOG_ANSWERS, routes.CATALOG_TASKS: (tasks, 200)})

    run_command(catalog)

    decoder = json.JSONDecoder()
    out = capsys.readouterr().out
    evals, end = decoder.raw_decode(out)
    out = out[end:].lstrip()
    printed_tasks, end = decoder.raw_decode(out)
    embodiments = EmbodimentListResponse.model_validate_json(out[end:])
    assert EvalListResponse.model_validate(evals).evals == [EVAL]
    assert [task['embodiments'] for task in printed_tasks['tasks']] == [['franka'], ['yam']]
    assert embodiments.embodiments == [EMBODIMENT]


def test_catalog_json_prints_every_list_as_one_value(
    platform: StubPlatform, run_command: Callable[..., object], capsys: pytest.CaptureFixture[str]
):
    platform.answer_by_route(CATALOG_ANSWERS)

    run_command(catalog, json=True)

    out, err = capsys.readouterr()
    assert CatalogView.model_validate_json(out) == CatalogView(evals=[EVAL], tasks=[TASK], embodiments=[EMBODIMENT])
    assert err == ''


def test_catalog_json_prints_null_lists_where_the_key_belongs_to_no_org(
    platform: StubPlatform, run_command: Callable[..., object], capsys: pytest.CaptureFixture[str]
):
    platform.answer_by_route(CATALOG_IN_NO_ORG)

    run_command(catalog, json=True)

    out, err = capsys.readouterr()
    assert CatalogView.model_validate_json(out) == CatalogView(evals=[EVAL], tasks=None, embodiments=None)
    assert err.splitlines() == IN_NO_ORG_LINES


# What a web framework answers for a path that it does not serve: no envelope of the platform.
NO_SUCH_ROUTE = ({'detail': 'Not Found'}, 404)
NOT_FOUND_ENVELOPE = (refusal(ErrorCode.not_found, 'no such route'), 404)


@pytest.mark.parametrize('no_route', [NO_SUCH_ROUTE, NOT_FOUND_ENVELOPE], ids=['no-envelope', 'envelope'])
def test_catalog_prints_the_rest_where_the_platform_has_no_embodiment_list(
    platform: StubPlatform,
    run_command: Callable[..., object],
    capsys: pytest.CaptureFixture[str],
    no_route: tuple[dict, int],
):
    platform.answer_by_route({**CATALOG_ANSWERS, routes.CATALOG_EMBODIMENTS: no_route})

    run_command(catalog, json=True)

    out, err = capsys.readouterr()
    assert CatalogView.model_validate_json(out) == CatalogView(evals=[EVAL], tasks=[TASK], embodiments=None)
    assert err.splitlines() == ['embodiments: not available: this platform does not list them']


def test_catalog_says_that_the_platform_does_not_list_the_stations(
    platform: StubPlatform, run_command: Callable[..., object], capsys: pytest.CaptureFixture[str]
):
    listed = EmbodimentListResponse(embodiments=[EMBODIMENT]).model_dump(mode='json')
    del listed['embodiments'][0]['stations']
    platform.answer_by_route({**CATALOG_ANSWERS, routes.CATALOG_EMBODIMENTS: (listed, 200)})

    run_command(catalog, json=True)

    out, err = capsys.readouterr()
    view = CatalogView.model_validate_json(out)
    assert view.embodiments is not None and view.embodiments[0].stations is None
    assert err.splitlines() == ['stations: not available: this platform does not list them']


def test_catalog_fails_where_the_platform_fails_to_list_the_embodiments(
    platform: StubPlatform, run_command: Callable[..., object]
):
    failure = (refusal(ErrorCode.internal_error), 500)
    platform.answer_by_route({**CATALOG_ANSWERS, routes.CATALOG_EMBODIMENTS: failure})

    with pytest.raises(CommandFailed) as caught:
        run_command(catalog)

    assert caught.value.fault is Fault.PLATFORM


def test_cancel_reports_whether_the_quota_came_back(platform, run_command, capsys):
    platform.answer(CancelResponse(status=SubmissionStatus.cancelled, refunded=True))

    run_command(cancel, id=ID)

    assert platform.request.url.path == routes.SUBMISSIONS_CANCEL
    assert CancelRequest.model_validate(platform.body) == CancelRequest(id=SUBMISSION)
    assert 'cancelled, quota refunded' in capsys.readouterr().out


def test_cancel_reports_a_run_the_platform_does_not_hold(platform, run_command):
    platform.answer_by_route({routes.SUBMISSIONS_CANCEL: NO_SUBMISSION})

    with pytest.raises(SystemExit, match='no such submission'):
        run_command(cancel, id=ID)


def test_station_sets_the_station_of_a_plan(
    platform: StubPlatform, run_command: Callable[..., object], capsys: pytest.CaptureFixture[str]
):
    answer = StationResponse(id=SUBMISSION, station=StationName('bench-b'))
    platform.answer(answer)

    run_command(set_station, id=ID, station='bench-b')
    assert platform.request.url.path == routes.SUBMISSIONS_STATION
    assert StationRequest.model_validate(platform.body) == StationRequest(id=SUBMISSION, station=StationName('bench-b'))
    assert capsys.readouterr().out == f'submission {ID} station bench-b\n'

    run_command(set_station, id=ID, station='bench-b', json=True)
    assert StationResponse.model_validate_json(capsys.readouterr().out) == answer


@pytest.mark.parametrize('no_route', [NO_SUCH_ROUTE, NOT_FOUND_ENVELOPE], ids=['no-envelope', 'envelope'])
def test_station_says_that_the_platform_cannot_change_it(
    platform: StubPlatform, run_command: Callable[..., object], no_route: tuple[dict, int]
):
    platform.answer_by_route({routes.SUBMISSIONS_STATION: no_route, routes.SUBMISSIONS_GET: (PENDING, 200)})

    with pytest.raises(CommandFailed, match='station: not available: this platform does not change') as caught:
        run_command(set_station, id=ID, station='bench-b')

    assert caught.value.fault is Fault.PLATFORM


def test_station_reports_a_run_the_platform_does_not_hold(platform: StubPlatform, run_command: Callable[..., object]):
    platform.answer_by_route({routes.SUBMISSIONS_STATION: NO_SUBMISSION, routes.SUBMISSIONS_GET: NO_SUBMISSION})

    with pytest.raises(CommandFailed, match='no such submission') as caught:
        run_command(set_station, id=ID, station='bench-b')

    assert caught.value.fault is Fault.CALLER


def test_station_prints_the_stations_on_offer_where_the_platform_refuses_one(
    platform: StubPlatform, run_command: Callable[..., object]
):
    platform.answer(refusal(ErrorCode.bad_request, 'no such station', stations=['bench-a']), status=400)

    with pytest.raises(CommandFailed, match=r'(?s)no such station.*stations: \["bench-a"\]') as caught:
        run_command(set_station, id=ID, station='bench-b')

    assert caught.value.fault is Fault.CALLER


@pytest.mark.parametrize('name', [True, 7, '', 'two words'])
def test_station_refuses_a_value_that_is_no_name_before_any_call(
    platform: StubPlatform, run_command: Callable[..., object], name: object
):
    with pytest.raises(CommandFailed, match='station name') as caught:
        run_command(set_station, id=ID, station=name)

    assert caught.value.fault is Fault.USAGE
    assert platform.sent == []


def test_a_refusal_that_is_not_a_missing_record_is_not_read_as_the_other_kind(platform, run_command):
    platform.answer(refusal(ErrorCode.forbidden, 'refused'), status=403)

    with pytest.raises(SystemExit, match='forbidden'):
        run_command(status, id=ID)


def test_an_id_the_parser_read_as_a_number_is_refused(platform, run_command):
    with pytest.raises(SystemExit, match='hexadecimal'):
        run_command(status, id=1234567890123456)


def test_an_id_that_is_not_hexadecimal_is_refused(platform, run_command):
    with pytest.raises(SystemExit, match='not an id'):
        run_command(cancel, id='zz')


def test_a_refusal_by_the_platform_exits_with_its_message(platform, run_command):
    platform.answer(refusal(ErrorCode.quota_exceeded, 'no submissions left today'), status=429)

    with pytest.raises(SystemExit) as exit_info:
        run_command(list_submissions)

    assert str(exit_info.value) == 'quota_exceeded: no submissions left today'


def test_a_command_needing_a_key_names_the_variable_that_holds_it(platform, run_command, monkeypatch):
    monkeypatch.delenv(gateway_module.API_KEY_ENV)

    with pytest.raises(CommandFailed, match=gateway_module.API_KEY_ENV) as exit_info:
        run_command(list_submissions)

    assert exit_info.value.fault is Fault.CALLER


@pytest.mark.parametrize(
    ('status_code', 'code', 'fault'),
    [
        (400, ErrorCode.bad_request, Fault.CALLER),
        (401, ErrorCode.unauthorized, Fault.CALLER),
        (404, ErrorCode.not_found, Fault.CALLER),
        (429, ErrorCode.quota_exceeded, Fault.CALLER),
        (500, ErrorCode.internal_error, Fault.PLATFORM),
        (503, ErrorCode.upstream_unavailable, Fault.PLATFORM),
        # Each half decides alone: a 5xx with a caller's code, and a 4xx with the platform's own.
        (503, ErrorCode.bad_request, Fault.PLATFORM),
        (409, ErrorCode.internal_error, Fault.PLATFORM),
    ],
)
def test_a_refusal_exits_with_the_fault_its_status_and_code_name(platform, run_command, status_code, code, fault):
    platform.answer(refusal(code), status=status_code)

    with pytest.raises(CommandFailed) as exit_info:
        run_command(status, id=ID)

    assert exit_info.value.fault is fault


def test_a_failure_without_an_envelope_is_the_platforms_fault(platform, run_command):
    # A proxy in front of the platform answers in its own shape.
    platform.answer('<html>502 Bad Gateway</html>', status=502)

    with pytest.raises(CommandFailed) as exit_info:
        run_command(status, id=ID)

    assert exit_info.value.fault is Fault.PLATFORM


@pytest.mark.parametrize('as_json', [False, True], ids=['text', 'json'])
def test_a_failure_without_an_envelope_prints_no_body_and_no_envelope(platform, run_command, capsys, as_json):
    # A proxy's whole page is not a detail of a platform refusal, and no platform envelope exists to print.
    platform.answer('<html>502 Bad Gateway</html>', status=502)

    with pytest.raises(CommandFailed) as exit_info:
        run_command(status, id=ID, json=as_json)

    assert str(exit_info.value) == 'internal_error: unparseable error response (HTTP 502)'
    assert exit_info.value.fault is Fault.PLATFORM
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize(
    'no_answer', [httpx.ConnectError('connection refused'), httpx.ReadTimeout('timed out')], ids=['refused', 'timeout']
)
def test_a_platform_that_does_not_answer_is_the_platforms_fault(platform, run_command, no_answer):
    platform.no_answer = no_answer

    with pytest.raises(CommandFailed, match=f'{BASE} did not answer') as exit_info:
        run_command(status, id=ID)

    assert exit_info.value.fault is Fault.PLATFORM


def test_an_argument_refused_before_any_call_is_a_usage_fault(platform, run_command):
    with pytest.raises(CommandFailed) as exit_info:
        run_command(status, id='zz')

    assert exit_info.value.fault is Fault.USAGE
    assert platform.seen is None


@pytest.mark.parametrize(
    ('argv', 'answer', 'fault', 'printed'),
    [
        (['--id=zz'], None, Fault.USAGE, 'not an id'),
        ([f'--id={ID}'], NO_SUBMISSION, Fault.CALLER, 'no such submission'),
        ([f'--id={ID}'], (refusal(ErrorCode.internal_error, 'boom'), 500), Fault.PLATFORM, 'boom'),
    ],
    ids=['usage', 'caller', 'platform'],
)
def test_positronic_exits_with_the_fault_as_its_status(platform, monkeypatch, capsys, argv, answer, fault, printed):
    if answer is not None:
        platform.answer(answer[0], status=answer[1])
    monkeypatch.setattr('sys.argv', ['positronic', 'eval', 'status', *argv])

    with pytest.raises(SystemExit) as exit_info:
        _internal_main()

    assert exit_info.value.code == fault
    assert printed in capsys.readouterr().err


UNPARSEABLE_URL = 'http://gateway:bad'


@pytest.mark.parametrize('named_in', ['argument', 'environment'])
def test_a_platform_url_that_does_not_parse_exits_with_the_usage_status(platform, monkeypatch, capsys, named_in):
    # The real client parses the URL before any call, so the stub transport stays out of it.
    monkeypatch.setattr(gateway_module, 'PlatformClient', PlatformClient)
    argv = ['positronic', 'eval', 'status', f'--id={ID}']
    if named_in == 'argument':
        argv.append(f'--platform_url={UNPARSEABLE_URL}')
    else:
        monkeypatch.setenv(gateway_module.API_URL_ENV, UNPARSEABLE_URL)
    monkeypatch.setattr('sys.argv', argv)

    with pytest.raises(SystemExit) as exit_info:
        _internal_main()

    assert exit_info.value.code == Fault.USAGE
    assert UNPARSEABLE_URL in capsys.readouterr().err


def test_status_json_prints_the_view_the_platform_answered(platform, run_command, capsys):
    platform.answer(PENDING)

    run_command(status, id=ID, json=True)

    assert TypeAdapter(SubmissionView).validate_json(capsys.readouterr().out) == PENDING


def test_status_json_keeps_the_score_of_a_failed_run(platform, run_command, capsys):
    platform.answer(PARTIAL)

    run_command(status, id=ID, json=True)

    assert TypeAdapter(SubmissionView).validate_json(capsys.readouterr().out) == PARTIAL


def test_list_json_prints_every_page_as_one(platform, run_command, capsys):
    platform.answer_in_turn(routes.SUBMISSIONS_LIST, [(FIRST_PAGE, 200), (LAST_PAGE, 200)])

    run_command(list_submissions, json=True)

    page = SubmissionListResponse.model_validate_json(capsys.readouterr().out)
    assert [row.id for row in page.submissions] == [SubmissionId.parse('1a'), SubmissionId.parse('2b')]
    assert page.next is None


@pytest.mark.parametrize(
    ('command', 'args'),
    [(status, {'id': ID}), (list_submissions, {}), (catalog, {})],
    ids=['status', 'list', 'catalog'],
)
@pytest.mark.parametrize(('status_code', 'fault'), [(404, Fault.CALLER), (503, Fault.PLATFORM)])
def test_a_refusal_under_json_prints_its_envelope(platform, run_command, capsys, command, args, status_code, fault):
    envelope = refusal(ErrorCode.not_found, eval='none')
    platform.answer(envelope, status=status_code)

    with pytest.raises(SystemExit) as exit_info:
        run_command(command, json=True, **args)

    out, err = capsys.readouterr()
    assert json.loads(out) == envelope
    assert err == ''
    assert exit_info.value.code == fault


def test_an_unconfigured_url_leaves_the_client_on_its_default_platform(platform, run_command, monkeypatch):
    # A user should never have to know a URL: with nothing set, the client reaches the platform.
    monkeypatch.delenv(gateway_module.API_URL_ENV)
    platform.answer(SubmissionListResponse())

    run_command(list_submissions)

    assert platform.base_url is None


def test_the_platform_url_argument_overrides_the_environment(platform, run_command):
    platform.answer(SubmissionListResponse())

    run_command(list_submissions, platform_url='http://other.test')

    assert platform.base_url == 'http://other.test'


STORE = 'https://store.test'


class StubStore:
    """The bucket that the signed URLs name. It answers each URL with the bytes, the HTTP status or the transport
    failure of a test."""

    def __init__(self):
        self.files: dict[str, bytes | int | httpx.TransportError] = {}
        self.seen: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        body = self.files[str(request.url)]
        if isinstance(body, httpx.TransportError):
            raise body
        return httpx.Response(body) if isinstance(body, int) else httpx.Response(200, content=body)

    def entries(self, files: dict[str, bytes | int | httpx.TransportError]) -> list[ArtifactEntry]:
        """One listed entry for each key, each under a signed URL of its own."""
        listed = []
        for key, body in files.items():
            url = f'{STORE}/{len(self.files)}?signature=s'
            self.files[url] = body
            listed.append(ArtifactEntry(key=key, size=len(body) if isinstance(body, bytes) else 1, url=url))
        return listed


@pytest.fixture
def store(monkeypatch):
    """A client that names no transport gets the store's. The stub platform's client names its own."""
    stub = StubStore()
    real_client = httpx.Client
    monkeypatch.setattr(
        httpx, 'Client', lambda **kwargs: real_client(**{'transport': httpx.MockTransport(stub), **kwargs})
    )
    return stub


STORED = ArtifactRefs(result='s3://bucket/run/result.json')
ONE_EVAL = FinishedSubmissionView(id=SUBMISSION, evals=[EvalView(status=SubmissionStatus.finished, artifacts=STORED)])
PARTS = [EvalRef('example.part_a'), EvalRef('example.part_b')]
SEVERAL_EVALS = FinishedSubmissionView(
    id=SUBMISSION, evals=[EvalView(eval=name, status=SubmissionStatus.finished, artifacts=STORED) for name in PARTS]
)


def _pages(platform: StubPlatform, *pages: list[ArtifactEntry]) -> None:
    """`submissions.artifacts` answers `pages` in order, each with the cursor of the next."""
    answers = [ArtifactListResponse(artifacts=page, next=page[-1].key) for page in pages]
    answers[-1].next = None
    platform.answer_in_turn(routes.SUBMISSIONS_ARTIFACTS, [(answer, 200) for answer in answers])


def _artifact_requests(platform: StubPlatform) -> list[httpx.Request]:
    return [request for request in platform.sent if request.url.path == routes.SUBMISSIONS_ARTIFACTS]


def test_download_writes_each_file_of_every_page_under_its_key(platform, store, run_command, tmp_path, capsys):
    first = store.entries({'attempts/1/episodes/0/image.wrist.mp4': b'video', 'policy.log': b'log'})
    _pages(platform, first, store.entries({'result.json': b'{}'}))
    platform.answer_by_route({routes.SUBMISSIONS_GET: (ONE_EVAL, 200)})

    run_command(download, id=ID, output_dir=str(tmp_path))

    assert (tmp_path / 'attempts' / '1' / 'episodes' / '0' / 'image.wrist.mp4').read_bytes() == b'video'
    assert (tmp_path / 'policy.log').read_bytes() == b'log'
    assert (tmp_path / 'result.json').read_bytes() == b'{}'
    pages = _artifact_requests(platform)
    assert [page.url.params.get('after') for page in pages] == [None, 'policy.log']
    assert all('eval' not in page.url.params for page in pages)
    assert capsys.readouterr().out.splitlines() == [f'{tmp_path}: 3 downloaded, 0 already there']


def test_download_sends_the_key_only_to_the_platform(platform, store, run_command, tmp_path):
    _pages(platform, store.entries({'policy.log': b'log'}))
    platform.answer_by_route({routes.SUBMISSIONS_GET: (ONE_EVAL, 200)})

    run_command(download, id=ID, output_dir=str(tmp_path))

    assert [request.url.host for request in store.seen] == ['store.test']
    assert all(KEY not in str(request.url) and KEY not in str(request.headers) for request in store.seen)


def test_download_puts_the_files_of_each_eval_in_a_directory_of_its_own(platform, store, run_command, tmp_path):
    _pages(platform, store.entries({'result.json': b'a'}))
    platform.in_turn[routes.SUBMISSIONS_ARTIFACTS].append((
        ArtifactListResponse(artifacts=store.entries({'result.json': b'b'})),
        200,
    ))
    platform.answer_by_route({routes.SUBMISSIONS_GET: (SEVERAL_EVALS, 200)})

    run_command(download, id=ID, output_dir=str(tmp_path))

    assert (tmp_path / 'example.part_a' / 'result.json').read_bytes() == b'a'
    assert (tmp_path / 'example.part_b' / 'result.json').read_bytes() == b'b'
    assert [page.url.params['eval'] for page in _artifact_requests(platform)] == PARTS


def test_download_of_a_named_eval_writes_its_files_into_the_directory(platform, store, run_command, tmp_path):
    _pages(platform, store.entries({'result.json': b'b'}))
    platform.answer_by_route({routes.SUBMISSIONS_GET: (SEVERAL_EVALS, 200)})

    run_command(download, id=ID, output_dir=str(tmp_path), eval='example.part_b')

    assert (tmp_path / 'result.json').read_bytes() == b'b'
    assert platform.request_to(routes.SUBMISSIONS_ARTIFACTS).url.params['eval'] == 'example.part_b'


def test_download_takes_a_directory_and_an_eval_whose_names_read_as_numbers(platform, store, tmp_path, monkeypatch):
    _pages(platform, store.entries({'result.json': b'{}'}))
    platform.answer_by_route({routes.SUBMISSIONS_GET: (SEVERAL_EVALS, 200)})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', ['positronic', 'eval', 'download', f'--id={ID}', '--output_dir=1', '--eval=1'])

    _internal_main()

    assert (tmp_path / '1' / 'result.json').read_bytes() == b'{}'
    assert platform.request_to(routes.SUBMISSIONS_ARTIFACTS).url.params['eval'] == '1'


def test_download_again_fetches_only_the_files_that_are_not_complete(platform, store, run_command, tmp_path, capsys):
    result, log = store.entries({'result.json': b'{}', 'policy.log': b'the whole log'})
    (tmp_path / 'result.json').write_bytes(b'{}')
    (tmp_path / 'policy.log').write_bytes(b'the who')
    _pages(platform, [result, log])
    platform.answer_by_route({routes.SUBMISSIONS_GET: (ONE_EVAL, 200)})

    run_command(download, id=ID, output_dir=str(tmp_path))

    assert [str(request.url) for request in store.seen] == [log.url]
    assert (tmp_path / 'policy.log').read_bytes() == b'the whole log'
    assert capsys.readouterr().out.splitlines() == [f'{tmp_path}: 1 downloaded, 1 already there']


# Each case names an eval (None for a submission of one eval), a key, and a link in the output directory that
# points outside it.
PLACES_OUTSIDE = {
    'key-up': (None, '../outside', None),
    'key-up-through-a-directory': (None, 'attempts/../../outside', None),
    'key-absolute': (None, '/outside', None),
    'key-empty': (None, '', None),
    'key-dot': (None, '.', None),
    'key-through-a-link': (None, 'attempts/result.json', 'attempts'),
    'eval-up': ('..', 'result.json', None),
    'eval-up-and-over': ('../outside', 'result.json', None),
    'eval-dot': ('.', 'result.json', None),
    'eval-through-a-link': ('example.linked', 'result.json', 'example.linked'),
}


@pytest.mark.parametrize(('eval', 'key', 'link'), PLACES_OUTSIDE.values(), ids=PLACES_OUTSIDE.keys())
def test_download_refuses_a_place_that_is_not_under_the_directory(
    platform, store, run_command, tmp_path, eval, key, link
):
    root, outside = tmp_path / 'run', tmp_path / 'outside'
    root.mkdir()
    outside.mkdir()
    if link is not None:
        (root / link).symlink_to(outside, target_is_directory=True)
    names = [PARTS[0]] if eval is None else [PARTS[0], EvalRef(eval)]
    evals = [EvalView(eval=name, status=SubmissionStatus.finished, artifacts=STORED) for name in names]
    platform.answer_by_route({routes.SUBMISSIONS_GET: (FinishedSubmissionView(id=SUBMISSION, evals=evals), 200)})
    pages = [(ArtifactListResponse(artifacts=store.entries({key: b'x'})), 200) for _ in names]
    platform.answer_in_turn(routes.SUBMISSIONS_ARTIFACTS, pages)

    with pytest.raises(CommandFailed, match='not a path under') as caught:
        run_command(download, id=ID, output_dir=str(root))

    assert caught.value.fault is Fault.PLATFORM
    assert store.seen == []
    assert list(outside.iterdir()) == []
    assert sorted(path.name for path in tmp_path.iterdir()) == ['outside', 'run']


def test_download_replaces_a_link_at_the_name_of_a_partial_file(platform, store, run_command, tmp_path):
    outside = tmp_path / 'outside.log'
    outside.write_bytes(b'kept')
    root = tmp_path / 'run'
    root.mkdir()
    (root / 'policy.log.part').symlink_to(outside)
    _pages(platform, store.entries({'policy.log': b'log'}))
    platform.answer_by_route({routes.SUBMISSIONS_GET: (ONE_EVAL, 200)})

    run_command(download, id=ID, output_dir=str(root))

    assert outside.read_bytes() == b'kept'
    assert (root / 'policy.log').read_bytes() == b'log'
    assert not (root / 'policy.log').is_symlink()


@pytest.mark.parametrize('status_code', [403, 302], ids=['refusal', 'redirect'])
def test_an_answer_of_the_store_without_the_file_names_the_file_and_not_its_url(
    platform, store, run_command, tmp_path, status_code
):
    _pages(platform, store.entries({'policy.log': status_code}))
    platform.answer_by_route({routes.SUBMISSIONS_GET: (ONE_EVAL, 200)})

    with pytest.raises(CommandFailed) as caught:
        run_command(download, id=ID, output_dir=str(tmp_path))

    assert str(caught.value) == (
        f'policy.log: the store answered HTTP {status_code}; run the command again for new links'
    )
    assert caught.value.fault is Fault.PLATFORM
    assert not (tmp_path / 'policy.log').exists()


def test_a_store_that_does_not_answer_names_the_file_and_not_its_url(platform, store, run_command, tmp_path):
    _pages(platform, store.entries({'policy.log': httpx.ConnectError('refused')}))
    platform.answer_by_route({routes.SUBMISSIONS_GET: (ONE_EVAL, 200)})

    with pytest.raises(CommandFailed) as caught:
        run_command(download, id=ID, output_dir=str(tmp_path))

    assert str(caught.value) == 'policy.log: the store did not answer: ConnectError'
    assert caught.value.fault is Fault.PLATFORM


def test_a_file_shorter_than_its_listed_size_is_not_kept(platform, store, run_command, tmp_path):
    url = f'{STORE}/cut'
    store.files[url] = b'cut'
    _pages(platform, [ArtifactEntry(key='policy.log', size=10, url=url)])
    platform.answer_by_route({routes.SUBMISSIONS_GET: (ONE_EVAL, 200)})

    with pytest.raises(CommandFailed, match='policy.log: the store sent 3 of 10 bytes') as caught:
        run_command(download, id=ID, output_dir=str(tmp_path))

    assert caught.value.fault is Fault.PLATFORM
    assert not (tmp_path / 'policy.log').exists()


def test_download_of_a_run_that_has_not_finished_reports_the_refusal(platform, store, run_command, tmp_path):
    not_finished = (refusal(ErrorCode.bad_request, 'submission is running, not finished'), 400)
    platform.answer_by_route({routes.SUBMISSIONS_GET: (ONE_EVAL, 200), routes.SUBMISSIONS_ARTIFACTS: not_finished})

    with pytest.raises(CommandFailed, match='not finished') as caught:
        run_command(download, id=ID, output_dir=str(tmp_path))

    assert caught.value.fault is Fault.CALLER
    assert store.seen == []


def test_download_of_a_plan_that_runs_gets_its_recordings_so_far_and_says_that_more_can_come(
    platform: StubPlatform,
    store: StubStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    evals = [EvalView(status=SubmissionStatus.running)]
    running = RunningSubmissionView(id=SUBMISSION, running_since=WHEN, evals=evals)
    platform.answer_by_route({routes.SUBMISSIONS_GET: (running, 200)})
    first, last = store.entries({'episodes/0/meta.json': b'{}', 'episodes/1/meta.json': b'[]'})
    pages = [
        ArtifactListResponse(artifacts=[first], next=first.key, complete=False),
        # The plan finished between the two pages, so the first page can lack a file.
        ArtifactListResponse(artifacts=[last]),
    ]
    platform.answer_in_turn(routes.SUBMISSIONS_ARTIFACTS, [(page, 200) for page in pages])

    argv = ['positronic', 'eval', 'download', f'--id={ID}', f'--output_dir={tmp_path}', '--partial']
    monkeypatch.setattr('sys.argv', argv)

    _internal_main()

    assert (tmp_path / 'episodes/1/meta.json').read_bytes() == b'[]'
    assert [page.url.params['partial'] for page in _artifact_requests(platform)] == ['true', 'true']
    assert capsys.readouterr().out.splitlines() == [
        f'{tmp_path}: 2 downloaded, 0 already there',
        'These files are not complete: the run had not finished. Run the command again to get the rest.',
    ]


def test_download_asks_for_a_whole_run_unless_partial_is_given(
    platform: StubPlatform, store: StubStore, run_command: Callable[..., object], tmp_path: Path
):
    _pages(platform, store.entries({'result.json': b'{}'}))
    platform.answer_by_route({routes.SUBMISSIONS_GET: (ONE_EVAL, 200)})

    run_command(download, id=ID, output_dir=str(tmp_path))

    assert platform.request_to(routes.SUBMISSIONS_ARTIFACTS).url.params['partial'] == 'false'


WITH_PAGES = FinishedSubmissionView(
    id=SUBMISSION,
    evals=[EvalView(status=SubmissionStatus.finished, artifacts=STORED)],
    replay=ReplayLink(url='https://pages.test/replay/1'),
    report=ReportLink(url='https://pages.test/report/1', expires_at=WHEN),
)


@pytest.mark.parametrize('eval', [None, 'example.part_b'], ids=['every-eval', 'named-eval'])
def test_download_lists_the_pages_of_the_run_in_the_links_file(platform, store, run_command, tmp_path, capsys, eval):
    _pages(platform, store.entries({'result.json': b'{}'}))
    platform.answer_by_route({routes.SUBMISSIONS_GET: (WITH_PAGES, 200)})

    run_command(download, id=ID, output_dir=str(tmp_path), eval=eval)

    assert (tmp_path / LINKS_FILE).read_text() == (
        f'# Submission {ID}\n'
        '\n'
        '- [Replay](https://pages.test/replay/1)\n'
        f'- [Report](https://pages.test/report/1) (expires {WHEN.isoformat()})\n'
    )
    assert (tmp_path / 'result.json').read_bytes() == b'{}'
    assert capsys.readouterr().out.splitlines()[0] == f'{tmp_path / LINKS_FILE}: Replay, Report'


@pytest.mark.parametrize('view', [ONE_EVAL, PARTIAL], ids=['finished', 'errored'])
def test_download_writes_no_links_file_for_a_run_without_pages(platform, store, run_command, tmp_path, view):
    _pages(platform, store.entries({'result.json': b'{}'}))
    platform.answer_by_route({routes.SUBMISSIONS_GET: (view, 200)})

    run_command(download, id=ID, output_dir=str(tmp_path))

    assert sorted(path.name for path in tmp_path.iterdir()) == ['result.json']


def test_download_replaces_a_link_at_the_name_of_the_links_file(platform, store, run_command, tmp_path):
    outside = tmp_path / 'outside.md'
    outside.write_text('kept')
    root = tmp_path / 'run'
    root.mkdir()
    (root / LINKS_FILE).symlink_to(outside)
    _pages(platform, store.entries({'result.json': b'{}'}))
    platform.answer_by_route({routes.SUBMISSIONS_GET: (WITH_PAGES, 200)})

    run_command(download, id=ID, output_dir=str(root))

    assert outside.read_text() == 'kept'
    assert not (root / LINKS_FILE).is_symlink()
    assert 'https://pages.test/replay/1' in (root / LINKS_FILE).read_text()
