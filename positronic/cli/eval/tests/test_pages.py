"""`positronic eval report|episodes|open`: the reports, the episodes and the console pages of a run."""

import json
import sys
import webbrowser
from collections.abc import Callable
from pathlib import Path

import pytest
from platform_client import routes
from platform_client.enums import ErrorCode, SubmissionStatus
from platform_client.ids import ReportVersionId
from platform_client.responses import (
    BlockedSubmissionView,
    ReportVersion,
    SubmissionEpisode,
    SubmissionEpisodesResponse,
    SubmissionListRow,
)
from positronic_evals.evals import EvalRef

from positronic.cli import _internal_main
from positronic.cli.account.gateway import CommandFailed, Fault
from positronic.cli.conftest import ID, SUBMISSION, USER, WHEN, StubPlatform, refusal
from positronic.cli.eval.pages import episodes, open_page, report

RunCommand = Callable[..., object]
Capture = pytest.CaptureFixture[str]

REQUEST_URL = f'https://console.example/requests/{ID}'
FIRST_ID = ReportVersionId('00000000-0000-4000-8000-000000000001')
LAST_ID = ReportVersionId('00000000-0000-4000-8000-000000000002')
FIRST = ReportVersion(id=FIRST_ID, delivered_at=WHEN, current=False, console_url=f'{REQUEST_URL}/report/{FIRST_ID}')
LAST = ReportVersion(
    id=LAST_ID,
    delivered_at=WHEN,
    current=True,
    console_url=f'{REQUEST_URL}/report/{LAST_ID}',
    what_changed='The verdict of 1 episode changed.',
)


def _run(*versions: ReportVersion, console_url: str | None = REQUEST_URL) -> tuple[BlockedSubmissionView, int]:
    """What `submissions.get` answers for a run with these report versions."""
    row = SubmissionListRow(
        id=SUBMISSION,
        user_id=USER,
        status=SubmissionStatus.blocked,
        received_at=WHEN,
        console_url=console_url,
        report_versions=list(versions),
    )
    return BlockedSubmissionView(id=SUBMISSION, summary=row), 200


def test_report_lists_each_version_with_its_address_and_what_it_changed(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture
):
    platform.answer_by_route({routes.SUBMISSIONS_GET: _run(FIRST, LAST)})

    run_command(report, id=ID)

    assert capsys.readouterr().out.splitlines() == [
        f'report {FIRST_ID} 2026-03-04 05:06',
        f'  {FIRST.console_url}',
        f'report {LAST_ID} 2026-03-04 05:06 current',
        f'  {LAST.console_url}',
        '  The verdict of 1 episode changed.',
    ]


def test_report_json_prints_the_versions_and_an_empty_list_for_a_run_with_none(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture
):
    platform.answer_in_turn(routes.SUBMISSIONS_GET, [_run(FIRST, LAST), _run()])

    run_command(report, id=ID, json=True)
    versions = json.loads(capsys.readouterr().out)
    assert [version['id'] for version in versions] == [FIRST_ID, LAST_ID]

    run_command(report, id=ID, json=True)
    assert json.loads(capsys.readouterr().out) == []


DOCUMENT = '<!doctype html><title>Überblick</title>'


@pytest.mark.parametrize(('named', 'fetched'), [({}, LAST_ID), ({'version': FIRST_ID}, FIRST_ID)])
def test_report_writes_the_document_of_the_latest_or_the_named_version(
    platform: StubPlatform,
    run_command: RunCommand,
    capsys: Capture,
    tmp_path: Path,
    named: dict[str, str],
    fetched: ReportVersionId,
):
    # The last entry is the latest report also where `current` marks another one.
    first, last = FIRST.model_copy(), LAST.model_copy()
    first.current, last.current = True, False
    platform.answer_by_route({routes.SUBMISSIONS_GET: _run(first, last), routes.SUBMISSIONS_REPORT: (DOCUMENT, 200)})
    target = tmp_path / 'new' / 'report.html'

    run_command(report, id=ID, output=str(target), **named)

    assert dict(platform.request_to(routes.SUBMISSIONS_REPORT).url.params) == {'id': ID, 'version': fetched}
    assert target.read_text(encoding='utf-8') == DOCUMENT
    assert capsys.readouterr().out == f'{target}: report {fetched}\n'


def test_report_refuses_a_version_with_no_output_before_any_call(platform: StubPlatform, run_command: RunCommand):
    with pytest.raises(CommandFailed, match='--output') as refused:
        run_command(report, id=ID, version=FIRST_ID)
    assert refused.value.fault is Fault.USAGE
    assert platform.sent == []


@pytest.mark.parametrize(
    ('versions', 'named', 'message'),
    [([], {}, 'no delivered report'), ([FIRST], {'version': LAST_ID}, f"no report '{LAST_ID}'")],
)
def test_report_refuses_a_report_that_the_run_does_not_have(
    platform: StubPlatform,
    run_command: RunCommand,
    tmp_path: Path,
    versions: list[ReportVersion],
    named: dict[str, str],
    message: str,
):
    platform.answer_by_route({routes.SUBMISSIONS_GET: _run(*versions)})
    with pytest.raises(CommandFailed, match=message) as refused:
        run_command(report, id=ID, output=str(tmp_path / 'report.html'), **named)
    assert refused.value.fault is Fault.CALLER
    assert not (tmp_path / 'report.html').exists()


NO_SUMMARY = (BlockedSubmissionView(id=SUBMISSION), 200)
NO_ROUTE = (refusal(ErrorCode.not_found, f'no route {routes.SUBMISSIONS_REPORT}'), 404)


@pytest.mark.parametrize(
    'answers',
    [
        {routes.SUBMISSIONS_GET: NO_SUMMARY},
        {routes.SUBMISSIONS_GET: _run(ReportVersion(delivered_at=WHEN, current=True))},
        {routes.SUBMISSIONS_GET: _run(LAST), routes.SUBMISSIONS_REPORT: NO_ROUTE},
    ],
    ids=['no-row', 'no-version-id', 'no-route'],
)
def test_report_says_that_an_older_platform_does_not_serve_the_document(
    platform: StubPlatform, run_command: RunCommand, tmp_path: Path, answers: dict[str, tuple[object, int]]
):
    platform.answer_by_route(answers)
    with pytest.raises(CommandFailed, match='not available: this platform does not') as refused:
        run_command(report, id=ID, output=str(tmp_path / 'report.html'))
    assert refused.value.fault is Fault.PLATFORM


def test_report_lists_the_versions_of_a_platform_that_gives_them_no_id(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture
):
    platform.answer_by_route({routes.SUBMISSIONS_GET: _run(ReportVersion(delivered_at=WHEN, current=True))})
    run_command(report, id=ID)
    assert capsys.readouterr().out == 'report 2026-03-04 05:06 current\n'


def test_a_run_that_the_platform_does_not_hold_keeps_the_refusal_of_the_platform(
    platform: StubPlatform, run_command: RunCommand
):
    platform.answer(refusal(ErrorCode.not_found, 'no such submission'), status=404)
    with pytest.raises(CommandFailed, match='no such submission') as refused:
        run_command(report, id=ID)
    assert refused.value.fault is Fault.CALLER


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each address that a command gave to the browser."""
    addresses: list[str] = []

    def record(address: str) -> bool:
        addresses.append(address)
        return True

    monkeypatch.setattr(webbrowser, 'open', record)
    return addresses


@pytest.mark.parametrize(
    ('flags', 'address'),
    [([], REQUEST_URL), (['--report'], LAST.console_url), ([f'--report={FIRST_ID}'], FIRST.console_url)],
)
def test_open_prints_the_address_and_gives_it_to_the_browser(
    platform: StubPlatform,
    opened: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: Capture,
    flags: list[str],
    address: str,
):
    # Through the CLI, because it reads a flag with no value as `True`.
    platform.answer_by_route({routes.SUBMISSIONS_GET: _run(FIRST, LAST)})
    monkeypatch.setattr(sys, 'argv', ['positronic', 'eval', 'open', f'--id={ID}', *flags])

    _internal_main()

    assert opened == [address]
    assert capsys.readouterr().out == f'{address}\n'


def test_open_prints_the_address_where_no_browser_opens(
    platform: StubPlatform, run_command: RunCommand, monkeypatch: pytest.MonkeyPatch, capsys: Capture
):
    platform.answer_by_route({routes.SUBMISSIONS_GET: _run()})
    monkeypatch.setattr(webbrowser, 'open', lambda address: False)

    run_command(open_page, id=ID)

    printed = capsys.readouterr()
    assert printed.out == f'{REQUEST_URL}\n'
    assert 'no browser' in printed.err


@pytest.mark.parametrize('answer', [NO_SUMMARY, _run(console_url=None)], ids=['no-row', 'no-address'])
def test_open_says_that_a_platform_gives_no_address(
    platform: StubPlatform, run_command: RunCommand, opened: list[str], answer: tuple[object, int]
):
    platform.answer_by_route({routes.SUBMISSIONS_GET: answer})
    with pytest.raises(CommandFailed, match='not available: this platform') as refused:
        run_command(open_page, id=ID)
    assert refused.value.fault is Fault.PLATFORM
    assert opened == []


def test_open_refuses_a_report_that_is_no_version_id(
    platform: StubPlatform, run_command: RunCommand, opened: list[str]
):
    with pytest.raises(CommandFailed, match='2 is no report id') as refused:
        run_command(open_page, id=ID, report=2)
    assert refused.value.fault is Fault.USAGE
    assert platform.sent == []


def test_report_writes_the_interim_report(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture, tmp_path: Path
):
    platform.answer_by_route({routes.SUBMISSIONS_INTERIM_REPORT: (DOCUMENT, 200)})
    target = tmp_path / 'interim.html'

    run_command(report, id=ID, output=str(target), interim=True)

    assert platform.paths == [routes.SUBMISSIONS_INTERIM_REPORT]
    assert target.read_text(encoding='utf-8') == DOCUMENT
    assert capsys.readouterr().out == f'{target}: interim report\n'


@pytest.mark.parametrize('flags', [{}, {'version': FIRST_ID, 'output': 'report.html'}])
def test_report_refuses_an_interim_report_with_no_output_or_with_a_version(
    platform: StubPlatform, run_command: RunCommand, flags: dict[str, str]
):
    with pytest.raises(CommandFailed, match='--interim') as refused:
        run_command(report, id=ID, interim=True, **flags)
    assert refused.value.fault is Fault.USAGE
    assert platform.sent == []


PART_A, PART_B = EvalRef('fake.part_a'), EvalRef('fake.part_b')


def _episode(number: int, eval: EvalRef | None = None, **fields: object) -> SubmissionEpisode:
    """An episode with its console address, and with `fields` added."""
    query = '' if eval is None else f'?eval={eval}'
    return SubmissionEpisode.model_validate({
        'eval': eval,
        'number': number,
        'task': 'stack-the-cubes',
        'endpoint': 'baseline',
        'console_url': f'{REQUEST_URL}/episodes/{number}{query}',
        **fields,
    })


def _episodes(*listed: SubmissionEpisode) -> dict[str, tuple[object, int]]:
    return {routes.SUBMISSIONS_EPISODES: (SubmissionEpisodesResponse(episodes=list(listed)), 200)}


def test_episodes_lists_each_episode_with_its_outcome_its_time_and_its_address(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture
):
    platform.answer_by_route(
        _episodes(_episode(1, outcome='success', duration_s=12.54), _episode(2), _episode(1, PART_B, outcome='error'))
    )

    run_command(episodes, id=ID)

    assert capsys.readouterr().out.splitlines() == [
        f'episode 1 stack-the-cubes baseline success 12.5s {REQUEST_URL}/episodes/1',
        f'episode 2 stack-the-cubes baseline no-result {REQUEST_URL}/episodes/2',
        f'episode 1 {PART_B} stack-the-cubes baseline error {REQUEST_URL}/episodes/1?eval={PART_B}',
    ]


def test_episodes_json_prints_the_answer_of_the_platform(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture
):
    answers = _episodes(_episode(1, outcome='success'))
    platform.answer_by_route(answers)
    run_command(episodes, id=ID, json=True)
    printed = SubmissionEpisodesResponse.model_validate_json(capsys.readouterr().out)
    assert printed == answers[routes.SUBMISSIONS_EPISODES][0]


@pytest.mark.parametrize(
    ('command', 'flags', 'route'),
    [
        (episodes, {}, routes.SUBMISSIONS_EPISODES),
        (open_page, {'episode': 1}, routes.SUBMISSIONS_EPISODES),
        (report, {'interim': True, 'output': 'report.html'}, routes.SUBMISSIONS_INTERIM_REPORT),
    ],
)
def test_a_missing_route_is_told_apart_from_a_run_that_the_platform_does_not_hold(
    platform: StubPlatform, run_command: RunCommand, command: object, flags: dict[str, object], route: str
):
    no_route = (refusal(ErrorCode.not_found, f'no route {route}'), 404)
    platform.answer_by_route({route: no_route, routes.SUBMISSIONS_GET: _run()})
    with pytest.raises(CommandFailed, match='not available: this platform does not') as refused:
        run_command(command, id=ID, **flags)
    assert refused.value.fault is Fault.PLATFORM

    no_run = (refusal(ErrorCode.not_found, 'no such submission'), 404)
    platform.answer_by_route({route: no_run, routes.SUBMISSIONS_GET: no_run})
    with pytest.raises(CommandFailed, match='no such submission') as refused:
        run_command(command, id=ID, **flags)
    assert refused.value.fault is Fault.CALLER


@pytest.mark.parametrize(
    ('listed', 'flags', 'address'),
    [
        ([_episode(1), _episode(2)], {}, f'{REQUEST_URL}/episodes/2'),
        ([_episode(2, PART_A), _episode(2, PART_B)], {'eval': PART_B}, f'{REQUEST_URL}/episodes/2?eval={PART_B}'),
    ],
)
def test_open_opens_an_episode(
    platform: StubPlatform,
    run_command: RunCommand,
    opened: list[str],
    listed: list[SubmissionEpisode],
    flags: dict[str, str],
    address: str,
):
    platform.answer_by_route(_episodes(*listed))
    run_command(open_page, id=ID, episode=2, **flags)
    assert opened == [address]


@pytest.mark.parametrize(
    ('listed', 'flags', 'message', 'fault'),
    [
        ([_episode(1)], {'episode': 7}, 'no episode 7', Fault.CALLER),
        ([_episode(1, PART_A), _episode(1, PART_B)], {'episode': 1}, f'--eval.*{PART_A}, {PART_B}', Fault.USAGE),
        ([], {'episode': 1, 'report': True}, 'one page', Fault.USAGE),
        ([], {'eval': PART_A}, '--episode', Fault.USAGE),
    ],
)
def test_open_refuses_an_episode_that_it_cannot_pick(
    platform: StubPlatform,
    run_command: RunCommand,
    opened: list[str],
    listed: list[SubmissionEpisode],
    flags: dict[str, object],
    message: str,
    fault: Fault,
):
    platform.answer_by_route(_episodes(*listed))
    with pytest.raises(CommandFailed, match=message) as refused:
        run_command(open_page, id=ID, **flags)
    assert refused.value.fault is fault
    assert opened == []


@pytest.mark.parametrize(
    ('command', 'flags'),
    [
        (report, {'id': 'xyz'}),
        (episodes, {'id': 12}),
        (open_page, {'id': ''}),
        (report, {'version': '', 'output': 'report.html'}),
        (report, {'version': 7, 'output': 'report.html'}),
        (report, {'output': True}),
        (open_page, {'report': ''}),
        (open_page, {'episode': 0}),
        (open_page, {'episode': True}),
        (open_page, {'episode': 1.5}),
        (open_page, {'episode': 'x'}),
        (open_page, {'episode': 1, 'eval': ''}),
        (open_page, {'episode': 1, 'eval': 'two words'}),
        (open_page, {'episode': 1, 'eval': True}),
    ],
)
def test_an_argument_that_cannot_be_read_is_a_usage_error_before_any_call(
    platform: StubPlatform, run_command: RunCommand, command: object, flags: dict[str, object]
):
    with pytest.raises(CommandFailed) as refused:
        run_command(command, **{'id': ID, **flags})
    assert refused.value.fault is Fault.USAGE
    assert platform.sent == []
