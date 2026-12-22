"""`positronic eval report|open`: the reports of a run and its pages on the console, over a stub transport."""

import json
import sys
import webbrowser
from collections.abc import Callable
from pathlib import Path

import pytest
from platform_client import routes
from platform_client.enums import ErrorCode, SubmissionStatus
from platform_client.ids import ReportVersionId
from platform_client.responses import BlockedSubmissionView, ReportVersion, SubmissionListRow

from positronic.cli import _internal_main
from positronic.cli.account.gateway import CommandFailed, Fault
from positronic.cli.conftest import ID, SUBMISSION, USER, WHEN, Html, StubPlatform, refusal
from positronic.cli.eval.pages import open_page, report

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
DOCUMENT = '<!doctype html><title>Überblick</title>'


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


NO_SUMMARY = (BlockedSubmissionView(id=SUBMISSION), 200)


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each address that a command gave to the browser."""
    addresses: list[str] = []

    def record(address: str) -> bool:
        addresses.append(address)
        return True

    monkeypatch.setattr(webbrowser, 'open', record)
    return addresses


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
    platform.answer_by_route({
        routes.SUBMISSIONS_GET: _run(first, last),
        routes.SUBMISSIONS_REPORT: (Html(DOCUMENT), 200),
    })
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
