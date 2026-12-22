"""`positronic eval report|open` — the reports of a run, and its pages on the console."""

import sys
import webbrowser
from http import HTTPStatus
from pathlib import Path

import configuronic as cfn
from platform_client.client import PlatformClient
from platform_client.errors import PlatformError
from platform_client.ids import ReportVersionId, SubmissionId
from platform_client.responses import ReportVersion, SubmissionListRow
from pydantic import TypeAdapter

from positronic.cli.account.gateway import CommandFailed, Fault, gateway, parse_id


def _not_available(what: str, does_not: str) -> CommandFailed:
    """The failure of a command that needs what an older platform does not do."""
    return CommandFailed(f'{what}: not available: this platform does not {does_not}', Fault.PLATFORM)


def _row_of(client: PlatformClient, run: SubmissionId) -> SubmissionListRow:
    """The row of `run`, which holds the addresses of its pages."""
    row = client.get_submission(run).summary
    if row is None:
        raise _not_available('pages', 'list the pages of a run')
    return row


def _named_version(token: object) -> ReportVersionId | None:
    """The report version that a flag names. None names the latest one: no value, or the bare flag."""
    if token is None or token is True:
        return None
    if isinstance(token, str):
        return ReportVersionId(token)
    raise CommandFailed(f'{token!r} is no report id: `positronic eval report` lists them', Fault.USAGE)


def _pick(versions: list[ReportVersion], named: ReportVersionId | None) -> ReportVersion:
    """The version that `named` names, else the latest."""
    if not versions:
        raise CommandFailed('this run has no delivered report', Fault.CALLER)
    if named is None:
        return versions[-1]
    found = next((version for version in versions if version.id == named), None)
    if found is None:
        raise CommandFailed(f'this run has no report {named!r}: `positronic eval report` lists them', Fault.CALLER)
    return found


def _document(client: PlatformClient, run: SubmissionId, version: ReportVersion) -> str:
    """The HTML of `version`, a report that the platform lists for `run`."""
    refusal = _not_available('report', 'serve the document of this report')
    if version.id is None:
        raise refusal
    try:
        return client.get_report(run, version.id)
    except PlatformError as exc:
        if exc.http_status != HTTPStatus.NOT_FOUND:
            raise
        raise refusal from exc


def _write(document: str, target: Path) -> None:
    """Write `document` to `target`, and make its directory."""
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(document, encoding='utf-8')
    except OSError as exc:
        raise CommandFailed(f'{target}: {exc.strerror}', Fault.USAGE) from exc


def _version_lines(version: ReportVersion) -> list[str]:
    named = f' {version.id}' if version.id is not None else ''
    current = ' current' if version.current else ''
    details = [detail for detail in (version.console_url, version.what_changed) if detail is not None]
    return [f'report{named} {version.delivered_at:%Y-%m-%d %H:%M}{current}', *(f'  {detail}' for detail in details)]


@cfn.config()
def report(
    id: str, version: object = None, output: str | None = None, platform_url: str | None = None, json: bool = False
):
    """List the delivered reports of a run, oldest first, each with what it changed.

    `--output=<file>` writes the HTML document of the latest report, or of the one that `--version=<report id>`
    names. `--json` prints the list as JSON.
    """
    run = parse_id(id, SubmissionId)
    named = _named_version(version)
    if output is None and version is not None:
        raise CommandFailed('--version names the report that --output writes: pass --output=<file>', Fault.USAGE)
    with gateway(platform_url, refusal_as_json=json) as client:
        versions = _row_of(client, run).report_versions
        if output is not None:
            picked = _pick(versions, named)
            target = Path(str(output)).expanduser()
            _write(_document(client, run, picked), target)
            print(f'{target}: report {picked.id}')
            return
    if json:
        print(TypeAdapter(list[ReportVersion]).dump_json(versions, indent=2).decode())
        return
    lines = [line for each in versions for line in _version_lines(each)]
    print('\n'.join(lines or ['no delivered report']))


@cfn.config()
def open_page(id: str, report: object = None, platform_url: str | None = None):
    """Print the console address of a run, and open it in the browser. The console asks for a sign-in.

    `--report` opens the latest report, and `--report=<report id>` the one that it names.
    """
    run = parse_id(id, SubmissionId)
    named = _named_version(report)
    with gateway(platform_url) as client:
        row = _row_of(client, run)
    page = row if report is None else _pick(row.report_versions, named)
    if page.console_url is None:
        raise _not_available('address', 'give a console address for this page')
    print(page.console_url)
    if not webbrowser.open(page.console_url):
        print('no browser opened: open the address yourself', file=sys.stderr)
