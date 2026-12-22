"""`positronic eval report|episodes|open` — the reports and the episodes of a run, and its pages on the console."""

import sys
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager
from http import HTTPStatus
from pathlib import Path

import configuronic as cfn
from platform_client.client import PlatformClient
from platform_client.errors import PlatformError
from platform_client.ids import ReportVersionId, SubmissionId
from platform_client.responses import ReportVersion, SubmissionEpisode, SubmissionEpisodesResponse, SubmissionListRow
from positronic_evals.evals import EvalRef
from pydantic import TypeAdapter

from positronic.cli.account.gateway import CommandFailed, Fault, gateway, parse_count, parse_id, refusing_bad_input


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
    if isinstance(token, str) and token:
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


@contextmanager
def _needs_route(client: PlatformClient, run: SubmissionId, what: str, does_not: str) -> Iterator[None]:
    """Tell a platform that lacks the route apart from one that does not hold `run`: both answer 404."""
    try:
        yield
    except PlatformError as exc:
        if exc.http_status != HTTPStatus.NOT_FOUND:
            raise
        client.get_submission(run)
        raise _not_available(what, does_not) from exc


def _write(document: str, target: Path, what: str) -> None:
    """Write `document` to `target`, make its directory, and print `what` it holds."""
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(document, encoding='utf-8')
    except OSError as exc:
        raise CommandFailed(f'{target}: {exc.strerror}', Fault.USAGE) from exc
    print(f'{target}: {what}')


@cfn.config()
def report(
    id: str,
    version: object = None,
    output: object = None,
    interim: bool = False,
    platform_url: str | None = None,
    json: bool = False,
):
    """List the delivered reports of a run, oldest first, each with what it changed.

    `--output=<file>` writes the HTML document of the latest report, or of the one that `--version=<report id>`
    names. With `--interim` it writes the report of a rig plan from the results that the plan has now. `--json` prints
    the list as JSON.
    """
    run = parse_id(id, SubmissionId)
    named = _named_version(version)
    if output is True:
        raise CommandFailed('--output names a file: pass --output=<file>', Fault.USAGE)
    target = Path(str(output)).expanduser() if output is not None else None
    if target is None and version is not None:
        raise CommandFailed('--version names the report that --output writes: pass --output=<file>', Fault.USAGE)
    if interim and version is not None:
        raise CommandFailed('--interim takes no --version', Fault.USAGE)
    if interim and target is None:
        raise CommandFailed('--interim needs --output=<file>', Fault.USAGE)
    with gateway(platform_url, refusal_as_json=json) as client:
        if interim and target is not None:
            with _needs_route(client, run, 'report', 'serve an interim report'):
                document = client.get_interim_report(run)
            _write(document, target, 'interim report')
            return
        versions = _row_of(client, run).report_versions
        if target is not None:
            picked = _pick(versions, named)
            missing = ('report', 'serve the document of this report')
            if picked.id is None:
                raise _not_available(*missing)
            with _needs_route(client, run, *missing):
                document = client.get_report(run, picked.id)
            _write(document, target, f'report {picked.id}')
            return
    if json:
        print(TypeAdapter(list[ReportVersion]).dump_json(versions, indent=2).decode())
        return
    if not versions:
        print('no delivered report')
    for each in versions:
        name = f' {each.id}' if each.id is not None else ''
        print(f'report{name} {each.delivered_at:%Y-%m-%d %H:%M}{" current" if each.current else ""}')
        for detail in (each.console_url, each.what_changed):
            if detail is not None:
                print(f'  {detail}')


def _episodes_of(client: PlatformClient, run: SubmissionId) -> SubmissionEpisodesResponse:
    with _needs_route(client, run, 'episodes', 'list the episodes of a run'):
        return client.list_episodes(run)


@cfn.config()
def episodes(id: str, platform_url: str | None = None, json: bool = False):
    """List every episode of a run: its number, task, endpoint, outcome, duration and console address.

    `no-result` marks an episode that did not run, or whose attempt does not count. `--json` prints the answer of the
    platform, which also holds the link to each public replay.
    """
    run = parse_id(id, SubmissionId)
    with gateway(platform_url, refusal_as_json=json) as client:
        answer = _episodes_of(client, run)
    if json:
        print(answer.model_dump_json(indent=2))
        return
    if not answer.episodes:
        print('no episodes')
    for each in answer.episodes:
        parts = [
            f'episode {each.number}',
            each.eval,
            each.task,
            each.endpoint,
            each.outcome or 'no-result',
            f'{each.duration_s:.1f}s' if each.duration_s is not None else None,
            each.console_url,
        ]
        print(' '.join(part for part in parts if part is not None))


def _pick_episode(listed: list[SubmissionEpisode], number: int, named: EvalRef | None) -> SubmissionEpisode:
    """The episode `number` of the eval `named`, or of the run where it has one eval."""
    found = [each for each in listed if each.number == number and named in (None, each.eval)]
    if not found:
        of_eval = f' of {named}' if named is not None else ''
        raise CommandFailed(
            f'this run has no episode {number}{of_eval}: `positronic eval episodes` lists them', Fault.CALLER
        )
    if len(found) > 1:
        evals = ', '.join(str(each.eval) for each in found)
        raise CommandFailed(
            f'{len(found)} evals of this run have an episode {number}: pass --eval, one of {evals}', Fault.USAGE
        )
    return found[0]


@cfn.config()
def open_page(
    id: str, report: object = None, episode: object = None, eval: object = None, platform_url: str | None = None
):
    """Print the console address of a run, and open it in the browser. The console asks for a sign-in.

    `--report` opens the latest report, and `--report=<report id>` the one that it names. `--episode=<number>` opens
    one episode, and `--eval` names its eval where the run has several.
    """
    run = parse_id(id, SubmissionId)
    named = _named_version(report)
    number = parse_count(episode, '--episode') if episode is not None else None
    if eval is not None and not isinstance(eval, str):
        raise CommandFailed(f'{eval!r} is no eval name: pass --eval=<eval>', Fault.USAGE)
    with refusing_bad_input():
        named_eval = EvalRef(eval) if eval is not None else None
    if report is not None and episode is not None:
        raise CommandFailed('--report and --episode each name one page: pass one of them', Fault.USAGE)
    if eval is not None and episode is None:
        raise CommandFailed('--eval names the eval of an episode: pass --episode=<number>', Fault.USAGE)
    with gateway(platform_url) as client:
        if number is not None:
            page = _pick_episode(_episodes_of(client, run).episodes, number, named_eval)
        elif report is not None:
            page = _pick(_row_of(client, run).report_versions, named)
        else:
            page = _row_of(client, run)
    if page.console_url is None:
        raise _not_available('address', 'give a console address for this page')
    print(page.console_url)
    if not webbrowser.open(page.console_url):
        print('no browser opened: open the address yourself', file=sys.stderr)
