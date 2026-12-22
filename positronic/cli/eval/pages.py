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


def _document(client: PlatformClient, run: SubmissionId, version: ReportVersion) -> str:
    """The HTML of `version`, a report that the platform lists for `run`."""
    missing = ('report', 'serve the document of this report')
    if version.id is None:
        raise _not_available(*missing)
    with _needs_route(client, run, *missing):
        return client.get_report(run, version.id)


def _write(document: str, target: Path, what: str) -> None:
    """Write `document` to `target`, make its directory, and print `what` it holds."""
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(document, encoding='utf-8')
    except OSError as exc:
        raise CommandFailed(f'{target}: {exc.strerror}', Fault.USAGE) from exc
    print(f'{target}: {what}')


def _version_lines(version: ReportVersion) -> list[str]:
    named = f' {version.id}' if version.id is not None else ''
    current = ' current' if version.current else ''
    details = [detail for detail in (version.console_url, version.what_changed) if detail is not None]
    return [f'report{named} {version.delivered_at:%Y-%m-%d %H:%M}{current}', *(f'  {detail}' for detail in details)]


@cfn.config()
def report(
    id: str,
    version: object = None,
    output: str | None = None,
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
            _write(_document(client, run, picked), target, f'report {picked.id}')
            return
    if json:
        print(TypeAdapter(list[ReportVersion]).dump_json(versions, indent=2).decode())
        return
    lines = [line for each in versions for line in _version_lines(each)]
    print('\n'.join(lines or ['no delivered report']))


def _episodes_of(client: PlatformClient, run: SubmissionId) -> SubmissionEpisodesResponse:
    with _needs_route(client, run, 'episodes', 'list the episodes of a run'):
        return client.list_episodes(run)


def _episode_line(episode: SubmissionEpisode) -> str:
    parts = [
        f'episode {episode.number}',
        episode.eval,
        episode.task,
        episode.endpoint,
        episode.outcome or 'no-result',
        f'{episode.duration_s:.1f}s' if episode.duration_s is not None else None,
        episode.console_url,
    ]
    return ' '.join(part for part in parts if part is not None)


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
    print('\n'.join([_episode_line(each) for each in answer.episodes] or ['no episodes']))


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
    id: str, report: object = None, episode: int | None = None, eval: str | None = None, platform_url: str | None = None
):
    """Print the console address of a run, and open it in the browser. The console asks for a sign-in.

    `--report` opens the latest report, and `--report=<report id>` the one that it names. `--episode=<number>` opens
    one episode, and `--eval` names its eval where the run has several.
    """
    run = parse_id(id, SubmissionId)
    named = _named_version(report)
    if report is not None and episode is not None:
        raise CommandFailed('--report and --episode each name one page: pass one of them', Fault.USAGE)
    if eval is not None and episode is None:
        raise CommandFailed('--eval names the eval of an episode: pass --episode=<number>', Fault.USAGE)
    with gateway(platform_url) as client:
        if episode is not None:
            eval_ref = EvalRef(eval) if eval is not None else None
            page = _pick_episode(_episodes_of(client, run).episodes, episode, eval_ref)
        elif report is not None:
            page = _pick(_row_of(client, run).report_versions, named)
        else:
            page = _row_of(client, run)
    if page.console_url is None:
        raise _not_available('address', 'give a console address for this page')
    print(page.console_url)
    if not webbrowser.open(page.console_url):
        print('no browser opened: open the address yourself', file=sys.stderr)
