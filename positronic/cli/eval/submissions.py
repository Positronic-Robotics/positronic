"""`positronic eval status|list|cancel|station|catalog|download` — what the runs you sent to the platform are doing."""

import sys
from collections.abc import Callable
from http import HTTPStatus
from pathlib import Path
from typing import TypeVar

import configuronic as cfn
import httpx
from platform_client.catalog import EmbodimentListResponse, EmbodimentSummary, EvalListResponse, TaskSummary
from platform_client.client import DEFAULT_TIMEOUT_S, PlatformClient
from platform_client.enums import ErrorCode, ListOrder, StationName
from platform_client.errors import PlatformError
from platform_client.ids import SubmissionId
from platform_client.requests import CancelRequest, SubmissionListQuery
from platform_client.responses import (
    EVAL_FIELD,
    EVALS_FIELD,
    ID_FIELD,
    OUTCOME_FIELD,
    REPLAY_FIELD,
    REPORT_FIELD,
    STATUS_FIELD,
    SUMMARY_FIELD,
    ArtifactEntry,
    Change,
    EndpointOutcome,
    EvalView,
    FinishedSubmissionView,
    Phase,
    SubmissionListResponse,
    SubmissionListRow,
    SubmissionView,
    Success,
)
from positronic_evals.evals import EvalRef
from pydantic import BaseModel, ValidationError

from positronic.cli.account.coupons import credits_text
from positronic.cli.account.gateway import (
    CommandFailed,
    Fault,
    gateway,
    is_newest_first,
    needs_route,
    not_available,
    one_line,
    parse_id,
    parse_order,
    refusing_bad_input,
)

# What `status` prints on its header line, so the body below it does not repeat them. Field names
# rather than literals, so a model rename cannot leave this excluding a field that no longer exists.
_HEADER_FIELDS = frozenset({ID_FIELD, STATUS_FIELD})
# The fields of a view that `status` prints as plain lines below the others.
_PLAIN_LINE_FIELDS = frozenset({OUTCOME_FIELD, REPORT_FIELD, REPLAY_FIELD, SUMMARY_FIELD})


def _outcome_line(entry: EndpointOutcome) -> str:
    """What one endpoint recorded: its items where its episodes have an item count, then its episodes."""
    has_items = entry.items_succeeded is not None
    items = f'{entry.items_succeeded} of {entry.items_total} items succeeded, ' if has_items else ''
    return (
        f'{entry.endpoint}: {items}{entry.succeeded} of {entry.judged} judged episodes succeeded, '
        f'{entry.kept} episodes kept'
    )


def _finished_lines(view: FinishedSubmissionView) -> list[str]:
    """The outcome of each endpoint, then the report and the replay page."""
    lines = [_outcome_line(entry) for entry in view.outcome.endpoints] if view.outcome is not None else []
    if view.report is not None:
        lines.append(f'Report: {view.report.url}')
    if view.replay is not None:
        lines.append(f'Replay: {view.replay.url}')
    return lines


def _success_text(success: Success) -> str:
    """`3/4 succeeded (75%)`, and `so far` while more verdicts can come."""
    rate = '' if success.rate is None else f' ({success.rate:.0%})'
    return f'{success.succeeded}/{success.judged} succeeded{rate}{" so far" if success.provisional else ""}'


def _change_text(change: Change) -> str:
    """`+8.5 points against <alias>`, or against the id of a plan with no alias."""
    return f'{change.points:+.1f} points against {change.alias or change.reference}'


def _phase_text(phase: Phase) -> str:
    """`queued, 3 in the queue`, or `awaiting_labels, 4 episodes wait for a label`."""
    place = f', {phase.queue_position} in the queue' if phase.queue_position is not None else ''
    labels = f', {phase.awaiting_label} episodes wait for a label' if phase.awaiting_label is not None else ''
    return f'{phase.name}{place}{labels}'


def _summary_lines(row: SubmissionListRow) -> list[str]:
    """What `row` says of a run and its view does not, where the platform gives it."""
    phase = [] if row.phase is None else [f'Phase: {_phase_text(row.phase)}']
    filed_by = [] if row.filed_by is None else [f'Filed by: {row.filed_by}']
    credit = []
    if (charge := row.charge) is not None:
        credit = [f'Credits: {credits_text(charge.charged_units)} charged, {credits_text(charge.held_units)} on hold']
    success = [] if row.success is None else [f'Success: {_success_text(row.success)}']
    change = [] if row.change is None else [f'Change: {_change_text(row.change)}']
    console = [] if row.console_url is None else [f'Console: {row.console_url}']
    return phase + filed_by + success + change + credit + console


@cfn.config()
def status(id: str, platform_url: str | None = None, json: bool = False):
    """Report what one run is doing, and what it produced once it is done. `--json` prints the view as JSON."""
    with gateway(platform_url, refusal_as_json=json) as client:
        view: SubmissionView = client.get_submission(parse_id(id, SubmissionId))
    if json:
        print(view.model_dump_json(indent=2))
        return
    print(f'submission {view.id} {view.status.name}')
    # A submission of one eval prints the fields of that eval in place of a list of one.
    one_eval = len(view.evals) == 1
    excluded = _HEADER_FIELDS | _PLAIN_LINE_FIELDS | ({EVALS_FIELD} if one_eval else set())
    fields = view.model_dump(mode='json', exclude=set(excluded))
    if one_eval:
        fields |= view.evals[0].model_dump(mode='json', exclude={EVAL_FIELD, STATUS_FIELD})
    for name, value in fields.items():
        print(f'  {name}: {value}')
    for line in [] if view.summary is None else _summary_lines(view.summary):
        print(f'  {line}')
    if isinstance(view, FinishedSubmissionView):
        for line in _finished_lines(view):
            print(f'  {line}')


def _every_submission(client: PlatformClient, query: SubmissionListQuery) -> list[SubmissionListRow]:
    """Every run that `query` keeps, in its order. A platform that ignores a filter or the order is refused."""
    rows: list[SubmissionListRow] = []
    cursor: SubmissionId | None = None
    while True:
        page = client.list_submissions(
            after=cursor, order=query.order, search=query.search, status=query.status, kind=query.kind
        )
        if any(
            (query.status is not None and row.status not in query.status)
            or (query.kind is not None and row.kind is not query.kind)
            for row in page.submissions
        ):
            raise not_available('filter', 'filter the list of runs')
        rows += page.submissions
        if page.next is None:
            break
        cursor = page.next
    if query.order is ListOrder.newest_first and not is_newest_first(row.received_at for row in rows):
        raise not_available('order', 'list the newest run first')
    return rows


@cfn.config()
def list_submissions(
    search: object = None,
    status: object = None,
    kind: object = None,
    newest_first: object = False,
    platform_url: str | None = None,
    json: bool = False,
):
    """List the runs this API key can see, oldest first. `--json` prints every page as one JSON page.

    `--search` keeps the runs whose eval or alias holds the text, `--status=running,blocked` the runs of these
    statuses, and `--kind=sim|rig` the runs of a simulator or of a rig. `--newest-first` turns the order around.
    """
    if search is not None and not isinstance(search, str):
        raise CommandFailed(f'the search is text; quote it: --search=\'"{search}"\'', Fault.USAGE)
    # The CLI reads `a,b` as a tuple.
    statuses = status.split(',') if isinstance(status, str) else status
    asked = {'order': parse_order(newest_first), 'search': search, 'status': statuses, 'kind': kind}
    try:
        query = SubmissionListQuery.model_validate(asked)
    except ValidationError as exc:
        raise CommandFailed(one_line(exc), Fault.USAGE) from exc
    with gateway(platform_url, refusal_as_json=json) as client:
        rows = _every_submission(client, query)
    # A note and no refusal: the platform owns what a search compares.
    if search is not None and any(search.lower() not in f'{row.eval or ""}\n{row.alias or ""}'.lower() for row in rows):
        print('some runs do not show the text: a platform that is too old to search lists each run', file=sys.stderr)
    if json:
        print(SubmissionListResponse(submissions=rows).model_dump_json(indent=2))
        return
    for row in rows:
        named = f' {row.eval}' if row.eval else ''
        alias = f' {row.alias}' if row.alias else ''
        # A run the platform executes itself reports no episode count, so the tail is the rig's.
        episodes = f' {row.episodes.done}/{row.episodes.total} episodes' if row.episodes.total else ''
        success = f' {_success_text(row.success)}' if row.success is not None else ''
        change = f', {_change_text(row.change)}' if row.change is not None else ''
        console = f' {row.console_url}' if row.console_url is not None else ''
        print(
            f'submission {row.id} {row.received_at:%Y-%m-%d %H:%M} {row.status.name}{named}{alias}{episodes}'
            f'{success}{change}{console}'
        )


@cfn.config()
def cancel(id: str, platform_url: str | None = None):
    """Cancel a run that has not reached a terminal status."""
    with refusing_bad_input():
        request = CancelRequest(id=parse_id(id, SubmissionId))
    with gateway(platform_url) as client:
        result = client.cancel_submission(request)
    print(f'{result.status.name}, quota {"refunded" if result.refunded else "charged"}')


@cfn.config()
def set_station(id: str, station: object, platform_url: str | None = None, json: bool = False):
    """Set the station, one robot, that runs the rest of a rig plan. `positronic eval catalog` lists the stations.

    The recorded episodes stay, so a plan can have episodes from two stations. While the station is paused, the plan
    waits. A station that you name gives the plan no priority. `--json` prints the answer as JSON.
    """
    run = parse_id(id, SubmissionId)
    if not isinstance(station, str):
        raise CommandFailed(f'{station!r} is no station name: pass --station=<station>', Fault.USAGE)
    with refusing_bad_input():
        named = StationName(station)
    with gateway(platform_url, refusal_as_json=json) as client:
        with needs_route('station', 'change the station of a run', read_subject=lambda: client.get_submission(run)):
            answer = client.set_station(run, named)
    print(answer.model_dump_json(indent=2) if json else f'submission {answer.id} station {answer.station}')


class CatalogView(EvalListResponse):
    """What `catalog --json` prints: the evals, the tasks and the embodiments.

    The tasks and the embodiments are null where the key may compose no plan. The embodiments are also null
    where the platform does not list them.
    """

    tasks: list[TaskSummary] | None
    embodiments: list[EmbodimentSummary] | None


Answer = TypeVar('Answer', bound=BaseModel)


def _unless_forbidden(name: str, read: Callable[[], Answer]) -> Answer | None:
    """What `read` answers, or None where the key belongs to no organization. The refusal goes to stderr."""
    try:
        return read()
    except PlatformError as exc:
        if exc.code is not ErrorCode.forbidden:
            raise
        print(f'{name}: {exc.code.name}: {exc.message}', file=sys.stderr)
        return None


def _embodiments_or_none(client: PlatformClient) -> EmbodimentListResponse | None:
    """`catalog.embodiments`, or None where the platform has no such route or the key belongs to no organization."""
    try:
        return _unless_forbidden('embodiments', client.catalog_embodiments)
    except PlatformError as exc:
        if exc.http_status != HTTPStatus.NOT_FOUND:
            raise
        print('embodiments: not available: this platform does not list them', file=sys.stderr)
        return None


@cfn.config()
def catalog(platform_url: str | None = None, json: bool = False):
    """Print what this key may name: the evals a plan names, the tasks it composes, and the real robots it runs on.

    Each real robot lists the stations that a plan of this key can name. A key in no organization composes no plan, so
    the platform refuses it the tasks and the embodiments. The evals print, and each refusal goes to stderr. Where the
    platform does not list the embodiments or their stations, one line on stderr says so. Each list prints as JSON.
    `--json` prints them as one `CatalogView`, and a refusal of the evals as JSON too.
    """
    with gateway(platform_url, refusal_as_json=json) as client:
        evals = client.catalog_evals()
        tasks = _unless_forbidden('tasks', client.catalog_tasks)
        embodiments = _embodiments_or_none(client)
    if embodiments is not None and any(robot.stations is None for robot in embodiments.embodiments):
        print('stations: not available: this platform does not list them', file=sys.stderr)
    if json:
        view = CatalogView(
            evals=evals.evals,
            tasks=None if tasks is None else tasks.tasks,
            embodiments=None if embodiments is None else embodiments.embodiments,
        )
        print(view.model_dump_json(indent=2))
        return
    print(evals.model_dump_json(indent=2))
    if tasks is not None:
        print(tasks.model_dump_json(indent=2))
    if embodiments is not None:
        print(embodiments.model_dump_json(indent=2))


def _stream(files: httpx.Client, entry: ArtifactEntry, partial: Path) -> None:
    """Write the body that the signed URL of `entry` answers to `partial`. No message names the URL: it is a
    credential for its file."""
    with files.stream('GET', entry.url) as response:
        if not response.is_success:
            raise CommandFailed(
                f'{entry.key}: the store answered HTTP {response.status_code}; run the command again for new links',
                Fault.PLATFORM,
            )
        with partial.open('wb') as out:
            for chunk in response.iter_bytes():
                out.write(chunk)


def _partial_of(target: Path) -> Path:
    """The path that the file `target` is written at until it is complete, with no file or link at it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    # A file that stops part way stays under this name, so a later run does not take it as complete.
    partial = target.with_name(f'{target.name}.part')
    # A link at this name would take the write out of the directory.
    partial.unlink(missing_ok=True)
    return partial


def _fetch(files: httpx.Client, entry: ArtifactEntry, target: Path) -> None:
    """Write the file of `entry` to `target`, and refuse a file that is not of the listed size."""
    partial = _partial_of(target)
    try:
        _stream(files, entry, partial)
    except httpx.TransportError as exc:
        raise CommandFailed(f'{entry.key}: the store did not answer: {type(exc).__name__}', Fault.PLATFORM) from exc
    got = partial.stat().st_size
    if got != entry.size:
        raise CommandFailed(f'{entry.key}: the store sent {got} of {entry.size} bytes', Fault.PLATFORM)
    partial.replace(target)


def _place_under(base: Path, name: str) -> Path:
    """The resolved path that `name` from the platform gives under `base`, a resolved directory. A path that is
    `base` itself or is not under it is refused, also where a link leads it out."""
    place = (base / name).resolve()
    if place == base or not place.is_relative_to(base):
        raise CommandFailed(f'the platform named {name!r}, which is not a path under {base}', Fault.PLATFORM)
    return place


def _download_eval(
    client: PlatformClient,
    files: httpx.Client,
    run: SubmissionId,
    eval: EvalRef | None,
    directory: Path,
    *,
    partial: bool,
) -> None:
    """Every page of `list_artifacts` for one eval of `run`, each file written under `directory`. A file that is
    already there with its listed size is kept. With `partial`, a rig plan that runs gives its recordings so far.

    A page is fetched only when the files of the page before it are written: its signed URLs expire.
    """
    fetched = kept = 0
    complete = True
    cursor: str | None = None
    while True:
        page = client.list_artifacts(run, eval=eval, after=cursor, partial=partial)
        complete = complete and page.complete
        for entry in page.artifacts:
            target = _place_under(directory, entry.key)
            if target.is_file() and target.stat().st_size == entry.size:
                kept += 1
                continue
            _fetch(files, entry, target)
            fetched += 1
        if page.next is None:
            break
        cursor = page.next
    print(f'{directory}: {fetched} downloaded, {kept} already there')
    if not complete:
        print('These files are not complete: the run had not finished. Run the command again to get the rest.')


def _evals_to_download(evals: list[EvalView], eval: EvalRef | None, root: Path) -> list[tuple[EvalRef | None, Path]]:
    """Each eval to download, and its directory. A submission of several evals gives each eval a directory."""
    if eval is not None:
        return [(eval, root)]
    if len(evals) == 1:
        return [(None, root)]
    # A submission of several evals names each of them: an absent name places the files at `root`, and is refused.
    return [(entry.eval, _place_under(root, entry.eval or '')) for entry in evals]


# The file in the output directory that links the pages of the run.
LINKS_FILE = 'links.md'


def _write_links(view: SubmissionView, root: Path) -> None:
    """List each page that the platform gives for the run in `root/LINKS_FILE`. A run with no page writes no file."""
    pages = {'Replay': view.replay, 'Report': view.report} if isinstance(view, FinishedSubmissionView) else {}
    given = {name: page for name, page in pages.items() if page is not None}
    if not given:
        return
    items = [
        f'- [{name}]({page.url})' + ('' if page.expires_at is None else f' (expires {page.expires_at.isoformat()})')
        for name, page in given.items()
    ]
    target = root / LINKS_FILE
    partial = _partial_of(target)
    partial.write_text('\n'.join([f'# Submission {view.id}', '', *items, '']))
    partial.replace(target)
    print(f'{target}: {", ".join(given)}')


@cfn.config()
def download(id: str, output_dir: str, eval: str | None = None, partial: bool = False, platform_url: str | None = None):
    """Download each file that a finished run stored into `output_dir`, at the path of its key.

    A submission of several evals puts the files of each eval in `output_dir/<eval>`. `--eval` downloads the
    files of one eval into `output_dir`. A file that is already there with its listed size is not downloaded again.
    `--partial` also downloads a rig plan that runs, or that waits for its labels: its recordings so far.
    Where the platform gives the run a replay or a report page, `output_dir/links.md` links each of them.
    """
    run = parse_id(id, SubmissionId)
    # The CLI reads a value such as `1` as a number, and a directory or an eval can have that name.
    with refusing_bad_input():
        named = None if eval is None else EvalRef(str(eval))
    root = Path(str(output_dir)).expanduser().resolve()
    with gateway(platform_url) as client, httpx.Client(timeout=DEFAULT_TIMEOUT_S) as files:
        view = client.get_submission(run)
        _write_links(view, root)
        for each, directory in _evals_to_download(view.evals, named, root):
            _download_eval(client, files, run, each, directory, partial=partial)
