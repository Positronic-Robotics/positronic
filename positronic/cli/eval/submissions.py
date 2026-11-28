"""`positronic eval status|list|cancel|catalog|download` — what the runs you sent to the platform are doing."""

import sys
from pathlib import Path, PurePosixPath

import configuronic as cfn
import httpx
from platform_client.catalog import EvalListResponse, TaskListResponse, TaskSummary
from platform_client.client import DEFAULT_TIMEOUT_S, PlatformClient
from platform_client.enums import ErrorCode
from platform_client.errors import PlatformError
from platform_client.ids import SubmissionId
from platform_client.requests import CancelRequest
from platform_client.responses import (
    EVAL_FIELD,
    EVALS_FIELD,
    ID_FIELD,
    STATUS_FIELD,
    ArtifactEntry,
    SubmissionListResponse,
    SubmissionListRow,
    SubmissionView,
)
from positronic_evals.evals import EvalRef

from positronic.cli.account.gateway import CommandFailed, Fault, gateway, parse_id, refusing_bad_input

# What `status` prints on its header line, so the body below it does not repeat them. Field names
# rather than literals, so a model rename cannot leave this excluding a field that no longer exists.
_HEADER_FIELDS = frozenset({ID_FIELD, STATUS_FIELD})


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
    fields = view.model_dump(mode='json', exclude=set(_HEADER_FIELDS) | ({EVALS_FIELD} if one_eval else set()))
    if one_eval:
        fields |= view.evals[0].model_dump(mode='json', exclude={EVAL_FIELD, STATUS_FIELD})
    for name, value in fields.items():
        print(f'  {name}: {value}')


def _every_submission(client: PlatformClient) -> list[SubmissionListRow]:
    """Every page of `submissions.list`, oldest first."""
    rows: list[SubmissionListRow] = []
    cursor: SubmissionId | None = None
    while True:
        page = client.list_submissions(after=cursor)
        rows += page.submissions
        if page.next is None:
            return rows
        cursor = page.next


@cfn.config()
def list_submissions(platform_url: str | None = None, json: bool = False):
    """List the runs this API key can see, oldest first. `--json` prints every page as one JSON page."""
    with gateway(platform_url, refusal_as_json=json) as client:
        rows = _every_submission(client)
    if json:
        print(SubmissionListResponse(submissions=rows).model_dump_json(indent=2))
        return
    for row in rows:
        named = f' {row.eval}' if row.eval else ''
        alias = f' {row.alias}' if row.alias else ''
        # A run the platform executes itself reports no episode count, so the tail is the rig's.
        episodes = f' {row.episodes.done}/{row.episodes.total} episodes' if row.episodes.total else ''
        print(f'submission {row.id} {row.received_at:%Y-%m-%d %H:%M} {row.status.name}{named}{alias}{episodes}')


@cfn.config()
def cancel(id: str, platform_url: str | None = None):
    """Cancel a run that has not reached a terminal status."""
    with refusing_bad_input():
        request = CancelRequest(id=parse_id(id, SubmissionId))
    with gateway(platform_url) as client:
        result = client.cancel_submission(request)
    print(f'{result.status.name}, quota {"refunded" if result.refunded else "charged"}')


class CatalogView(EvalListResponse):
    """What `catalog --json` prints: the evals, and the tasks, or null where the key may compose no plan."""

    tasks: list[TaskSummary] | None


def _tasks_or_none(client: PlatformClient) -> TaskListResponse | None:
    """`catalog.tasks`, or None where the key belongs to no organization. The refusal goes to stderr."""
    try:
        return client.catalog_tasks()
    except PlatformError as exc:
        if exc.code is not ErrorCode.forbidden:
            raise
        print(f'tasks: {exc.code.name}: {exc.message}', file=sys.stderr)
        return None


@cfn.config()
def catalog(platform_url: str | None = None, json: bool = False):
    """Print what this key may name: the evals a plan names, and the tasks a plan composes.

    A key in no organization composes no plan, so `catalog.tasks` refuses it; the evals print, and
    the refusal goes to stderr. Both print as JSON. `--json` prints them as one `CatalogView`, and a
    refusal of the evals as JSON too.
    """
    with gateway(platform_url, refusal_as_json=json) as client:
        evals = client.catalog_evals()
        tasks = _tasks_or_none(client)
    if json:
        view = CatalogView(evals=evals.evals, tasks=None if tasks is None else tasks.tasks)
        print(view.model_dump_json(indent=2))
        return
    print(evals.model_dump_json(indent=2))
    if tasks is not None:
        print(tasks.model_dump_json(indent=2))


def _stream(files: httpx.Client, entry: ArtifactEntry, partial: Path) -> None:
    """Write the body that the signed URL of `entry` answers to `partial`. No message names the URL: it is a
    credential for its file."""
    with files.stream('GET', entry.url) as response:
        if response.is_error:
            raise CommandFailed(
                f'{entry.key}: the store answered HTTP {response.status_code}; run the command again for new links',
                Fault.PLATFORM,
            )
        with partial.open('wb') as out:
            for chunk in response.iter_bytes():
                out.write(chunk)


def _fetch(files: httpx.Client, entry: ArtifactEntry, target: Path) -> None:
    """Write the file of `entry` to `target`, and refuse a file that is not of the listed size."""
    target.parent.mkdir(parents=True, exist_ok=True)
    # A file that stops part way stays under this name, so a later run does not take it as complete.
    partial = target.with_name(f'{target.name}.part')
    try:
        _stream(files, entry, partial)
    except httpx.TransportError as exc:
        raise CommandFailed(f'{entry.key}: the store did not answer: {type(exc).__name__}', Fault.PLATFORM) from exc
    got = partial.stat().st_size
    if got != entry.size:
        raise CommandFailed(f'{entry.key}: the store sent {got} of {entry.size} bytes', Fault.PLATFORM)
    partial.replace(target)


def _local_path(directory: Path, key: str) -> Path:
    """Where the file that `key` names goes under `directory`."""
    path = PurePosixPath(key)
    if path.is_absolute() or '..' in path.parts:
        raise CommandFailed(f'the platform named a file outside the run: {key!r}', Fault.PLATFORM)
    return directory.joinpath(*path.parts)


def _download_eval(
    client: PlatformClient, files: httpx.Client, run: SubmissionId, eval: EvalRef | None, directory: Path
) -> None:
    """Every page of `list_artifacts` for one eval of `run`, each file written under `directory`. A file that is
    already there with its listed size is kept.

    A page is fetched only when the files of the page before it are written: its signed URLs expire.
    """
    fetched = kept = 0
    cursor: str | None = None
    while True:
        page = client.list_artifacts(run, eval=eval, after=cursor)
        for entry in page.artifacts:
            target = _local_path(directory, entry.key)
            if target.is_file() and target.stat().st_size == entry.size:
                kept += 1
                continue
            _fetch(files, entry, target)
            fetched += 1
        if page.next is None:
            break
        cursor = page.next
    print(f'{directory}: {fetched} downloaded, {kept} already there')


def _eval_directory(root: Path, eval: EvalRef | None) -> Path:
    """The directory under `root` that holds the files of `eval`, one eval of a submission of several."""
    if eval is None or PurePosixPath(eval).parts != (eval,) or eval == '..':
        raise CommandFailed(f'the platform named an eval that is not a directory name: {eval!r}', Fault.PLATFORM)
    return root / eval


def _evals_to_download(
    client: PlatformClient, run: SubmissionId, eval: EvalRef | None, root: Path
) -> list[tuple[EvalRef | None, Path]]:
    """Each eval to download, and its directory. A submission of several evals gives each eval a directory."""
    if eval is not None:
        return [(eval, root)]
    evals = client.get_submission(run).evals
    if len(evals) == 1:
        return [(None, root)]
    return [(entry.eval, _eval_directory(root, entry.eval)) for entry in evals]


@cfn.config()
def download(id: str, output_dir: str, eval: str | None = None, platform_url: str | None = None):
    """Download each file that a finished run stored into `output_dir`, at the path of its key.

    A submission of several evals puts the files of each eval in `output_dir/<eval>`. `--eval` downloads the
    files of one eval into `output_dir`. A file that is already there with its listed size is not downloaded again.
    """
    run = parse_id(id, SubmissionId)
    with refusing_bad_input():
        named = None if eval is None else EvalRef(eval)
    root = Path(output_dir).expanduser()
    with gateway(platform_url) as client, httpx.Client(timeout=DEFAULT_TIMEOUT_S) as files:
        for each, directory in _evals_to_download(client, run, named, root):
            _download_eval(client, files, run, each, directory)
