"""`positronic eval share create|list|revoke` — links that open a page of a run for a person with no account."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from http import HTTPStatus

import configuronic as cfn
import httpx
from platform_client.client import PlatformClient
from platform_client.enums import ShareKind, ShareState
from platform_client.errors import PlatformError
from platform_client.eval_plan import REVEAL_SECRETS
from platform_client.ids import ShareId, SubmissionId, TransactionKey
from platform_client.requests import ShareCreateRequest, new_transaction_key
from platform_client.shares import ShareView
from positronic_evals.slug import slug_of
from pydantic import BaseModel

from positronic.cli.account.gateway import (
    CommandFailed,
    Fault,
    gateway,
    needs_route,
    not_available,
    parse_count,
    parse_id,
)
from positronic.cli.eval.pages import named_eval, named_version, pick_version, row_of


@contextmanager
def _share_route(client: PlatformClient, *, not_found: str, unconfirmed: str | None = None) -> Iterator[None]:
    """Print what to do about a refusal on stderr, before the refusal. An older platform answers the 404 of an unknown
    id, so a list of the links tells the two apart."""
    try:
        yield
    except (PlatformError, httpx.TransportError) as exc:
        status = exc.http_status if isinstance(exc, PlatformError) else None
        if status == HTTPStatus.NOT_FOUND:
            with needs_route('share', 'make share links'):
                client.list_shares(limit=1)
            print(not_found, file=sys.stderr)
        elif unconfirmed is not None and (status is None or status >= HTTPStatus.INTERNAL_SERVER_ERROR):
            print(unconfirmed, file=sys.stderr)
        raise


def _print_json(answer: BaseModel) -> None:
    """Print `answer` with each link in plain text."""
    print(answer.model_dump_json(indent=2, context={REVEAL_SECRETS: True}))


def _print_share(share: ShareView) -> None:
    """The line of one link, and its address where it opens."""
    rebuilding = ' (its replay is being built again)' if share.is_rebuilding else ''
    parts = [f'share {share.id.to_str()} {slug_of(share.state)}{rebuilding}: {slug_of(share.kind)}']
    parts += [str(part) for part in (share.report_version, share.episode) if part is not None]
    parts += [f'of {share.eval}'] if share.eval is not None else []
    maker = share.created_by_name or f'user {share.created_by.to_str()}'
    print(f'{" ".join(parts)} of run {share.submission_id.to_str()}, by {maker}, ends {share.ends_at:%Y-%m-%d %H:%M}')
    if share.url is not None:
        print(f'  {share.url.get_secret_value()}')


def _kind_of(report: object, replay: object, episode: object) -> ShareKind:
    """The kind of the one page that the flags name."""
    if not isinstance(replay, bool):
        raise CommandFailed(f'--replay takes no value, not {replay!r}', Fault.USAGE)
    flags = {ShareKind.report: report is not None, ShareKind.replay: replay, ShareKind.episode: episode is not None}
    kinds = [kind for kind, given in flags.items() if given]
    if len(kinds) != 1:
        raise CommandFailed('a link opens one page: pass one of --report, --replay and --episode=<number>', Fault.USAGE)
    return kinds[0]


def _end_of(token: object) -> datetime | None:
    """The time that `--ends-at` names. A time with no offset is in UTC, as each time that a command prints."""
    if token is None:
        return None
    try:
        end = datetime.fromisoformat(token) if isinstance(token, str) else None
    except ValueError:
        end = None
    if end is None:
        raise CommandFailed(f'--ends-at is a date or a time, as 2026-03-18T12:00, not {token!r}', Fault.USAGE)
    return end if end.tzinfo is not None else end.replace(tzinfo=UTC)


@cfn.config()
def create(
    id: str,
    report: object = None,
    replay: object = False,
    episode: object = None,
    eval: object = None,
    ends_at: object = None,
    transaction_key: object = None,
    platform_url: str | None = None,
    json: bool = False,
):
    """Make a link that opens one page of a run for each person who holds the link, until its end.

    `--report` shares the latest report, and `--report=<report id>` the one that it names. `--replay` shares the
    private replay of the run, and `--episode=<number>` one episode of it. `--eval` names the eval where the run has
    several. `--ends-at` is a date or a time in UTC. `--transaction-key` repeats an earlier call.
    """
    run = parse_id(id, SubmissionId)
    kind = _kind_of(report, replay, episode)
    named = named_version(report) if kind is ShareKind.report else None
    number = parse_count(episode, '--episode') if episode is not None else None
    of_eval = named_eval(eval)
    if of_eval is not None and kind is ShareKind.report:
        raise CommandFailed('--eval goes with --replay or --episode', Fault.USAGE)
    end = _end_of(ends_at)
    if transaction_key is not None and not (isinstance(transaction_key, str) and transaction_key):
        raise CommandFailed(f'--transaction-key is text, not {transaction_key!r}', Fault.USAGE)
    key = TransactionKey(transaction_key) if transaction_key is not None else new_transaction_key()
    with gateway(platform_url, refusal_as_json=json) as client:
        version, repeat = None, f'--transaction-key={key}'
        if kind is ShareKind.report:
            version = pick_version(row_of(client, run).report_versions, named).id
            if version is None:
                raise not_available('share', 'give an id to this report')
            # A later report can come before the repeat.
            repeat = f'--report={version} {repeat}'
        request = ShareCreateRequest(
            transaction_key=key,
            submission_id=run,
            kind=kind,
            report_version=version,
            eval=of_eval,
            episode=number,
            ends_at=end,
        )
        with _share_route(
            client,
            not_found='No such page to share. A replay link needs a private replay of the run, and only a member of '
            'the organization of the run makes a link.',
            unconfirmed=f'To send the same request again, repeat the command with {repeat}',
        ):
            share = client.create_share(request)
    _print_json(share) if json else _print_share(share)


@cfn.config()
def list_shares(
    id: object = None, after: object = None, limit: object = None, platform_url: str | None = None, json: bool = False
):
    """List the share links of your organizations, newest first: one page. `--id` lists the links of one run.

    Each entry gives the state of the link, what it opens, who made it and its end. `--after=<share id>` lists the
    links after that one.
    """
    run = parse_id(id, SubmissionId) if id is not None else None
    cursor = parse_id(after, ShareId) if after is not None else None
    page_limit = parse_count(limit, '--limit') if limit is not None else None
    with gateway(platform_url, refusal_as_json=json) as client:
        with _share_route(client, not_found='No such run or share in your organizations.'):
            page = client.list_shares(run, after=cursor, limit=page_limit)
    if json:
        _print_json(page)
        return
    if not page.shares:
        print('no share links')
    for share in page.shares:
        _print_share(share)
    if page.next is not None:
        print(f'older links: --after={page.next.to_str()}')


@cfn.config()
def revoke(id: str, platform_url: str | None = None, json: bool = False):
    """Close a share link. `--id` is the id of the link, as `share list` prints it, and not its address."""
    named = parse_id(id, ShareId)
    with gateway(platform_url, refusal_as_json=json) as client:
        with _share_route(
            client,
            not_found='No such share in your organizations: `positronic eval share list` lists them.',
            unconfirmed='The link can still open. Repeat the command until it says that the link is closed.',
        ):
            share = client.revoke_share(named)
    if share.state is not ShareState.revoked:
        raise CommandFailed(
            f'the link can still open: its state is {slug_of(share.state)}. Repeat the command', Fault.PLATFORM
        )
    if json:
        _print_json(share)
        return
    print(f'share {share.id.to_str()} is closed: the link opens nothing')
