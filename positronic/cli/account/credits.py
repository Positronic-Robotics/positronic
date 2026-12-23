import sys

import configuronic as cfn
from platform_client.billing import LedgerEntry
from platform_client.client import PlatformClient
from platform_client.ids import OrgSlug, PackageId, PurchaseId, TransactionKey
from platform_client.requests import (
    DEFAULT_PURCHASE_PAGE_SIZE,
    BillingOrgQuery,
    BillingPurchaseCreateRequest,
    BillingPurchaseGetQuery,
)

from positronic.cli.account.coupons import credits_text
from positronic.cli.account.gateway import (
    CommandFailed,
    Fault,
    gateway,
    is_newest_first,
    needs_route,
    not_available,
    parse_count,
    parse_order,
    refusing_bad_input,
)


def _text(token: object, field: str) -> str:
    if not isinstance(token, str):
        raise CommandFailed(f'{field} must be text; quote the original argument with inner double quotes', Fault.USAGE)
    if not token:
        raise CommandFailed(f'{field} must not be empty', Fault.USAGE)
    return token


def _named_org(org: object) -> OrgSlug | None:
    if org is None:
        return None
    with refusing_bad_input():
        return BillingOrgQuery(org=OrgSlug(_text(org, 'org'))).org


def _org(client: PlatformClient, named: OrgSlug | None) -> OrgSlug:
    """`named` or the caller's sole organization membership."""
    if named is not None:
        org, source = named, 'from --org'
    else:
        organizations = client.me().organizations
        if len(organizations) != 1:
            raise CommandFailed(
                f'choose an organization with --org: the platform lists {len(organizations)} organizations', Fault.USAGE
            )
        org, source = organizations[0], 'sole organization'
    # On stderr, because stdout carries only the JSON answer.
    print(f'org: {org} ({source})', file=sys.stderr)
    return org


@cfn.config()
def account(org: object = None, platform_url: str | None = None, json: bool = False):
    """Print exact credit units, tariff rates and purchase packages of the named or sole organization."""
    named = _named_org(org)
    with gateway(platform_url, refusal_as_json=json) as client:
        result = client.billing_account(_org(client, named))
    print(result.model_dump_json(indent=2))


@cfn.config()
def buy(package_id: object, transaction_key: object, org: object = None, platform_url: str | None = None):
    """Create a purchase for the named or sole organization. A used retry key reads the same purchase."""
    package, key = _text(package_id, 'package_id'), _text(transaction_key, 'transaction_key')
    named = _named_org(org)
    with gateway(platform_url) as client:
        owner = _org(client, named)
        with refusing_bad_input():
            request = BillingPurchaseCreateRequest(
                org=owner, package_id=PackageId(package), transaction_key=TransactionKey(key)
            )
        result = client.create_purchase(request)
    print(result.model_dump_json(indent=2))


@cfn.config()
def get_purchase(id: object, platform_url: str | None = None, json: bool = False):
    """Print one purchase and any Checkout URL still available to its initiating member."""
    with refusing_bad_input():
        query = BillingPurchaseGetQuery(id=PurchaseId(_text(id, 'id')))
    with gateway(platform_url, refusal_as_json=json) as client:
        result = client.get_purchase(query.id)
    print(result.model_dump_json(indent=2))


@cfn.config()
def list_purchases(
    org: object = None,
    after: object | None = None,
    limit: object = DEFAULT_PURCHASE_PAGE_SIZE,
    newest_first: object = False,
    platform_url: str | None = None,
    json: bool = False,
):
    """Print one purchase history page, oldest first, or newest first with `--newest-first`. Pass its next cursor as
    after to continue."""
    order = parse_order(newest_first)
    named = _named_org(org)
    cursor = PurchaseId(_text(after, 'after')) if after is not None else None
    page_limit = parse_count(limit, '--limit')
    with gateway(platform_url, refusal_as_json=json) as client:
        result = client.list_purchases(_org(client, named), after=cursor, limit=page_limit, order=order)
    if order is not None and not is_newest_first(purchase.created_at for purchase in result.purchases):
        raise not_available('order', 'list the newest purchase first')
    print(result.model_dump_json(indent=2))


def _entry_line(entry: LedgerEntry) -> str:
    """One ledger entry: each amount that it changes, in credits with a sign."""
    changes = [
        f'{name} {"+" if units > 0 else ""}{credits_text(units)}'
        for name, units in (('credits', entry.posted_delta), ('on hold', entry.reserved_delta))
        if units
    ]
    if entry.submission is not None:
        changes.append(f'submission {entry.submission}')
    return f'entry {entry.id} {entry.created_at:%Y-%m-%d %H:%M} {entry.kind} {", ".join(changes)}'


@cfn.config()
def ledger(
    org: object = None, before: object = None, limit: object = None, platform_url: str | None = None, json: bool = False
):
    """List what changed the credits of the named or sole organization, newest first: one page.

    `--before=<entry>` lists the entries before that one. `--json` prints the page with the exact credit units.
    """
    named = _named_org(org)
    page_start = parse_count(before, '--before') if before is not None else None
    page_limit = parse_count(limit, '--limit') if limit is not None else None
    with gateway(platform_url, refusal_as_json=json) as client:
        owner = _org(client, named)
        with needs_route('ledger', 'list the credit ledger', read_subject=lambda: client.billing_account(owner)):
            page = client.list_ledger(owner, before=page_start, limit=page_limit)
    if json:
        print(page.model_dump_json(indent=2))
        return
    print('\n'.join([_entry_line(entry) for entry in page.entries] or ['no entries']))
    if page.next is not None:
        print(f'older entries: --before={page.next}')


@cfn.config()
def expiry(org: object = None, platform_url: str | None = None, json: bool = False):
    """Print the available credits of the named or sole organization, and the time at which they expire."""
    named = _named_org(org)
    with gateway(platform_url, refusal_as_json=json) as client:
        owner = _org(client, named)
        with needs_route('expiry', 'give the expiry of credits', read_subject=lambda: client.billing_account(owner)):
            answer = client.credit_expiry(owner)
    if json:
        print(answer.model_dump_json(indent=2))
        return
    expiring = answer.expiring
    if expiring is None:
        print('no available credits')
        return
    print(
        f'{credits_text(expiring.units)} credits ({expiring.units} units) expire at {expiring.at:%Y-%m-%d %H:%M}, '
        'unless credits are added before'
    )
