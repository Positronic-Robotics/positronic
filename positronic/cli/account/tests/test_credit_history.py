"""`positronic account credits ledger|expiry`: what changed the credits of an organization, and when they expire."""

from collections.abc import Callable

import pytest
from platform_client import routes
from platform_client.billing import (
    CREDIT_SCALE,
    BillingAccount,
    CreditBalance,
    CreditExpiry,
    ExpiringCredits,
    LedgerEntry,
    LedgerListResponse,
    Tariff,
)
from platform_client.enums import BillingMode, BillingRole, ErrorCode
from platform_client.ids import OrgSlug

from positronic.cli.account.credits import expiry, ledger
from positronic.cli.account.gateway import CommandFailed, Fault
from positronic.cli.conftest import ID, SUBMISSION, WHEN, StubPlatform, refusal

RunCommand = Callable[..., object]
Capture = pytest.CaptureFixture[str]

PAGE = LedgerListResponse(
    entries=[
        LedgerEntry(
            id=9,
            created_at=WHEN,
            kind='rig_settlement',
            posted_delta=-3 * CREDIT_SCALE // 2,
            reserved_delta=-2 * CREDIT_SCALE,
            submission=SUBMISSION,
        ),
        LedgerEntry(id=7, created_at=WHEN, kind='purchase', posted_delta=20 * CREDIT_SCALE, reserved_delta=0),
    ],
    next=7,
)


def test_ledger_lists_what_each_entry_changes(platform: StubPlatform, run_command: RunCommand, capsys: Capture):
    platform.answer_by_route({routes.BILLING_LEDGER_LIST: (PAGE, 200)})

    run_command(ledger, org='acme', before=12, limit=2)

    assert dict(platform.request.url.params) == {'org': 'acme', 'before': '12', 'limit': '2'}
    assert capsys.readouterr().out.splitlines() == [
        f'entry 9 2026-03-04 05:06 rig_settlement credits -1.50, on hold -2.00, submission {ID}',
        'entry 7 2026-03-04 05:06 purchase credits +20.00',
        'older entries: --before=7',
    ]


EXPIRY = CreditExpiry(expiring=ExpiringCredits(at=WHEN, units=5 * CREDIT_SCALE // 2))


def test_expiry_prints_the_credits_that_expire(platform: StubPlatform, run_command: RunCommand, capsys: Capture):
    platform.answer_by_route({routes.BILLING_CREDITS_EXPIRY: (EXPIRY, 200)})
    run_command(expiry, org='acme')
    assert capsys.readouterr().out.startswith(
        f'2.50 credits ({5 * CREDIT_SCALE // 2} units) expire at 2026-03-04 05:06'
    )


@pytest.mark.parametrize(
    ('command', 'route', 'answer', 'text'),
    [
        (ledger, routes.BILLING_LEDGER_LIST, LedgerListResponse(entries=[], next=None), 'no entries\n'),
        (expiry, routes.BILLING_CREDITS_EXPIRY, CreditExpiry(expiring=None), 'no available credits\n'),
    ],
)
def test_an_org_with_no_credits_has_an_empty_answer(
    platform: StubPlatform,
    run_command: RunCommand,
    capsys: Capture,
    command: object,
    route: str,
    answer: object,
    text: str,
):
    platform.answer_by_route({route: (answer, 200)})
    run_command(command, org='acme')
    assert capsys.readouterr().out == text


@pytest.mark.parametrize(
    ('command', 'route', 'answer'),
    [(ledger, routes.BILLING_LEDGER_LIST, PAGE), (expiry, routes.BILLING_CREDITS_EXPIRY, EXPIRY)],
)
def test_json_prints_the_answer_of_the_platform(
    platform: StubPlatform,
    run_command: RunCommand,
    capsys: Capture,
    command: object,
    route: str,
    answer: LedgerListResponse | CreditExpiry,
):
    platform.answer_by_route({route: (answer, 200)})
    run_command(command, org='acme', json=True)
    assert type(answer).model_validate_json(capsys.readouterr().out) == answer


ACCOUNT = BillingAccount(
    org=OrgSlug('acme'),
    mode=BillingMode.pay_as_you_go,
    billing_role=BillingRole.none,
    balance=CreditBalance(posted_units=0, reserved_units=0),
    tariff=Tariff.for_rates(CREDIT_SCALE, CREDIT_SCALE, duration_rounding_sec=0),
    packages=(),
)


@pytest.mark.parametrize(
    ('command', 'route'), [(ledger, routes.BILLING_LEDGER_LIST), (expiry, routes.BILLING_CREDITS_EXPIRY)]
)
def test_a_missing_route_is_told_apart_from_an_org_that_the_caller_is_not_in(
    platform: StubPlatform, run_command: RunCommand, command: object, route: str
):
    no_route = (refusal(ErrorCode.not_found, f'no route {route}'), 404)
    platform.answer_by_route({route: no_route, routes.BILLING_ACCOUNT: (ACCOUNT, 200)})
    with pytest.raises(CommandFailed, match='not available: this platform does not') as refused:
        run_command(command, org='acme')
    assert refused.value.fault is Fault.PLATFORM

    no_org = (refusal(ErrorCode.not_found, "org 'acme' not found"), 404)
    platform.answer_by_route({route: no_org, routes.BILLING_ACCOUNT: no_org})
    with pytest.raises(CommandFailed, match="org 'acme' not found") as refused:
        run_command(command, org='acme')
    assert refused.value.fault is Fault.CALLER


@pytest.mark.parametrize('flags', [{'limit': 0}, {'before': 0}, {'before': 'x'}, {'limit': True}])
def test_ledger_refuses_a_page_that_is_no_positive_number(
    platform: StubPlatform, run_command: RunCommand, flags: dict[str, object]
):
    with pytest.raises(CommandFailed, match=next(iter(flags))) as refused:
        run_command(ledger, org='acme', **flags)
    assert refused.value.fault is Fault.USAGE
    assert platform.sent == []
