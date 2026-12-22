"""`positronic account credits pricing`: the public price list."""

from collections.abc import Callable

import pytest
from platform_client import routes
from platform_client.billing import CREDIT_SCALE, CreditPrice, Pricing, RigRates, SimExample, SimPrice, SimPriceLine
from platform_client.client import API_KEY_ENV
from platform_client.enums import ErrorCode
from positronic_evals.evals import EvalRef

from positronic.cli.account.gateway import CommandFailed, Fault
from positronic.cli.account.pricing import pricing
from positronic.cli.conftest import StubPlatform, refusal

RunCommand = Callable[..., object]
Capture = pytest.CaptureFixture[str]

PRICES = Pricing(
    units_per_credit=CREDIT_SCALE,
    credit_price=CreditPrice(
        unit_amount_minor=100, currency='usd', min_credits=5, max_credits=1000, default_credits=20
    ),
    rig=RigRates(episode_units=CREDIT_SCALE // 4, units_per_hour=60 * CREDIT_SCALE, duration_rounding_sec=30),
    sim=[
        SimPriceLine(
            simulator='robolab',
            hosting='own_server',
            price=SimPrice(episode_units=0, minute_units=CREDIT_SCALE // 2, duration_rounding_sec=0),
        )
    ],
    sim_examples=[
        SimExample(
            eval=EvalRef('fake.smoke'),
            simulator='robolab',
            hosting='own_server',
            episodes=120,
            sim_seconds=3600.0,
            credit_units=30 * CREDIT_SCALE,
        )
    ],
)
NO_PRICES = Pricing(units_per_credit=CREDIT_SCALE, credit_price=None, rig=None, sim=[], sim_examples=[])


@pytest.mark.parametrize(
    ('prices', 'lines'),
    [
        (
            PRICES,
            [
                '1 credit: 100 minor units of usd, 5 to 1000 credits in one purchase',
                'rig: 0.25 credits per episode + 60.00 per hour, in steps of 30 s',
                'robolab own_server: 0.00 credits per episode + 0.50 per simulated minute',
                'example fake.smoke own_server: 120 episodes, at most 30.00 credits',
            ],
        ),
        (NO_PRICES, ['no published price']),
    ],
    ids=['prices', 'none'],
)
def test_pricing_prints_each_price_without_a_key(
    platform: StubPlatform,
    run_command: RunCommand,
    capsys: Capture,
    monkeypatch: pytest.MonkeyPatch,
    prices: Pricing,
    lines: list[str],
):
    monkeypatch.delenv(API_KEY_ENV)
    platform.answer_by_route({routes.PRICING_GET: (prices, 200)})
    run_command(pricing)
    assert capsys.readouterr().out.splitlines() == lines


@pytest.mark.parametrize(
    ('units_per_credit', 'episode', 'hour'),
    [
        (2 * CREDIT_SCALE, '0.125', '30.00'),
        # Not a whole number of decimals: the price rounds up.
        (3 * CREDIT_SCALE, '0.083334', '20.00'),
    ],
)
def test_pricing_does_not_understate_a_price(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture, units_per_credit: int, episode: str, hour: str
):
    prices = PRICES.model_copy()
    prices.units_per_credit = units_per_credit
    platform.answer(prices)
    run_command(pricing)
    line = f'rig: {episode} credits per episode + {hour} per hour, in steps of 30 s'
    assert line in capsys.readouterr().out.splitlines()


def test_pricing_json_prints_the_answer_of_the_platform(
    platform: StubPlatform, run_command: RunCommand, capsys: Capture
):
    platform.answer(PRICES)
    run_command(pricing, json=True)
    assert Pricing.model_validate_json(capsys.readouterr().out) == PRICES


def test_a_platform_with_no_price_list_is_named_as_the_reason(platform: StubPlatform, run_command: RunCommand):
    platform.answer(refusal(ErrorCode.not_found, 'no route'), status=404)
    with pytest.raises(CommandFailed, match='pricing: not available') as refused:
        run_command(pricing)
    assert refused.value.fault is Fault.PLATFORM
