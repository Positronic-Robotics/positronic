"""`positronic account credits pricing` — the public price list."""

from decimal import ROUND_UP, Decimal
from functools import partial

import configuronic as cfn
from platform_client.billing import Pricing

from positronic.cli.account.gateway import gateway, needs_route


def _rate_line(what: str, per_episode: str, rate: str, period: str, rounding_sec: int) -> str:
    step = f', in steps of {rounding_sec} s' if rounding_sec else ''
    return f'{what}: {per_episode} credits per episode + {rate} per {period}{step}'


def _price_text(units: int, units_per_credit: int) -> str:
    """`units` as credits with two to six decimals, rounded up, so a line never understates a price."""
    price = (Decimal(units) / units_per_credit).quantize(Decimal('0.000001'), rounding=ROUND_UP)
    whole, decimals = f'{price:f}'.split('.')
    return f'{whole}.{decimals.rstrip("0"):0<2}'


def _price_lines(prices: Pricing) -> list[str]:
    text = partial(_price_text, units_per_credit=prices.units_per_credit)
    lines = []
    if (credit := prices.credit_price) is not None:
        lines.append(
            f'1 credit: {credit.unit_amount_minor} minor units of {credit.currency}, '
            f'{credit.min_credits} to {credit.max_credits} credits in one purchase'
        )
    if (rig := prices.rig) is not None:
        lines.append(
            _rate_line('rig', text(rig.episode_units), text(rig.units_per_hour), 'hour', rig.duration_rounding_sec)
        )
    for line in prices.sim:
        price = line.price
        what = f'{line.simulator} {line.hosting}'
        rounding = price.duration_rounding_sec
        lines.append(
            _rate_line(what, text(price.episode_units), text(price.minute_units), 'simulated minute', rounding)
        )
    for example in prices.sim_examples:
        lines.append(
            f'example {example.eval} {example.hosting}: {example.episodes} episodes, '
            f'at most {text(example.credit_units)} credits'
        )
    return lines


@cfn.config()
def pricing(platform_url: str | None = None, json: bool = False):
    """Print the public price list: a credit, an episode on a rig or a simulator, and example runs. It needs no key.

    `--json` prints the exact credit units."""
    with (
        gateway(platform_url, key_required=False, refusal_as_json=json) as client,
        needs_route('pricing', 'publish its price list'),
    ):
        prices = client.pricing()
    if json:
        print(prices.model_dump_json(indent=2))
        return
    print('\n'.join(_price_lines(prices) or ['no published price']))
