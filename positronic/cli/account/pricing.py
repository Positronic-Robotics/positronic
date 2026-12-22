"""`positronic account credits pricing` — the public price list."""

import configuronic as cfn
from platform_client.billing import Pricing

from positronic.cli.account.coupons import credits_text
from positronic.cli.account.gateway import gateway, needs_route


def _rate_line(what: str, episode_units: int, units: int, period: str, rounding_sec: int) -> str:
    step = f', in steps of {rounding_sec} s' if rounding_sec else ''
    return f'{what}: {credits_text(episode_units)} credits per episode + {credits_text(units)} per {period}{step}'


def _price_lines(prices: Pricing) -> list[str]:
    lines = []
    if (credit := prices.credit_price) is not None:
        lines.append(
            f'1 credit: {credit.unit_amount_minor} minor units of {credit.currency}, '
            f'{credit.min_credits} to {credit.max_credits} credits in one purchase'
        )
    if (rig := prices.rig) is not None:
        lines.append(_rate_line('rig', rig.episode_units, rig.units_per_hour, 'hour', rig.duration_rounding_sec))
    for line in prices.sim:
        price = line.price
        what = f'{line.simulator} {line.hosting}'
        rounding = price.duration_rounding_sec
        lines.append(_rate_line(what, price.episode_units, price.minute_units, 'simulated minute', rounding))
    for example in prices.sim_examples:
        lines.append(
            f'example {example.eval} {example.hosting}: {example.episodes} episodes, '
            f'at most {credits_text(example.credit_units)} credits'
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
