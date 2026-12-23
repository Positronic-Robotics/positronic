from configuronic.cli import CommandTree

from positronic.cli.account.coupons import redeem
from positronic.cli.account.credits import account, buy, expiry, get_purchase, ledger, list_purchases
from positronic.cli.account.pricing import pricing
from positronic.cli.account.register import register
from positronic.cli.account.settings import settings
from positronic.cli.account.terms import accept_terms, terms

commands: CommandTree = {
    'register': register,
    'terms': terms,
    'accept-terms': accept_terms,
    'redeem': redeem,
    'settings': settings,
    'credits': {
        'account': account,
        'buy': buy,
        'get-purchase': get_purchase,
        'list-purchases': list_purchases,
        'ledger': ledger,
        'expiry': expiry,
        'pricing': pricing,
    },
}
