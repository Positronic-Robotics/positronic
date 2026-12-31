"""The gateway's paths — one definition the client and the server both bind to.

Every write is a POST, every read a GET, all under `/v1`. Field names live in `requests`, so no
parameter is spelled out here a second time as a string.
"""

from __future__ import annotations

API_PREFIX = '/v1'

USERS_REGISTER = f'{API_PREFIX}/users.register'
USERS_ME = f'{API_PREFIX}/users.me'
USERS_SETTINGS_GET = f'{API_PREFIX}/users.settings.get'
USERS_SETTINGS_SET = f'{API_PREFIX}/users.settings.set'
# The sign-in the platform takes. It needs no key, so a caller reads it before it holds one.
AUTH_CONFIG = f'{API_PREFIX}/auth.config'
SUBMISSIONS_CREATE = f'{API_PREFIX}/submissions.create'
SUBMISSIONS_RESOLVE = f'{API_PREFIX}/submissions.resolve'
SUBMISSIONS_LIST = f'{API_PREFIX}/submissions.list'
SUBMISSIONS_GET = f'{API_PREFIX}/submissions.get'
SUBMISSIONS_CANCEL = f'{API_PREFIX}/submissions.cancel'
SUBMISSIONS_STATION = f'{API_PREFIX}/submissions.station'
SUBMISSIONS_ARTIFACTS = f'{API_PREFIX}/submissions.artifacts'
SUBMISSIONS_REPORT = f'{API_PREFIX}/submissions.report'
SUBMISSIONS_INTERIM_REPORT = f'{API_PREFIX}/submissions.interim_report'
SUBMISSIONS_EPISODES = f'{API_PREFIX}/submissions.episodes'
SUBMISSIONS_REPLAY = f'{API_PREFIX}/submissions.replay'
SHARES_CREATE = f'{API_PREFIX}/shares.create'
SHARES_LIST = f'{API_PREFIX}/shares.list'
SHARES_REVOKE = f'{API_PREFIX}/shares.revoke'
RANKINGS_GET = f'{API_PREFIX}/rankings.get'
RANKINGS_LIST = f'{API_PREFIX}/rankings.list'
# The published leaderboards. Every one of these routes needs no key.
LEADERBOARDS_LIST = f'{API_PREFIX}/leaderboards.list'
LEADERBOARDS_GET = f'{API_PREFIX}/leaderboards.get'
LEADERBOARDS_CHARTS = f'{API_PREFIX}/leaderboards.charts'
LEADERBOARDS_EPISODES = f'{API_PREFIX}/leaderboards.episodes'
LEADERBOARDS_PROGRESS = f'{API_PREFIX}/leaderboards.progress'
LEADERBOARDS_MODELS = f'{API_PREFIX}/leaderboards.models'
# What the platform offers the caller: the evals a plan may name, the tasks it may compose, and the real robots it
# may run on.
CATALOG_EVALS = f'{API_PREFIX}/catalog.evals'
CATALOG_TASKS = f'{API_PREFIX}/catalog.tasks'
CATALOG_EMBODIMENTS = f'{API_PREFIX}/catalog.embodiments'

# The tasks that an organization writes for itself.
OWN_TASKS_FILE = f'{API_PREFIX}/own_tasks.file'
OWN_TASKS_LIST = f'{API_PREFIX}/own_tasks.list'
OWN_TASKS_GET = f'{API_PREFIX}/own_tasks.get'
OWN_TASKS_ACCEPT = f'{API_PREFIX}/own_tasks.accept'
OWN_TASKS_WITHDRAW = f'{API_PREFIX}/own_tasks.withdraw'

# The terms of a program, the caller's entry in it, and the acceptance of the platform terms. `terms.get` needs no key.
TERMS_GET = f'{API_PREFIX}/terms.get'
PROGRAMS_ENTRY = f'{API_PREFIX}/programs.entry'
PLATFORM_ACCEPT_TERMS = f'{API_PREFIX}/platform.accept_terms'

PRICING_GET = f'{API_PREFIX}/pricing.get'
BILLING_ACCOUNT = f'{API_PREFIX}/billing.account'
BILLING_PURCHASES_CREATE = f'{API_PREFIX}/billing.purchases.create'
BILLING_PURCHASES_GET = f'{API_PREFIX}/billing.purchases.get'
BILLING_PURCHASES_LIST = f'{API_PREFIX}/billing.purchases.list'
BILLING_LEDGER_LIST = f'{API_PREFIX}/billing.ledger.list'
BILLING_CREDITS_EXPIRY = f'{API_PREFIX}/billing.credits.expiry'
BILLING_COUPONS_REDEEM = f'{API_PREFIX}/billing.coupons.redeem'
