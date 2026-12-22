"""`positronic account settings` — read and change the settings of the account."""

import configuronic as cfn
from platform_client.responses import UserSettings

from positronic.cli.account.gateway import CommandFailed, Fault, gateway, needs_route

_SWITCH = {'on': True, 'off': False}


def _switch(token: object, flag: str) -> bool:
    """A switch off the command line, which reads `True` and `False` as values and `on` and `off` as text."""
    if isinstance(token, bool):
        return token
    if isinstance(token, str) and token in _SWITCH:
        return _SWITCH[token]
    raise CommandFailed(f'pass {flag}=on or {flag}=off', Fault.USAGE)


@cfn.config()
def settings(run_emails: object = None, platform_url: str | None = None, json: bool = False):
    """Print the settings of the account. `--run-emails=off` stops the emails about the runs that you file, and
    `--run-emails=on` starts them again."""
    wanted = UserSettings(run_emails=_switch(run_emails, '--run-emails')) if run_emails is not None else None
    with gateway(platform_url, refusal_as_json=json) as client, needs_route('settings', 'hold settings of an account'):
        held = client.set_user_settings(wanted) if wanted is not None else client.user_settings()
    if json:
        print(held.model_dump_json(indent=2))
        return
    print(f'run-emails: {"on" if held.run_emails else "off"}')
