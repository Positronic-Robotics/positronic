# Read the credit history and the prices, and turn the emails about runs off

Each command but `pricing` needs the API key of the account. `ledger` and `expiry` use the sole organization of the
account when you give no `--org`.

## The credit history

```bash
uv run positronic account credits ledger --org=<org>
uv run positronic account credits ledger --org=<org> --before=<entry> --limit=<count>
```

The command prints one page of what changed the credits of the organization, newest first:

```text
entry 9 2026-03-04 05:06 rig_settlement credits -1.50, on hold -2.00, submission 5f3a91c2b7d40e18
entry 7 2026-03-04 05:06 purchase credits +20.00
older entries: --before=7
```

- `credits` is a change of the credits of the organization. `on hold` is a change of the credits on hold for a run.
- `rig_hold` and `sim_hold` put credits on hold when you file a run. `rig_settlement` and `sim_settlement` end the hold
  and charge the run.
- `purchase`, `coupon` and `adjustment` add credits. An adjustment can also subtract. `expiry` removes expired credits.
- An amount shows two decimals. `--json` prints the exact credit units.

## The expiry of credits

```bash
uv run positronic account credits expiry --org=<org>
```

The command prints the available credits and the time in UTC at which they expire. Credits that you add before that time
move it.

## The prices

```bash
uv run positronic account credits pricing
```

The command prints the public price list: a credit, an episode on a rig or on a simulator, and the most that some full
runs cost. It needs no key.

## The emails about runs

```bash
uv run positronic account settings
uv run positronic account settings --run-emails=off
uv run positronic account settings --run-emails=on
```

The first command prints the setting. `off` stops the emails about the runs that you file. The email about a credit
purchase does not use this setting.

## A platform that does not have these functions

A command prints `not available: this platform does not …` and exits with status 3 when the platform is older than the
function.

## In Python

```python
with PlatformClient() as client:
    page = client.list_ledger(org)
    while page.next is not None:
        page = client.list_ledger(org, before=page.next)
    expiring = client.credit_expiry(org).expiring
    client.set_user_settings(UserSettings(run_emails=False))
```
