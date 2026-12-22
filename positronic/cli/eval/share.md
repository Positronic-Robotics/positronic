# Share a page of a run

A share link opens one report, one replay or one episode for a person with no account, until its end. The commands need
the API key of a member of the organization of the run.

**Each person who holds the link can open the page.** Do not put a link in a log or in a public place.

## Make a link

```bash
uv run positronic eval share create --id=<hex id> --report
uv run positronic eval share create --id=<hex id> --report=<report id>
uv run positronic eval share create --id=<hex id> --replay
uv run positronic eval share create --id=<hex id> --episode=<number> --eval=<eval>
uv run positronic eval share create --id=<hex id> --replay --ends-at=2026-03-18T12:00
```

The command prints the link and its end in UTC:

```text
share 2a live: episode 3 of run 5f3a91c2b7d40e18, by Ada, ends 2026-03-18 05:06
  https://share.example/s/<secret>/
```

- `--report` shares the latest report, or the report that you name. `positronic eval report` lists them.
- `--replay` and `--episode` need a private replay of the run. `--eval` names the eval where the run has several.
- `--ends-at` is a date or a time. It is in UTC where you give no offset. The platform limits how late it is. With no
  `--ends-at`, the platform gives the end.

The platform can stop before it confirms the link. The command then prints a `--transaction-key`, and for a report also
its id. Repeat the command with these flags: the platform answers the link that it made first, and makes no second one.

An organization and a run each have a limit of links that can open. At the limit, the command prints `quota_exceeded`.
Close a link that you do not need.

## List the links

```bash
uv run positronic eval share list
uv run positronic eval share list --id=<hex id>
uv run positronic eval share list --after=<share id> --limit=<count>
```

The command prints one page of the links of your organizations, newest first. Each entry gives the id of the link, its
state, what it opens, who made it and its end. A link that opens also has its address.

| State | The link |
|---|---|
| `pending` | The platform did not confirm it yet. |
| `live` | It opens the page. |
| `revoking` | A close of it started. It can still open the page. |
| `revoked` | It is closed. |
| `ended` | It is past its end. |

`live (its replay is being built again)` marks a link that opens a notice until the new replay is there. The link stays
the same.

## Close a link

```bash
uv run positronic eval share revoke --id=<share id>
```

The command prints `is closed` only after the platform confirms that the link opens nothing. After each other answer,
the link can still open: repeat the command. Each member of the organization can close each of its links.

## A platform that does not have this function

A command prints `share: not available: this platform does not make share links` and exits with status 3 when the
platform is older than the function.

## In Python

```python
request = ShareCreateRequest(submission_id=run, kind=ShareKind.replay)
with PlatformClient() as client:
    share = client.create_share(request)
    link = share.url.get_secret_value()
    client.revoke_share(share.id)
```

A request holds its own `transaction_key`. After a 502, a 503 or no answer, send the same request again. `share.url` is
a secret: no repr and no JSON dump shows it, except a dump with the context `REVEAL_SECRETS`.
