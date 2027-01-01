# Read the reports and the episodes of a run, and open its pages

The commands need the API key of the account that filed the run. The key of a member of the organization of the run
works too.

## The reports

A plan that the lab rig ran gets a report. A later change of a result gives a correction, which is a new report. A run
on a simulator has no report.

```bash
uv run positronic eval report --id=<hex id>
uv run positronic eval report --id=<hex id> --output=<file>
uv run positronic eval report --id=<hex id> --output=<file> --version=<report id>
```

The first command lists the delivered reports, oldest first. Each entry gives the id of the report, its time in UTC, its
address on the console, and what a correction changed:

```text
report 00000000-0000-4000-8000-000000000001 2026-03-04 05:06
  https://console.example/requests/5f3a91c2b7d40e18/report/00000000-0000-4000-8000-000000000001
report 00000000-0000-4000-8000-000000000002 2026-03-05 09:30 current
  https://console.example/requests/5f3a91c2b7d40e18/report/00000000-0000-4000-8000-000000000002
  The verdict of 1 episode changed.
```

- `current` marks the report that the `Report:` line of `positronic eval status` links.
- `--output` writes the HTML document of the latest report to a file. `--version` names an earlier report.
- `--json` prints the list as JSON.

A plan that still runs has an interim report, from the results that it has now:

```bash
uv run positronic eval report --id=<hex id> --interim --output=<file>
```

## The episodes

```bash
uv run positronic eval episodes --id=<hex id>
```

The command prints one line for each episode: its number, its eval where the run has several, its task, its endpoint,
its outcome, its duration and its address on the console:

```text
episode 1 stack-the-cubes baseline success 12.5s https://console.example/requests/5f3a91c2b7d40e18/episodes/1
episode 2 stack-the-cubes baseline no-result https://console.example/requests/5f3a91c2b7d40e18/episodes/2
```

- The outcome is `success`, `failure`, `timeout` or `safety` where the episode judges the policy. `error` is a fault of
  the system. `discarded` is an episode that is left out of every result, for example because its setup was invalid or
  the operator ended it early. `unlabeled` waits for its label.
- `no-result` marks an episode that did not run, or whose attempt does not count.
- `no episodes` is the answer for a simulator run that has no list of its episodes.
- `--json` prints the answer of the platform. It also holds the link to each public replay.

## The pages on the console

```bash
uv run positronic eval open --id=<hex id>
uv run positronic eval open --id=<hex id> --report
uv run positronic eval open --id=<hex id> --report=<report id>
uv run positronic eval open --id=<hex id> --episode=<number>
uv run positronic eval open --id=<hex id> --episode=<number> --eval=<eval>
```

`eval open` prints the address of the page and opens it in your browser. The console asks for a sign-in. `--report`
opens the latest report, or the report that you name. `--episode` opens one episode. `--eval` names its eval where
several evals of the run have an episode with that number. Where no browser opens, use the address that the command prints.

## A platform that does not have these functions

A command prints `not available: this platform does not …` and exits with status 3 when the platform is older than the
function. A platform can list the reports and give them no id: `eval report` then lists them, and `--output` stops.

## In Python

```python
with PlatformClient() as client:
    row = client.get_submission(run).summary
    if row is not None and row.report_versions and (latest := row.report_versions[-1]).id is not None:
        html = client.get_report(run, latest.id)
```

A private replay needs a grant, a credential that the platform gives for one replay and for a short time. No command
prints a grant. `get_replay_grant` asks for one, and `read_replay` sends it in a header to the host of the replay alone:

```python
with PlatformClient() as client:
    for episode in client.list_episodes(run).episodes:
        print(episode.number, episode.outcome)
    grant = client.get_replay_grant(run, episode=1)
    page = client.read_replay(grant)
```

`read_replay(grant, address)` reads another file of the same replay, by the address that the page gives. A platform with
no private replay for you answers 404, and `replay` of the run or of the episode links a public one. Ask for a new grant
after `grant_expires_at`.
