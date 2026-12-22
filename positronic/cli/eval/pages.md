# Read the reports of a run, and open its pages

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

## The pages on the console

```bash
uv run positronic eval open --id=<hex id>
uv run positronic eval open --id=<hex id> --report
uv run positronic eval open --id=<hex id> --report=<report id>
```

`eval open` prints the address of the page and opens it in your browser. The console asks for a sign-in. `--report`
opens the latest report, or the report that you name. Where no browser opens, use the address that the command prints.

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
