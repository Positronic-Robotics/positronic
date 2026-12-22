# List the runs

The command needs an API key. It lists the runs of the account and the runs of each organization that the account
belongs to, oldest first.

```bash
uv run positronic eval list
uv run positronic eval list --newest-first
uv run positronic eval list --search=<text>
uv run positronic eval list --status=running,blocked --kind=rig
```

- `--search` keeps the runs whose eval or alias holds the text. Upper and lower case are the same. Quote a text that
  reads as a number, for example `--search='"2026"'`.
- `--status` keeps the runs of each status that you name: `pending`, `running`, `blocked`, `finished`, `errored` or
  `cancelled`.
- `--kind` is `sim` for the runs on a simulator, and `rig` for the plans on a lab rig.
- A run must match each filter that you give.
- `--json` prints the runs as JSON. Each run then also has its `phase`, what it does now, the `filed_by` name and the
  `charge` in credit units. `positronic eval status` prints these three for one run.

A platform that is older than a filter ignores it. For `--status` and `--kind`, the command then prints
`filter: not available: this platform does not filter the list of runs` and exits with status 3. For `--search`, it
lists the runs and prints a note.
