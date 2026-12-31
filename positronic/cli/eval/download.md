# Download the files of a run

`positronic eval download` downloads each file that a finished run stored on the platform. It works for a
simulator run and for a plan that the lab rig ran. Use the API key of the account that filed the run. For
a rig plan filed for your organization, the key of any member of that organization works too.

```bash
uv run positronic eval download --id=<hex id> --output_dir=<dir>
uv run positronic eval download --id=<hex id> --output_dir=<dir> --eval=<eval name>
```

- The command writes each file at the path of its key under `<dir>`, for example
  `<dir>/attempts/1/episodes/000000000000/000000000000/image.wrist.mp4`.
- When the platform gives the run a replay page or a report page, the command writes `<dir>/links.md` with a
  link to each page, and the expiry time of a link that expires. For a run with neither page, it writes no
  `links.md`.
- The command writes no file outside `<dir>`. It stops at a path that a link in `<dir>` takes out of `<dir>`.
- A submission of several evals has the files of each eval in `<dir>/<eval name>/`. `--eval` downloads the
  files of one eval into `<dir>`. `positronic eval status --id=<hex id>` lists the evals of a submission.
- The platform refuses a run that is not finished. It also lists a failed run that has scores.
- `--partial` also downloads a rig plan that runs, that waits for its labels, or that was cancelled or failed (below).
- A file that is already in `<dir>` with the same size is not downloaded again. If a download stops, run the
  same command again.
- The command writes a file as `<name>.part` until the file is complete.
- The command gets the links one page at a time, and each link expires after 15 minutes. When a link expires
  before its file starts, the command stops. Run it again for new links.

## Download a rig plan that runs

A rig plan can run for days, and its last episodes can then wait for their labels. `--partial` downloads each
episode that is recorded so far:

```bash
uv run positronic eval download --id=<hex id> --output_dir=<dir> --partial
```

- A recording is ready soon after its episode ends, and the command gets only whole recordings. A label can add
  files to a recording later.
- The command says when more files can come. Run it again to get the new episodes.
- A plan that was cancelled or that failed keeps its recordings, and `--partial` downloads them. More files can come
  while a label is still out: that label can bring back an episode that an earlier label left out.
- An episode can wait for its label. `PlatformClient.list_episodes` gives such an episode the outcome `unlabeled`.
- An episode that the lab rejects runs again under another path. The command does not delete the recording that you
  downloaded before. When the plan finishes, download it into a new directory: `<dir>` then holds no such recording.

## The files

[Submit a policy image](../../../docs/submit-a-policy-image.md#the-episodes) tells what the files of a run
hold and where to start: `result.json`, then the episodes under `attempts/<n>/episodes/`.

In Python, `PlatformClient.list_artifacts` gives the same files, one page at a time, each with a signed URL. Pass
`partial=True` for a rig plan that did not finish. `complete` of a page is false until the plan ends. It is also
false for a cancelled or failed plan while a late label can bring back a recording.
