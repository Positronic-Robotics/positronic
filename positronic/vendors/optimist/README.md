# Optimist in Positronic

[Optimist](https://github.com/MaxSobolMark/Optimist) is a bimanual policy that predicts a short video and then the
actions of both grippers. This adapter serves it through Positronic's session protocol, so that a YAM rig or the ABC
sim station runs it like any other bimanual YAM policy. See [NOTICE](NOTICE) for the licences.

## How it runs

- Optimist's own policy server (`scripts/release/serve.sh` of Optimist's repository) holds the model on loopback. The
  adapter does not change it, and reaches it at `--model.url`.
- In the task-graph mode, a checker model (Inkling 2 Mini on vLLM, which Optimist's launcher starts beside the
  policy) answers yes/no questions at `--model.checker_url`, as the model `--model.checker_model.name`. The
  answer settings of the model (`max_tokens`, `temperature`, `reasoning_effort`) are settings under
  `--model.checker_model`.
- In the planner mode, Optimist's own planner broker (`apps/planner_harness/broker.py`) holds the planner model and
  the checker. The adapter asks it for each decision and each checker answer on the Unix socket
  `--model.planner_socket`.
- The [server](server.py) speaks Positronic's session protocol to the client, and Optimist's wire
  ([`wire.py`](wire.py)) to the policy server.

Optimist reads the recent past: 16 composites over the last 1.5 s, and the gripper poses at 15 lags, 0.1 s apart. Each
composite is the one of the nearest sample. Each lag reads the poses at its own time, between the two samples around
it: linear for the position and the opening, and on the shorter arc for the rotation. Optimist's training reads the
poses at each lag, and Optimist's own client reads the nearest of its ticks, which come much faster than the samples
here. The client asks for a sample every 1/20 s, but the samples are not always 50 ms apart:

- The client takes a sample only on a step of the rig. The ABC sim steps every 34 ms, so its samples are 34 or 68 ms
  apart.
- The client runs one call at a time, and drops a sample that comes while a call runs. So no sample comes while a
  chunk call runs. On the ABC sim, a sample also drops when the last call did not answer before the step, and then
  two samples are 102 ms apart.

So on the ABC sim a composite can be 50 ms or more from its time. On a real rig the samples are 50 ms apart, except
while a chunk call runs.

The history runs on its own clock, as in Optimist's own client. The clock follows the client's clock, but it stops
while the arms are parked and the history covers 1.5 s: no chunk plays, and both grasp points move at most 2 cm/s
since the last sample. The arms hold while a chunk call runs, so that time is not in the history. So the history of a
request shows the last 1.5 s in which the arms moved. The current composite and poses of a request are those of the
latest sample.

Before the first chunk, the adapter moves both grippers 5 cm back along their approach axes, and then forward again,
each move over 1.5 s (`--model.sweep`). Optimist's YAM rig does the same, so that the history of the first request
shows the arms move. The history starts again with the forward move. Each move waits until the last one plays and the
arms settle. `--model.sweep=None` turns the sweep off; then the first request reads 1.5 s of still arms.

Most calls only add a sample to the history of the session and answer no chunk. A call asks Optimist for a chunk when
the next chunk is due, as Optimist's own client asks:

- the first chunk, when the history holds 1.5 s and the sweep is done;
- each later chunk, after the client plays the last one and the grasp points of both arms move slower than 2 cm/s,
  or 2 s after the chunk;
- at once, when the client drops its plan (`replan_now`).

Each chunk holds 90 actions at 30 Hz. The client plays the first 45 (`--model.executed_actions`), 1.5 s, as Optimist's
client does. The arms hold the last target while Optimist plans the next chunk.

## Conversion

The [codec](codecs.py) runs on the server:

| Direction | Conversion |
| --- | --- |
| Views | `image.exterior`, `image.wrist_left`, `image.wrist_right` → top, left wrist, right wrist. Each frame is resized to 360 rows at its own aspect, cut to a window of the tile's aspect, and resized to a 192x256 tile. Each wrist window holds 95 % of the view, low toward the gripper, as Optimist's client cuts it. The top window is a setting of each rig (below). The three tiles make one 192x768 composite |
| State | Per arm, left first: the grasp-point position, the xyzw quaternion of Optimist's gripper axes, and the opening |
| Gripper | Optimist reads 1 as open; Positronic's grip is 1 for closed. The codec flips it both ways. The session's grasp can change the grip of each command (below) |
| Frame | Optimist's gripper axes are x on the approach axis, y on the jaw axis. In the `gripper` site, z is the approach axis and x the jaw axis. The codec states the `gripper` site with that rotation in `ee_frames`. The origin is the grasp point of the rig's gripper: the `gripper` site of the crank gripper on `abc_sim`, and the wrist axis of the linear gripper on `yam` |
| Action | 90 rows of 20 values: per arm the position, the Rot6D (the first two columns) and the opening → per row, one `CartesianPosition` and one grip target per arm |

The poses are in the world frame of the rig. Optimist's experts read only the pose of each arm relative to its own past
and to the other arm, so the origin of the frame does not change what they read.

## Prompt modes

A session picks the mode with the `mode` query parameter. Each command defaults to `instruction`.

- `instruction`: the prompt is `Now: <task>.` for the whole episode.
- `task_graph`: the prompt follows the steps of the task's graph, `Now: <step>. Next: <step>.`. The server reads the
  graphs from `--model.graphs_dir`: the JSON files that Optimist's `apps/planner_harness/planner/bake.py` writes, one
  per task. After each chunk, the checker gets the question of the step and a picture of each camera of its view: the
  window of the camera's tile, at the camera's own resolution, as Optimist's client shows it. A yes goes to the
  `on_yes` step. A step that plays `--model.max_chunks` chunks (5) with no yes goes to its `on_limit` step. A reply
  that is not yes or no, a checker failure, or a chunk that the client cuts short (`replan_now`) runs the step again,
  as a new loop. A step that runs `max_visits` loops goes to its `on_exhausted` step. The `done` target ends the
  walk, and the rig sets what follows (below).

- `planner`: a planner model picks each prompt, as in Optimist's live planner. See [Planner mode](#planner-mode).

The adapter does not ask a step's `fail_if` question and does not follow `on_failure`. It refuses a graph whose step
targets the `planner`, because the task-graph mode runs no planner model.

The load reads the graphs before it waits for the servers. A missing directory, a directory with no graph, or a file
that is not a valid graph stops the load with an error that names the directory or the file.

## Planner mode

The adapter does what Optimist's rig client (`apps/planner_harness/rig_client/link.py`) does, and Optimist's broker
does the rest: the planner's prompts and tools, its transcript, the checker, and the log of each turn. So the planner
is Optimist's own code, and its settings (the planner model, its effort, the checker) are settings of the broker.

When a chunk is due and no prompt plays, the adapter asks the broker for a decision. The request holds the task, the
window of each camera and the top window of the last chunk call (`previous_top`), each a JPEG of quality 92. Its
observation holds the result of the last chunk and of the last loop, the episode time, the position and the opening of
each grasp point, and one line on how each arm moved since the last chunk call. The planner answers:

- `Policy`: the prompt plays one chunk, then the planner decides again;
- `PolicyUntil`: the prompt plays one chunk after the other. After each chunk the broker's checker answers the
  question of the prompt about the named camera. On a no, the next chunk plays with no decision. On any other answer,
  a checker failure, `--model.max_chunks` chunks, or a chunk that the client cuts short, the planner decides again;
- `Done`: the walk ends, and the rig sets what follows (below).

The decision blocks the chunk call, and the arms hold their last targets while the planner thinks. One chunk call takes
at most `--model.call_budget_s` (170 s), under the client's call timeout of 180 s. The broker requests of the call take
what the Optimist reply timeout (`--model.timeouts.reply_s`, 60 s) leaves of it: 110 s by default. When a
request fails or takes longer, the call answers no chunk, so the arms hold. A decision that takes longer goes on in the
broker. The next call waits for its reply on the same connection and sends no new decision, so the broker never runs
two decisions of one episode at once. After a failed request, the adapter asks again `--model.planner_retry_s` (2 s)
later on the client's clock.

The adapter asks no failure question. Start the broker with `fail_check` off, so the planner writes no `fail_if`.

## Grasp

A session picks how its commands close the grippers with the `grasp` query parameter, for example `?grasp=full_close`.

- `model` (default): each command has the grip that Optimist commands.
- `full_close`: each command with a grip of 0.1 or more has a grip of 1, a full close. Optimist often commands a
  partial close. The rig's own force cap still limits the squeeze.

## Rigs

A session picks the rig with the `rig` query parameter, for example `ws://<host>:<port>/api/v1/session?rig=yam`. Each
command sets a default. The rig sets what follows after the task graph or the planner is done. The episode ends by its
own rule:

| `rig` | After the graph or the planner is done |
| --- | --- |
| `abc_sim` | no new chunk: the arms hold their last targets. The sim scores the episode at its own end |
| `yam` | the prompt is `Now: <task>.` for the rest of the episode, as in the `instruction` mode. The walk often runs out of steps with time left |

The rig also sets the window of the top camera: the share of the largest box of the tile's aspect (`scale`), and where
the window sits in the free columns and rows (`horizontal_position`, `vertical_position`, 0 at the left and the top).
Optimist trains the top window at 90-95 %.

| `rig` | Top window | Why |
| --- | --- | --- |
| `abc_sim` | 95 %, at 0.8 across and at the bottom | The top camera of the sim (zed_x, 416x260) shows the table and both arms low and right of its centre |
| `yam` | 95 %, at 0.7 across and at the bottom | The top camera of the YAM rig (960x600) shows the table and both arms low and a little right of its centre. Optimist's own client cuts 65 % at the centre, which cuts off the grippers at the sides and the bottom |

A rig with other framing sets its window on the command line, for example `--pipeline.top_crops.yam.scale=0.9`.

## Setup

Set up Optimist's repository and download its weights as Optimist's `README.md` says. Start its policy server, with the
checker for the task-graph mode:

```bash
scripts/release/serve.sh
```

Then serve it over Positronic's session protocol:

```bash
uv run --locked python -m positronic.vendors.optimist.server abc_sim --model.url=ws://127.0.0.1:8000 \
    --model.graphs_dir=<graphs> --model.checker_url=http://127.0.0.1:8856 --websocket.served_address.port=8100
```

For the planner mode, start Optimist's broker on a Unix socket in Optimist's own environment, with the planner and
checker settings of the run, and give the socket to the adapter with `--model.planner_socket=<socket>`. Positronic does
not hold the start script of the broker.

Optimist's policy server takes port 8000, so the adapter takes another port. `abc_sim` and `yam` set the default rig.
The load waits for the policy server and the checker. With `--model.graphs_dir`, it asks the checker one question, so
the first question of an episode finds the checker warm. With `--model.planner_socket`, it waits for the broker, and
reads the label of its settings, which the meta gives as `optimist.planner`. Then it sends Optimist one request, which
compiles its model.

One adapter serves one Optimist server, and one session at a time. The adapter runs one model call at a time for all
of its sessions, and a chunk call holds the checker question, the planner decision and the Optimist request. So a second session waits
behind each chunk of the first. A plan that runs this adapter states `max_concurrent_sessions: 1` on its endpoint
([client README](../../../client/README.md)).
