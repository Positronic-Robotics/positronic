# Recording and playback

## Inference recordings

[`Harness`](../../policy/harness.py) writes through the same dataset interfaces as `DsWriterAgent`.
It keeps the original message timestamps and adds `harness.world` and `harness.wall`.
These coordinates give the time of first receipt for a new input, read for a held input and emission for a command.
The harness also adds `harness.step`, the [step number](../../policy/DESIGN.md) of the sample.

### Joint requests from the Franka driver

The harness records `driver.requested_joints` outside the policy observations.
Each sample holds the joint angles in radians that the driver passed to `set_target_joints` for one streamed command.
The driver solves a Cartesian command and applies its soft limits before the call.
It sends the sample after the call returns without an exception.
The library can still refuse the move, shorten it or stop it.
The sample gives no evidence of the committed target or the measured position.

The recorder keeps a report only when the original command's `emitted.wall` is later than the recording start.
Both times use the host's monotonic clock, even in simulation. A newer report can replace an unread report.
The report's own `harness.step` and `harness.wall` give its receipt step and time.
Throughput calculations exclude these reports because the first one can arrive at the end of the trial.

Match the report's `command.emitted.wall` to the command's `emitted.wall` in integer nanoseconds.
Require one command and one report at that exact time across all command types and sources for this arm and episode.
Skip missing, ambiguous and unmatched samples. Never carry a target forward or select the nearest time.
Use the original command's step to check the source and holds for [human corrections](../../dagger/README.md).

## `DsWriterAgent` (streaming recorder)

Import from `positronic.drivers.recording.ds_writer_agent`.

`DsWriterAgent` records data collection and replay runs. It listens for commands to start, stop or abort an episode.
While an episode is open, it appends updated inputs with their `pimm.Message.time` timestamps.

Key ideas
- Inputs are registered explicitly through `DsWriterAgent.add_signal(name, serializer=None)`.
- Each `START_EPISODE` names the path its episode records into, and `None` names nowhere. The agent holds no dataset of its own: it opens each named one through the factory it was built with (`DsWriterAgent(LocalDatasetWriter)`), once per name, and closes them all when it stops.
- The agent polls inputs at a configurable rate and appends only on updates.
- Recording is best effort, and this is a deliberate trade rather than an oversight. Each input arrives over a one-slot `pimm` signal where a new value overwrites one still unread, so a recorder that stalls for longer than the gap between two samples loses the older one — commands exactly as much as camera frames or arm state. An episode is what the recorder managed to observe, not a guaranteed-complete log of what happened; treat a missing sample as possible in any analysis that counts them.
- A separate `command` channel controls episode lifecycle.
- Every message coordinate is saved: emission, first delivery, and optional producer timelines.
  Training joins, export, and analysis use `harness.world`, then `received.world`, then legacy `recorded`
  (`eval_vocabulary.timeline.recording_timeline`).
  Playback uses `harness.world` when present and otherwise `recorded`.
  Replay of data collection recordings requires an explicit `received.world` timeline.
  Pass `--timeline=received.world` to `positronic/replay_record.py` for these recordings.
- `positronic.dataset.transforms.quality.cmd_delay_ms` gives the delay of the measured arm pose behind its
  commands. On `emitted.wall` it holds the transfer of the command, the driver's loop and the motion of the arm.
  On `harness.wall` it also holds the transfer of the pose to the harness.

`Serializer` is a pure function that know how to translate the incoming data into a format that `SignalWriter` can accept:
- A serializer receives the latest value for the input and can return:
  - Transformed value: recorded under the same input name.
  - Dict of suffix -> value: expanded and recorded as `name + suffix` for each
    item (use empty suffix `""` to keep the base name as-is).
  - `None`: the sample is dropped (not recorded).
- Omitting the serializer (or passing `None`) records the value unchanged.

Built‑in serializers (`positronic.dataset.serializers.Serializers`)
- `transform_3d(pose: Transform3D) -> np.ndarray`
  - Returns `[tx, ty, tz, qw, qx, qy, qz]` (shape `(7,)`).
- `robot_state(state: roboarm.State) -> dict | None`
  - Expands to `{'.status': status, '.q': q, '.dq': dq, '.ee_pose': transform_3d(ee)}`; every sample is
    recorded whatever the status.
- `robot_command(command) -> dict`
  - `CartesianPosition(pose)` -> `{'.pose': transform_3d(pose)}`
  - `JointPosition(positions)` -> `{'.joints': positions}`

Lifecycle
- `START_EPISODE`: opens a new episode in the dataset the command names and applies provided static
  metadata (`DsWriterCommand.START(output_path, static_data)`). A command that names no path opens an episode
  that records nowhere, so the `STOP_EPISODE` that ends it is as ordinary as any other.
- `STOP_EPISODE`: finalizes the episode (applies static data then closes).
- `ABORT_EPISODE`: aborts and discards the episode directory.

## `DsPlayerAgent` (dataset player)

Import from `positronic.drivers.recording.ds_player_agent`.

`DsPlayerAgent` replays recorded `Episode` objects back into a live `pimm` world by streaming signal values on demand. It mirrors the lifecycle style of `DsWriterAgent`, making it easy to pipe existing datasets through simulators, robots, or other consumers.

Component layout
- Outputs are dynamically declared via `player.outputs[name]` before playback begins; every declared name must map to a dynamic signal in the episode. Static-only items raise `ValueError`, and missing signals raise `KeyError` so wiring mistakes surface immediately.
- `command` receives control messages. `DsPlayerStartCommand(episode, start_ts=None, end_ts=None, timeline=None)`
  starts playback on the selected timeline, optionally restricting the time window.
  `DsPlayerAbortCommand()` stops immediately without emitting `finished`.
- `finished` emits the originating `DsPlayerStartCommand` once all scheduled samples have been streamed.
- `poll_hz` (default `100 Hz`) governs how frequently the agent checks for new work.

Playback semantics
- `timeline` selects the nanosecond clock used for scheduling and command bounds. When omitted,
  playback uses `harness.world` when present and otherwise `recorded` for legacy data.
  Other timelines require an explicit name. Every requested output must expose the selected
  timeline. Window selection uses the dataset's carry-back semantics.
- Playback anchors the first sample to the world clock when `START` is handled and preserves
  inter-sample spacing. Messages carry this scheduled time as `playback.scheduled`; pimm stamps
  their actual emission and first delivery times.

Typical use cases
- Driving robots or simulators from a stored episode while optionally recording the run again. See [`positronic/replay_record.py`](../../replay_record.py) where `DsPlayerAgent` feeds a Mujoco simulation and simultaneously streams into a `DsWriterAgent` to capture the replay.
- Scrubbing subsets of an episode (via `start_ts`/`end_ts`) for debugging or visualization tools without rewriting the dataset.
- Streaming into analysis pipelines that expect live `pimm` signals; consumers just connect to `player.outputs[...]` as if they were real hardware feeds.
