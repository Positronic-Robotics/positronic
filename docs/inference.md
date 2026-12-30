# Inference Guide

Deploy trained policies for evaluation and production use. Positronic supports local inference (model loaded on robot/simulator machine) and inference with remote server (model runs on a separate GPU server, over a websocket or gRPC).

## Inference with Remote Server

Positronic's unified session protocol connects any hardware to any model (LeRobot, GR00T, OpenPI); the same frames cross either wire, a websocket or gRPC. A heavy model (OpenPI needs ~62GB, GR00T ~8GB) runs on GPU hardware separate from the robot/simulator machine.

Each server loads one model at launch and serves it through a `PolicyDeployment`: a
client processor stack, an optional server codec and an optional model input. The handshake declares the
client stack, which `RemotePolicy` builds automatically. Each vendor supplies named
deployment configs as server subcommands, such as `groot-server droid`.

**Start inference server:**
```bash
# The subcommand pairs a model with a pipeline; --model.* names the checkpoint.
# A pose pipeline also takes --pipeline.ee_frame: the EE frame the checkpoint speaks.
# LeRobot (SmolVLA — 0.4.x)
cd docker && docker compose run --rm --service-ports lerobot-server ee \
  --model.checkpoints_dir=~/checkpoints/lerobot/experiment_v1/ \
  --pipeline.ee_frame=@positronic.cfg.codecs.gripper_frame

# LeRobot (ACT — 0.3.3)
cd docker && docker compose run --rm --service-ports lerobot-0_3_3-server ee \
  --model.checkpoints_dir=~/checkpoints/lerobot/experiment_v1/ \
  --pipeline.ee_frame=@positronic.cfg.codecs.gripper_frame

# GR00T
cd docker && docker compose run --rm --service-ports -v "$PWD/groot-data:/data" groot-server droid \
  --model.model_source=/data/checkpoints/experiment_v1/

# OpenPI
cd docker && docker compose run --rm --service-ports openpi-server ee \
  --model.checkpoints_dir=~/checkpoints/openpi/experiment_v1/ \
  --pipeline.ee_frame=@positronic.cfg.codecs.gripper_frame
```

Check server: `curl -X POST http://localhost:8000/api/v1/keepalive` answers once the model has loaded and warmed.

**Run inference:**
```bash
# Simulation
uv run positronic eval run --eval=.sim.positronic.stack_cubes \
  --policy=.remote \
  --policy.address.host=localhost --policy.address.port=8000 \
  --output_dir=~/datasets/inference_logs/exp_v1

# Hardware — the same command against a rig's eval
uv run positronic eval run --eval=.real.droid.pick_place \
  --policy=.remote \
  --policy.address.host=gpu-server --policy.address.port=8000 \
  --output_dir=~/datasets/inference_logs/franka_eval
```

`--eval` names what runs: a whole benchmark, a suite, or one task. [Evaluation](evaluation.md) lists the targets and the flags that shape a sweep — `--eval.trial_count`, `--inference_charge`, `--timing`. (`positronic-inference sim` is a shorthand for the same command with `--eval=.sim.positronic.stack_cubes` fixed.)

**Flags name the endpoint.** `--policy.wire` is the transport by name — `websocket`, `websocket_tls`, `websocket_unix`, `grpc`, `grpc_tls` or `modal_websocket_tls`; the `_tls` members dial a TLS front, and `websocket_unix` a Unix socket (below). Each wire then takes its own address, and `--policy.address.*` fills it: `--policy.address.host` and `--policy.address.port` for a network wire (`8000` is every vendor server's websocket default; a TLS front answers on `443`), or `--policy.address=@positronic.cfg.policy.socket_address --policy.address.uds=…` for `websocket_unix`, which names no host and no port. `--policy.address.query` carries the session params:

```bash
uv run positronic eval run --eval=.sim.positronic.stack_cubes \
  --policy=.remote \
  --policy.wire=websocket_tls --policy.address.host=gpu-server --policy.address.port=443 \
  --policy.address.query='fps=10'
```

**A Unix socket reaches a server on the same machine.** `--policy.wire=websocket_unix --policy.address=@positronic.cfg.policy.socket_address --policy.address.uds=/run/policy.sock` dials the socket a server bound with `--websocket.served_address=@positronic.offboard.server.socket_at --websocket.served_address.uds=/run/policy.sock`, over no network. `--policy.address.query` names session params as it does on any other wire; this wire's address has no host and no port to fill. Use this carrier for a policy process that runs beside the harness and has no network interface of its own.

**Credentials stay off the command line.** A token rides a header instead. It stays off the command line too: `save_run_metadata()` writes `sys.argv` beside the run's episodes. Three policy configs build the header:

- `.authed_remote` — a bearer token read from `AUTH_TOKEN`, which it raises about when that is unset. Every endpoint [`workflows/nebius/serve.sh`](../workflows/nebius/README.md) creates is gated this way, whether the server checks the token itself or a proxy in front of it does.
- `.nebius_remote` — the same header, with the Nebius token fetched for you (see [the Nebius workflow README](../workflows/nebius/README.md#authenticated-inference)).
- `.file_authed_remote` — any header set, read from the JSON object in the file at `--policy.headers.path`.

```bash
uv run positronic eval run --eval=.sim.positronic.stack_cubes \
  --policy=.file_authed_remote \
  --policy.wire=websocket_tls --policy.address.host=<endpoint-managed-host> --policy.address.port=443 \
  --policy.headers.path=~/.config/endpoint/headers.json \
  --output_dir=~/datasets/inference_logs/exp_v1
```

**A slow-starting endpoint takes a longer dial.** `--policy.open_timeout` bounds one connect (10 s by default), and `--policy.connect_deadline` bounds the whole session opening with its retries (900 s). No connect, status wait or retry lasts past the deadline. Inside it, `--policy.unresolved_host_deadline` bounds the retries while the resolver has no answer for the host name (300 s). Some endpoints hold a connect while they start a backend, and start one more backend for each connect the client gave up on. Give them an `open_timeout` and a `connect_deadline` as long as the cold start: one dial then waits through it.

```bash
uv run positronic eval run --eval=.sim.positronic.stack_cubes \
  --policy=.file_authed_remote \
  --policy.wire=websocket_tls --policy.address.host=<endpoint-managed-host> --policy.address.port=443 \
  --policy.headers.path=~/.config/endpoint/headers.json \
  --policy.open_timeout=900 \
  --output_dir=~/datasets/inference_logs/exp_v1
```

**A Modal Server with sticky sessions takes `modal_websocket_tls`.** Its URL ends in `.modal.direct`, and its edge refuses every request without a Modal session token. The wire starts a Modal session with the header file's proxy credentials, dials with the session's token, and ends the session when the connection closes, so one session uses one container. The wire's [README](../wire/README.md#a-modal-server-with-sticky-sessions) states how it waits for a cold start and how a reconnect reaches the same container. It needs no long `open_timeout`.

```bash
uv run positronic eval run --eval=.sim.positronic.stack_cubes \
  --policy=.file_authed_remote \
  --policy.wire=modal_websocket_tls --policy.address.host=<app>-server.eu-west.modal.direct --policy.address.port=443 \
  --policy.headers.path=~/.config/modal/headers.json \
  --output_dir=~/datasets/inference_logs/exp_v1
```

**Session parameters** are `--policy.address.query`, a query string: the server applies them as overrides to its pipeline config, so you can tune the served pipeline without restarting the server. Keys are dotted paths into that config and values are JSON literals, forwarded verbatim so they arrive exactly as written (`fps=10`, `pad=false`, `name="s3"`).

Session parameters reach the pipeline only. The model (`--model.checkpoints_dir`, `--model.checkpoint`, device...) is fixed at server launch, and a key that names it is an unknown key. A server serves one checkpoint; to serve another, start another server. Bad params fail at connect with a clear server error. Full rules in the [Offboard README](../positronic/offboard/README.md).

**The server declares data preparation.** Its client stack can contain
`TransformImages` to bound uploaded frames and `ChangeEEFrame` to convert poses.
The client JPEG-encodes each frame unless the deployment sets `compress_images=False`. The
websocket wire adds no other compression: neither end accepts permessage-deflate. The model returns
full chunks; client scheduling emits commands immediately when they become due.

**The handshake is recorded as the server sent it.** Every episode stores the server's handshake metadata under `inference.policy.server.*`. The client reads the declared stack, `compress_images`, `needs` and `ee_frames` from it. A `prompt` field there is the server's own field, and positronic gives it no meaning.

The run wires one instruction source to the harness, usually the driver or the simulator. Policy observations carry
the latest text under `task` once the source publishes it. The recording's `eval.instruction` signal records the
first text the policy receives and each change. Episode metadata stores the latest text the harness read under
`task`. The harness clears the instruction before answering the rollout. An instruction published between episodes
is available on the first observation of the next episode.

## Running on the same machine

Run the model server beside the robot or simulator, then connect with
`--policy=.remote --policy.address.host=localhost`. A Unix socket also works, using
the address configuration above. The same model and processor APIs apply whether
the server is local or on another machine.

## Public VLM / LLM APIs

The [LLM policy](../positronic/vendors/llm/README.md) calls OpenAI, Anthropic, Google, or an OpenAI-compatible endpoint directly from the rig. It needs no Positronic inference server. Install the matching provider extra (`llm-openai`, `llm-anthropic`, or `llm-google`) and select `--policy=@positronic.vendors.llm.policy.llm` with a model name and provider credentials.

The model sees measured hand state and camera images, then requests one bounded absolute hand move at a time. The existing robot driver performs inverse kinematics. Each episode has its own conversation and transcript.

## Who Decides Episode Boundaries

Something has to say when an episode starts and when it finishes.

**Unattended — `positronic eval run`:** a driver walks the eval's tasks, `--eval.trial_count=10` episodes back-to-back. Each ends when its benchmark reports the task done, when the policy ends it, or when the task's timeout expires (`--eval.timeout=60`, seconds per episode). Each task runs once, and a failed episode, a `pimm.SignalError` too, ends the run. Batch evaluation with nobody in the loop.

**Keyboard — `positronic-inference real`:** press `s` to start an episode, `p` to stop and save, `q` to quit. Headless — it renders nothing — and it takes `--next_task`, `--embodiment`, `--policy` and `--output_dir`. `--next_task` names the config that makes each trial, one per press. The default draws a new start pose for every one of them. Set the goal with `--next_task.instruction="..."`. An episode that fails is logged, and `s` starts the next one. Manual evaluation and debugging on hardware.

**Browser — `positronic-inference web`:** a page at `http://127.0.0.1:8080/` shows a live tile for each camera that the policy observes. Start opens an episode on the trial `--next_task` makes. Finish ends it with a pass or fail verdict. When the policy ends the episode, the page shows `Ended by policy` and records no verdict. The instruction field shows the configured instruction. Before Start, an edit becomes an override that stays in force until Reset to configured. During an episode, edit the text and click **Update** to apply it. The next episode starts with its usual configured text or pre-run override. It takes the flags of `real`, plus `--host` and `--port` for the page. The page serves on localhost; reach it from another machine over an SSH tunnel. `--host=0.0.0.0` lets anyone who reaches the machine start an episode. An episode that fails, for example on a home move that stops short, records nothing. The page shows its error, and Start runs the next episode. End run on the page, or Ctrl-C, ends the run: each device runs its own shutdown, and the program exits. The page refuses End run while an episode is open. Each recorded episode stores the latest instruction the harness read (`task`), whether it started with an override (`eval.instruction_overridden`), its number in the run (`eval.trial_index`), and how it ended: the verdict (`eval.success`) after Finish, `eval.ended_by` and `eval.policy_end` after a policy end, or `eval.terminated = False` after the timeout.

`positronic-inference web_eval` opens the same page on the embodiment of an eval, `--eval` in place of `--embodiment`. Each episode then also records the signals of `Eval.privileged`, such as a camera that the policy does not observe. The page shows no tile for such a camera and no error when it fails: the log and the static items `privileged_faults.<name>` show the error. Each Start takes the next trial of the eval, and the first trial follows the last one, so the operator decides the number of episodes. `--eval.instruction` and `--eval.timeout` set the trials of an eval in `positronic.cfg.eval.real`. An episode ends at the timeout of its trial.

Browser mode requires a serializable policy. `RemotePolicy` is supported.

A person can also be the policy: [Teleoperation](../positronic/teleop/README.md) runs a human trial in VR through the same eval.

A custom driver, such as a foot pedal or rig UI, calls `perform_task` with the trial, its policy, and an unopened
dataset writer. By default, the driver publishes the trial's text on its `instruction` emitter before making the
call. To use an external instruction source, pass its emitter to `run_world(..., instruction=source)`. The harness
opens the writer and answers with the terminal payload or the error that failed the episode. The driver decides
whether to run another trial. [KeyboardOperator](../positronic/inference.py) is a worked example.

**A device in error fails only its episode.** A device driver emits a `pimm.SignalError` on its observation signal while the device gives no data or takes no commands, for example after a camera drops off the USB bus or an arm loses its controller. The harness reads that value before the policy does. It discards the episode, records nothing, and answers the ask with that `SignalError`. A pressed emergency stop is the exception: a `DeviceFault` of the kind `E_STOP` ends the episode at the read that finds it, before a `done`, the timeout and the error of another device. After that read the harness sends no command, and it does not move the rig back. It keeps the record and answers the ask with `eval.ended_by = operator`. The harness does not run the task again. The driver decides what follows, as it does for any failed episode: `positronic eval run` ends the run. The device driver keeps the error as the newest value on the signal until a ready call or a recover call repairs the device. A repair that needs a step a ready call must not take, such as one that needs a person at the rig, waits for a recover call, and the ready call answers with the error. A device driver that stops emitting without a `SignalError` leaves the policy on the last value it sent. Each driver documents its own faults and repairs in its code.

**A device error names its kind.** A device driver emits a `positronic.drivers.faults.DeviceFault`, a subclass of `pimm.SignalError`. Its `kind` field is a `FaultKind`: `E_STOP` for a pressed emergency stop, `CAMERA` for a camera, `ARM` for an arm, and `GRIPPER` for a gripper. The kind names the device that failed, so an arm that also drives its gripper puts its `ARM` fault on the grip too when the arm fails. A consumer reads `kind` to tell the faults apart. A device failure that the driver knows, such as a lost bus or a lost controller, never leaves the driver as a raised exception. The device's signal carries it, and a call to the driver, such as a move or a ready call, answers with the same `DeviceFault`, with the raw error as its `__cause__`. A command streamed with no answer reports its failure only on the signal. A malformed command answers with its own error. The error keeps its kind and its cause when it crosses a process boundary.

**The client raises a `PolicyCommandError` for a policy's stack or answer that it cannot use.** The error is `positronic.policy.PolicyCommandError`, a subclass of `ValueError`, and the error that refused the policy's data is its cause. It comes from:

- `Codec.run` or `Codec.wrap`, when a codec cannot decode a command the policy returns.
- `RemotePolicy`, when it cannot build the client stack that the server declares, or cannot use the metadata that the server states: metadata that is not a mapping, a v3 stack whose metadata does not compose, or two different frames for one pose.
- `RemotePolicy`, when that stack, or its check of a step, raises a `KeyError`, `TypeError`, `ValueError`, `IndexError` or `AttributeError` on an answer or an observation. Example: a v3 answer whose command channel name is bytes.
- `RemotePolicy`, when a step from that stack puts no command object at a robot command channel.
- The harness, when a step names a channel that the embodiment does not take.
- The harness, when a policy sends a pose command on a channel and states no `ee_frames` entry for the pose of that channel.

An error that the policy itself raises reaches the caller unchanged, and so does a server's error answer, a timeout or a lost connection.

**Every device is ready before an episode starts.** Before each episode, the harness calls each handler in `Embodiment.ready_handlers` with no argument, then the prepare handlers that the task names. A healthy device answers at once. A device that holds an error repairs first and answers when it gives data again. A device that cannot repair answers with its error. That error fails the ask, and the harness keeps serving asks. One error does not fail the ask: that of a camera that the policy does not observe, which an eval records through `Eval.privileged`. The harness logs it and starts the episode without that camera. The static items `privileged_faults.<name>` and `privileged_fault_ns.<name>` of the episode give how many errors the camera sent and how long it held them. `privileged_samples.<name>` gives how many of its samples the episode holds. A camera that sent no image since the run started has 0. A camera that stopped before the episode, with no error, has 1: the last image that it sent, which the episode records at its start. The next ask calls the handler again.

**A device in error is repaired between episodes.** A ready handler and the observation of its device share one name in `Embodiment`. The handler of a recording-only camera has the name of its input in `Eval.privileged`. Between episodes, the harness reads each such observation and input. When it carries a `pimm.SignalError`, the harness calls that handler at once, with no ask. It makes one call at a time, and calls again while the error stays. A ready handler with no observation or input of its name is called only before an episode. The arm and gripper drivers name their handlers this way, because a repair moves them. An observation in error with no ready handler of its name gets no call.

## Recording and Replay

Specify `--output_dir` to record runs as Positronic datasets. Recorded data includes robot state, camera feeds, actions, gripper commands, and timing information.

Replay recorded runs: `uv run positronic-dataset-viewer --dataset.path=~/datasets/inference_logs/run1 --port=5001` and open `http://localhost:5001` to review episodes, identify failure modes, and extract clips for dataset augmentation.

## Evaluation Workflow

Run inference with recording, review in the dataset viewer, score manually (success/partial/failure), repeat for 10-50 trials, calculate success rate and note common failure modes. To compare checkpoints, start one server for each and run the same evaluation against each server.

**Iteration:** Evaluate checkpoint → identify failures in server → collect targeted demos for failure modes → append to dataset → retrain → re-evaluate. Convergence typically occurs after 3-5 iterations.

## See Also

- [Training Workflow](training-workflow.md) – Preparing data and training
- [Codecs Guide](../positronic/policy/codecs/README.md) – Observation/action encoding
- [Offboard README](../positronic/offboard/README.md) – the session protocol and both wires
- Vendor guides: [OpenPI](../positronic/vendors/openpi/README.md) | [GR00T](../positronic/vendors/gr00t/README.md) | [SmolVLA](../positronic/vendors/lerobot/README.md) | [LeRobot ACT](../positronic/vendors/lerobot_0_3_3/README.md)
