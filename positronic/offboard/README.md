# Positronic Offboard Inference

This package implements the protocol and utilities for offboard policy inference, allowing robots or simulators to stream observations to a remote server and receive actions.

The server configuration examples describe `PolicyServer`. GR00T uses the lightweight `ModelServer` with codecs on the client.
See [GR00T serving](../vendors/gr00t/README.md#serve) for its CLI and session controls.

## Protocol

The protocol connects clients to callable models. Each deployment declares a client stack of
processors and codecs. A `PolicyServer` deployment can also have a codec and a model input around the server call.

### Wires

The protocol is a sequence of msgpack frames, and two wires carry them. Both carry the same frames in
the same order. The client side of each wire, and the facts both ends share, ship as the
`positronic-wire` distribution ([wire/README.md](../../wire/README.md)). The server transports,
shared message fields, pipeline descriptions and neutral value serialization live in
[`positronic-model-server`](../../model_server/README.md). Robot-command encoding and protocol
v2 support remain in `positronic.offboard.protocol`.

| Wire                       | `--policy.wire`                                   | Where it answers                                                  |
| -------------------------- | ------------------------------------------------- | ----------------------------------------------------------------- |
| WebSocket                  | `websocket`, or `websocket_tls` behind a TLS edge | the websocket wire's port, beside the keepalive route             |
| WebSocket on a Unix socket | `websocket_unix`                                  | the websocket wire's socket path, beside the same keepalive route |
| gRPC                       | `grpc`                                            | the gRPC wire's own port, beside the keepalive method             |
| gRPC over TLS              | `grpc_tls`                                        | a TLS edge in front of that same port                             |

- A client names its wire; nothing reads one off a URL. The WebSocket wire is the default, and a server
  serves gRPC only where `--grpc` names that wire.
- Each server wire carries the address it binds, and `serve` binds what it is given:
  `--websocket.served_address.port=9000` moves the WebSocket wire, and
  `--websocket.served_address=@positronic.offboard.server.socket_at --websocket.served_address.uds=/run/policy.sock` binds it
  to a Unix socket instead. `--grpc=@positronic.offboard.server.grpc --grpc.served_address.port=9001` serves the gRPC wire beside it,
  on an address of its own.
- `websocket_unix` reaches a server on the same machine, over no network, and
  `--policy.address=@positronic.cfg.policy.socket_address --policy.address.uds=…` dials it.
  A caller names the wire and then fills that wire's address, so a socket address carries no host and no
  port at all — on either end. Both paths are absolute: a relative one is resolved against whatever
  directory each side was started from, and the address refuses it. A socket is same-machine by
  construction, so there is no TLS member beside it.
- A gRPC session is one bidirectional stream on `/positronic.offboard.v1.Inference/Session`.
  No `.proto` file describes the frames.
- The keepalive call is beside the session: `POST /api/v1/keepalive` on the WebSocket wire, and the
  unary `KeepAlive` method of the same gRPC service. Both answer JSON.
- The session path, the query and the bearer token cross as the `positronic-session-path`,
  `positronic-session-query` and `authorization` metadata.
- Take the gRPC wire wherever it reaches. Python's WebSocket stack spends about 30 ms per
  846 KiB observation on framing; gRPC spends about 1 ms. Through a managed front the same
  observation round-trips in about 6 ms over gRPC and about 60 ms over the WebSocket.
- gRPC reaches through a managed HTTPS front. The front terminates TLS and must select HTTP/2
  over ALPN. The server binds a plaintext port and holds no certificate.
- On Nebius, declare the gRPC port as an HTTP port and dial it on `grpc_tls`, port 443.
  A `/tcp` port selects no ALPN protocol, and gRPC refuses it. See
  [workflows/nebius/README.md](../../workflows/nebius/README.md#serve-a-checkpoint-as-an-endpoint).

Both wires ping through a silent wait. A front drops a connection it reads nothing from (the managed
front after about 90 s), and the pings keep an inference open through that wait.

The keepalive call answers as an HTTP route on the address the WebSocket wire binds, a port or a Unix
socket, and as a unary call on the gRPC port.

### Authentication

`PolicyServer(auth_token=...)` gates every route below on `Authorization: Bearer <token>`, answering
`401` on the keepalive route, refusing the WebSocket upgrade before the session opens, and answering
`PERMISSION_DENIED` on the gRPC wire. `serve_model`, which every vendor CLI built on `PolicyServer`
calls, takes that token from the `AUTH_TOKEN` environment variable, so a secret never lands in the
process arguments. No token serves open, which is the usual shape on a trusted LAN; an empty one is a
broken secret and refuses to start. `InferenceClient(headers=...)` carries the header, and
`positronic.cfg.policy.authed_remote` fills it in from the same variable.

A plan file for the platform sends the token with `auth_token_file` on the endpoint (see
[client/README.md](../../client/README.md)). The `websocket`, `grpc` and `roboarena` wires have no TLS, so the token
travels in clear on them. Keep such a server on a private network, such as a tailnet, or put it behind a TLS wire.

### Endpoints

#### `POST /api/v1/keepalive`

Resets the server's idle timer, as a session does, and opens no session.

```bash
curl -X POST http://localhost:8000/api/v1/keepalive
```

**Response:**

```json
{ "alive_seconds": 1800 }
```

`alive_seconds` is the number of seconds the server stays alive after the call, if nothing else calls
it. It is `null` for a server with no idle timeout.

The server builds its model before it binds a wire, and the build warms the model (see
[`server.PolicyServer`](#serverpolicyserver)). So any answer means the policy is ready and warm. A server
that is still loading answers nothing.

A server without the call answers `404` on HTTP and `UNIMPLEMENTED` on gRPC, and the client raises
`wire.KeepaliveUnsupported`. On a `404` the client also probes the session route. If no session server
answers there, no positronic server is at the address, and the client raises `wire.ConnectRefused`.

#### `/api/v1/session`

Establishes an inference session with the server's model. The server loads one checkpoint at startup:
the configured one, or the latest available at that moment. To serve another checkpoint, start another
server.

**Example:**

- `ws://localhost:8000/api/v1/session` → over the WebSocket wire
- `localhost:9000/api/v1/session` → over gRPC

Each wire from the table above carries the same route, and each names the server its own way:
`websocket` and `websocket_tls` a host and a port with a scheme, `grpc` and `grpc_tls` a target, and
`websocket_unix` a socket path and no authority at all. A route below `/api/v1/session` opens no
session.

#### Session parameters

Query params on the session URL tune the served policy pipeline for that one session.
With `PolicyServer`, each key is a dotted path into the pipeline config, applied before the session is built.
`ModelServer` accepts only the parameters declared by its model:

```
ws://localhost:8000/api/v1/session?fps=10&horizon_sec=1.0
```

Rules:

- **Values are JSON literals.** The server parses each value as JSON (`10` → int, `false` → bool, `"hello"` → str); a value that does not parse passes through as a plain string, so a hand-typed `?tag=hello` works. The query travels verbatim — `InferenceClient` forwards whatever the URL already says — so a caller who means the string `true` rather than the boolean writes the quoted literal itself, percent-encoded: `?tag=%22true%22`.
- **Values never cause imports.** `PolicyServer` uses `Config.override_data`, which rejects Configuronic import syntax. `ModelServer` passes plain data to the model's session factory.
- **Duplicate keys are rejected.**
- **Params cannot change the loaded checkpoint.** The server builds the model once at launch. Session parameters configure the pipeline or the model's session state.
- **A configured pipeline accepts params.** A `PolicyServer` built from an already-instantiated pipeline rejects every param.

Any violation — including an unknown key — fails at connect: the server sends `{"status": "error", "error": ...}` and ends the session before anything moves, and the Python client raises `PolicyServerError` (a `RuntimeError` whose `answer` holds the server's text). Overrides apply per session, and the `local_stack` declared in the ready handshake reflects them.

The client names each part: `--policy=.remote --policy.wire=websocket --policy.address.host=gpu-host --policy.address.port=8000
--policy.address.query='fps=10'`, and forwards the query string verbatim. Credentials stay a
separate `headers` argument.

A warm-up session carries the header `positronic-session-purpose: warm-up` in `headers`, not a session
parameter. `ModelServer` gives its value to the model as `Model.session_purpose`. `PolicyServer` does not read it,
and opens a normal session.

### Session Flow

#### 1. Handshake

Upon connection, the server sends a ready packet with metadata:

```json
{
  "status": "ready",
  "protocol_version": 2,
  "session_id": "<server-issued ID>",
  "meta": {
    "type": "lerobot",
    "host": "localhost",
    "port": 8000,
    "checkpoint_path": "~/checkpoints/lerobot/experiment_v1",
    "checkpoint_id": "10000",
    "action_fps": 15.0,
    "action_horizon_sec": 1.0,
    "local_stack": {
      "seq": [
        {
          "name": "trajectory_player",
          "version": 1,
          "args": { "replan_on_error": true }
        },
        {
          "name": "inference_schedule",
          "version": 1,
          "args": {
            "fps": 15.0,
            "request_timing": { "reference": "before_end" },
            "merge": { "start": "after_previous", "horizon_sec": 1.0 },
            "latency_estimate": 0.0
          }
        },
        {
          "name": "restrict_image_size",
          "version": 1,
          "args": { "width": 224, "height": 224 }
        }
      ]
    },
    "compress_images": true,
    "positronic_version": "0.2.1"
  }
}
```

The client ignores all messages until it sees `status == "ready"` (status updates like `loading`/`waiting` may arrive first).

The session ID belongs to this connection and is separate from model metadata. `RemotePolicy.run()`
owns the session, includes its ID in each inference request, and records it in the episode as
`inference.policy.session_id`.

This metadata tells the client:

- Which checkpoint is loaded
- Server connection details
- Scheduler cadence (`action_fps`, `action_horizon_sec`).
- `local_stack` — processors and codecs composed by `"seq"`, with the first outermost.
  `RemotePolicy.run` starts these generators and supplies an ordinary remote inference callable.
  `InferenceSchedule` submits that callable and places the returned trajectories in time.
  `TrajectoryPlayer` emits their commands as they become due; the harness delivers them immediately.
  A codec outside the scheduler runs on every policy call and decodes each emitted command set,
  preserving the step's wake-up time. A codec inside the scheduler runs with submitted inference
  and decodes whole chunks. Declare an image codec inside the scheduler
  ([Images](../policy/codecs/README.md#images)). Codec specs also support `"par"` composition.
  Processor and codec names and versions resolve only through `COMPONENTS` in
  `positronic.policy.spec`, or through a Processor or Codec class that an installed package declares
  under its `WIRE_NAME` in the `positronic.policy.components` entry-point group. The client imports such a
  class only when a stack names it. An unsupported declaration fails before the policy emits commands.
- `compress_images` — whether the client JPEG-encodes frames before
  sending. It is true unless the deployment sets it false.
  The client sets the quality with `RemotePolicy(jpeg_quality=...)`, 90 by default, and
  each run records it in the episode metadata.
- `positronic_version` — the server's positronic version, for diagnosing declaration mismatches

#### Observation requirements

When a session opens, `RemotePolicy` combines `needs.observations` from the server and its declared
client stack. Every listed observation is required. The server may also read other state fields.
For example, a server that lists only `image.wrist` may still read joints, grip and task. The client
includes these additional fields as optional inputs in its [run signature](../policy/DESIGN.md#observation-signatures).

Two rules determine which images reach the client stack:

1. If the combined list names any primary cameras, select only those cameras. Otherwise select all
   primary cameras.
2. Select each extra output, such as a depth image or right stereo view, only if the list names its
   exact key. The same rule applies to camera metadata such as `camera_meta.exterior`.

| Camera keys in `needs.observations` | Images available to the client stack |
|---|---|
| None | All primary images |
| `image.exterior` | `image.exterior` |
| `image.exterior.depth` | All primary images and `image.exterior.depth` |
| `image.exterior.right` | All primary images and `image.exterior.right` |
| `image.exterior` and `image.exterior.right` | `image.exterior` and `image.exterior.right` |

Use `observations_entry` in a codec's `meta()` to declare the camera keys it reads. See
[Signals of a camera](../CAMERA_OUTPUTS.md) for the keys used by `image_observation` and `encode_depth`.

Invalid declarations raise `PolicyCommandError`. The client accepts `"helpers": []` and
`"pause_while_not_driving": false` in legacy metadata and rejects active requirements it cannot enforce.

#### Compatibility and deprecation

Protocol and component versions are independent positive integers. A server must announce protocol
v2 or later as `protocol_version` in its ready message. A component with no `version` means its **v1**.
The client reads the handshake before sending requests; it never probes an old server with new
messages. Protocol v2 uses the session-ID envelope and explicit end-session acknowledgement described
below. The URL's `/api/v1` prefix identifies the route; it does not select the inference-message protocol.

Each component leaf declares its own `version`. `seq` and `par` belong to the protocol grammar.
The client preserves the behavior of the requested version, translating older configurations when needed.
Published `chunked_schedule` v2/v3 and `rtc_schedule` v1 include playback, including when selected as
`latest`. New compositions declare `trajectory_player` and `inference_schedule` separately.
Unsupported versions fail with supported-version information.
`positronic_version` identifies the server build for diagnostics, not compatibility selection.

`positronic.offboard.server` serves v2, including its optional server codec and model input. `positronic_model_server.server`
serves v3: the same session envelopes carry native model results without robot-command interpretation. Its
full codec pipeline runs on the client, and image compression is explicitly selected by client components.
See [the lightweight server contract](../../model_server/README.md) for readiness, parameters and cleanup.

Published versions have three states in the protocol and component registries:

- **Supported:** an implementation is available without a warning.
- **Deprecated:** the implementation remains available, with an announcement date, earliest removal
  date, and migration instructions. Selection emits a visible warning, once per component version
  in a stack. The notice period is measured in calendar time.
- **Removed:** a later client release explicitly removes the implementation and retains the notice
  and removal date so the error explains how to migrate. Removal cannot precede the announced date.

Dates never disable an installed client. Reaching the earliest removal date leaves a deprecated
version working until an upgrade installs a release that explicitly removes it. No protocol or
component version is currently deprecated.

To evolve a component, add a `Version(factory)` under a new integer in `COMPONENTS` and set the
emitting class's `WIRE_VERSION`. Keep the old factory and its input/output behavior. Its input includes
the argument names that a spec can give and the names that a spec must give, so a new argument or a new
default needs a new version.
Breaking changes to message shapes or composition grammar instead need a new protocol version. Mark a version
deprecated by attaching `Deprecation(announced_on, remove_after, replacement)` to its registry entry;
removal replaces the factory with `None` and records `removed_on`. Both registries use the same
validation in `positronic.utils.versions`. Compatibility tests cover wire messages and behavior,
including chunk timing and fault cancellation.

#### 2. Status Updates

The server loads its checkpoint before any wire binds, so every session opens on a loaded model. A
load can take minutes (OpenPI and GR00T take 120-300 s), and its progress goes to the server log.

The protocol keeps the `loading` and `waiting` statuses. The client gives the handshake 30 s per
message, and logs each status it receives before `ready`:

```json
{
  "status": "loading",
  "message": "Loading checkpoint 10000, please wait..."
}
```

#### 3. Inference Loop

After handshake, the client streams observations and receives actions:

**Client → Server (Observation):**

Keys are flat strings — the dots are literal, not nesting. Arrays travel as numpy, not base64.
The [observation requirements](#observation-requirements) determine which images the client selects.
Each frame travels as JPEG unless the deployment sets `compress_images` false. `deserialise()` decodes
each frame to the uint8 array below. [Connect your model](../../docs/connect-your-model.md) carries
the full key table and the JPEG envelope.

```json
{
  "session_id": "<server-issued ID>",
  "observation": {
    "robot_state.ee_pose": [0.5, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
    "robot_state.q": [0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.8],
    "grip": 0.04,
    "image.wrist": "<uint8 (H, W, 3)>",
    "image.exterior": "<uint8 (H, W, 3)>",
    "task": "pick up the red cube"
  }
}
```

**Server → Client (Actions):**

For `PolicyServer` deployments, `result` is a **list** of command dicts, one per action in the predicted chunk. The client
scheduler supplies timing; commands carry no timestamps or end-of-chunk sentinel.
`robot_command` carries the control command, and a rig with more than one arm names the channel per arm
(`robot_command.left`). GR00T returns the native model result; its declared client stack converts that result into commands:

```json
{
  "result": [
    {
      "robot_command": {
        "type": "cartesian_pos",
        "pose": [0.51, 0.21, 0.31, 1, 0, 0, 0, 1, 0, 0, 0, 1]
      },
      "target_grip": 0.02
    }
  ]
}
```

Beside `result`, an answer can carry `usage`: a mapping of what the session spent so far, such as the token counts of
an API model. Each answer carries the running totals, so the latest one holds the total. The server sends it when
`model.usage(session_id)` gives one. `RemotePolicy` records the `usage` of the latest answer as
`inference.policy.usage`. A server that sends no `usage` gives the episode no `usage` keys.

A command's `type` selects the fields beside it: `cartesian_pos` (`pose`), `joint_pos` (`positions`), `joint_delta` (`velocities`), and `cartesian_delta` (`delta`, `frame`). A pose is translation followed by a row-major 3x3 rotation.

Every command may carry a `mode`, itself a tagged mapping naming the control law to execute under: `{"type": "position_control", "stiffness": [...]}` or `{"type": "impedance", "kq": [...], "kqd": [...], "kx": [...], "kxd": [...], "frame": [...]}`. Omit `stiffness` to take the arm's own gains — an empty list is refused. An impedance `frame` is a pose in the same form, measured from the rig's control frame: the point where the Cartesian stiffness acts. Omit it and the stiffness acts at the control frame. The Franka arm refuses a `frame` with a rotation. Omit `mode` entirely and the arm runs its native law. `positronic.offboard.protocol` reads that mapping into the typed command the drivers dispatch on, so a server written against another stack sends it as plain data; one built on positronic may instead put a `positronic.drivers.roboarm.command` instance here and let `serialise` encode it.

**Server → Client (Error):**

```json
{
  "error": "Shape mismatch: expected (7,) but got (6,)"
}
```

The server passes the encoded observation to `model(obs, session_id=...)`; codecs receive only the
observation. An ID from another connection returns an error and closes the requesting session
before invoking the model. The other session stays open; no replacement session is created automatically.

#### 4. End the session

After inference finishes, closing the policy run sends:

```json
{ "session_id": "<server-issued ID>", "end_session": true }
```

The server calls `model.end_session(id)` and acknowledges with the same message. The client then
closes the connection. The loaded model stays available for other sessions. ACT retains no episode
state, so its `end_session` does nothing. A disconnected client also triggers session cleanup after
any running inference finishes. Reconnecting creates a new session ID.

#### Call records

`RemotePolicy` and `RoboarenaPolicy` record each call with `telemetry.append`, as series under `call.`. The episode
keeps them as `policy.log.call.*` ([policy design](../policy/DESIGN.md#recording-and-logging)):

| Series | Holds |
|---|---|
| `call.id` | the `call_id` of the observation; a call whose observation has no `call_id` records none. `RoboarenaPolicy` records none: its codec keeps only the keys of the server |
| `call.sent_ns`, `call.answered_ns` | the episode-clock times of the start of the call and of its answer |
| `call.elapsed_ms` | the time from the send to the answer |
| `call.served_ms` | the compute time of a server that reports its timing |
| `call.uplink_ms`, `call.downlink_ms` | the one-way times of a server that stamps them |
| `call.answer` | the answer as the wire carried it |
| `call.request` | the observation as sent, in the encoding of the wire; each bytes value, each array of three or more dimensions and each value in a wire envelope, such as an image, is in place of its shape and the SHA-256 of its encoding |
| `call.error` | the failure of a call that raised |

`call.answer` keeps each field of the answer, so a server puts a value into the episode as a field of its answer.
`InferenceSession.infer_reply` and `RoboarenaClient.infer_reply` give the result of a call and the bytes of its answer.

### Key Benefits

**Unified API:** All vendors implement the same protocol, so swapping models is as simple as changing the server:

```bash
# LeRobot server (SmolVLA — 0.4.x); the subcommand names the codec pipeline
cd docker && docker compose run --rm --service-ports lerobot-server ee \
  --model.checkpoints_dir=~/checkpoints/lerobot/exp_v1 \
  --pipeline.ee_frame=@positronic.cfg.codecs.gripper_frame

# GR00T server (swap hardware code stays the same)
cd docker && docker compose run --rm --service-ports groot-server droid \
  --model.model_source=~/checkpoints/groot/exp_v1

# Client connects the same way
uv run positronic eval run --eval=.sim.positronic.stack_cubes \
  --policy=.remote \
  --policy.address.host=localhost --policy.address.port=8000
```

**One checkpoint per server:** A server serves the checkpoint it was launched with. To compare
checkpoints, start one server for each.

**Python Client:** A Python client (`positronic.offboard.client.InferenceClient`) handles the protocol. The API is in alpha and may change.

Servers can set `Session(max_in_flight=...)` above its default of one to pipeline the calls of a client stack that
keeps no state between encodes. The client runs a stack that keeps such state, such as one with `EncodeVideo` or
`ChangesOnly`, one call at a time.
The ready handshake carries this setting separately from metadata.
Each remote session owns its workers and limit: calls occupy capacity until their answers are read
or cancelled calls finish. Sessions share episode timing and completion delivery, without a shared
worker limit or an additional waiting queue.
Replies must arrive in actual send order, including `None`
and errors; observation timestamps need not arrive in order and are the server's responsibility.
At capacity, the scheduler skips new samples and records `skipped_samples` in episode
metadata. A pending `replan_now` survives skipped samples and remains available to the recipe's
observation codecs. The first inference establishes the session before pipelining begins.

In every scheduling mode, `InferenceSchedule` adds a `call_id` starting at zero and increasing
with each accepted submission. IDs identify submission order, which can differ from arrival order.
Each call also carries `call_timings`: a list of `{call_id, elapsed_sec}` records for completed calls,
including those that returned `None`. Elapsed time runs from runtime submission to callable completion.
Records accumulate until the next accepted submission; skipped samples do not discard them.
There is no final flush after the run ends. These are ordinary observation fields: the server's
recipe must preserve them if it uses them. Direct callers supply their own IDs and feedback.

On `replan_now`, predictions from already submitted calls are ignored, but those calls still finish
and contribute timing feedback. Their observations remain available to the server's history.

## Real-time chunking

Real-time chunking (RTC) predicts a new action chunk while the client executes
queued commands. It combines local scheduling and remote prediction through the
policy API's [composition model](../policy/DESIGN.md#composability).

The division of responsibility follows where the information is available:

- **The client owns the timeline.** It samples observations and plays commands on its clock.
  The recipe chooses how predictions are placed on that timeline; playback follows their assigned
  times, skipping elapsed actions.
- **The server owns model semantics.** An ordinary inference call can contribute history, produce
  a prediction, or return `None` to leave the plan unchanged. This lets a periodic server choose
  its prediction moments without a separate caching protocol.
- **Submission order governs replacement.** The scheduler consumes answers in `call_id` order,
  so encoding or network delays do not decide which prediction supersedes another. Transport
  replies still follow actual send order to match each answer to its request.
- **Timing feedback reports facts about calls.** The client reports completed calls without
  classifying their purpose. The server knows which timings matter for its model and how to use
  them for conditioning. `elapsed_sec` ends at callable completion; handling the answer and
  playing its commands happen separately.

For RTC, the client supplies the whole remaining plan as a snapshot at observation time, alongside
completed call timings. The server chooses its conditioning window and which actions to freeze or
blend. Predictions produced after that snapshot are known to the server through its own results.

The prefix represents planned commands in model action units. If command
preparation changes a grip prediction from `0.7` to `1.0`, the prefix reflects
`1.0`. It describes intended commands, not measured physical motion.

Latency and offsets are in seconds. The prefix's start within the preceding
prediction identifies its source actions; its start relative to the observation
says when they are due. With the original action spacing preserved, the server
knows the remaining times from its action rate. Relative offsets avoid requiring
synchronized client and server clocks.

Action codecs encode commands at a configured input path through ordinary
`encode()` calls. Observation codecs, field selection and packing compose with
them to prepare the request explicitly. The scheduler owns the local context;
the model's recipe maps it to the adapter's input format, just like state and
camera observations. The transport wrapper does not interpret RTC fields.

A complete prefix can support stateless inference, but models may retain session
history. [GR00T](../vendors/gr00t/README.md#real-time-chunking) uses cached pose
predictions alongside client-supplied joint and grip targets.

## Replay an episode

`positronic.offboard.replay_episode` plays the observations of a recorded episode to a policy server. The client stack
that the server declares runs as on a rig. The clock of the episode stops during each call. Each command prints beside
the command that the episode recorded at the same time.

A public episode is at `s3://positronic-public/datasets/droid-3cam-pi05/v1/`. In it, the π0.5 DROID policy of the
`positro/pi05-droid` image takes a marker out of a mug on a Franka DROID rig, in 90 s. The episode records
`image.exterior`, `image.exterior_2` and `image.wrist` at 1280 × 720, the arm state, the grip and the policy commands.

Make one call on the observation 10 s into the episode:

```bash
uv run python -m positronic.offboard.replay_episode \
  --dataset.path=s3://PUBLIC@positronic-public/datasets/droid-3cam-pi05/v1/ \
  --policy.address.host=localhost --policy.address.port=8000 \
  --start_sec=10 --calls=1
```

`PUBLIC@` reads the bucket with no credentials. The tool prints each command of the answer at the time that the client
plays it. In this output, the server answers the joint positions that it gets:

```
Episode of 89.9 s on harness.world: 'Take the marker out of the mug and put it on the table'
Observations sent: ['grip', 'image.exterior', 'image.exterior_2', 'image.wrist', 'robot_state.dq', 'robot_state.ee_wrench', 'robot_state.q', 'robot_state.status']
  10.000 s  call 1 answered in 79 ms
  10.000 s  robot_command = JointPosition(positions=array([-0.011,  0.497, -0.035, -1.583,  0.104,  1.535,  0.156], dtype=float32), mode=None)
  10.000 s  target_grip = 0.7372549019607844
  10.000 s  recorded robot_command.joints = [-0.011  0.504 -0.034 -1.575  0.106  1.526  0.175]
  10.000 s  recorded target_grip = 1.0
  10.067 s  robot_command = JointPosition(positions=array([-0.011,  0.497, -0.035, -1.583,  0.104,  1.535,  0.156], dtype=float32), mode=None)
  ...
1 calls answered
```

- Remove `--start_sec` and `--calls` to play the whole episode. `--end_sec` stops the play at that time.
- `--dataset.path` also takes a local directory, such as the `--output_dir` of an eval. `--episode` selects an
  episode of a dataset that holds more than one.
- The server gets `robot_state.ee_pose` only when it states the frame of that pose, at the site the recording
  reports it at, as on a rig
  ([State the end-effector frame](../../docs/connect-your-model.md#state-the-end-effector-frame)).
- Each observation comes from the recording, whatever the server commands.
- The recorded commands are the commands of π0.5. Compare the type, the size and the range of your commands with them.
- A command on a channel that the episode records no command on prints with the mark
  `(the episode records no command on this channel)`. The tool does not refuse it, because a rig can take a channel
  that the recorded policy did not use.
- A pose command whose frame the server does not state stops the play with a `PolicyCommandError`. A rig refuses the
  same step.
- `--calls` is the most calls that the client sends. The play stops when the client asks for one more call.

### Replay to a remote server

Name the public host and port of the server:

```bash
uv run python -m positronic.offboard.replay_episode \
  --dataset.path=s3://PUBLIC@positronic-public/datasets/droid-3cam-pi05/v1/ \
  --policy.address.host=policy.example.com --policy.address.port=8000 \
  --start_sec=10 --calls=1
```

For a server with a token and TLS, put the token in `AUTH_TOKEN` and add
`--policy=@positronic.cfg.policy.authed_remote --policy.wire=websocket_tls --policy.address.port=443`.
For a server on the gRPC wire, add `--policy.wire=grpc`, or `--policy.wire=grpc_tls` behind a TLS edge.

## Classes

### `server.PolicyServer`

Serves one `Model` through a `PolicyDeployment` with explicit `local`, `codec` and `model_input` arguments. The server
calls `build_model` once, when `serve` starts, and the model it returns owns the loaded resources and
reports its checkpoint in `meta()`. `build_model` warms the model before it returns: it runs one inference
with `server_utils.warmup`, on an observation that the model defines. The client receives one stack spec containing its processors and codecs.

Two optional codecs wrap the model's call on the server, `codec` outside `model_input`:

- `codec` converts between the robot and generic data. It selects the observation fields, prepares the state and the
  images, and decodes each action to robot commands.
- `model_input` holds the format of one model: its field names, its image layout, its prompts. It encodes the output of
  `codec` for the model, and decodes the model's output to plain data (arrays, numbers, strings) for `codec`.

The session metadata holds the `meta` of both. The two must not state different values under one name.

```python
from positronic.offboard.server import PolicyServer
from positronic_model_server.server_wire import ServedHostPort
from positronic_model_server.websocket_wire import WebsocketWire
from positronic.policy import Sequential
from positronic.policy.codecs import ResizeMode, TransformImages
from positronic.offboard.spec import PolicyDeployment
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer

pipeline = PolicyDeployment(
    local=Sequential(
        TrajectoryPlayer(),
        ChunkedSchedule(fps=15, horizon_sec=1.0),
        TransformImages(224, 224, mode=ResizeMode.BOUND),
    ),
    codec=my_robot_codec,
    model_input=MyModelInput(),
)
server = PolicyServer(build_my_model, pipeline)
server.serve([WebsocketWire(ServedHostPort('0.0.0.0', 8000))])
```

`serve` takes the wires that sessions arrive on. Each wire carries the address it binds, and checks
its own session headers:

```python
from positronic_model_server import grpc_wire, server_wire, websocket_wire

wires = [
    websocket_wire.WebsocketWire(server_wire.ServedHostPort('0.0.0.0', 8000)),
    # or on this machine only: websocket_wire.WebsocketWire(websocket_wire.ServedUnixSocket(Path('/run/p.sock')))
    grpc_wire.GrpcWire(server_wire.ServedHostPort('0.0.0.0', 8001)),
]
server.serve(wires)
```

`serve` hands every wire the session handler and the keepalive handler. A wire names
where it bound in its `served_address` property: `ServedHostPort` for a host and a port — a wire
asked for port 0 binds any free one, and `ws.served_address.port` is the port it took — or
`ServedUnixSocket` for a socket path, which has no port at all.

Passing a `cfn.Config` that builds the pipeline enables [session parameters](#session-parameters);
an instantiated pipeline serves exactly as launched. `idle_timeout_min` ends the server after that
many minutes with no session and no keepalive call.

### `server.serve`

The CLI entry point for `PolicyServer` deployments. A vendor binds `model` and `pipeline` and exposes named configurations as subcommands.
`--model.checkpoints_dir=...` names the checkpoint for LeRobot and OpenPI. `--pipeline.*` configures the client stack, the codec and the model input.
`--websocket.served_address.port=9000` moves the WebSocket listener. `--grpc=@positronic.offboard.server.grpc` adds a gRPC listener.
GR00T has its own [standalone CLI](../vendors/gr00t/README.md#serve), with `--model.model_source=...` and `--grpc=@gr00t_serving.server.grpc`.

### `client.InferenceClient`

A Python client for connecting to an inference server. It takes the wire and the address that wire
dials (`positronic_wire.registry.CLIENT_WIRES` lists every wire by name); the address fixes the server
and the session params. Each wire names its own address type, and the client refuses one built for
another wire.

```python
from pathlib import Path

from positronic.offboard.client import InferenceClient
from positronic_wire import registry
from positronic_wire.wire import SESSION_PATH, HostPortAddress, UnixSocketAddress

# The server's model, with no session params
client = InferenceClient(registry.client_wire('websocket'), HostPortAddress('localhost', 8000, SESSION_PATH, ''))
# The same model, tuned for every session this client opens
# client = InferenceClient(registry.client_wire('websocket'), HostPortAddress('localhost', 8000, SESSION_PATH, 'fps=10'))
# The same session on the gRPC wire, on a LAN and behind a TLS edge
# client = InferenceClient(registry.client_wire('grpc'), HostPortAddress('localhost', 9000, SESSION_PATH, ''))
# client = InferenceClient(registry.client_wire('grpc_tls'), HostPortAddress('gpu-host', 443, SESSION_PATH, ''))
# A server on this machine: the socket wire's address names the socket, and no host and no port
# client = InferenceClient(registry.client_wire('websocket_unix'), UnixSocketAddress(Path('/run/policy.sock'), SESSION_PATH, ''))

session = client.new_session()
meta = session.metadata
action = session.infer(observation)
```

`keepalive()` resets the server's idle timer and returns `alive_seconds`. It raises
`wire.KeepaliveUnsupported` on a server without the call.

`new_session` retries a cold backend until `connect_deadline`, and raises `TimeoutError` when it stays cold.
The deadline bounds the whole opening: each dial gets `open_timeout` or the time left, whichever is shorter,
and no status wait lasts past the deadline. `RemotePolicy` takes these settings. A refusal that no retry clears raises `wire.ConnectRefused`, whose `refusal` says
what the server answered: `FORBIDDEN` for a refused credential, `FINAL` for a permanent refusal,
`UNRESOLVED` for a host name the resolver had no answer for during `unresolved_host_deadline` (300 s). `new_session`
raises no exception of the WebSocket or gRPC library.

`wait_for_server()` returns once a server answers a probe, and opens no session. It retries as `new_session`
does. On a wire that raises `wire.ProbeUnsupported` (`modal_websocket_tls`), it asks `keepalive` instead.

A session recovers a connection that drops before the server's first answer. A later drop raises
`wire.PeerDisconnected`.

## Vendor Implementations

Vendors provide their own launch configurations and share the inference protocol:

- **LeRobot (0.4.x)**: `positronic.vendors.lerobot.server` - Serves SmolVLA/ACT/Diffusion checkpoints (auto-detects policy type)
- **LeRobot (0.3.3)**: `positronic.vendors.lerobot_0_3_3.server` - Serves ACT checkpoints
- **GR00T**: [`vendors/gr00t/serving/server.py`](../vendors/gr00t/serving/server.py) serves a native checkpoint through the lightweight wrapper.
- **OpenPI**: `positronic.vendors.openpi.server` - Serves OpenPI checkpoints with config name
- **DreamZero**: `positronic.vendors.dreamzero.serving.server` - Serves the public DROID checkpoint directly through the standalone model server
- **MolmoAct2**: `positronic.vendors.molmoact2.server` - Serves the pretrained MolmoAct2 DROID model
- **LLM**: `positronic.vendors.llm.server` - Serves an API-backed LLM policy, one conversation per session
- **Ora**: `positronic.vendors.ora.server` - Serves Ora of Amazon FAR from its own model server, one Ora episode per session

## See Also

- [Training Workflow](../../docs/training-workflow.md) - Starting inference servers
- [Inference Guide](../../docs/inference.md) - Remote policy usage and patterns
- [Model Selection](../../docs/model-selection.md) - Choosing between vendors
