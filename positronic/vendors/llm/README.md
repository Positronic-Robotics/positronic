# Direct API robot policy

`LLMPolicy` runs on the rig and calls a public model API on a worker thread. The same policy can also run behind an inference server; see [Serve as an endpoint](#serve-as-an-endpoint). Pydantic AI selects the provider and manages its client, native messages, and SDK defaults; the policy owns the conversation, tools, and validation. The runner owns episode boundaries.

## Run in simulation

Set `OPENAI_API_KEY` and `OPENAI_MODEL` in the rig's environment. Choose a model that accepts images and function calls.

```bash
uv sync --extra llm-openai
uv run --extra llm-openai positronic eval run \
  --eval=.sim.positronic.stack_cubes --eval.timeout=300 \
  --policy=@positronic.vendors.llm.policy.llm \
  --policy.model="openai-responses:$OPENAI_MODEL" \
  --policy.settings="{'openai_store': False}" \
  --output_dir=~/datasets/llm-policy/sim
```

Use `--inference_charge=wall` (the default) to count API latency against simulated trial time, or `--inference_charge=none` to pause simulated time while waiting for inference. Hardware always pays wall time. Use separate output directories when comparing the two modes.

### Models and dependencies

`--policy.model` takes Pydantic AI's `provider:model` identifier. Pydantic AI loads the selected provider and reads its standard credential environment variables. MysteryBox can populate those variables before starting the rig.

| Model prefix | Install extra | Credential environment variable |
| --- | --- | --- |
| `openai-responses:` or `openai-chat:` | `llm-openai` | `OPENAI_API_KEY` |
| `anthropic:` | `llm-anthropic` | `ANTHROPIC_API_KEY`, or a pool in `ANTHROPIC_API_KEYS` |
| `google:` | `llm-google` | `GOOGLE_API_KEY` (also accepts `GEMINI_API_KEY`) |

The `llm` extra installs the Pydantic AI core and Pillow for image encoding. Each provider extra adds only that provider's SDK dependencies. Other [Pydantic AI providers](https://ai.pydantic.dev/models/overview/) work without policy changes when their dependencies are installed. Choose a model that supports images and function calls; incompatible models raise errors.

To spread `anthropic:` episodes over the keys of different organizations, set `ANTHROPIC_API_KEYS` to a comma-separated list of keys. Each episode starts on one key from the list at random; a model name with no prefix that pydantic-ai reads as Anthropic, such as `claude-sonnet-4-5`, uses the list too. When the variable is set, `ANTHROPIC_API_KEY` has no effect on `anthropic:` models. A list that is empty or has a blank entry stops the episode with an error.

A call that fails on its key can retry on another key from the list. It tries each other key at most once:

- The API refuses the key (HTTP 401 or 403), or the organization of the key has no credit: the call retries, and no later episode of the process uses that key. Anthropic gives a missing credit no error type of its own, so the policy finds it from the text of the error message.
- The API is busy (HTTP 429 or 5xx): the call retries after the SDK's own retries on the key. All keys stay in use.

The episode stays on the new key. When no key is left to try, the episode stops with the last error of the API. All the attempts of a call share its `timeout`. The pool does not apply to a `gateway/anthropic:` model, which uses the gateway key, or to a configured `Model`, which uses its own provider. Do not put keys in arguments or config values: the episode records those.

Use provider environment variables for supported endpoint overrides, such as `OPENAI_BASE_URL` for an OpenAI-compatible service. For further customization, a Python config can pass an already configured Pydantic AI `Model` to `llm(model=...)`. For example:

```python
import os

from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from positronic.vendors.llm.policy import llm

policy = llm(
    model=OpenAIChatModel(
        os.environ['LLM_MODEL'],
        provider=OpenAIProvider(
            base_url='https://your-provider.example/v1',
            api_key=os.environ['YOUR_KEY_VARIABLE'],
        ),
    ),
)
```

`--policy.settings` accepts [Pydantic AI model settings](https://ai.pydantic.dev/api/settings/), including provider-specific options. These override defaults on a configured model and are recorded with the episode. Put authentication and transport configuration on the provider, not in these recorded settings. Endpoint URLs must use HTTP(S) and have no userinfo, query parameters, or fragments.

Provider-specific behavior follows the library defaults. The example explicitly sets `openai_store=False` to disable OpenAI response storage. Conversation history belongs to each episode; do not configure server-side conversation IDs shared across episodes.

## Control contract

The default config runs `LLMPolicy`. Each episode runs a processor generator that yields `Step` values with commands and the next requested call time. A decision sees one frozen observation. The control thread prepares the messages and images, then submits one model invocation to the worker runtime. SDK network retries belong to that invocation. The processor consumes the reply on a later control-loop call. It can request a correction or picture, play a path, or end the episode. Picture and correction requests share the frozen observation. Once the waypoints play, the next decision receives measured state. Each observation includes the previous target and the remaining error: `remaining_translation_m` in metres, `remaining_rotation_rad` (the shortest turn angle, from 0 to pi), `remaining_twist_rad` (the signed part of that turn about hand z, from -pi to pi), and `remaining_gripper`.

Only the task instruction, the measured hand pose and gripper, the configured camera mounts, and selected labelled RGB images enter the model prompt. Privileged simulator state and ground-truth success do not. Positions use the measured pose's coordinate frame, in metres. The axes of a hand start at its measured position and turn with its measured rotation, and hand z points along the approach direction. The prompt does not say where the measured position is on the gripper, because that point is not the same on every embodiment. Orientations use roll/pitch/yaw in radians, with `R = Rz(yaw) Ry(pitch) Rx(roll)`. Gripper values run from 0 (open) to 1 (closed).

| Tool | Arguments / effect |
| --- | --- |
| `move_path` | `waypoints`, each with absolute `x`, `y`, `z`, `roll`, `pitch`, `yaw` and `gripper`, and a short `note`. With named arms, each waypoint maps arm names to these targets |
| `done` | `reason` and `hindsight`; end the episode with `PolicyEnd.COMPLETE` |
| `reveal_frames` | `cameras` and `note`; reveal selected frames in `images=on_demand` mode |

The model must return exactly one tool call. Malformed arguments, unavailable tools, and multiple calls receive explicit correction feedback. Oversized segments are clamped and accepted with the bounded waypoints in the tool result. A path with more than `motion.max_waypoints` waypoints receives correction feedback. Three consecutive invalid replies raise an error. SDK retry defaults apply, and terminal API errors propagate. The overall timeout covers the invocation and its retry waits. With `attempt_timeout`, a network attempt that gets no answer in that time fails, and an SDK that retries on a timeout, such as the OpenAI and Anthropic SDKs, sends the request again. Set it longer than the slowest usual answer: a normal answer that takes longer is lost and paid for. The episode has a budget of 100 model invocations, including pictures and corrections; individual network attempts within an invocation do not consume additional budget. Exhaustion ends the episode with `PolicyEnd.GIVE_UP`. The budget is a stop on cost, and the prompt does not state it: a model that knows a call limit can end an episode early to stay inside it.

After `done` or call-budget exhaustion, the run returns its `PolicyEnd`, and the harness ends the episode at once. The episode records `eval.ended_by = policy` and `eval.policy_end`. The `PolicyEnd` is the claim of the model, not a verdict. Each new episode gets a fresh conversation.

The policy's stop reason and hindsight are recorded for inspection, without setting a success label or carrying advice into other episodes. There are no code-execution, crop, VLA, or skill-selection tools.

### Motion and images

Defaults are experimental bounds for supervised testing:

| Setting | Default |
| --- | --- |
| `motion.max_translation` | 0.4 m per segment |
| `motion.max_rotation` | 1.5708 rad (90°) per segment |
| `motion.linear_speed` | 0.15 m/s |
| `motion.angular_speed` | 0.5236 rad/s (30°/s) |
| `motion.fps` | 25 commands/s |
| `motion.grip_hold` | 0.5 s still at a waypoint that changes the gripper |
| `motion.max_waypoints` | 5 per path |
| `timeout` | 120 seconds per model invocation, including retries |
| `attempt_timeout` | none: each network attempt can use the whole `timeout` |
| `max_calls` / `max_invalid` | 100 / 3 |
| `camera_keys` | `image.wrist`, `image.exterior` |
| `camera_mounts` | none |
| `rig_notes` | none |
| `arms` / `min_hand_distance` / `max_tracking_error` | `ONE_ARM` (one arm with no name) / 0.1 m / 0.005 m |
| `control_mode` | none: the arm runs its native law |
| `image_size` | 640 pixels on the longest edge; aspect ratio preserved |
| `image_horizon` | Frames of the most recent 3 observations |
| `images` | `always` |

Set, for example, `--policy.motion.max_translation=0.02` or `--policy.images=on_demand`. On-demand pictures reveal frames from the current frozen observation; they do not advance time or move a camera. A camera cannot be revealed twice during one decision. The history keeps the frames of the last `image_horizon` observations. When an observation leaves that window, its frames change to the text `[older camera frame omitted]`, once. Each request carries a cache point after the newest changed frame message and one at its end. A request that ends in tool results has its end point on the newest user prompt instead. Pydantic AI sends a cache point to Anthropic as `cache_control`. A cache entry stays in the cache for five minutes after its last use. With `--policy.cache_ttl=1h`, it stays for one hour. Anthropic, Bedrock, and OpenRouter with an Anthropic model use this TTL. The other providers ignore it. The policy refuses a provider cache setting, such as `anthropic_cache_tool_definitions`, in `--policy.settings`. Anthropic charges two times the base input price to write a one-hour entry, and 1.25 times for a five-minute entry. Use `1h` when calls are more than five minutes apart, as in a slow simulator. With `--policy.cache_breakpoints=True`, an `openai-responses:` model gets each cache point as `prompt_cache_breakpoint` on the block before it. Only the GPT-5.6 family and later accept it: an earlier model answers with HTTP 400, so the flag is off by default. Without the breakpoint, Azure OpenAI reads no cache after a frame changes. A configured `OpenAIResponsesModel` drops cache points, so with the flag the policy refuses it. Configure a `BreakpointResponsesModel` from `positronic.vendors.llm.responses` instead. Azure OpenAI refuses a request with more than 50 images.

`--policy.camera_mounts` states in the prompt where a camera of `camera_keys` is attached to a hand. Each entry gives `camera` and `arm`; leave out `arm` for one arm. In the axes of that hand, it gives `position_m` of the lens, the unit `view` direction and the unit `image_up` direction of the image top. The mount is a fact of the robot, so a run sets it for its embodiment. The wrist camera of the simulated DROID robot in RoboLab (RoboLab 93a8e064, `robots/droid.py`) is:

```bash
'--policy.camera_mounts=[{"camera": "image.wrist", "position_m": [-0.074, 0.031, -0.126], "view": [0.313, 0.008, 0.95], "image_up": [-0.95, -0.016, 0.313]}]'
```

`--policy.rig_notes` adds text about the robot to the prompt, as it is written. `YAM_CLEARANCE` holds the notes for two YAM arms that face +x, with their bases at x 0.3 and y ±0.3 and a camera on each wrist. They tell the model to keep out of the camera and the cable of the other arm, to keep the hands apart, not to reach behind the arm bases, not to put a hand close to the base of its own arm, to pull an object back from these places, not to wind a wrist, and to go back when a hand is blocked:

```bash
--policy.rig_notes=@positronic.vendors.llm.policy.YAM_CLEARANCE
```

The notes are instructions to the model. The policy does not check a path against them.

`--policy.control_mode` sets the control mode of every arm command. The native law of a Franka is a stiff position servo, and the workspace guard gives it no allowance to press into a surface. For contact with a table, as when the hand picks up a flat object, run the Franka under the DROID impedance:

```bash
--policy.control_mode=@positronic.cfg.hardware.roboarm.DROID_IMPEDANCE
```

An arm that runs only its native law refuses a command with a control mode.

A path plays its waypoints in order, with no observation between them. Translation is linear and rotation follows the shortest spherical interpolation. The first segment starts from the latest measured pose, and each later segment from the previous bounded waypoint. Oversized translation and rotation are clamped independently to the per-segment limits, preserving the translation direction and shortest rotation path. A waypoint sets its gripper at the start of its segment. When the gripper changes, the hand holds still at the waypoint for `motion.grip_hold`. The processor waits one sampling period after the final command before requesting the next decision. The tool result and recorded acceptance contain the bounded waypoints, whether any was clamped, and the trajectory duration including that final period. The next observation reports the final waypoint as `previous_target` alongside the measured state; scheduling a path does not confirm arrival. Malformed tool arguments still require correction. The driver performs inverse kinematics and enforces its own joint constraints. These bounds are not collision detection or contact-force limits.

### Named arms

`--policy=@positronic.vendors.llm.policy.llm_bimanual` drives the `left` and `right` arms of a bimanual embodiment, such as the YAM, with its top camera and the camera on each wrist. `--policy.arms` sets other arm names. The policy reads `robot_state.{arm}.ee_pose` and `grip.{arm}`, and commands `robot_command.{arm}` and `target_grip.{arm}`. All arms use one frame. The observation holds the hand state of each arm under `arms`.

A waypoint of `move_path` maps arm names to hand targets. An arm that a waypoint leaves out holds its previous target, or its measured pose before its first target. All arms reach a waypoint together: a segment lasts as long as the slower arm needs. A gripper change of one arm holds every hand still. The model gets a correction for a path with an unknown arm name. A path that brings a pair of hands closer than `min_hand_distance` does not play: the tool result rejects it and the next decision starts. When the hands or their previous targets are closer than that, the hands must not come closer than the smaller of the two distances. While each hand of the pair is within `max_tracking_error` of its previous target, the hands can come closer. They can then come as close as the shortest offset on the straight line from their measured offset to their previous offset. So a path that keeps the previous targets plays. This rejection does not count toward `max_invalid`; `max_calls` bounds it. This check covers the commanded hand positions only, not the links of the arms.

## Recordings and lifecycle

Each episode buffers a compact transcript. With `--output_dir`, the episode recorder saves the event list as `inference.policy.transcript` in the episode's `static.json` when the episode finishes. Model configuration, stop reason, and hindsight are stored alongside it in the policy metadata. An episode that used keys from `ANTHROPIC_API_KEYS` records `inference.policy.api_key_fingerprints`: for each key, the first 8 hex digits of the SHA-256 of that key, in order of use. A list with more than one fingerprint shows that a call moved to another key. To find the organization of a fingerprint, compare it with the fingerprint of each key: `printf %s "$KEY" | sha256sum | cut -c1-8`. The keys are not recorded. Endpoint URLs are not recorded. Without an output directory, the transcript remains in memory.

The episode also records the token usage of its model calls, summed over the episode, under `inference.policy.usage`. The fields are those of the Pydantic AI `RequestUsage` of each response: `input_tokens`, `cache_read_tokens`, `cache_write_tokens`, `output_tokens`, the audio counts, and the provider's own counts under `details`. An OpenAI Responses model gives `details.reasoning_tokens`. The sum includes the calls of rejected replies and of pictures. It does not include a call that fails before its response.

Events contain the system prompt and tool schemas, measured observations, call numbers, tool replies and text, SDK token usage, rejections, and accepted decisions. Camera names and observation timestamps refer to the recorded image signals. Images, repeated conversation history, raw HTTP bodies, and provider reasoning signatures are excluded from the transcript. The model's live conversation retains the images and native reasoning metadata needed for subsequent API calls.

The processor records responses when it consumes them. The recorded snapshot contains events available when the episode finishes; an unconsumed response is absent even if its API call has completed. Later responses and generator cleanup do not modify it. Failed or aborted episodes need not retain a transcript.

Only one model invocation can be in flight. The processor continues consuming replies and playing commands while the robot reports an unavailable status. Playback combines overdue commands into the latest command, but not past the end of a segment or a gripper hold, so each waypoint and each gripper change reaches the robot. API failures propagate. Follow-up invocations start only when the control loop resumes the processor. An ended episode starts no further invocations, and a late response cannot command motion. The runtime waits for the current invocation, including SDK retries within its timeout, before closing the generator.

## Serve as an endpoint

`positronic.vendors.llm.server` serves the policy over the [offboard protocol](../../offboard/README.md). One process serves one model, and the API key comes from the server's environment. Each session opens its own model client at its first call, and closes it when the session ends or fails. So with `ANTHROPIC_API_KEYS` set, each session starts on one key from the list at random, as each local episode does. No later session of the server process uses a key that the API refused or that has no credit. `--policy.*` takes the same flags as the local config:

```bash
uv run --locked --extra llm-anthropic python -m positronic.vendors.llm.server \
  --policy.model=anthropic:claude-opus-5-5 --policy.motion.max_translation=0.02
```

The server listens on port 8000 and takes the wire flags of `positronic.offboard.server.serve`. A client connects as to any other server:

```bash
uv run --locked positronic eval run --eval=.sim.positronic.stack_cubes --eval.timeout=300 \
  --policy=.remote --policy.address.host=<server> --policy.address.port=8000 \
  --policy.infer_timeout=600 --output_dir=~/datasets/llm-policy/remote
```

Each session has its own conversation, and the end of the session drops it. One inference call is one decision, and it includes all corrections and pictures. A decision makes at most `max_invalid` API calls with `images=always`, and `(cameras + 1) × max_invalid` with `images=on_demand`, each up to `timeout` seconds. `--decision_timeout` (360 s by default) stops a decision before its next call, so one decision takes at most `decision_timeout + timeout` seconds: 480 s by default. Set the client's `--policy.infer_timeout` above that: 600 s here. The server sees a dropped client only when it sends the answer, so the dropped decision runs to its end beside the session of the reconnect. A decision that raises or passes its deadline fails the session, and every later call of that session fails. A path answers one part per call: its first segment, then each later segment and gripper hold. A call for a later part makes no model call. The client plays each part at `motion.fps` with the local cadence, and asks for the next part when it ends, so each waypoint and each gripper hold reaches the robot. Between two parts the hand holds still for one round trip. A path starts from the pose in the request, not from the pose when the answer arrives. `done` and call-budget exhaustion answer with the `end` field, and the episode records `eval.policy_end`.

Each session runs its calls on a thread of its own, so the sessions of concurrent episodes do not wait for each other. One server process serves all parallel episodes. The provider's rate limit and the CPU and memory of the host set how many it can serve. In a platform endpoint, set `max_concurrent_sessions` to that number. The server runs no warmup inference, because each call to the provider is paid.

### Find the transcript of a remote episode

The episode records the model configuration under `inference.policy.server`, and the session ID under `inference.policy.session_id`. Each answer carries the token usage of the session so far, and the episode records the usage of its last answer under `inference.policy.usage`, as a local episode does. The server writes the rest of what a local episode records to `<sessions_dir>/<session_id>.json` on the server host: the policy meta, `stop_reason`, `hindsight`, `transcript` with the token usage of each response, `usage`, `session_id`, and `api_key_fingerprints` when the session used keys from `ANTHROPIC_API_KEYS`. `--sessions_dir` is `llm_sessions` under the server's working directory by default, and the server logs the absolute path when it starts. It writes the file when the session decides its end or fails, and again when the session closes. So a session that the client ends by a timeout or a disconnect also has a file, without `stop_reason`. A connection that drops before its first answer reconnects under a new session ID, and the dropped session keeps a file of its own. The episode records the new ID once the new session has answered; an episode that ends first, or whose new session fails, records the dropped ID. The server stamps each observation with its own monotonic clock, so the `obs_time_ns` values in a remote transcript do not match the times of the recorded signals.

## Supervised hardware

After validating the task in simulation, use the same policy with `positronic-inference real` and the DROID embodiment. Set the task instruction and output directory explicitly. The keyboard operator controls episode start/stop; the hardware's independent emergency stop remains available. This policy supports the hand-pose contract of one arm or of named arms, without a workspace/collision model. The RoboLab mount above is a fact of the simulated robot only. No mount of a real robot camera is measured, so a rig run gives no `camera_mounts`.

## Tests

```bash
uv run --extra llm pytest -o addopts= -m 'not extra' positronic/vendors/llm/tests
uv run --extra llm-openai --extra llm-anthropic pytest -o addopts= positronic/vendors/llm/tests
```

`-o addopts=` clears the `--ignore` paths of the default run, which leaves out each file that needs Pydantic AI. The core suite uses Pydantic AI's in-process test model without provider SDKs. Mocked OpenAI and Anthropic HTTP tests check endpoint configuration, images, tools, cache points, and client cleanup; each carries the `extra` mark, so the first command leaves it out. Policy tests cover history retention, deadlines, errors, motion, budgets, and recording, including the full harness with a deterministic robot. Provider-specific serialization and SDK retries are handled by Pydantic AI. Tests need no API credentials or hardware.
