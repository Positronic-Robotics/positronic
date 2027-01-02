# Ora in Positronic

Ora is the bimanual YAM policy of [Amazon FAR](https://github.com/amazon-far/Ora), a 9B vision-language-action model.
This adapter serves it through Positronic's session protocol, so that a YAM rig or the ABC sim station runs it like
any other bimanual YAM policy. The Ora code and the checkpoints are under the Apache License 2.0. See [NOTICE](NOTICE).

## How it runs

Three processes take part:

- Ora's own model server (`serving/sglang/run.sh` of Ora's repository) holds the model. The adapter does not change
  it, and reaches it at `--model.url`.
- [`backend.py`](backend.py) runs Ora's YAM kinematics in Ora's interpreter, on loopback. The
  [server](server.py) starts it as a child process.
- The [server](server.py) speaks Positronic's session protocol to the client, and Ora's streaming protocol (version
  6, [`episode.py`](episode.py)) to the model server.

Ora reads and writes end-effector poses, and the rigs read and write joints. So the adapter runs Ora's forward
kinematics on each observation and Ora's inverse kinematics on each chunk, on the server side. The rig and the client
need no change.

Ora's model server also has an HTTP `/act` route that runs the same kinematics. The adapter does not use it:

- `/act` serves one trial at a time on each port, and guesses where a trial starts from pauses and instruction
  changes. The adapter needs one Ora episode for each session.
- `/act` makes its model frames only from 640x480 or 1280x720 frames, in the pipeline of the `yam_box` rig, and fixes
  the arm-base height when it starts. The ABC sim rig needs 600x450 views, and a session picks its rig.

The adapter speaks Ora's streaming protocol directly, so each session opens its own episode and declares the camera
shapes of its rig. The kinematics run in Ora's interpreter, so they are Ora's own code at Ora's pinned versions.

## Conversion

The [codec](codecs.py) runs on the server:

| Direction | Conversion |
| --- | --- |
| Views | `image.exterior`, `image.wrist_left`, `image.wrist_right` → Ora's `base_0_rgb`, `left_wrist_0_rgb`, `right_wrist_0_rgb`, through the camera pipeline of the rig, then JPEG at quality 85 |
| State | Per arm, 6 joints then the grip, left arm first: 14 values. Ora's forward kinematics makes the 20-D state: per arm, the grasp-site position, its Rot6D and the gripper |
| Gripper | Positronic and Ora both read 0 as open and 1 as closed. No flip |
| Prompt | The task instruction, or the prompt that Ora's ABC suite sends for that task (`ORA_PROMPTS`) |
| Action | 5 actions of 20 values, relative to the observation's state → Ora's inverse kinematics → per action, one `JointPosition` and one grip target per arm |

Each chunk starts from the last joint target of the previous chunk, as Ora's stations chain their inverse
kinematics. An arm that Ora's kinematics finds still in a chunk keeps the joints it had when it stopped, as Ora's
`/act` bridge holds it. That bridge holds one arm; the adapter holds each still arm.

## Rigs

A session picks the rig with the `rig` query parameter, for example `ws://<host>:<port>/api/v1/session?rig=yam`.
Each command sets a default.

| `rig` | Model frames (top, wrists), height x width | Frames the client sends | Arm-base height | IK continuity | Decode settings | After Ora's done | Stalled arm, fast base turn or swing |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `abc_sim` | 450x600, 450x600, 450x600 | 600x450 | 0.75 m | 0.3 | Ora's sim preset: text 0.0, actions 0.05 | hold | plays on |
| `yam` | 320x512 (top rows), 200x320, 200x320 | 640x480 | 0.75 m | 0.3 | Ora's real preset: text 0.1, actions 0.6 | end | ends the run |
| `yam_box` | 540x960 (a box of 1280x720), 360x640, 360x640 (half size) | 1280x720 | 0.78 m | 0.2 | Ora's real preset | end | ends the run |

Each view first cuts the frame to the aspect ratio of its render size and resizes it, as Ora's camera pipeline does.
A frame of another aspect ratio loses its sides or its top and bottom. For the 960x600 (16:10) ZED frames of
`yam_bimanual_yambox`:

| `rig` | What each view keeps of a 960x600 frame |
| --- | --- |
| `abc_sim` | 800x600: 80 columns go from each side (17 %) |
| `yam` | the whole frame, because its views are 16:10 |
| `yam_box` | 960x540: 30 rows go from the top and the bottom (10 %), before the box of the top view |

The `yam` rig cuts a 640x480 frame to 16:10 too, so on Ora's own cameras its views hold less than a 4:3 frame. The
field of view of each camera still differs from the cameras that Ora trained on. The ABC sim station of Ora's suite
renders ABC's own cameras at 600x450. The `.sim.amazon_abc` eval renders a ZED X fit at 416x260 by default; its
`camera_view=d405`, `camera_width=600` and `camera_height=450` give the views of Ora's suite.

## Session lifecycle

- The first request of a session opens an Ora episode with its prompt and the camera shapes of its rig, and a
  kinematics session.
- Ora can answer an observation with reasoning text. The adapter then sends the same frames and state again, up to 8
  times, as Ora's client does, and logs the text.
- A new task instruction goes to Ora as a chat about the current frames, as Ora's suite sends the new prompt of a
  task.
- When the client drops its plan (`replan_now`), the next chunk starts from the measured joints.
- When Ora ends the episode as done, the rig sets the reply (`on_done`):
  - `end` (`yam`, `yam_box`): a row with `end` set to `complete`. The client stack ends the run on it (`EndOnField`),
    so the episode can end. Each later request gets the same row.
  - `hold` (`abc_sim`): one chunk of the last joint targets, and the same chunk for each later request. The adapter
    does not call Ora again. The sim ends the episode by its own rule and scores it there. An episode that the policy
    ends records no success, so a count task, which the sim decides at its time limit, would always fail.
- When an arm stalls on a real rig (`yam`, `yam_box`), the server stops the run. An arm is stalled when one of its
  joints stays more than 0.5 rad from its target for 1 s of playback. `--model.stall_gap_rad` and
  `--model.stall_seconds` set these limits for the server; a session cannot change them. The reply is a row that holds
  the measured joints of both arms and the last grip targets, with `end` set to `give_up`. So the arm does not push on
  against an obstacle. Each later request gets the same row. An arm that a guard of the rig keeps away from Ora's
  targets stalls in the same way.
- When a chunk turns the base joint of an arm too fast on a real rig, the server stops the run too, and no row of that
  chunk plays. Too fast is more than 1.57 rad/s (90 degrees/s) over 0.5 s of playback, which
  `--model.base_speed_rad_s` and `--model.base_speed_seconds` set. An arm that Ora moves over its own base folds and
  turns in this way, and it follows its targets, so it does not stall. The reply is a row that holds the last targets
  of both arms, with `end` set to `give_up`, and each later request gets the same row.
- When an arm swings between two places on a real rig, the server holds both arms for one chunk. An arm swings when 6
  chunks in a row each go back on the chunk before, and each moves the joints of the arm by more than 0.05 rad.
  A chunk goes back when the cosine of its angle to the chunk before is below -0.7. `--model.swing_reversals`,
  `--model.swing_step_rad` and `--model.swing_reversal_cos` set these limits. Ora plans a chunk from the pose at the
  start of the chunk before it. In a swing it leaves out the motion of that chunk, so odd and even chunks go to two
  places. After the hold, the pose that Ora saw is the last target. The server holds 2 swings in a run
  (`--model.swings_held`). The next swing ends the run, as a fast base turn does.
- The end of the session closes the Ora episode, if Ora has not closed it, and the kinematics session.

## Timing

Each chunk holds 5 actions at 30 Hz, 167 ms at the full speed. The client asks for the next chunk when a chunk starts,
so Ora plans it while this one plays, as Ora's stations pipeline their chunks. At most one request is open. When a
chunk comes late, the arm keeps the last target until it comes.

The [server](server.py) slows the playback as Ora's station does. A call is late when its round trip, as the client
measures it, is longer than the chunk that played during the call. After 3 late calls in a row, the speed drops to the
speed that the median round trip of those calls keeps up with. It keeps 10 % spare, goes in steps of 0.05, and does
not go below 0.25. The speed does not rise again in the session. A call in which Ora answers with reasoning or replies
to a new prompt does not count: it takes longer than the calls that only make a chunk. At the speed `s`, the server
sends a chunk as `round(5 / s)` rows at 30 Hz, on a line from the last target through each target of the chunk. For
example, a round trip of 240 ms sets the speed 0.6, and each chunk plays as 8 rows, 267 ms.

Ora's station counts only the network's part of the round trip, and its operator accepts the new speed. The adapter
counts the whole round trip of a call with no text, and sets the speed itself: on a real YAM rig, the time of Ora's
model server alone can be longer than a chunk.

These parts of Ora's stations are not in the adapter:

- Ora's station plans a chunk from rest after the arms hold for more than 1 s. The adapter does that only after a
  dropped plan.
- Ora's station settles a still arm in its playback. The adapter holds it in the joint targets.
- The client sends JPEG frames, and the adapter encodes the model frames as JPEG again for Ora.

## Setup

Set up Ora's repository and its SGLang environment as Ora's `docs/playground-quickstart.md` says, and download a
checkpoint. The adapter needs the Ora checkout and the Python of `envs/sglang`, which holds Ora's kinematics
dependencies (MuJoCo, mink, daqp) and `gcc` for Ora's compiled inverse kinematics.

Start Ora's model server, for example with the FP8 checkpoint on GPU 0:

```bash
serving/sglang/run.sh .cache/models/policy-fp8 0 18060 --quantization fp8 --prefill-graph breakable \
    --max-context-tokens 65536 --engine-json '{"enable_mixed_chunk": true}'
```

Then serve it over Positronic's session protocol:

```bash
uv run --locked python -m positronic.vendors.ora.server abc_sim --model.url=ws://127.0.0.1:18060 \
    --model.ora_python=<ora>/envs/sglang/.venv/bin/python --model.ora_root=<ora>
```

`abc_sim` and `yam` set the default rig. The load waits for the model server and the kinematics, then runs one warm-up
episode for each rig, so the model server has seen the camera shapes of each rig. A model server with fixed camera
shapes accepts only the rig of those shapes, and the load fails.

## Docker image

[`docker/Dockerfile.serve-ora`](../../../docker/Dockerfile.serve-ora) builds a policy image that serves on `:8000` with
no arguments and no network. It holds Ora's code and engine environment, the mixed-precision checkpoint (NVFP4 and FP8)
with its drafter, and this adapter. [`docker/serve_ora.sh`](../../../docker/serve_ora.sh) starts Ora's model server on
loopback, then the `yam` command. The session query sets another rig, for example `?rig=abc_sim`. Arguments after the
image name go to the `yam` command.

The image needs a Blackwell GPU. Ora's engine compiles its GPU kernels at the first start on a type of card, which
takes about 20 minutes. With its kernels in the image, a start takes about 2 minutes. To put the kernels in the image, start a first build once on the card, copy the kernels out of
the container, and build again:

```bash
make -C docker build-serve-ora
docker run -d --name ora --gpus all -p 8000:8000 <registry>/ora-yam:local   # wait until a session opens
docker cp ora:/opt/ora-home/.cache/sglang <dir>
make -C docker push-serve-ora ORA_KERNELS=<dir>
```

`make -C docker push-serve-ora` pushes the image to the private registry, as `ora-yam`.
