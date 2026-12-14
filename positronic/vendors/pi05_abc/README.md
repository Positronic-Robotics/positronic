# pi0.5 ABC checkpoints in Positronic

This adapter serves pi0.5 (openpi, JAX) checkpoints fine-tuned on the real teleoperation data of the
[ABC-130k release](https://huggingface.co/datasets/XDOF/ABC-130k) through Positronic's session protocol. Their training
code is the fork [yam-abc-reproduce](https://github.com/ninghaolu/yam-abc-reproduce), and their config is
`pi05_abc130k`. Each command serves one checkpoint:

| Command | Checkpoint | Tasks | Norm stats in the checkpoint |
| --- | --- | --- | --- |
| `bottles_16k` | [MikhailBird/pi05-abc-130k-task-finetune](https://huggingface.co/MikhailBird/pi05-abc-130k-task-finetune), step 16000 | put the plastic bottles in the bin | `assets/put_the_plastic_bottles_in_the_bin/norm_stats.json` |
| `abc4_30k` | A full fine-tune of `pi05_abc130k` from the pi0.5 base on the real data of four tasks, step 29999 (a local directory) | put the plastic bottles in the bin, sweep away the paper scraps from the table, turn the mug right side up, load the plates into the dish rack | `assets/abc4_yam/norm_stats.json` |
| `abc11_30k` | A full fine-tune of `pi05_abc130k` from the pi0.5 base on the real data of eleven tasks, step 29999 (a local directory) | the four tasks of `abc4_30k`, unload the plates from the dish rack, load the cups into the dish rack, put the screwdriver in the bin, place and organize the fake fruits in the fruit bowl, build the wood block tower, place the snacks into the paper bag, take the snacks out of the paper bag | `assets/abc11_yam/norm_stats.json` |
| `abc15_30k` | A full fine-tune of `pi05_abc130k` from the pi0.5 base on the real data of fifteen tasks, step 29999 (a local directory) | the eleven tasks of `abc11_30k`, unload the cups from the dish rack, set the dinner table for one person, turn the large container upside down, unscrew the bottle caps | `assets/abc15_yam/norm_stats.json` |
| `abc11_last_command` | A fine-tune of `pi05_abc130k_last_command_and_measured` on the real data of ABC, with the norm stats of `abc11_30k` (a local directory) | the tasks of `abc11_30k` | `assets/abc11_yam_last_command_and_measured/norm_stats.json` |
| `abc11_last_command_chunked` | The checkpoint of `abc11_last_command`, with the chunked schedule | the tasks of `abc11_30k` | `assets/abc11_yam_last_command_and_measured/norm_stats.json` |
| `abc11_last_command_rtc` | A fine-tune of `pi05_abc130k_last_command_and_measured_rtc` (a committed prefix of 0 to 20 actions) on the real data of ABC (a local directory) | the tasks of `abc11_30k` | `assets/abc11_yam_last_command_and_measured/norm_stats.json` |

## Licences

The checkpoint card states no licence, and the Hub repository holds no licence file. The fork is under the Apache
License 2.0. The openpi repository holds its code under the Apache License 2.0, and it also carries a copy of the
Gemma Terms of Use in `LICENSE_GEMMA.txt`. pi0.5 builds on PaliGemma, a Gemma model.

## How it runs

The policy runs in the fork's openpi environment, as the fork's own server,
`yam_abc_reproduce/deploy/servers/openpi_server.py` at commit `e0aedd27`. That file is the same as the server snapshot
`inference/openpi_server.py` in the Hub repository of the bottles checkpoint. The [server](server.py) starts it on
`127.0.0.1` as a child process, with the norm stats of the command's checkpoint. It loads the checkpoint and compiles
the model before it listens. The server then sends one warm-up request, and then each encoded observation.

The [codec](codecs.py) follows the ABC-DiT codec of [`abc_dit`](../abc_dit/README.md), with the prompt of ABC's
real data. It holds its own copy, because no vendor imports another:

| Direction | Conversion |
| --- | --- |
| Views | `image.exterior`, `image.wrist_left`, `image.wrist_right` → the snapshot's `top`, `left`, `right`, resized with pad to 224x168, channels first. openpi pads each view to 224x224 |
| State | Per arm, 6 joints then the gripper, left arm first: 14 values |
| Gripper state | Positronic `0=open, 1=closed` → the checkpoint's `1=open, 0=closed`, using `1 - grip` |
| Prompt | The prompt of the task instruction. Any other task instruction goes as its own prompt |
| Action | 50 absolute actions of 14 values → one `JointPosition` and one grip target per arm, with `1 - width` for the grip |

The codec takes the task instruction that ABC's sim reports, and sends the prompt that the checkpoint trained under:
the task folder name of the ABC-130k release, with underscores as spaces. The session metadata names the prompt of
each instruction under `pi05_abc.prompts`.

A task instruction that is not in the table goes to the model as its own prompt, with the outer whitespace removed, in
every command. The server logs one line for that instruction in each session, and the session metadata sets
`pi05_abc.any_task` to `true`. A rig text that is the task string a checkpoint trained under needs no table entry.
`--pipeline.any_task=False` refuses each instruction that is not in the table. An empty instruction is refused in both
modes.

The client plays each chunk at 30 Hz from the time of its observation. It asks for the next chunk 15 actions after that
time, as often as the author's evaluation does, and the arm plays the old chunk while the next one is on the way. The
new chunk replaces the old one at its action that is due when it arrives. So the arm does not stop between chunks, and
it skips the actions that the round trip made late: with an answer 197 ms after its observation, the arm skips the
first 5 actions of the new chunk. With an answer that takes no time, as in a simulation that does not charge the
inference time, each chunk plays its first 15 actions, as in the author's evaluation. The new chunk joins the old one
with no blend. The gripper outputs can go outside 0 to 1.

ABC's cameras are RealSense D405s at 640x480. A session picks the crop of the yambox views with the `crop` query
parameter, as for ABC-DiT: `none`, `yambox` or `yambox_wide_top` (the default). The [ABC-DiT README](../abc_dit/README.md)
gives the boxes and the reason for each. For example:

    ws://<host>:<port>/api/v1/session?crop=yambox

The session metadata names the crop boxes under `pi05_abc.crops`.

## Setup

Set up the fork's environment at commit `e0aedd27`. Its openpi sources and its lock are the same as at `fa9c447e`, the
commit that the bottles checkpoint card names, and its server reads a norm stats file. Its `i2rt` submodule URL needs
an SSH key, so take it over HTTPS:

```bash
git clone https://github.com/ninghaolu/yam-abc-reproduce && cd yam-abc-reproduce
git checkout e0aedd27ed97a60b8b79cb813d6372dece292b6d
git -c url."https://github.com/".insteadOf=git@github.com: submodule update --init --recursive
uv sync --frozen --no-dev --extra deploy --group openpi
```

Download the inference files of the bottles checkpoint (12.4 GB). The training state (30 GB) is not necessary:

```bash
hf download MikhailBird/pi05-abc-130k-task-finetune --revision 2e7ac0d02158cbe7b64926831d6f6748ef5fd45c \
    --local-dir <dir>/pi05-abc-130k-task-finetune-16000 \
    --include 'params/*' 'assets/*' 'inference/*' '_CHECKPOINT_METADATA' 'checkpoint_info.json' 'README.md'
```

openpi reads the PaliGemma tokenizer from `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model`, and downloads it
when it is absent. Serve the checkpoint on a CUDA GPU:

```bash
uv run --locked python -m positronic.vendors.pi05_abc.server bottles_16k \
    --model.checkpoint=<dir>/pi05-abc-130k-task-finetune-16000 --model.fork=<yam-abc-reproduce>
```

`abc4_30k`, `abc11_30k`, `abc15_30k`, `abc11_last_command`, `abc11_last_command_chunked` and `abc11_last_command_rtc` need these files of their checkpoint directory:
`params/`, the norm stats of the table above and `_CHECKPOINT_METADATA`. The training state is not necessary.

## The last command as the state

The fork's config `pi05_abc130k_last_command_and_measured` trains with a 28-D model state: the last command that the
arms got, then the measured joints. Its norm stats hold the 14-D state stats of `abc11_yam` for each half. The last
command at a frame is the action of the frame before. At the first frame of an episode no command was sent yet, so the
last command is the measured state.

`abc11_last_command` serves such a checkpoint. The client sends its plan in each observation, and the codec sends the
first command of that plan as `last_command`: the command that the arm holds at the observation, per arm the joints
and then the gripper width. Before the first chunk the plan is empty, and the codec sends the state. A plan that ends
before the next answer arrives also sends the state. The codec clamps each joint of a command from the plan to the
joint range of the YAM model, and sends the state as it is. The arm stops at that range, and the checkpoint takes each
action relative to the last command, so a held command past the range moves each later chunk farther from the arm. The
author's server passes `last_command` to the model with its flag `--last-command-key`, which the fork's server at
commit `e0aedd27` does not have. Serve the command from a fork commit whose server has the flag.

The model gets no plan after the held command, so a new chunk starts from the command that the arm held at the
observation. With the schedule of the other commands, the arm switches to the new chunk at the action that is due when
the answer arrives, after the old chunk moved on. The new chunk does not continue the old one, so the command jumps at
the join. `abc11_last_command_chunked` serves the same checkpoint with the chunked schedule. The client asks for the
next chunk one action before the old chunk ends, so the last command is the last old command. The arm keeps that
command until the answer arrives, and then plays the new chunk from its first action. Each join then starts from the
command that the model got. The cost is a stop of one round trip at each join, once per 15 actions.

## A committed prefix

The fork's config `pi05_abc130k_last_command_and_measured_rtc` trains as `pi05_abc130k_last_command_and_measured`, and
each training sample also commits the first d actions of its chunk, d from 0 to 20. The committed actions are clean
inputs and carry no loss (training-time real-time chunking, [arXiv 2512.05964](https://arxiv.org/abs/2512.05964)).

`abc11_last_command_rtc` serves such a checkpoint. The codec sends the commands of the plan after the held one, clamped
as the last command, and the durations of the client's completed calls. The server commits as many of them as the arm
plays during the recent calls of the session (`CommittedLength` in `server.py`). The author's server takes them as
`action_prefix` and `prefix_length` with its flag `--action-prefix`. The model keeps those actions fixed and predicts the rest of the chunk after them. When the
answer arrives within d actions, the arm switches to the new chunk inside the committed actions, so the join has no
jump. The first request of a session has no plan and commits nothing.

## A gripper wait

The rig gripper with its 20 N force cap closes slower than the gripper in ABC's data. A close reaches its command in
about 1 s on the rig and in 0.07 s in ABC's data (medians), but the checkpoint moves the arm on as if the close is done.
The pipeline flag `gripper_wait` makes the server hold the joints of an arm while its gripper closes
([`gripper_wait.py`](gripper_wait.py)). It is off by default and needs `last_command`. A session sets it in its URL
query, for example `?crop=none&gripper_wait=true`, so one server serves sessions with and without it. The session
metadata sets `pi05_abc.gripper_wait`.

For each arm at each request:

- If the measured width is more open than the held command by more than 0.1, the arm keeps the joints of the held
  command for the whole chunk.
- Else, if the chunk closes the gripper more than 0.1 past the held command, the arm keeps the joints of the first
  closing action for the rest of the chunk.
- The hold ends when the measured width comes within 0.1 of the command, when the gripper moves less than 0.05 in
  0.4 s (a grip on an object), or after 3 s. After a hold that ends short of the command, no new hold starts until the
  gripper reaches its command, for example at an open.

The gripper commands of a chunk stay as the model returns them. An open does not hold the arm: it is as fast on the rig
as in ABC's data. A hold is part of the plan that the client plays, so the next request carries it: the last command
holds the held joints, and a committed prefix commits the held actions. The client asks for a chunk once per 0.5 s, so
a hold ends at the first answer after the gripper is done.

## Docker image

[`docker/Dockerfile.serve-pi05-abc`](../../../docker/Dockerfile.serve-pi05-abc) builds a policy image that the
platform runs as a `kind: image` endpoint: the fork's environment, the checkpoint's inference files and the PaliGemma
tokenizer inside, offline, serving on `:8000`. `make -C docker push-serve-pi05-abc` builds it and pushes it to the
private Nebius registry, as `pi05-abc-yam`. The default build serves `bottles_16k` from the Hub. A build with
`--build-arg WEIGHTS=local --build-arg COMMAND=<command> --build-arg CHECKPOINT=<name>` takes a local checkpoint
directory as the build context `checkpoint` (`--build-context checkpoint=<dir>`); the Dockerfile header gives the
command. The session query sets another crop, and arguments after the image name
override the command's flags, for example `docker run … <image> --pipeline.crop=yambox`.
