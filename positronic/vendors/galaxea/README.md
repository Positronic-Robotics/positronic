# Galaxea G0.5-DROID in Positronic

**For internal, non-commercial evaluation only.** This integration is not intended
for production, customer demonstrations, or hosted services. Galaxea's model code,
weights, and associated materials are governed by [LICENSE-G0.5](LICENSE-G0.5),
including its Authorized Hardware and Authorized Image conditions for company
evaluation. Confirm that your environment qualifies with Galaxea before running
the model. See [NOTICE](NOTICE). The adapter does not grant additional model rights.

## Scope

Pretrained DROID/Franka inference through Positronic's standard remote policy API.
The backend calls Galaxea's `PolicyInferencer` and returns the **entire predicted
chunk in one response**. It does not use the upstream step cache, and it neither
repeats nor reorders steps. The checkpoint determines the prediction length. The
`droid` pipeline then plays the first 16 steps and takes a fresh observation, which
is the cadence Galaxea's own server serves per inference. GPU and real-robot
evaluation are required to establish performance on a particular rig.

The codec `droid` selects the observation fields, converts the grip and makes the robot commands. The model input
`GalaxeaModelInput` makes the G0.5 request and checks the prediction. Both are in [codecs.py](codecs.py) and run on the
server:

| Direction | Conversion |
| --- | --- |
| Observation | Exterior + wrist RGB from HWC to CHW, zero dummy wrist view, 7 joint angles, instruction, 15 Hz |
| Gripper state | Positronic `0=open, 1=closed` → Galaxea `1=open, 0=closed`, using `FlipGrip` (`1 - grip`) |
| Arm action | Absolute joint targets in radians → `JointPosition` with DROID impedance gains |
| Gripper action | Galaxea `1=open, 0=closed` → Positronic `0=open, 1=closed`, using `FlipGrip` on `clip(predicted_grip, 0, 1)` |
| Missing arm or gripper / malformed prediction | Fail the request |

Galaxea's DROID dataset loader flips both recorded gripper state and action with
`1 - x` before training. Its evaluation client applies the same conversion when
sending observations and receiving predictions. The model therefore represents
openness, while Positronic and DROID's robot interface represent closure.
See upstream [`DroidLerobotDataset._slice_meta_feature`](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/data/droid/droid_lerobot_dataset.py#L319).

Galaxea's processor performs image resizing, state normalization, and action
denormalization. The server returns full chunks with decoded joint and gripper
commands. The client `ChunkedSchedule` schedules up to `execution_steps` actions
(default 16), played by `TrajectoryPlayer` at `codec.fps` (default 15 Hz), before requesting another chunk.
That same frequency is sent to the model as an observation field. Short chunks
execute completely. The backend has no per-episode action cache; each server
session owns and closes its backend connection.

## Docker setup

The `galaxea` serving image, [`docker/Dockerfile.serve-galaxea`](../../../docker/Dockerfile.serve-galaxea),
contains Galaxea's Python 3.10 environment, a separate Positronic Python 3.13
environment and the DROID checkpoint bundle at `/galaxea/checkpoints`. Galaxea is
pinned to `89f2322b4ad016e192437adc1a2c253b05bab246`, and the checkpoint to
`OpenGalaxea/G05` at `e312be81e90c56a55bcb26b57429bd39a335b449`. Its [inference dependencies](requirements-inference.txt)
are constrained to the versions in that revision's lockfile. PyTorch supplies CUDA
12.8 runtime libraries; the image uses an Ubuntu base and omits Galaxea's training
and simulation packages. Positronic installs its locked dependencies without extras.
Inference requires a CUDA GPU; Galaxea's DROID guide estimates about 12 GB of free
GPU memory. RoboLab also needs GPU memory and graphics support.

FlashAttention 4 fails every call on an RTX PRO 6000 (sm_120). The image patches one line of
Galaxea's vision tower, so the tower uses FlashAttention 4 on compute capability 9 and 10 only,
and its own SDPA path on other cards.

The image carries the gated weights, so a person who pulls it accepts no terms.
Push it to a private registry only. CI does not build it.

Build and push from the Positronic repository root. The Hugging Face account of the
token must have access to G05 (see [Checkpoint access](#checkpoint-access)), and the
build reads the token through a secret mount:

```bash
HF_TOKEN="$(cat $HOME/.hf_token)" make -C docker build-serve-galaxea
HF_TOKEN="$(cat $HOME/.hf_token)" make -C docker push-serve-galaxea
```

`push-serve-galaxea` needs a BuildKit `docker-container` builder. It pushes to
`GALAXEA_REPO`, which is the Nebius registry by default. To push to a different
private repository, set `GALAXEA_REPO`.

### Checkpoint access

Download directly from [OpenGalaxea/G05](https://huggingface.co/OpenGalaxea/G05)
using your own Hugging Face account. Hugging Face grants gated model access
[to individual users](https://huggingface.co/docs/hub/models-gated), so each
user must accept Galaxea's conditions and obtain access for their account.
That access remains subject to the model license, including the hardware and
image conditions above.

Log in and check the account:

```bash
uvx hf auth login
uvx hf auth whoami
```

If downloading returns `403` with a request to enable public gated repositories,
edit the active token in [Hugging Face settings](https://huggingface.co/settings/tokens)
and enable **Read access to contents of all public gated repos you can access**.
The account must also have access to G05; the token permission alone does not grant it.

For a source installation, download the pinned DROID checkpoint and shared
resources (about 12 GB):

```bash
uvx hf download OpenGalaxea/G05 \
  --revision e312be81e90c56a55bcb26b57429bd39a335b449 \
  --local-dir "$HOME/.cache/galaxea/checkpoints" \
  --include 'g05-droid/*' \
  --include 'action_tokenizer.pt' \
  --include 'qwen3_5_2b_base_processor/*' \
  --include 'licenses/*'
```

### Start the server

Start the server on the GPU host:

```bash
IMAGE_TAG=local docker compose -f docker/docker-compose.yml \
  run --rm --service-ports --use-aliases galaxea-server --websocket.served_address.port=8000
```

The published API binds to `127.0.0.1:8000` on the Docker host. Use Docker Engine
28 or newer: older releases can expose localhost ports to the local network
([Docker reference](https://docs.docker.com/engine/network/port-publishing/)).
Keep Docker's default bridge networking without external direct routing. Access
to the host and its Compose network must remain within the authorized corporate group.

With a remote Docker context, set `CACHE_ROOT` to the cache owner's home directory
on that host. At startup the server loads `g05-droid` by launching
[backend.py](backend.py) on the container's private `127.0.0.1:9000` endpoint.
The server then runs one warm inference, and `POST /api/v1/keepalive` answers only after it.
Unloading the policy stops the child process. Each request runs fresh inference and returns
the full chunk. The warm inference can include model compilation latency; set
`--model.infer_timeout=300` if needed.

The `droid` pipeline places the vendor codec and model input after the remote boundary, so existing
clients use `.remote` without Galaxea dependencies. For a source installation,
create Galaxea's `.venv` with its locked dependencies. Link or copy the complete
downloaded checkpoint bundle to `<galaxea_root>/checkpoints`. The upstream config
resolves the shared action tokenizer and processor files from this location. Start
the server in the Positronic environment with an explicit localhost bind:

```bash
uv run --locked python -m positronic.vendors.galaxea.server \
  --websocket.served_address.host=127.0.0.1 --websocket.served_address.port=8000 \
  --model.galaxea_root=/path/to/GalaxeaVLA \
  --model.checkpoint_path=/path/to/GalaxeaVLA/checkpoints/g05-droid/checkpoints/model_state_dict.pt
```

For DROID clients on another machine, forward the API through SSH to the GPU host
(the Docker daemon's host when using a remote context). Run this on the client
machine and keep it open while evaluating:

```bash
ssh -N -L 127.0.0.1:8000:127.0.0.1:8000 user@host
```

Use the existing DROID evaluation configuration in another terminal. The same
localhost URL works for clients running directly on the GPU host:

```bash
uv run --locked positronic eval run --eval=.real.droid.pick_place \
  --policy=.remote --policy.address.host=localhost --policy.address.port=8000 \
  --output_dir=/path/to/evaluation-recordings
```

For RoboLab, the Docker host also needs RTX graphics support. Run both services
through the same Docker context/daemon and Compose project (the same `-f` path
and, if set, `--project-name`). The server's `--use-aliases` flag registers
`galaxea-server` on their shared private bridge network. RoboLab connects directly
to that service name; its container's localhost is separate from the host.
Use a unique output directory for each run:

```bash
IMAGE_TAG=latest docker compose -f docker/docker-compose.yml run --rm robolab-eval \
  --eval=.sim.robolab.banana_in_bowl --eval.trial_count=1 \
  --policy=.remote --policy.address.host=galaxea-server --policy.address.port=8000 \
  --output_dir=s3://store@inference/tmp/galaxea-robolab/<run-id>/
```

The private backend protocol is `galaxea-full-chunk-v1`; connecting this adapter to
Galaxea's stock step-serving endpoint raises a protocol error. Transport timeouts
close the connection, and an in-flight result cancelled by the caller is discarded.
Reconnect after a transport failure. Fine-tuning and dataset conversion are outside
this vendor's scope.

## Validation

```bash
uv run --locked pytest positronic/vendors/galaxea/tests positronic/tests/test_vendor_boundary.py
```

CPU tests cover full-chunk conversion, the live WebSocket adapter, action timing,
gripper conventions, refused predictions, cancellation, and subprocess ownership.
They do not establish GPU compatibility or robot performance.

Upstream references: [DROID deployment](https://github.com/OpenGalaxea/GalaxeaVLA/tree/89f2322b4ad016e192437adc1a2c253b05bab246/experiments/droid),
[model weights](https://huggingface.co/OpenGalaxea/G05),
[inferencer](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/inferencer.py).
