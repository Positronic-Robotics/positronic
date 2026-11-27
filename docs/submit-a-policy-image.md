# Submit a policy image

Positronic runs your policy for you. You provide a Docker image that runs an inference server: an
HTTP server on port 8000 that speaks the positronic
[session protocol](../positronic/offboard/README.md). The platform pulls the image, starts it on a
GPU beside a simulator, plays an eval against it, and scores the result. An eval is a named set of
tasks from the platform's catalog.

The container gets no network access. Bake every package, weight and tokenizer into the image, and
test that the image starts with the network denied before you submit
([Test the image before you submit](#test-the-image-before-you-submit)).

## Example images

The openpi and GR00T recipes build on a `positro/<vendor>-base` image on Docker Hub, which carries
the vendor stack. The MolmoAct2 recipe builds on a Python 3.13 image with uv: MolmoAct2 has no
vendor stack. The FLUX 3 Action and Cosmos3-Nano recipes build the vendor stack themselves. Each
recipe adds the weights, the positronic source with an offline environment, `EXPOSE 8000` and a
start command. Weight downloads use separate build stages, so source changes reuse the cached downloads.
The FLUX adapter and weights use `COPY --link` after package installation. An adapter-only change
reuses the package installation and weight layers. CI publishes the first five images to Docker Hub.
Build from the root of a positronic checkout:

| Model | Recipe | Base | Serves |
|---|---|---|---|
| openpi π0.5 DROID | [`docker/Dockerfile.serve-pi05-droid`](../docker/Dockerfile.serve-pi05-droid), published as `positro/pi05-droid` | `positro/openpi-base` | `pi05_droid_jointpos`, the public checkpoint |
| GR00T N1.7 DROID | [`docker/Dockerfile.serve-gr00t-n17-droid`](../docker/Dockerfile.serve-gr00t-n17-droid), published as `positro/gr00t-n17-droid` | `positro/gr00t-base` | `nvidia/GR00T-N1.7-DROID` at a pinned revision |
| MolmoAct2 DROID | [`docker/Dockerfile.serve-molmoact2-droid`](../docker/Dockerfile.serve-molmoact2-droid), published as `positro/molmoact2-droid` | `ghcr.io/astral-sh/uv:python3.13-bookworm` | `allenai/MolmoAct2-DROID` at a pinned revision |
| FLUX 3 Action DROID | [`docker/Dockerfile.serve-flux3-action`](../docker/Dockerfile.serve-flux3-action), published as `positro/flux3-action` | `python:3.12-slim-bookworm` | `black-forest-labs/flux-3-action-droid`, `variants/gd`; see [FLUX 3 Action](#flux-3-action) |
| Cosmos3-Nano DROID | [`docker/Dockerfile.serve-cosmos3-nano`](../docker/Dockerfile.serve-cosmos3-nano), published as `positro/cosmos3-nano` | `nvidia/cuda:13.0.2-cudnn-devel-ubuntu24.04` | `nvidia/Cosmos3-Nano-Policy-DROID`; see [Cosmos3-Nano](#cosmos3-nano) |
| Spirit v1.8 DROID | [`docker/Dockerfile.serve-spirit-v18-droid`](../docker/Dockerfile.serve-spirit-v18-droid), not published | `python:3.12-slim-bookworm` | `Spirit-AI-robotics/Spirit-v1.8-Franka` at a pinned revision; see [Spirit v1.8](#spirit-v18) |

`positro/gr00t-n17-droid-rtc` is the GR00T image with the `droid_rtc` start command, which serves
[real-time chunking](../positronic/vendors/gr00t/README.md#real-time-chunking). Its recipe,
[`docker/Dockerfile.serve-gr00t-n17-droid-rtc`](../docker/Dockerfile.serve-gr00t-n17-droid-rtc), adds no
layer to `positro/gr00t-n17-droid`.

CI builds each image when its recipe or the code it installs changes, and tags each build `main`, `latest`
and the commit. A release also tags each of them `v<version>`. CI does not test an
image: run the checks in [Test the image before you submit](#test-the-image-before-you-submit).
Read the digest of a published image with `docker/read_image_digest.sh positro/<image>:main`, and
pin it.

The header of each recipe gives its build command. The comments in each recipe say where a
checkpoint of your own goes and how the server is pointed at it. Loading GR00T needs about 15 GB of CPU RAM
before anything reaches the GPU.

The GR00T recipe downloads `nvidia/GR00T-N1.7-DROID` (6.9 GB) and its backbone
`nvidia/Cosmos-Reason2-2B` (4.9 GB). The backbone repository is gated: accept NVIDIA's terms on its
Hub page, then put a read token in `$HOME/.hf_token`, or in `HF_TOKEN` for
`make -C docker build-serve-gr00t-n17-droid`. The build reads the token through a secret mount, and
it enters no layer.

Both GR00T models are under the NVIDIA Open Model License. `positro/gr00t-n17-droid` is Built on
NVIDIA Cosmos. The image carries the agreement and its notice in `/opt/gr00t`, as the licence
requires of each copy of the models.

The MolmoAct2 recipe downloads `allenai/MolmoAct2-DROID` (21.8 GB in float32). The build needs no
token: the repository is not gated. The image is 24.4 GB compressed. The image serves the
`droid_3cam` command. It sends the policy `image.exterior`, `image.exterior_2` and the wrist view,
the three views the checkpoint was fine-tuned on. On an eval or a rig with one exterior view, the
server answers each observation with an error that names `image.exterior_2`. To run there, build with
`--build-arg PIPELINE=droid`, or start the image with `-e MOLMOACT2_PIPELINE=droid`: `droid` sends
`image.exterior` in both exterior slots.

Other models:

- **DreamZero.** The public `GEAR-Dreams/DreamZero-DROID` checkpoint is 65 GB on the Hub, and the
  `positro/dreamzero` base is 20 GB compressed. Together they exceed the 50 GB budget. Serve
  DreamZero on your own GPU and file an eval plan with a `remote` endpoint
  ([Eval plans](../client/README.md#eval-plans)).
- **A model of your own.** Write an inference server ([Connect your model](connect-your-model.md))
  and hold the image to the rules in [Life of a submission](#life-of-a-submission).

### What the example images use

Approximate values, from one run of each image in October 2026. A later build of an image can use
different values. The platform gives an image 24 GB of GPU memory unless its endpoint states a larger
need ([GPU memory](#gpu-memory)). The last two images need more, so a competition run of them does
not fit.

| Image | Disk, pulled image | Memory, test without a GPU | GPU memory |
|---|---|---|---|
| `positro/pi05-droid` | 50 GB | 20 GB | 10 GB |
| `positro/gr00t-n17-droid` | 40 GB | needs a GPU | 10 GB |
| `positro/molmoact2-droid` | 35 GB | 12 GB | 15 GB |
| `positro/flux3-action` | 40 GB | needs a GPU | 35 GB, over the 24 GB |
| `positro/cosmos3-nano` | 55 GB | needs a GPU | 35 GB, over the 24 GB |

### Three traps in the `positro/*` bases

**`uv run` needs the network.** The `positro/<vendor>` images carry the positronic tree at
`/positronic` and no environment for it. The repository's `docker/docker-compose.yml` starts every
server with `uv run`, which builds that environment at container start. With the network denied
the container dies in seconds on a DNS error. Each recipe runs
`uv sync --locked --python 3.13 --no-dev` at build time and starts the interpreter the sync made,
`/positronic/.venv/bin/python`.

**Hugging Face asks the Hub about a local checkpoint.** `transformers` and `huggingface_hub` send
a HEAD request per file, each retried five times, about 23 s per file against a resolver that
cannot answer. Each recipe sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. GR00T needs one
more variable, `GROOT_PATCH_MISTRAL=1`, because `transformers` also asks the Hub about the
backbone's tokenizer with no cache fallback. The offline variables alone fail at once with
`OfflineModeIsEnabled`. The patch alone times out after 600 s of retried HEAD requests. Both
together load the model in 151 s.

**openpi resolves the container's hostname.** openpi's `scripts/serve_policy.py` calls
`gethostbyname` on the hostname before it serves. Under `--network none`, Docker writes no record
of the hostname into `/etc/hosts`, and the server dies with `socket.gaierror: Temporary failure in
name resolution`. A Docker network with no egress has the record, so only `--network none` shows
the trap. The openpi recipe installs `libnss-myhostname`, which resolves the hostname to a local
address.

### FLUX 3 Action

`positro/flux3-action` holds FLUX 3 Action DROID, the serving code of Black Forest Labs (BFL), and
every weight the server loads. It serves the session protocol, and the platform runs the published image as a
submission.

- The thin server runs in BFL's Python environment on port 8000 and calls the model directly.
  Model loading and warm-up finish before the listener binds.
- The default command is `droid`: wrist plus `image.exterior` in both exterior slots. Run the image
  with `droid_3cam` to use `image.exterior_2` as the second exterior view.
- Ordinary sessions play each chunk whole. `horizon_sec=<seconds>` limits playback before replanning.
- A gripper value above 0.5 closes the gripper, and a value at or below opens it, as in the RoboLab client that
  BFL's server is written for.
- `inference_lead=<seconds>` requests the next chunk that long before the current chunk ends. The default `0`
  requests it at the end, and the arm holds its last target while the call runs. `--inference_lead=0.4` sets
  the default of every session at launch. An RTC session refuses a lead.
- `--offload_text_encoder=True` keeps the text encoder on CPU between prompt-cache misses,
  reducing GPU memory use on cards such as the 32 GB RTX 5090.
- `droid_rtc` and `droid_3cam_rtc` use the client's remaining plan and recent round-trip durations
  to supply native `committed_actions`. They require a BF16 DROID checkpoint trained with
  `rtc_max_prefix > 0`. The bundled guidance-distilled checkpoint has `rtc_max_prefix=0` and cannot enable RTC.
  Select a compatible package with `--checkpoint`, `--revision` and `--subfolder`.
  `--rtc.call_after_sec` sets the replan interval; `--rtc.max_delay_sec` bounds the supported delay
  and must fit the checkpoint's prefix capacity. A measured delay beyond that bound fails explicitly.
  RTC sessions require `horizon_sec=None` and return the full chunk; the client schedules it from
  the observation time, skipping commands whose times have passed.
- `black-forest-labs/flux-3-action-droid` and `black-forest-labs/flux-3-action-base` are gated. Accept
  BFL's terms on the Hub page of each, then put a read token in `$HOME/.hf_token`, or in `HF_TOKEN` for
  `make -C docker build-serve-flux3-action`. The build reads the token through a secret mount, and it
  enters no layer.

### Cosmos3-Nano

`positro/cosmos3-nano` holds Cosmos3-Nano-Policy-DROID, NVIDIA's action server with its environment,
and the Wan2.2 VAE the model loads. It serves the session protocol, and the platform runs the
published image as a submission.

- The image holds two Python environments. positronic's server answers on port 8000. It starts
  NVIDIA's server in NVIDIA's environment, on port 9000 inside the container, and sends it each
  observation.
- The image serves the `droid` command. It sends the policy the wrist view and `image.exterior` in
  both exterior slots, so it runs on every eval. An eval with two exterior views, such as RoboLab or
  a DROID rig, runs better on `droid_3cam`: to select it in your own image, change `droid` to
  `droid_3cam` in the recipe's `ENTRYPOINT`.
- The client plays each chunk of 32 actions in full, and a gripper value above 0.5 closes the
  gripper, as in NVIDIA's RoboLab client.
- The guardrails are off. Their model repository is gated, and they serve only the video and text
  generation paths, which the action server does not use.
- The GPU memory peaks at about 32 500 MiB.

### Spirit v1.8

`docker/Dockerfile.serve-spirit-v18-droid` builds Spirit v1.8 Franka, the DROID fine-tune of the Spirit AI Team, with
the Spirit AI code and the weights. CI does not publish it. Build it with
`make -C docker build-serve-spirit-v18-droid`.

- The thin server runs in Spirit's Python environment on port 8000 and calls Spirit's `SpiritExecutor` and Franka
  processor directly. Model loading and warm-up finish before the listener binds.
- The policy reads three views: `image.exterior`, the wrist view and `image.exterior_2`. On an eval with one exterior
  view, each observation fails. The `image_mappings` session param sets which view goes to which camera of the
  checkpoint.
- The policy reads and commands the DROID flange pose, and the client converts it from the grip point. A grip target
  above 0.5 closes the gripper.
- The client plays each chunk of 16 actions at 15 Hz. `horizon_sec=<seconds>` limits playback before replanning.
- The GPU memory is about 20 500 MiB.

### Build and push

- `--platform linux/amd64` names the architecture the platform runs. Both `positro/*` bases
  publish amd64 only, so a build on an ARM host resolves nothing without it.
- `--provenance=false --sbom=false` makes buildx push one image manifest. Without them it pushes a
  manifest index with an `unknown/unknown` attestation entry beside the image.
- Push to Docker Hub when your base is `positro/*`. The base layers cross-mount from the public
  repository, so only your layers upload. Another registry re-uploads all of them.
- A public repository needs nothing else. A private one takes a credential, below.

### A private image

Push to a private repository and hand the platform a read-only credential for it. At submission,
the platform copies the image into a private registry of its own, and the run pulls that copy. The
platform uses the credential only at submission and for the copy, so a short-lived password works.

Write the password into a file of its own and name the file:

```bash
mkdir -p ~/.config/positronic
install -m 600 /dev/null ~/.config/positronic/registry-password
printf 'Registry token: '; IFS= read -rs token; echo        # paste the token at the prompt
printf %s "$token" > ~/.config/positronic/registry-password; unset token
uv run positronic eval run --eval=<eval> \
    --policy-image=<registry>/<you>/<image>@sha256:<digest> \
    --registry-username=<user> \
    --registry-password-file=~/.config/positronic/registry-password
```

- The password is in the file and never on the command line, where every `ps` on the machine
  reads it and every shell history keeps it. `read -s` keeps it off the screen and out of a
  terminal or agent transcript, so run it in your own terminal.
- One trailing line ending goes, so a file written with `echo` needs no trimming. Everything
  else in the file is the password, a leading or trailing space included.
- Give the credential read on that one repository. A registry issues a token for exactly this:
  Docker Hub calls it an access token, and a cloud registry a service account key.

What the platform does with the credential:

1. At submission, the platform reads the image with it. A credential your registry refuses fails
   the submission with `image_unpullable`, charged.
2. The platform answers the submission after that read. Then it copies the image from your
   registry into its own, with the same credential. The submission is `pending` while the copy
   runs, and the run starts after the copy.
3. The copy keeps the digest you pinned. For a multi-platform image, the platform copies every
   platform.
4. The platform uses the password only at submission and during the copy. It keeps the password
   in memory only, and discards it when the copy ends. No secret, no record, no response and no
   log holds the password.
5. The run pulls the copy with a credential of the platform. It does not use your registry or
   your password. The policy container never gets a registry credential.
6. After the submission ends, the platform deletes the copy.

- Keep the password valid until the copy ends, not only at submission. A large image takes
  longer to copy. A submission is `running` only after its copy ends. Then you can revoke the
  token or let it expire.
- A copy that fails, for any reason, ends the submission `errored` with `internal_error`, not
  charged. Submit again with a new transaction key.
- Only the platform can read the copy: its run services, the VMs that run your image and a
  platform administrator.
- A retry with the same transaction key returns the first submission, also with a changed
  credential. To submit with a new credential, use a new transaction key.
- An `image` endpoint of an [eval plan](../client/README.md#eval-plans) that states
  `image_credential` gets the same copy when you file the plan. The plan is `pending` while the
  copy runs, and a copy that fails ends the plan the same way.

#### An image in Amazon ECR

Amazon ECR takes the user name `AWS` and a password from `aws ecr get-login-password`. The password
is valid for 12 hours, and only in the region that issued it. The copy must end inside those 12
hours, so make a new password just before you submit:

```bash
mkdir -p ~/.config/positronic
install -m 600 /dev/null ~/.config/positronic/registry-password
aws ecr get-login-password --region <region> > ~/.config/positronic/registry-password
uv run positronic eval run --eval=<eval> \
    --policy-image=<account>.dkr.ecr.<region>.amazonaws.com/<repository>@sha256:<digest> \
    --registry-username=AWS \
    --registry-password-file=~/.config/positronic/registry-password
```

- `<region>` is the region of the repository.
- The password has the permissions of the AWS identity that makes it. Make it as an identity with
  `ecr:GetAuthorizationToken`, and with `ecr:BatchGetImage` and `ecr:GetDownloadUrlForLayer` on
  that one repository.
- The run pulls the copy, so a run that starts after the 12 hours is not affected.

## Life of a submission

1. The platform resolves your image reference to a digest at submission and records it as
   `policy_image_digest`. The run pulls that digest when its VM starts. It pulls a public image
   from your registry, and a private image from the copy that the platform made at submission
   ([A private image](#a-private-image)). The platform keeps no copy of a public image.
2. It refuses an image it cannot pull — anonymously, or with the credential you named
   (`image_unpullable`) — and one whose compressed size, config and layers summed, is over 50 GB
   (`image_too_large`). Both are charged to your quota. The image has two more budgets, in
   [The container](#the-container).
3. It runs the image on a GPU VM with **no arguments**. Your `CMD` or `ENTRYPOINT` starts the
   server. The platform passes no flags and no secrets. It sets two variables: `AUTH_TOKEN`, the
   run's bearer token, and `POLICY_FILES_DIR`, the directory for the files that the run returns
   ([Return your own files](#return-your-own-files)). An image with no start command runs the base image's `CMD ["bash"]`, which
   exits, and the run fails with `policy_setup_crash`.
4. It denies all network egress from the container for the whole run. Only the simulator can
   reach your container, on port 8000. A download at start hangs or fails.
5. It waits for `POST /api/v1/keepalive` to answer on port 8000. VM boot and the image pull have a
   deadline of 1800 s from the start of the VM. A miss there is the platform's fault. Your
   server's start has its own deadline of 1800 s, from the end of the pull to the first
   answer. A 25 GB image takes about 10 minutes to pull.
6. It opens one WebSocket session per episode at `/api/v1/session`, with the bearer token and the
   endpoint's `query`, if it states one ([Session params](#session-params)). A
   competition run plays up to 12 episodes at the same time, so up to 12 sessions are open at the same
   time. The server must answer all of them, with one state for each session. A plan outside the
   competition can state a lower count ([Session limit](#session-limit)).
7. It fails the run with `policy_setup_crash` if a route refuses the run's own token. The vendor
   servers read `AUTH_TOKEN` and check it. A server of your own may check it or ignore it.
8. The GPU is one `1g.24gb` slice of an RTX PRO 6000: 24192 MiB of VRAM and a quarter of the card's
   compute, unless the endpoint states a larger need ([GPU memory](#gpu-memory)). The container runs
   under the limits in [The container](#the-container).

The RTX PRO 6000 is a Blackwell card with compute capability 12.0 (`sm_120`). Each framework in the
image needs kernels for `sm_120`. Without them, the first inference fails with
`CUDA error: no kernel image is available for execution on the device`. The PyPI build of torch 2.7.1
is a CUDA 12.6 build, and its kernels stop at `sm_90`. Install a PyTorch build for CUDA 12.8 or newer,
for example from the `https://download.pytorch.org/whl/cu128` index, as the MolmoAct2 recipe does. A
CUDA 12.8 build needs NVIDIA driver 570 or newer. `docker/test_policy_image.sh` runs no inference, so
check the kernels on a machine with a GPU:

```bash
docker run --rm --gpus device=0 --entrypoint python docker.io/<you>/<image>:v1 \
  -c "import torch; print(torch.cuda.get_arch_list())"
```

The list must contain `sm_120`. If `python` in your image is not the interpreter your server uses,
give the full path to that interpreter.

## The container

[`client/platform_client/policy_container.py`](../client/platform_client/policy_container.py)
holds each value below. The platform runs every image under them. An endpoint that states
`min_vram_gb` gets a larger GPU slice ([GPU memory](#gpu-memory)).

| Limit | Value | Constant |
|---|---|---|
| The port the server listens on | 8000 | `POLICY_PORT` |
| The variable that holds the run's token | `AUTH_TOKEN` | `AUTH_TOKEN_ENV` |
| The directory whose files a run returns | `/policy_files` | `FILES_DIR` |
| The variable that names that directory | `POLICY_FILES_DIR` | `FILES_DIR_ENV` |
| The room in that directory | 1 GiB | `FILES_ROOM_BYTES` |
| The entries in that directory | 16,384 | `FILES_ROOM_ENTRIES` |
| The file data that one run gets | 64 MiB | `FILES_DELIVERED_BYTES` |
| The files that one run gets | 1,000 | `FILES_DELIVERED_COUNT` |
| The deadline for VM boot and the pull | 1800 s | `IMAGE_FETCH_DEADLINE_S` |
| The deadline for the server's start, from the end of the pull | 1800 s | `WARMUP_DEADLINE_S` |
| The GPU slice, with no `min_vram_gb` | `1g.24gb` | `MIG_PROFILE` |
| VRAM, with no `min_vram_gb` | 24192 MiB | `VRAM_MIB` |
| The compressed image | 50 GB | `COMPRESSED_IMAGE_BYTES` |
| The unpacked image | 55 GB | `UNPACKED_IMAGE_BYTES` |
| The files in the image | 3,300,000 | `IMAGE_FILES` |
| The block an unpacked entry is counted in | 4096 bytes | `IMAGE_BLOCK_BYTES` |
| The image store | 120 GiB | `IMAGE_STORE_BYTES` |
| Memory, with no swap | 150 GiB | `MEMORY_BYTES` |
| CPUs | 14 | `CPUS` |
| Processes and threads | 4,096 | `PIDS` |
| The container log | 200 MiB | `LOG_BYTES` |
| Disk reads | 500 MiB/s | `DISK_READ_BYTES_PER_S` |
| Disk writes | 100 MiB/s | `DISK_WRITE_BYTES_PER_S` |
| Disk read operations | 2,000/s | `DISK_READ_IOPS` |
| Disk write operations | 1,000/s | `DISK_WRITE_IOPS` |
| The send rate | 500 Mbit/s | `SEND_BITS_PER_S` |
| The send burst | 5 MiB | `SEND_BURST_BYTES` |

- The container has no Linux capabilities and runs with `no-new-privileges`. It has no route out,
  and a name lookup gets no answer. `docker_limit_flags(disk)` gives the `docker run` flags that set
  the limits. The send rate is a policer on the host, and a packet above it is dropped.
- The compressed size is the config blob and every layer, as the registry stores them
  (`ImageManifest.compressed_size`).
- The unpacked size counts every entry of every layer: its size rounded up to a whole 4096-byte
  block, and at least one block. The file count counts every entry of every layer: files,
  directories, links and deletions. A file that a later layer replaces or deletes counts in each
  layer that carries it.
- The image store is an ext4 filesystem. Its metadata and the 5% that ext4 keeps for root leave
  119.78 GB that any writer can use. It holds the compressed layers beside the unpacked ones, the
  writable layer of the container and its log, so an image inside both budgets leaves the writable
  layer about 14.5 GB. A process that runs as root in the container can also use the 6 GiB reserve.
- An image over a budget fails with `image_too_large`, charged. A container over its memory is
  killed, and the run fails with `policy_oom`. The other limits slow the server, or stop it with
  `policy_setup_crash` or `policy_inference_crash`.

## Test the image before you submit

Run it with the network denied, and wait for its server. This reproduces the platform's own
conditions and needs no GPU. It needs an amd64 machine: on an ARM machine, such as a Mac with Apple
silicon, Docker emulates amd64, and the model does not load in the time limit. The script does not
start the test there.

```bash
bash docker/test_policy_image.sh docker.io/<you>/<image>:v1
```

[`docker/test_policy_image.sh`](../docker/test_policy_image.sh) starts the image on a Docker network with
no egress, with no capabilities, and with the token `test` in `AUTH_TOKEN`. Every 5 s, it calls the
keepalive route from outside the container, as the platform does. It waits up to 900 s, because a model
loads more slowly on a CPU. A ready server prints `the server answered: {"alive_seconds": ...}`. A server
that stops prints `the server exited`, and a hung one prints `no answer in 900 s`. A server that refuses
the request prints `the server answered HTTP <code>`, and a `401` means that it does not accept the token
in `AUTH_TOKEN`. A server that listens only on `127.0.0.1` cannot answer the platform, and the script says
so. The log follows each of them.

In a correct image, the server pins its checkpoint and starts the model process. The openpi recipe
then loads the model on the CPU and serves. The MolmoAct2 server stops without a GPU with `MolmoAct2
found no CUDA GPU`, so that it cannot serve from the CPU on the platform. Add `--model.device_map=cpu`
after the image name, and it loads the model on the CPU and serves:

```bash
bash docker/test_policy_image.sh docker.io/<you>/molmoact2-droid:v1 --model.device_map=cpu
```
The GR00T recipe stops on the missing GPU
with `Flash Attention 2 is not available on CPU`. The FLUX 3 Action server loads weights on CPU,
then fails when it initializes CUDA without a GPU. For the Cosmos3-Nano
recipe, NVIDIA's server exits the same way, and the server reports `Cosmos3 backend exited with code 1`.
These three recipes need the GPU test below to verify startup. The log
must not show `NameResolutionError`, `dns error` or `OfflineModeIsEnabled`.
albumentations prints a `UserWarning` about fetching its version; ignore it. MolmoAct2 prints
`A new version of the following files was downloaded` when `transformers` copies the model's code
into its module cache; no download occurs.

On a machine with a GPU, add `--gpu`:

```bash
bash docker/test_policy_image.sh --gpu docker.io/<you>/<image>:v1
```

The script then waits up to 600 s. FLUX 3 Action binds port 8000 after model loading and compilation finish.
`no answer in 600 s` means a hung server, or a slow one. The platform gives the server's start
1800 s from the end of the pull.

The platform gives the image one GPU with 24 GB of memory, or the slice that holds the need its
endpoint states ([GPU memory](#gpu-memory)). On a larger GPU, use `nvidia-smi` to make sure that your
model uses less. A memory setting that is a fraction of the GPU, such as
`XLA_PYTHON_CLIENT_MEM_FRACTION`, is a fraction of the slice.

### GPU memory

An `image` endpoint may state `min_vram_gb`: the least GPU memory the image needs, in GB of 10^9
bytes. The platform then gives the run the smallest slice that holds it:

| Slice | VRAM | Holds `min_vram_gb` up to |
|---|---|---|
| `1g.24gb` (the published slice) | 24192 MiB | 25 |
| `2g.48gb` | 48512 MiB | 50 |
| `4g.96gb` | 97280 MiB | 102 |

`nvidia-smi` reports MiB. Convert a peak you measured with MiB × 2^20 / 10^9, round up, and add
headroom. The largest slice depends on the GPU the run is placed on. A need that no slice of that GPU
holds is refused when you submit. A competition run keeps the published slice: a competition plan
whose `min_vram_gb` is more than 25 is refused. A run that dies when it runs out of GPU memory names
`min_vram_gb` in its failure.

`positronic eval run --min-vram-gb=40` states it beside `--policy-image`. A plan file states it on
the image endpoint:

```yaml
endpoints:
  - name: policy
    kind: image
    wire: websocket
    image: docker.io/<you>/<image>@sha256:<digest>
    min_vram_gb: 40
```

After the push of a public image, read the digest and the compressed size the way the platform
does, anonymously:

```bash
docker/read_image_digest.sh <you>/<image>:v1
```

[`docker/read_image_digest.sh`](../docker/read_image_digest.sh) prints the `docker-content-digest`
header, which names the manifest the registry served. Pin that digest. The `config.digest` inside
the manifest names the config blob, and the registry refuses a reference to it. The size adds the layers and the config blob, which is the count the platform makes against
the 50 GB budget. When the tag names an index, as a push from the containerd image store does, the
digest is the index's and the size is its linux/amd64 image's, as the platform counts it. The platform sees the same `401` or `404`: the image is not public, or the name
is wrong.

The script reads a public image only. For a private image, log in with the credential you give
the platform, and read the same two values with it:

```bash
docker login <registry> --username=<user> --password-stdin < ~/.config/positronic/registry-password
docker buildx imagetools inspect <registry>/<you>/<image>:v1                  # the digest
docker buildx imagetools inspect --raw <registry>/<you>/<image>:v1 \
  | jq '([.layers[].size] | add) + .config.size'                             # the compressed size
```

When the tag names an index, the raw output lists `manifests` and no `layers`, and `jq` fails. Then
run the size command on `<registry>/<you>/<image>@<digest>`, with the digest of the `linux/amd64`
entry of that list.

The platform sees the same `401` or `404`: the credential does not read the image, or the name is
wrong.

### Session limit

An `image` endpoint may state `max_concurrent_sessions`: the most sessions the platform holds open to
the image at the same time, an integer of 1 or more. A server that answers one session at a time
states 1. The platform then plays fewer episodes at the same time, and the run takes longer. With no
value, a run may open up to 12 sessions. A competition run keeps the published count: a competition
plan that states `max_concurrent_sessions` is refused.

```yaml
endpoints:
  - name: policy
    kind: image
    wire: websocket
    image: docker.io/<you>/<image>@sha256:<digest>
    max_concurrent_sessions: 1
```

### Session params

An `image` endpoint may state `query`: the params the platform puts on each session URL, for example
`horizon_sec=0.5`. One image then runs with another setting and no rebuild. A positronic server reads
each value as a JSON literal and applies it to its pipeline config, and it refuses a param that the
pipeline does not take. The query has no leading `?` and holds visible ASCII only: write a space as
`%20` and `#` as `%23`. A competition run may state a query too.

```yaml
endpoints:
  - name: policy
    kind: image
    wire: websocket
    image: docker.io/<you>/<image>@sha256:<digest>
    query: horizon_sec=0.5
```

## Submit

The commands ship with `positronic`, and a checkout of this repository carries the platform
client at the version it pins. Run them from the checkout:

```bash
uv run platform-register --alias="<display name>"      # a device sign-in; prints the key once
export POSITRONIC_PLATFORM_API_KEY=<the key it printed>
uv run positronic eval catalog                          # the evals your key may name
uv run positronic eval run --eval=<eval> \
    --policy-image=docker.io/<you>/<image>@sha256:<digest> \
    --transaction-key=<a name for this attempt>
uv run positronic eval status --id=<hex id>
uv run positronic eval list
```

- Pin by digest. A tag is resolved at submission, so a tag can name bytes you did not test.
- A private image adds `--registry-username` and `--registry-password-file`; see
  [A private image](#a-private-image).
- `--policy-query=horizon_sec=0.5` states the session params of the image; see
  [Session params](#session-params).
- `--min-vram-gb=40` states the GPU memory the image needs. A private run (`--org`) then gets a
  larger slice; see [GPU memory](#gpu-memory).
- Reuse the transaction key on a retry. The same key returns the original submission; a retry
  without one spends quota again. The same key with a different request is refused as a conflict.
- `positronic eval catalog` prints the evals your key may name, and the tasks each one runs. The
  catalog changes, so read the names from it. Start with the smallest eval it offers: it answers
  whether the image serves at all.
- A competition submission needs an entry from your team:
  [Enter the competition](nebius-competition.md#enter-the-competition).
- `users.me` reports your quota. A competition submission counts against a daily limit:
  [Submissions per day](nebius-competition.md#submissions-per-day). An
  [eval plan](../client/README.md#eval-plans) for the lab rig, a real robot, does not count against
  it.

## Read the outcome

The lifecycle is `pending -> running -> finished | errored | cancelled`. A `blocked` run waits on
what its `reason` names. A `running` run reports its `stage`:

| stage | meaning |
|---|---|
| `provisioning` | the VMs boot and pull your image |
| `evaluating` | your server answered on port 8000 and episodes run |
| `persisting` | the run writes its files |

Reaching `evaluating` proves the image works. A run can go back to `provisioning` from
`evaluating`: a lost simulator VM is replaced, and `result.json` records where the episodes are.
An image run reports `episodes` as `0/0` and `runs` as an empty list while it runs.

A `finished` submission carries `scores.primary`, the value a leaderboard ranks on, and
`artifacts` with signed links:

| link | content | present |
|---|---|---|
| `result` | the run id, where its episodes are, and `scores` with `primary`, `episodes` and `unscored` | on a finished run, and on an errored run that wrote its records |
| `policy_log` | your container's stdout and stderr while it served the run | on the same runs as `result`, when it is not empty ([below](#what-policy_log-holds)) |
| `diagnostics` | why the run failed, and the state of the box | on an errored run whose record was written |

An `errored` run of a private eval (`--org`) can publish the episodes that closed before it failed.
It then also carries `scores` over those episodes, and `episodes` counts them: `done` closed of the
`total` that the run asked for. `positronic eval status` prints both. A run that published no
episode carries no `scores`, and a failed competition run carries none.

The links expire after 15 minutes. Read `submissions.get` again for fresh ones. `submissions.get`
returns these three files. The episodes are a separate call, below.

Read `policy_log` first on a failed run. `diagnostics` answers the questions the
log cannot:

```json
{
  "reason_code": "policy_setup_crash",
  "reason": "the policy container exited with 25 MiB of its 24192 MiB slice in use, before it served",
  "egress_probe": "denied",
  "pull": "pulled",
  "container_started": true,
  "container_exit_code": 1,
  "container_oom_killed": false,
  "vram_peak_mib": 25,
  "vram_capacity_mib": 24192,
  "serving": false,
  "served_on_boot": 0,
  "token_rejected": false,
  "startup_log": "..."
}
```

- `vram_peak_mib` near 25 means the container never reached the GPU. The failure is in startup,
  before the model loads. Read `policy_log` for the exception.
- `container_oom_killed: false` with a low `vram_peak_mib` rules out both memory limits at once.

### What `policy_log` holds

`policy_log` is what your container printed to stdout and stderr while it served this run. It
comes from the last 4 MiB of that output. One container can serve several runs of the same image
at the same time. Your runs that overlap this one get the same lines. Lines from a time when the
container served a run of another account are left out, so such a run can get a short log or no
log.

### Return your own files

Your server can write its own files, for example a trace of each call, and the run returns them.

- Write the files under `/policy_files`. The variable `POLICY_FILES_DIR` names that path. Any
  user in the container can write there.
- The directory holds up to 1 GiB and 16,384 entries for the life of the container. The file
  system rounds its entry count up, so a few more entries fit, but a run takes no file past the
  first 16,384 entries (`walk_stopped` below). A write past the room fails with "No space left on
  device". The platform does not delete your files. Delete the old ones yourself.
- One container serves many runs and many episodes, also at the same time. Put the session id in
  each file name, for example `/policy_files/<session_id>/trace.jsonl`. A model in the positronic
  server gets that id as `session_id` on each call ([Connect your model](connect-your-model.md)).
  Each episode records it in its metadata as `session_id`, so you can match each file to its
  episode. A server of your own sends the id in its ready message, as the positronic server does.
- Each run gets the directory as it was after the run's last session on that container: the
  newest files first, up to 64 MiB and 1,000 files. A file that does not fit whole gives its last
  bytes.
- The platform takes regular files only. It skips links, pipes and sockets, a name that is not
  UTF-8 or holds a control character, a path deeper than 8 directories, and a name part over
  255 bytes.
- The platform takes the files every minute, and when the container exits or stops answering. A
  VM that the cloud takes back can lose the files of the last minute.
- A run gets no files from a container that served a run of another account before the files
  were taken. This happens only where two accounts submit the same image digest.
- The files are shown only to your team, as the log is. A run returns them on the same runs as
  `policy_log`.

`positronic eval download --id=<run> --output_dir=<dir>` saves the files under
`<dir>/policy_files/`: `manifest.json`, and one archive `<number>.tar.gz` for each container that
gives its files. Unpack an archive with `tar -xzf`. A run whose containers hold no file gets no
`policy_files/`.

`manifest.json` holds `copies`: one entry for each container that served a session of the run, in
the order of the run's first session on each. An entry has these fields:

| Field | What it holds |
|---|---|
| `number` | The number of the container in the run, from 1. Its archive is `<number>.tar.gz`. |
| `windows` | The times of the run's sessions on the container, each a `start` and an `end`. An empty list means that the container served this run alone. |
| `archive` | The name of the archive, or `null` where the container gives no file. |
| `taken_at` | When the platform took the files. |
| `files` | Each file in the archive, newest first: its `path` under `/policy_files`, its `size`, its `mtime`, and `cut`, which is `true` where the archive holds only the last bytes of the file. |
| `left_out` | The newest files past the share of a run, up to 1,000, in the form of `files`. |
| `more_left_out` | The count of the other files past the share. |
| `skipped` | The count of each kind of entry that the platform does not take: `links`, `special_files` (pipes, sockets and devices), `bad_names`, `too_deep`, and `unreadable` (an entry that went away or changed while the platform read it). |
| `walk_stopped` | `true` where the directory held more than 16,384 entries. The platform reads only the first 16,384 entries that it finds, so it does not take the files past them, and `files`, `left_out` and the counts miss them. |
| `withheld` | Why the run gets no files of the container, or `null`. |

`withheld` is one of these:

- `another_account`: before the files were taken, the container served a run of another account.
- `unknown_account`: before the files were taken, the container served a session that the
  platform could not tie to a run.
- `no_record`: the platform took no files of the container.
- `another_generation`: the files that the platform holds are of another container.
- `archive_changed`: the files changed at each of three reads, so the platform got no whole copy.
- `bad_record`: the platform's record of the files is too large or does not parse.
- `archive_too_large`: the archive is larger than the share of a run.

### The episodes

`submissions.artifacts` lists what a finished run wrote, one page at a time, and it is the only
route to an episode: a signed link covers one key, and the bucket refuses a listing. The
client calls it with `list_artifacts`, and `positronic eval download` downloads each file of a run
([usage](../positronic/cli/eval/download.md)).

- Read `result.json` first. Its `episode_locations` lists the addresses of the episodes. Where it
  is absent, its `attempt_location` gives the address.
- The route's `prefix` filter is read under the submission's own prefix, so one attempt's
  episodes are `attempts/<n>/episodes/`. A run of a MolmoSpaces or a RoboLab eval writes
  `episodes/` and `timing.jsonl` under an attempt ([below](#the-time-of-each-call)). A run of
  another eval can also write `logs/`, the output of the eval itself. `policy_files/` holds the
  files that your policy wrote ([Return your own files](#return-your-own-files)). `control/` is
  never listed.
- The route pages: pass `after` with the `next` of the page before it. These links expire after
  15 minutes, like the three above.
- `attempts/<n>/episodes/` is a positronic dataset root. Download the whole tree, and positronic
  reads it as a dataset, the same as one a local `positronic eval run` writes
  ([Evaluation](evaluation.md)). The eval's privileged ground-truth is stripped from it.
- A finished rig plan lists here too, for the account that filed it. Its episodes are under the
  prefix that its `artifacts.result` names ([Eval plans](../client/README.md#eval-plans)).

### The time of each call

`attempts/<n>/timing.jsonl` holds one line for each call that the eval made to your policy in that
attempt. An attempt with no call has no file. Each line is one JSON object:

| field | content |
|---|---|
| `episode` | the id of the episode. Its recording holds the same id in `eval.assignment_id`. |
| `call` | the place of the call in its episode, from 0, in the order that the eval sent the calls |
| `sent_at` | when the eval sent the request, in UTC |
| `received_at` | when the eval received the whole answer, in UTC |
| `latency_ms` | the time from `sent_at` to `received_at`, in milliseconds |
| `server_infer_ms` | the `infer_ms` that your server put in the `timing` block of its answer, or `null` where it sent none |
| `request_bytes` | the size of the request, in bytes, or `null` where the eval did not measure it |

Where `server_infer_ms` is a number, `latency_ms` minus `server_infer_ms` is the transfer of the
request and the answer, plus the time that your server spent on the call outside `infer_ms`, for
example the decode of the request, the wait before the call starts and the encode of the answer.
Where `server_infer_ms` is `null`, the line gives only the whole time of the call, `latency_ms`.

### Failure reasons

`reason_code` is a closed set, split by fault. A caller fault is charged to your quota; a platform
fault is not.

| reason_code | fault | first thing to check |
|---|---|---|
| `image_unpullable` | caller | is the image public, or does your credential read it? Is the digest right? |
| `image_too_large` | caller | the compressed size, against 50 GB |
| `policy_setup_crash` | caller | `policy_log`: the server did not come up, or refused the run's own token |
| `policy_inference_crash` | caller | `policy_log`: the server died after it served. Or `reason`: the client could not use the declared client stack, or an answer |
| `policy_oom` | caller | `diagnostics.container_oom_killed`; the model against its slice (`vram_capacity_mib`) |
| `latency_budget_exceeded` | caller | inference time per step |
| `wall_clock_exceeded` | caller | the run passed its ceiling |
| `invalid_flags` | caller | the plan the platform recorded |
| `not_runnable` | caller | `reason`: what in the submission no machine runs, and what to change |
| `quota_exceeded` | platform | the platform's own capacity; resubmit, then report it |
| `provision_wedged` | platform | resubmit with a new transaction key |
| `runner_unresponsive` | platform | resubmit |
| `internal_error` | platform | resubmit, then report it |
| `not_served` | platform | `reason`: what no machine serves now; resubmit later |

A `policy_setup_crash` whose `policy_log` ends in a readiness timeout of the model process is a
model that loaded too slowly. Check the offline variables above first.

## See also

- [Eval plans](../client/README.md#eval-plans) — compose your own tasks and endpoints. Your
  personal organization needs no grant.
- [Examples](../positronic/cli/examples/README.md) — the same flow from Python.
- [Evaluation](evaluation.md) — the evals, and the local run that needs no platform.
