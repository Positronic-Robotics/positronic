# Enter the Physical AI Competition

The [competition site](https://competition.phail.ai/) has the rules, the dates
and the leaderboard.

A coding agent can do most of the work. You approve the sign-in, and you choose where to push your image.

Six steps: 1 [Install](#install-the-commands) · 2 [Register](#register) ·
3 [Enter](#enter-the-competition) · 4 [Build](#build-and-push-your-image) · 5 [Test](#test-the-image) ·
6 [Submit](#submit)

## Before you start

- A machine to build and test on: Linux on amd64, with enough memory and free disk space for your model.
  [What the example images use](https://github.com/Positronic-Robotics/positronic/blob/main/docs/submit-a-policy-image.md#what-the-example-images-use)
  gives values for each example image. Some images also need a GPU.
  - No such machine? [Build and test on a Nebius VM](#build-and-test-on-a-nebius-vm) creates one with one
    command. Sign up for Nebius Builder with the email address of the account that you register with.
    Nebius also has the GPUs to train your policy:
    [Fine-tune GR00T on demonstrations](#fine-tune-gr00t-on-demonstrations) shows how.
  - A Mac with Apple silicon, or another ARM machine, can build and submit the image: the build command
    names `--platform linux/amd64`. Docker emulates amd64 there, so the build is slower. The local test
    does not run there, because the model does not load in the time limit, and the test script stops at
    once. Skip the test, or run it on an amd64 Linux machine. Without the test, a broken image uses one
    submission of the day.
- On that machine: git, [uv](https://docs.astral.sh/uv/) 0.8.5 or later, and Docker.
- Push access to a container registry, such as Docker Hub.

You can install the commands, register, enter and submit on any computer. Do these four steps on the same
computer, because the API key stays on the computer that registered. Build and test, and run your coding
agent, on the build machine.

## Quickstart

These are the commands of the six steps, in order. Replace each `<...>` first:
[Fill in the placeholders](#fill-in-the-placeholders) says what goes there. Run one step at a time, and
read what it prints. Step 3 shows what becomes public before `competition-enter --yes` enters your team.
Each step of [Get started by hand](#get-started-by-hand) tells more.

```bash
# 1 Install
uv tool install --managed-python --python 3.13 'positronic @ git+https://github.com/Positronic-Robotics/positronic'
# 2 Register: open the sign-in link within 5 minutes
positronic account register --alias="<team name>"
# 3 Enter: read what becomes public, then enter
competition-enter
competition-enter --yes
# 4 Build and push an example image (π0.5 DROID)
git clone https://github.com/Positronic-Robotics/positronic
cd positronic
docker login
docker buildx build --platform linux/amd64 --provenance=false --sbom=false \
    -f docker/Dockerfile.serve-pi05-droid -t docker.io/<you>/<image>:v1 --push .
# 5 Test with the network denied (uses no submission)
bash docker/test_policy_image.sh docker.io/<you>/<image>:v1
# 6 Submit, pinned by digest, to the eval that the leaderboard ranks
docker buildx imagetools inspect docker.io/<you>/<image>:v1
positronic eval run --policy-image=docker.io/<you>/<image>@sha256:<digest> \
    --transaction-key="<a name for this attempt>"
positronic eval status --id=<submission id>
```

The first submission of your team asks it to accept the terms. [Submit](#submit) tells how.

## Fill in the placeholders

| Placeholder | What goes there |
|---|---|
| `<team name>` | The name of your team. The competition publishes it. |
| `<you>/<image>` | Your repository on Docker Hub. For another registry, replace `docker.io` with the host of that registry in each command, and log in with `docker login <host>`. A private repository needs a credential: [A private image](#a-private-image). |
| `<digest>` | The digest of your image, from `docker buildx imagetools inspect docker.io/<you>/<image>:v1`, without its `sha256:` prefix, because `--policy-image` already has `@sha256:`. A tag can move to an image that you did not test. |
| `<a name for this attempt>` | The transaction key. Keep the quotes, because a name can contain spaces. Use a new key for a new image or another eval. The same key only retries the same submission. |
| `<submission id>` | The id that `positronic eval run` prints. |

## Use a coding agent

Paste this prompt into Claude Code, Codex or a similar agent:

```prompt
Help me enter the Nebius × Positronic Physical AI Competition.
Follow this guide step by step:
https://github.com/Positronic-Robotics/positronic/blob/main/docs/nebius-competition.md

1. Install the commands and register me. Ask me for a team name first.
   Run the register command in the background, and show me its
   sign-in line at once. The link expires in 5 minutes.
   Wait while I sign in.
   The command saves my API key on this computer. Never print the key.
2. Enter me in the competition. Show me what becomes public and
   where to read how my data is used, and ask whether to enter.
   Never enter without explicit human approval.
3. Help me build a policy image, and push it to a container registry
   that I choose.
4. Test the image with the network denied.
5. Before the first submission, show me the terms link and ask
   whether I accept the terms for my team. Never accept the terms
   without explicit human approval.
6. Submit it, pinned by digest, and check its status until the scores
   arrive.
```

## Get started by hand

### Install the commands

The commands need [uv](https://docs.astral.sh/uv/) 0.8.5 or later. Run `uv --version` to check. To update
uv, run `uv self update`, or use the tool that installed uv.

This command installs `positronic` from the `main` branch of its repository. It uses about 2.5 GB of disk
space.

```bash
uv tool install --managed-python --python 3.13 'positronic @ git+https://github.com/Positronic-Robotics/positronic'
```

`--managed-python --python 3.13` makes uv install Python 3.13 and use it, whatever Python the machine has.
`positronic` does not run on Python 3.14 or later.

To update the commands later, run `uv tool upgrade positronic`.

### Register

Choose a team name. The command prints a sign-in link and a code, and waits while you sign in. The link
expires in 5 minutes. If it expires, run the command again. Open the link and sign in. The link carries the
code, so the page shows it: make sure that it is the code that the command printed. If the page asks for
the code, enter it. The sign-in page shows the ways to sign in that the platform takes. The sign-in can
send you a code by email, from Physical AI Competition (`competition@phail.ai`). If the code is not in your
inbox, look in your spam folder. The command saves your API key on this computer, and prints the path of
the file. The other commands read the key from that file.

```bash
positronic account register --alias="<team name>"
```

- Keep the key file secret. If you lose it, run `positronic account register --rotate` to get a new key.
  This stops the old key.
- If your account already has a key, the command does not show the key again. Set
  `POSITRONIC_PLATFORM_API_KEY` to the key that you have.

### Enter the competition

You can enter in your browser or with a command. Both enter the same team, so do one of the two. The
entry asks for no terms: your team accepts the [terms](https://competition.phail.ai/terms) with its first
submission (see [Submit](#submit)). The section "Your data" of the terms tells how the organizers use
your data.

- In your browser, open the [entry page](https://competition.phail.ai/enter). Sign in with the same
  account that you used for `positronic account register`.
- With the command, `competition-enter` shows what becomes public about your team. With `--yes`, your
  team enters.

```bash
competition-enter
competition-enter --yes
```

- The command prints the current version of the terms. `competition-enter --accept-terms=<version>` enters and accepts it.
- When you enter, the competition publishes your team name and the date you entered. When a run is
  scored, it publishes the scores and the videos of the run. All of this stays public after the
  competition.
- The platform refuses a competition submission from an account that has not entered.

### Build and push your image

Your image runs an inference server for your policy. Start from an example image: each one serves a public
DROID checkpoint, and its recipe says where your own checkpoint goes.
[Your policy image](#your-policy-image) lists the examples, and says what the platform needs from an
image.

The recipes build from the root of the positronic source. The header of each recipe gives its build
command. For example, for π0.5 DROID:

```bash
git clone https://github.com/Positronic-Robotics/positronic
cd positronic
docker login
docker buildx build --platform linux/amd64 --provenance=false --sbom=false \
    -f docker/Dockerfile.serve-pi05-droid -t docker.io/<you>/<image>:v1 --push .
```

- `--platform linux/amd64` names the architecture that the platform runs.
- `--provenance=false --sbom=false` makes buildx push one image manifest, with no attestation beside it.
- Push to Docker Hub when your base is a `positro/*` image. Then only your own layers upload, because the
  base layers come from the public repository.
- A public repository needs nothing more. A private repository needs a credential, as
  [A private image](#a-private-image) shows.

After the push, read the compressed size of the image. The size limit counts the layers and the config, as
this command adds them. The command needs [jq](https://jqlang.org/download/).

```bash
docker buildx imagetools inspect --raw docker.io/<you>/<image>:v1 \
  | jq '([.layers[].size] | add) + .config.size'
```

### Test the image

Start the image as the platform starts it, with the network denied, and wait for its server. The test uses
no submission. Run it on the build machine that [Before you start](#before-you-start) describes, in the
positronic source:

```bash
bash docker/test_policy_image.sh docker.io/<you>/<image>:v1
```

The script pulls the image from your registry, so it tests what the platform pulls. It calls the keepalive
route from outside the container every 5 s, for up to 900 s, because a model loads more slowly on a CPU
than on a GPU. Then it prints one of these lines, and the end of the log:

- `the server answered: {"alive_seconds": ...}`: the server loaded its weights. The test passed.
- `the server exited`: read the log. An image that needs a GPU stops with an error about CUDA. The GR00T
  N1.7 example image stops in this way. Test such an image on a GPU.
- `the server answered HTTP <code>`: the server runs, but it refused the request. A `401` means that the
  server does not accept the token in `AUTH_TOKEN`. On the platform, this fails the run with
  `policy_setup_crash`.
- `the server answered 200 without {"alive_seconds": ...}`: the keepalive route must answer a JSON object
  whose `alive_seconds` is an integer or `null`. On the platform, any other answer fails the run.
- `the server listens only on 127.0.0.1`: the platform connects from outside the container, so the run
  fails with `policy_setup_crash`. Make the server listen on `0.0.0.0`.
- `no answer in 900 s`: the server hung. Read the log for the step where it stopped.

The log must not show a DNS error.

On a machine with a GPU, add `--gpu`. The script then gives the server 600 s:

```bash
bash docker/test_policy_image.sh --gpu docker.io/<you>/<image>:v1
```

- The platform gives the image one GPU with 24 GB of memory. A competition plan whose image endpoint
  states `min_vram_gb` above 25 is refused. On a larger GPU, use `nvidia-smi` to make
  sure that your model uses less. A memory setting that is a fraction of the GPU, such as
  `XLA_PYTHON_CLIENT_MEM_FRACTION`, is a fraction of the 24 GB.
- On the platform, the server's start has a deadline of 1800 s, from the end of the image pull to the
  first answer. Machine boot and the pull have their own deadline, and a miss there is the
  platform's fault.

### Submit

Read the digest of your image:

```bash
docker buildx imagetools inspect docker.io/<you>/<image>:v1
```

Submit the image, pinned by its digest. The command runs the eval that the leaderboard ranks, and prints
its name. Then follow the submission:

```bash
positronic eval run --policy-image=docker.io/<you>/<image>@sha256:<digest> \
    --transaction-key="<a name for this attempt>"
positronic eval status --id=<submission id>
positronic eval list
```

Your submissions also show in your browser: the [entry page](https://competition.phail.ai/enter) shows the
status of each one, and how many more submissions your team can make today. Sign in with the same account
that you used for `positronic account register`.

- The platform refuses the first submission of your team until your team accepts the terms. Read the
  [terms](https://competition.phail.ai/terms), then run `competition-enter --accept-terms=<version>` with
  the version that you read, and submit again. The platform refuses a version that is not current, and it
  records the version and the time.
  A team that accepted the terms submits again with no new acceptance.
- Pin the image by its digest. A tag can move to an image that you did not test.
- Reuse the transaction key only to retry the same submission. The same key returns the same submission,
  and it does not count again. A new image or another eval needs a new key: the platform refuses a changed
  request under a used key with `transaction_conflict`.
- Your team has a daily limit of submissions. [Submissions per day](#submissions-per-day) says where to
  read the limit and what counts.
- [Read the outcome](#read-the-outcome) says what the status tells you.
- To run another eval, add `--eval=<name>`. `positronic eval catalog` lists the evals that you can name.
  Such a submission counts for the day, and the leaderboard does not rank it.

### Choose your final entry

Before submissions close, choose your final entry, as the
[rules](https://competition.phail.ai/rules#finale) say.

### Ask for help

Ask your questions on the [Positronic Discord](https://discord.gg/PXvBy4NBgv). The commands above call
the platform's [HTTP API](https://platform.positronic.ro/docs), and your own tools can call it too.

---

<!-- The competition site reads this file at its start page. It finds the sections above this line by
their headings: keep "Quickstart", "Fill in the placeholders", "Use a coding agent", "Get started by hand"
and the six step headings under it. It shows each section below this line as a block that opens and
closes. -->

## Your policy image

The platform pulls your image and starts it on a GPU machine. The simulator runs on another machine and
plays the competition eval against the server in the image over the network.

### What the platform runs

- The server listens on port 8000 on all interfaces (`0.0.0.0`), and speaks the positronic
  [session protocol](https://github.com/Positronic-Robotics/positronic/blob/main/positronic/offboard/README.md).
- The platform starts the image with no arguments. Your `ENTRYPOINT` or `CMD` starts the server.
- The platform sets one environment variable, `AUTH_TOKEN`, the bearer token of the run. It passes no
  flags and no secrets.
- The container has no network access at any time. Put every package, weight and tokenizer into the
  image.
- The platform waits until `POST /api/v1/keepalive` answers on port 8000. Then it opens one WebSocket
  session for each episode at `/api/v1/session`.
- The platform runs up to 12 episodes at the same time, so up to 12 sessions are open at the same time.
  The server must answer all of them. A model that keeps state from one call to the next, such as a queue
  of actions, keeps one state for each session. The
  [rules](https://competition.phail.ai/rules#evaluation) state this in "Many episodes at once".
- Each session must open within 15 s, from the first connect to the server's `ready` message. The limit
  applies while other sessions are open, and while the server loads or switches a model. A session that
  misses it fails its episode. The platform plays the episode again, and a run whose episodes keep missing
  the limit fails with `latency_budget_exceeded`.
- Ask the client for JPEG frames. Raw frames from three 640x360 cameras are about 2 MB for each call.
  They add time to each call in simulation, and much more on the real robot in the finale, where the robot
  reaches your container over the internet. A server built on `PolicyDeployment` asks for JPEG at quality
  90 by default: do not set `compress_images=False`. A server that writes its own handshake sets
  `"compress_images": true` and decodes each `__jpeg__` envelope
  ([Serialization](https://github.com/Positronic-Robotics/positronic/blob/main/docs/connect-your-model.md#serialization)).
  A protocol v3 server ends the client stack that it declares with `component("encode_images", quality=90)`.
- A server that reads the arm pose or sends pose commands states its end-effector frame as `ee_frames` in its
  metadata ([State the end-effector frame](https://github.com/Positronic-Robotics/positronic/blob/main/docs/connect-your-model.md#state-the-end-effector-frame)).
  A server that states no frame gets no `robot_state.ee_pose`. The code that reads the pose then fails with
  `KeyError('robot_state.ee_pose')`, and the run fails with `policy_inference_crash`.
- If a route refuses the token of the run, the run fails with `policy_setup_crash`.
- The GPU is one `1g.24gb` slice of an NVIDIA RTX PRO 6000, with 24192 MiB of memory and a quarter
  of the card's compute.
- The card is a Blackwell GPU with compute capability 12.0 (`sm_120`). Each framework in the image needs
  kernels for `sm_120`, or the first inference fails with
  `CUDA error: no kernel image is available for execution on the device`. For PyTorch, install a build
  for CUDA 12.8 or newer (`cu128`): the PyPI build of torch 2.7.1 stops at `sm_90`. To check, run
  `python -c "import torch; print(torch.cuda.get_arch_list())"` in the image on a machine with a GPU. The
  list must contain `sm_120`.
- The platform runs the image digest that it found when you submitted. It pulls a public image from your
  registry when the run starts. It copies a private image when you submit, and the run pulls that copy
  ([A private image](#a-private-image)).
- The [rules](https://competition.phail.ai/rules#limits) give the other limits on
  the image.

### Start from an example image

Three example images fit the 24 GB of GPU memory that a competition run gets: π0.5 DROID, GR00T N1.7 DROID
and MolmoAct2 DROID. Each one serves a public DROID checkpoint. CI publishes each one to Docker Hub as a
`positro/` image, from a recipe in the positronic repository.
[Example images](https://github.com/Positronic-Robotics/positronic/blob/main/docs/submit-a-policy-image.md#example-images)
lists all five example images, with the recipe for each. FLUX 3 Action DROID and Cosmos3-Nano DROID need
about 35 GB of GPU memory, so a competition run of them does not fit.

- The comments in each recipe say where a checkpoint of your own goes.
- The GR00T recipe needs a Hugging Face read token, because the repository of its backbone is gated.
- To write a server for a model of your own, read
  [Connect your model](https://github.com/Positronic-Robotics/positronic/blob/main/docs/connect-your-model.md#implement-your-own-server).
- [Three traps in the `positro/*` bases](https://github.com/Positronic-Robotics/positronic/blob/main/docs/submit-a-policy-image.md#three-traps-in-the-positro-bases)
  are failures that show only when the network is denied.

### A private image

Push to a private repository, and give the platform a read-only credential for it. First write the
password into a file of its own. Run these commands in your own terminal, paste the token at the prompt,
and press Enter:

```bash
mkdir -p ~/.config/positronic
install -m 600 /dev/null ~/.config/positronic/registry-password
printf 'Registry token: '; IFS= read -rs token; echo
printf %s "$token" > ~/.config/positronic/registry-password; unset token
```

`read -s` keeps the token off the screen and out of a terminal or agent transcript.

Then add `--registry-username=<user>` and `--registry-password-file=~/.config/positronic/registry-password`
to `positronic eval run`.

- Give the credential read access to that one repository. Docker Hub calls this type of token an access
  token.
- The password stays in the file. It is not on the command line, where other processes and the shell
  history can read it.
- The command removes one line ending from the end of the file. All other characters are the password.

What the platform does with your credential:

- When you submit, the platform reads your image with the credential. If your registry refuses it, the
  submission fails with `image_unpullable`, and the submission counts.
- The platform answers the submission after that read. Then it copies the image into a private registry
  of its own, with the same credential. The submission stays `pending` while the copy runs, and the run
  starts after the copy.
- The copy keeps the digest you pinned. For a multi-platform image, the platform copies every platform.
- The platform uses the password only at submission and during the copy. It keeps the password in memory
  only, and discards it when the copy ends. No API response and no log shows the password.
- The run pulls the copy. It does not use your registry or your credential. Your container never gets a
  registry credential.
- The platform deletes the copy after the submission ends. Only the services that start the run, the
  machine that runs your image and the platform administrators can read the copy.
- Keep the credential valid until the copy ends, not only at submission. A large image takes longer to
  copy. A submission is `running` only after its copy ends. Then you can revoke the token or let it expire.
- If the copy fails, for any reason, the submission ends `errored` with `internal_error`, and it does not
  count. Submit again with a new transaction key.
- A retry with the same `--transaction-key` returns the first submission, also with a new credential. To
  use a new credential, use a new transaction key.
- For an image in Amazon ECR, use the user name `AWS` and a password from `aws ecr get-login-password`:
  [An image in Amazon ECR](https://github.com/Positronic-Robotics/positronic/blob/main/docs/submit-a-policy-image.md#an-image-in-amazon-ecr).

## Build and test on a Nebius VM

[`docker/nebius_vm.sh`](https://github.com/Positronic-Robotics/positronic/blob/main/docker/nebius_vm.sh)
creates a Nebius virtual machine for the build and the tests, and deletes it. The VM has 32 GB of memory,
a 200 GB disk, one NVIDIA L40S GPU with 48 GB of GPU memory, Docker with GPU access, and uv.

Before you start:

- Sign up for Nebius Builder, as [Before you start](#before-you-start) says.
- Install the [Nebius CLI](https://docs.nebius.com/cli/install), and run `nebius profile create`. The
  script creates the VM in the project of the profile.
- If you have no SSH key, make one with `ssh-keygen -t ed25519`.

```bash
git clone https://github.com/Positronic-Robotics/positronic
bash positronic/docker/nebius_vm.sh create
```

When the VM is ready, the command prints `ssh ubuntu@<address>`. Connect to the VM, and do the steps of
this guide on it. Run your coding agent on the VM too.

When you finish, delete the VM. Nebius charges for the VM until you delete it, also when it does nothing.

```bash
bash positronic/docker/nebius_vm.sh delete
```

- [Nebius prices](https://nebius.com/prices) give the cost of each VM type.
- For a VM with no GPU, set `NEBIUS_PLATFORM=cpu-d3 NEBIUS_PRESET=8vcpu-32gb`. The header of the script
  gives all the settings.
- If Nebius has no free L40S, the command stops with `NotEnoughResources`, and it deletes the VM. Try
  again later, or set `NEBIUS_PLATFORM` and `NEBIUS_PRESET` to another GPU type.
- `nebius compute platform list` shows the VM types and presets in your region.
- If Nebius refuses the VM because of a [quota](https://docs.nebius.com/overview/quotas), ask Nebius
  for a larger quota.

## Fine-tune GR00T on demonstrations

These steps fine-tune the GR00T N1.7 DROID example on MolmoSpaces demonstrations, and put the checkpoint into
a policy image. A person records the demonstrations with a phone or a Meta Quest.

You need two machines, or one machine that does both:

- Any machine with uv and the positronic source converts the demonstrations.
- A machine with a GPU trains the model. At the default batch of 64, training needs about 50 GB of GPU
  memory, so an H100 with 80 GB has enough. An L40S with 48 GB does not have enough. On Nebius, make the VM of
  [Build and test on a Nebius VM](#build-and-test-on-a-nebius-vm) with an H100 and a disk of 400 GB:

  ```bash
  NEBIUS_PLATFORM=gpu-h100-sxm NEBIUS_PRESET=1gpu-16vcpu-200gb NEBIUS_DISK_GIB=400 \
    bash positronic/docker/nebius_vm.sh create
  ```

### 1. Get the demonstrations

Use the 10 example demonstrations, `@positronic.cfg.ds.sim.molmo_pick_demos`. They are public, and the convert
step downloads them. They are an example of the steps only: do not expect a dataset of this size to improve the
policy.

Or record your own. The
[teleoperation guide](https://github.com/Positronic-Robotics/positronic/blob/main/positronic/teleop/README.md#collect-demonstrations-in-molmospaces)
gives the commands.

If you have ideas about how to get demonstrations for a fine-tune, please share them on the
[Positronic Discord](https://discord.gg/PXvBy4NBgv). We are grateful for each one.

### 2. Convert the demonstrations

In the positronic source, convert the demonstrations into the training format of GR00T:

```bash
uv run --extra lerobot_0_3_3 python -m positronic.vendors.lerobot_0_3_3.to_lerobot convert \
  --dataset=@positronic.cfg.ds.transform \
  --dataset.base=@positronic.cfg.ds.sim.molmo_pick_demos \
  '--dataset.transforms=["@positronic.vendors.gr00t.recipes.droid_molmo"]' \
  --output_dir=$HOME/groot-data/datasets/molmo_pick_demos
```

- `droid_molmo` trains on the wrist camera and one shoulder camera, as the example image serves.
- For your own recordings, set `--dataset.base=@positronic.cfg.ds.local_all` and
  `--dataset.base.path=<the directory of your recordings>`. It reads every recording under that directory.
- The convert step takes every episode. Delete the episodes that failed first, or the model learns them too.
- Copy `$HOME/groot-data` to the GPU machine if the convert step ran on another machine.

### 3. Train

On the GPU machine, copy the weights of GR00T N1.7 DROID and of its gated backbone out of the example image,
into the cache that training reads. Then training needs no Hugging Face token:

```bash
mkdir -p ~/.cache/huggingface
cid=$(docker create positro/gr00t-n17-droid:latest)
docker cp "$cid":/opt/hf/. ~/.cache/huggingface/
docker rm "$cid"
```

In the `docker` directory of the positronic source, train:

```bash
docker compose run --rm -v "$HOME/groot-data:/data" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e GROOT_PATCH_MISTRAL=1 -e WANDB_MODE=offline groot-train \
  --input_path=/data/datasets/molmo_pick_demos --output_path=/data/checkpoints --exp_name=molmo_pick_demos \
  --learning_rate=2e-5 --num_train_steps=2000 --save_steps=1000
```

- Before the first step, training loads the dataset and computes its statistics.
- The step count and the learning rate are example values.
- Training keeps the normalization statistics of the base checkpoint. The log shows `new stats DISCARDED`.
- Each checkpoint is about 24 GB, and it goes to `$HOME/groot-data/checkpoints/molmo_pick_demos/checkpoint-<step>`.

### 4. Build the image

Delete the optimizer state from the checkpoint, because the server does not read it. It is about 12 GB. Then
build the image from the example image:

```bash
cd $HOME/groot-data/checkpoints/molmo_pick_demos
rm checkpoint-2000/optimizer.pt checkpoint-2000/scheduler.pt checkpoint-2000/rng_state.pth
cat > Dockerfile <<'DOCKERFILE'
FROM positro/gr00t-n17-droid:latest
COPY checkpoint-2000 /opt/checkpoint
ENV GROOT_MODEL_SOURCE=/opt/checkpoint
DOCKERFILE
docker login
docker buildx build --platform linux/amd64 --provenance=false --sbom=false \
  -t docker.io/<you>/<image>:v1 --push .
```

The example image serves the cameras of `droid_molmo`, so the image needs no other command.

### 5. Test, score and submit

- Go back to the positronic source, and test the image with the GPU, as [Test the image](#test-the-image)
  says:

  ```bash
  cd <the positronic source>
  bash docker/test_policy_image.sh --gpu docker.io/<you>/<image>:v1
  ```

- Score it on your machine before you submit, as
  [Score a policy on MolmoSpaces on your machine](https://github.com/Positronic-Robotics/positronic/blob/main/docs/local-molmospaces-eval.md)
  says. Compare the score with the score of `positro/gr00t-n17-droid`.
- Then [submit](#submit) the image.

## Submissions per day

Your team has a daily limit of submissions. The [rules](https://competition.phail.ai/rules) state the
current limit. The count starts again at 00:00 UTC each day.

`users.me` tells how many submissions your team used today, and how many are left. Save this as
`quota.py`:

```python
import os

from platform_client.client import PlatformClient
from platform_client.config import api_key_from, platform_url_from, record_if_needed
from platform_client.responses import QUOTA_SUBMISSIONS_DAY

record = record_if_needed(os.environ, None)  # the key that `positronic account register` saved
client = PlatformClient(platform_url_from(os.environ, None, record), api_key=api_key_from(os.environ, record))
day = client.me().quota_for(QUOTA_SUBMISSIONS_DAY)
print(f'{day.used} of {day.limit} used, {day.remaining} left, until {day.resets_at}')
```

Run it with the Python of the installed commands:

```bash
"$(uv tool dir)/positronic/bin/python" quota.py
```

`users.me` carries this rule only for an account that has entered. For another account, `quota_for`
returns `None`.

- A submission counts from the time that the platform accepts it. Your cancel never gives it back, also
  when you cancel before the run starts.
- When the platform cannot start a run for a submission and ends the submission itself, it gives the
  submission back. That submission ends `errored` with `internal_error`.
- A submission that fails also counts. If the fault is the platform's, the organizers give the submission
  back.
- A submission to an eval that the leaderboard does not rank, such as `molmo.franka_pick_mini_smoke`,
  counts too.
- A retry with the same `--transaction-key` returns the first submission, and it does not count again.
- The platform refuses a submission over the limit with `quota_exceeded`.
- The competition can change the limit during the season. It announces each change on the
  [competition site](https://competition.phail.ai/).

## Read the outcome

A submission goes from `pending` to `running`, and then to `finished`, `errored` or `cancelled`. Before
it ends, a submission can also show `blocked`. A `blocked` submission waits on what its `reason` names,
and the platform changes its status later. `positronic eval status` prints the `reason`.

A `running` submission reports its `stage`:

| stage | meaning |
|---|---|
| `provisioning` | the machines start and pull your image |
| `evaluating` | your server answered on port 8000, and the episodes run |
| `persisting` | the run writes its files |

When a submission gets to `evaluating`, your image works. A lost simulator machine is replaced, so a run
can go back from `evaluating` to `provisioning`. An image submission reports `episodes` as `0/0` and
`runs` as an empty list, because those fields do not apply to it.

A `finished` submission has `scores.primary`, the value that the leaderboard ranks. It also has
`artifacts`, with signed links to the files of the run. An `errored` submission has `artifacts` only if
the run wrote its files. If the run failed before that, the submission has no links, and `reason_code`
and `reason` tell you why it failed.

| link | content | when it is there |
|---|---|---|
| `result` | the run, where its episodes are, and `scores` with `primary`, `episodes` and `unscored` | in all `artifacts` |
| `policy_log` | the stdout and stderr of your container while it served this run | when it is not empty ([What `policy_log` holds](https://github.com/Positronic-Robotics/positronic/blob/main/docs/submit-a-policy-image.md#what-policy_log-holds)) |
| `diagnostics` | why the run failed, and the state of the machine | on a failed run, when the run wrote it |

`positronic eval download --id=<submission id> --output_dir=<dir>` downloads each file of a run
([usage](../positronic/cli/eval/download.md)).

The links expire after 15 minutes. Run `positronic eval status` again to get new links. On a failed run,
read `policy_log` first, if it is there. In `diagnostics`, a `vram_peak_mib` near 25 means that the
container failed before the model got to the GPU. `container_oom_killed` tells you if the memory limit
stopped the container.

### Failure reasons

`reason_code` tells you why a run failed. These reasons are faults of the image, and they count against
your submissions:

| reason_code | first thing to check |
|---|---|
| `image_unpullable` | Is the image public, or does your credential read it? Is the digest correct? |
| `image_too_large` | the compressed size of the image, against the limit in the rules |
| `policy_setup_crash` | `policy_log`: the server did not start, or it refused the token of the run |
| `policy_inference_crash` | `policy_log`: the server stopped after it started to serve. Or `reason`: the client could not use the client stack that the server declared, or an answer. `KeyError('robot_state.ee_pose')` in `reason` means that the server states no end-effector frame |
| `policy_oom` | `diagnostics.container_oom_killed`, and the size of the model against the memory limits |
| `latency_budget_exceeded` | the inference time for each step, and the 15 s that each session has to open |
| `wall_clock_exceeded` | the run went past its time limit |

The reasons `provision_wedged`, `runner_unresponsive`, `internal_error` and `quota_exceeded` are faults of
the platform. As a `reason_code`, `quota_exceeded` means that the platform had no capacity for the run.
Tell the organizers about a fault of the platform on the [Positronic Discord](https://discord.gg/PXvBy4NBgv).
