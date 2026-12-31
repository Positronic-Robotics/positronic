# Evaluation

Independent evaluation for VLA policies — in simulation and on real hardware, through one API.

## The problem

You ship a new checkpoint and want a clean answer to one question: is it actually better than last week's? On real hardware that's hard to get — building and maintaining a rig, operators, and stable baselines is a serious sink, and "looks better to three of us" isn't a number you can cite. So most teams either skip real-world eval or trust sim results that may not transfer.

## What you get

- **One checkpoint, every target.** Sim: LIBERO, RoboLab (NVIDIA Isaac Lab), MolmoSpaces. Real hardware: the DROID setup (Franka FR3 + Robotiq 2F-85), bimanual next. Serve a DROID policy once and it runs across all of them, and on the rig, with nothing to port. Sim for cheap, broad iteration; real hardware as ground truth.
- **Blinded A/B.** Your checkpoint against your own previous checkpoints, or against our maintained baselines (π0.5, GR00T, SmolVLA, ACT) — randomized and blinded, so lighting and setup drift don't bias the result.
- **Every run returned.** Multi-view video, full telemetry, and the complete run dataset — not just a success rate. Yours to analyze.
- **Latency-honest execution.** On real hardware, inference and network delay are real — a slow model is scored as slow. Sim charges the model's measured inference time too, so sim scores reflect the delay the robot would actually feel — something sim-only harnesses can't model. Pass `--inference_charge=none` to pause the world during inference instead, which scores a slow model as if it answered at once. Pass `--inference_charge=server` to charge only the time that the server reports it computed for each call. The network and a wait at a server that other sessions share then cost the episode nothing. A server that reports no time costs its wall time. Pass `--max_real_time_factor=0.5` to hold each trial's clock to at most 0.5 simulated seconds per wall second, so that the trials that share one server call it at a known rate.

## How it works

You keep the weights. Your model runs as an inference server, reached over a WebSocket or a gRPC endpoint; a lightweight client streams observations and executes the returned trajectory — identical for sim and real. See [Connect your model](connect-your-model.md) and [Inference](inference.md).

## Try it now

Two commands and you have a scored run: no checkpoint of your own, no rig. The first run pulls the image, the checkpoint and LIBERO itself, so give it a few minutes and some disk. Serve a public policy — Ubuntu with an NVIDIA card, and it holds its terminal, so run the eval from a second one.

```bash
cd docker && docker compose run --rm --service-ports openpi-server libero
```

Score a suite, and browse every trial — video, robot state, per-trial success:

```bash
# --policy.address.host and --policy.address.port say where the server is — a remote host and 8000 off-machine
uv run positronic eval run --eval=.sim.libero.object \
  --policy=.remote --policy.address.host=localhost --policy.address.port=8000 \
  --eval.trial_count=10 --output_dir=~/evals/libero

uv run positronic-dataset-viewer --dataset.path=~/evals/libero \
  --ep_table_cfg=@positronic.cfg.dataset_viewer.eval_table
```

**One server, many targets.** Every target publishes the same observation keys (see [the wire format](connect-your-model.md#the-wire-format)), so a DROID policy served once is scored on LIBERO, RoboLab, MolmoSpaces and our rig without a restart. Running everywhere is not the same as being comparable everywhere: each benchmark points `image.exterior` at its own camera, so a checkpoint scored on a target it was never trained for measures the viewpoint gap as much as the policy. Your own model is served the same way — [Connect your model](connect-your-model.md).

`--eval` takes any target the catalog exposes: a whole benchmark (`.sim.libero.all`), a suite or category (`.sim.robolab.visual`), or one task (`.sim.robolab.banana_in_bowl`). A sim run charges the model's inference time; add `--inference_charge=none` to pause the world during inference instead. Every trial is recorded as a Positronic dataset under `--output_dir`, carrying whatever verdict its benchmark reported.

RoboDojo (`.sim.robodojo.benchmark`, a dimension such as `.sim.robodojo.precision`, or one task such as `.sim.robodojo.stack_bowls`) runs two ARX X5 arms in Isaac Lab. Each arm takes joint commands and end-effector poses at `gripper` of the bundled ARX X5 model. The garment of the two `fold_clothes` tasks is a PhysX surface deformable, not the particle cloth of RoboDojo's published results.

With `--inference_charge=none` the simulator stops while the model computes each answer, so thinking time costs the episode nothing. The score then shows what the policy does, apart from its speed:

```bash
uv run positronic eval run --eval=.sim.libero.object \
  --policy=.remote --policy.address.host=localhost --policy.address.port=8000 \
  --eval.trial_count=10 --inference_charge=none --output_dir=~/evals/libero_no_charge
```

A real robot does not stop: on the rig the model's latency always counts. A sim run that you file on our platform also charges the inference time.

`--eval` also takes the name of a public platform eval. The run then uses the config, the arguments and the trials that the platform runs under that name. It runs on the positronic you installed, and it warns when that positronic is not the commit that the platform runs ([Public evals](../client/README.md#public-evals)):

```bash
uv run positronic eval run --eval=molmo.franka_pick_mini_smoke \
  --policy=.remote --policy.address.host=localhost --policy.address.port=8000 \
  --output_dir=~/evals/molmo_smoke
```

Real-hardware DROID evals take the same model endpoint. An operator runs and scores them on our robots. File one yourself as an [eval plan](../client/README.md#eval-plans): it names the tasks and your image or server. Credits pay for it, unless your organization is on invoice terms ([Credits and billing](credits-and-billing.md)). Write to hi@phail.ai if you want us to set up the run.

## What a run cost

`--timing` records the wall-clock cost of a sim sweep — the split across reset, env step, inference and
recording, the machine's load, and the inference-latency distribution — into sidecar files beside the
dataset, and `positronic eval timing-report` reduces them. Sizing and performance work reads that; a run's
scores never do. See [Eval telemetry](telemetry.md).

## Four ways to start

1. **Run it yourself, in sim.** Self-serve, on your own compute — the reference-policy path above. RoboLab and RoboDojo render in Isaac Sim and want an RTX-class host.
2. **Have us run the sim.** Point us at your endpoint and we run the suite on our GPUs and return the runs, so nobody on your side provisions a GPU or installs Isaac.
3. **Get evaluated on real hardware.** The same endpoint, on our rigs, operated and operator-scored. File an [eval plan](../client/README.md#eval-plans) yourself. Credits pay for it, unless your organization is on invoice terms. Welcome credits can pay for your first run ([Credits and billing](credits-and-billing.md#credits)).
4. **Submit a policy image to the platform.** Self-serve: the platform pulls an image that serves your model, runs a named eval on its own GPUs, and scores it. [Submit a policy image](submit-a-policy-image.md) is the path, with a recipe per model family.

Write to hi@phail.ai for the second, or for a third that we set up for you.

## Public or private

Results are private to you by default. If you want the visibility, opt into the public leaderboard at [phail.ai](https://phail.ai) alongside π0.5, GR00T, SmolVLA, and ACT. Methodology and trial-count detail are in the [paper](https://arxiv.org/abs/2605.29710).
