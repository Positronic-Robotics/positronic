# OpenPI Workflow in Positronic

This guide details the end-to-end workflow for training and deploying OpenPI models using the Positronic stack. The pipeline leverages Docker for reproducibility and supports both local directories and S3 for data storage. This integration relies on [our fork of OpenPI](https://github.com/Positronic-Robotics/openpi) (branch `main-positronic`). The default training configuration is `pi05_positronic_lowmem`, which is LoRA that works with single H100 machine.

> All `docker compose` commands below assume you are in the [`docker`](https://github.com/Positronic-Robotics/positronic/tree/main/docker) directory (`cd docker`)

## Available Codecs

OpenPI supports multiple codecs for different use cases:

| Codec | Observation | Action | Use Case |
|-------|-------------|--------|----------|
| `ee` | EE pose + grip | Absolute position | Default codec for training and inference |
| `ee_joints` | EE pose + grip + joints | Absolute position | Combined feedback for better performance |
| `ee_traj` | EE pose + grip | Absolute EE trajectory (binarized grip) | Training on actual robot trajectory |
| `ee_joints_traj` | EE pose + grip + joints | Absolute EE trajectory (binarized grip) | Trajectory training with joint feedback |
| `joints_traj` | Joints + grip (no EE pose) | Absolute joint trajectory (binarized grip) | Pure joint-space trajectory training |
| `droid` | Joint positions + grip | Per-step `JointDelta` | Inference with pretrained DROID models |
| `droid_jointpos` | Joint positions + grip | Absolute `JointPosition` (binarized grip) | Inference with DROID jointpos models (RoboLab leaderboard) |
| `libero` | EE pose + finger positions, rotated cameras | Per-step `CartesianDelta` | Inference with pretrained LIBERO models |

**Key notes:**
- **`ee`**: The primary codec. Handles both training data generation (LeRobot format) and inference (OpenPI format) automatically.
- **`ee_joints`**: Same as `ee` but includes joint positions in the observation for richer state feedback.
- **`_traj` variants**: Train on actual robot trajectory instead of commanded targets, with binarized grip signals.
- **`droid`**: Inference-only codec for pretrained DROID checkpoints. The model predicts per-step joint velocities; the codec scales each into a `JointDelta` command (grip binarized) and the client scheduler executes DROID's 8-step open-loop horizon. While the arm moves, the driver applies each delta to the live measured joints (`set_target_joints(st.q + delta)`), reproducing the DROID controller; a Franka arm at rest takes it from the target it settled at (see `JointDelta`). Serve with `droid` and run inference normally.
- **`droid_jointpos`**: Inference-only codec for openpi's `*_droid_jointpos` checkpoints — the policies RoboLab's leaderboard evaluates. The model emits absolute joint-position chunks; the codec decodes each step into a `JointPosition` command (grip binarized at 0.5) and the client scheduler executes the whole chunk before replanning, matching RoboLab's client cadence (`open_loop_horizon` = the model's `action_horizon`). Serve with `droid_jointpos`.

Both DROID codecs execute each chunk under DROID's impedance gains (`codecs.droid_execution`; see [Control mode](../../policy/codecs/README.md#control-mode)).

Use the `libero` server preset with its matching codec and model input: `LiberoModelInput` makes the state and the
rotated images of the checkpoint, the server converts predictions into physical units, and the codec builds robot
commands.

## 1. Prepare Data

Positronic datasets must be converted into the LeRobot format using an OpenPI codec.

**Command:**
```bash
docker compose run --rm -v ~/datasets:/data lerobot-0_3_3-convert convert \
  --dataset.dataset=@positronic.cfg.phail.v1_0.ds.teleop \
  --dataset.codec=@positronic.vendors.openpi.codecs.ee \
  --output_dir=/data/my_lerobot_data
```

**Available public datasets:**
- `@positronic.cfg.phail.v1_0.ds.teleop` - DROID teleoperation data (12GB, 352 episodes)
- `@positronic.cfg.ds.sim.sim_stack_cubes` - Simulated cube stacking (499MB, 317 episodes)
- `@positronic.cfg.ds.sim.sim_pick_place` - Simulated pick-and-place (1.3GB, 214 episodes)

**Examples for different codecs:**
```bash
# Default codec (EE pose + grip -> absolute position)
--dataset.codec=@positronic.vendors.openpi.codecs.ee

# Combined feedback (EE pose + grip + joints -> absolute position)
--dataset.codec=@positronic.vendors.openpi.codecs.ee_joints
```

**Parameters:**
- `--dataset.dataset`: The raw dataset configuration (see available datasets above)
- `--dataset.codec`: OpenPI codec that defines observation/action encoding (see table above)
- `--output_dir`: Destination for the converted LeRobot dataset (can be local or `s3://bucket/path`)
- `--fps`: (Optional) Override frames per second (defaults to codec's `training_fps`)

### Bimanual YAM recordings in the ABC-130k layout

The `yam_abc` [training recipe](recipes.py) writes the columns of the ABC-130k dataset at 30 fps, so that a
checkpoint trained on ABC-130k can train on your recordings too. It needs recordings that hold the setpoints of
both arms (`robot_setpoint.{side}.q` and `robot_setpoint.{side}.grip`).

```bash
docker compose run --rm -v ~/datasets:/data lerobot-convert convert \
  --dataset=@positronic.cfg.ds.transform \
  --dataset.base=@positronic.cfg.ds.local \
  --dataset.base.path=/data/recordings \
  --dataset.transforms='["@positronic.vendors.openpi.recipes.yam_abc"]' \
  --output_dir=/data/my_yam_data
```

- State: per arm, left first, the 6 measured joints and the gripper width (1 is open).
- Action: the setpoint one frame later, in the same order.
- Images: each whole view, padded to 224x224.
- The still time before the first motion and after the last one is cut.

## 2. Generate Assets

Before training, you must compute dataset statistics (normalization constants). The `openpi-stats` service handles this.

**Command:**
```bash
docker compose run --rm -v ~/datasets:/data openpi-stats \
  --input_path=/data/my_lerobot_data \
  --output_path=/data/openpi_assets
```

- `--input_path`: The directory containing the LeRobot dataset (from step 1).
- `--output_path`: Destination for the computed assets.

## 3. Train Model

Run the training job using the `openpi-train` service. You can customize the training process with various arguments provided [by training script](train.py).

**Command:**
```bash
docker compose run --rm -v ~/datasets:/data -v ~/checkpoints:/checkpoints openpi-train \
  --input_path=/data/my_lerobot_data \
  --stats_path=/data/openpi_assets/assets/ \
  --output_path=/checkpoints/openpi \
  --exp_name=experiment_v1
```

**Common Parameters:**
- `--config_name`: The OpenPI config to use (default: `pi05_positronic_lowmem`).
- `--exp_name`: Unique name for this run.
- `--num_train_steps`: Total training steps (optional).
- `--resume`: Set to `True` to resume an existing run from the same experiment directory.
- `--stats_path`: Path to the generated assets (must end in `.../assets/`).
- `--output_path`: Destination for checkpoints and logs.

If you want your run to report to wandb, add `docker/.env.wandb` containing your `WANDB_API_KEY`.

## 4. Serve Inference

The OpenPI inference server uses `positronic.offboard.server.PolicyServer` with the shared transports
from `positronic-model-server`. WebSocket serving uses Uvicorn; gRPC serving uses `grpc.aio`.
The server manages the OpenPI subprocess and handles observation encoding and action decoding.

### Starting the Server

```bash
# The ee pipeline. `gripper_frame` states a checkpoint trained on the poses the rig reports at `gripper`
docker compose run --rm --service-ports -v ~/checkpoints:/checkpoints openpi-server ee \
  --model.checkpoints_dir=/checkpoints/openpi/pi05_positronic_lowmem/experiment_v1/ \
  --pipeline.ee_frame=@positronic.cfg.codecs.gripper_frame

# With joint feedback
docker compose run --rm --service-ports -v ~/checkpoints:/checkpoints openpi-server ee_joints \
  --model.checkpoints_dir=/checkpoints/openpi/pi05_positronic_lowmem/experiment_v1/ \
  --pipeline.ee_frame=@positronic.cfg.codecs.gripper_frame

# Pretrained DROID model (pi05_droid) — preset model (public checkpoint + config) and pipeline (codec)
docker compose run --rm --service-ports openpi-server droid

# DROID jointpos model (pi05_droid_jointpos) — the RoboLab leaderboard policy
docker compose run --rm --service-ports openpi-server droid_jointpos
```

The `droid` config serves the public `pi05_droid` checkpoint from
`s3://positronic-public/checkpoints/openpi/pi05_droid/` (downloaded on first request);
no local checkpoint mount is needed. The server emits per-step `JointDelta` commands (grip
binarized); the driver applies each delta to the live joints.

The `droid_jointpos` config serves openpi's `pi05_droid_jointpos` checkpoint from
`gs://openpi-assets-simeval/pi05_droid_jointpos` (openpi fetches it itself on first request). The server
emits absolute `JointPosition` chunks executed at RoboLab's leaderboard cadence — see the codec note above.

**Parameters:**
- subcommand: Named policy pipeline (`serve` is `ee`). Picks the server-side codec and, for `droid` /
  `droid_jointpos` / `libero`, the paired OpenPI config. Available: `ee`, `ee_joints`, `ee_traj`,
  `ee_joints_traj`, `joints_traj`, `ee_flip_grip`, `droid`, `droid_jointpos`, `libero`
- `--model.checkpoints_dir`: Full path to the experiment directory containing checkpoints
- `--pipeline.ee_frame`: The end-effector frame the checkpoint speaks: an offset from a site of the rig's model.
  Required on the EE pipelines. Pass `@positronic.cfg.codecs.gripper_frame` for a checkpoint trained on poses at
  `gripper`, `@positronic.cfg.codecs.franka_hand_frame` or `panda_hand_frame` for one trained on real FR3 or MuJoCo
  sim recordings made before the rigs reported at `gripper`, and `@positronic.cfg.codecs.droid_frame` for one that
  speaks the DROID flange. `None` states a checkpoint that speaks joints only. The joint-space pipelines set `None`
  themselves
- `--model.checkpoint`: (Optional) Specific checkpoint step to load. If omitted, loads the latest checkpoint
- `--model.license`: Set this only for the exact checkpoint that the terms cover.
  Supply the agreed identifier as one nonempty string. In a shell, quote the string as in `--model.license='"test-only#1"'`.
  If the identifier starts with `@`, double the first `@`. For example, `--model.license='"@@terms"'` sends `@terms`.
  The server sends the string unchanged as `license` in each handshake.
  By default, the server omits this field. A client cannot set it.
  [DAgger recordings](../../dagger/README.md) store it as `inference.policy.base.server.license`.
  The declaration grants no rights.
- `--model.config_name`: (Optional) OpenPI config name; overrides the pipeline's pairing (base pipelines use `pi05_positronic_lowmem`)
- `--websocket.served_address.port`: (Optional) WebSocket wire port (default: 8000)
- `--websocket.served_address=@positronic.offboard.server.socket_at --websocket.served_address.uds=<path>`: (Optional) bind the
  WebSocket wire to a Unix socket for a client on the same machine; that address names no host and no port
- `--grpc=@positronic.offboard.server.grpc --grpc.served_address.port=<port>`: (Optional) serve the gRPC wire beside the websocket one
- `--model.openpi_ws_port`: (Optional) Internal port for OpenPI subprocess (default: 8001)
- `--model.infer_timeout`: (Optional) Seconds the server waits for one inference from the OpenPI subprocess
  (default: 120). It covers the first inference, which compiles the model
- `--idle_timeout_min`: (Optional) Shut down after this many minutes without activity

### Serving More Than One Policy On One GPU

The server starts its OpenPI subprocess with `XLA_PYTHON_CLIENT_PREALLOCATE=false`, so JAX allocates on
demand. JAX otherwise takes ~75% of the device at its first use, and a second server on that GPU then fails
with `RESOURCE_EXHAUSTED` while `nvidia-smi` reports the device almost free.

`XLA_PYTHON_CLIENT_MEM_FRACTION` caps what one server allocates when preallocation is off. Set it
per container when you co-host N policies. Leave it unset for one policy: a cap that is too low makes a large
model fail with the same `RESOURCE_EXHAUSTED`. Three policies held 30.4 GB together on an 80 GB H100 with
`XLA_PYTHON_CLIENT_MEM_FRACTION=.25`.

The `openpi-server-8001` service is a second server on the same machine, on host port 8001:

```bash
docker compose run --rm --service-ports -e XLA_PYTHON_CLIENT_MEM_FRACTION=.25 \
  -v ~/checkpoints:/checkpoints openpi-server-8001 ee \
  --model.checkpoints_dir=/checkpoints/openpi/pi05_positronic_lowmem/experiment_v1/ \
  --pipeline.ee_frame=@positronic.cfg.codecs.gripper_frame
```

### API Endpoints

The server exposes the following endpoints:

**POST `/api/v1/keepalive`**
- Resets the server's idle timer, and answers once the model has loaded and warmed
- Response: `{"alive_seconds": 1800}`, or `{"alive_seconds": null}` for a server with no idle timeout

**WebSocket `/api/v1/session`**
- Session with the checkpoint the server serves: `--model.checkpoint`, else the latest
- Sends metadata on connection, then enters inference loop
- Client sends serialized observations, server responds with serialized actions

**Session parameters:** query params on the session URL tune the serving pipeline per session — each key
is a dotted path into the pipeline config, e.g. `ws://host:8000/api/v1/session?fps=10`. Values must
be JSON literals; the model is fixed at launch, and a session param cannot reach it. See
[`positronic/offboard/README.md`](../../offboard/README.md) for the full rules.

**Message Protocol:**
`RemotePolicy` handles the handshake, session ID, inference requests, and session cleanup.
For a low-level client, use `InferenceClient` and `InferenceSession` as described in the
[offboard protocol](../../offboard/README.md). The session must end after its outstanding
calls finish. Inference replies contain full action chunks.

## 5. Run Inference

To evaluate the policy, run the inference client locally using the unified `.remote` policy (same client for all vendors).

**Command:**
```bash
uv run --locked positronic eval run --eval=.sim.positronic.stack_cubes \
  --policy=.remote \
  --policy.address.host=vm-h100 --policy.address.port=8000 \
  --eval.timeout=20 \
  --output_dir=~/datasets/inference_logs
```

- `--policy.address.host` and `--policy.address.port`: the inference server; `--policy.wire=websocket_tls`
  behind a TLS front.

A `droid` server emits `JointDelta` commands; the driver applies each to the live joints.

## Troubleshooting

### Server fails to start

**Problem:** Server exits with "OpenPI subprocess exited with code 1"

**Solutions:**
1. Check checkpoint directory exists and contains valid checkpoint files
2. Verify config_name matches the training config used
3. Check OpenPI subprocess logs for dependency issues
4. Ensure OpenPI repository is available at `../openpi/` (sibling directory)

### WebSocket connection refused

**Problem:** Client cannot connect to server WebSocket endpoint

**Solutions:**
1. Verify server is running with `--service-ports` flag (exposes port 8000)
2. Check firewall settings allow connections on port 8000
3. Try `curl -X POST http://localhost:8000/api/v1/keepalive` to verify server is responsive
4. Check server logs for startup errors

### Checkpoint not found

**Problem:** Server fails at startup: it finds no checkpoint, or cannot download the one it names

**Solutions:**
1. Verify the `--model.checkpoints_dir` path is correct (should end with experiment directory)
2. Check checkpoint directory structure: `checkpoints/<checkpoint-id>/`
3. If using `--model.checkpoint`, verify the checkpoint ID exists

### Checkpoint directory one level too deep

**Problem:** Server exits with "No checkpoint found in `<dir>`: it is a single checkpoint, not a checkpoints directory"

**Solutions:**
1. `--model.checkpoints_dir` takes the experiment directory, which holds the numbered checkpoint
   subdirectories — drop the trailing checkpoint number from the path
2. A directory holding `_CHECKPOINT_METADATA`, `assets`, `params` and `train_state` is one checkpoint; its
   parent is the experiment directory

### Missing `ee_frame`

**Problem:** Server exits with "TypeError: pipeline() missing 1 required positional argument: 'ee_frame'"

**Solutions:**
1. The EE pipelines (`serve`, `ee`, `ee_joints`, `ee_traj`, `ee_joints_traj`, `ee_flip_grip`) bind no
   checkpoint, so they state no frame and require `--pipeline.ee_frame`. The `droid`, `droid_jointpos` and
   `libero` deployments bind their own, which is why moving off one of them needs the flag added
2. Pass `--pipeline.ee_frame=@positronic.cfg.codecs.gripper_frame` for a checkpoint trained on poses at the rig's `gripper` site
3. Otherwise pass the frame the checkpoint was trained in: `franka_hand_frame` or `panda_hand_frame` for real FR3 or
   MuJoCo sim recordings made before the rigs reported at `gripper`, `droid_frame` for the DROID flange

### Action decoding fails

**Problem:** Server returns error during action decoding

**Solutions:**
1. Verify codec matches the model training config:
   - Positronic models need `ee` codec (default)
   - DROID models need the `droid` codec
2. Check observation format matches codec requirements
3. Verify image shapes are correct (will be resized to 224x224)
4. Check action space dimensions match expected values

### Subprocess startup timeout

**Problem:** "OpenPI subprocess did not become ready within 1800.0s"

**Solutions:**
1. First startup may be slow (model download, loading weights)
2. Check available GPU memory (OpenPI requires ~8GB VRAM)
3. The wait is `WARMUP_DEADLINE_S` (`platform_client.policy_container`), the published start deadline of a policy image
4. Check OpenPI subprocess logs for slow operations
