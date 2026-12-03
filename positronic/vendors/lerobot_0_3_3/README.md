# LeRobot ACT in Positronic

## What is LeRobot ACT?

LeRobot ACT (Action Chunking Transformer) is a single-task imitation learning model from [HuggingFace LeRobot](https://github.com/huggingface/lerobot). Based on the [ACT paper](https://arxiv.org/abs/2304.13705) (foundational work in recent ML robotics), it's designed for efficient learning on focused manipulation tasks, offering excellent performance with modest hardware requirements and fast training times.

ACT uses action chunking to output sequences of future actions, enabling smooth execution and reducing compounding errors. This makes it particularly effective for precise manipulation tasks where consistency and repeatability are critical.

See [Model Selection Guide](../../../docs/model-selection.md) for comparison.

## Hardware Requirements

| Phase | Requirement | Notes |
|-------|-------------|-------|
| **Training** | Consumer GPU (RTX 3090, 4090) | 16GB+ VRAM recommended, 8GB minimum |
| **Inference** | Consumer GPU (4GB+) | RTX 3060, 4060, or similar |
| **Development** | CPU acceptable | For testing (slower inference) |

On Linux aarch64, the `lerobot_0_3_3` extra installs the CUDA 13.0 build of `torch` 2.9.1 and `torchvision` 0.24.1.
A GPU there needs a driver that supports CUDA 13.0, such as the driver of JetPack 7.

LeRobot installs `torchcodec` on Linux x86_64 and macOS arm64, and training reads the videos of a dataset with it.
`torchcodec` loads the FFmpeg libraries of the host, versions 4 to 7. On Ubuntu, install the `ffmpeg` package.
Where LeRobot installs no `torchcodec`, such as on Linux aarch64, training reads the videos with PyAV. The PyAV wheels
include FFmpeg.

## Quick Start

```bash
# 1. Convert dataset (output_dir supports both local paths and s3://)
cd docker && docker compose run --rm lerobot-0_3_3-convert convert \
  --dataset.dataset.path=~/datasets/my_task_raw \
  --dataset.codec=@positronic.vendors.lerobot_0_3_3.codecs.ee \
  --output_dir=~/datasets/lerobot/my_task

# 2. Train
cd docker && docker compose run --rm lerobot-0_3_3-train \
  --input_path=~/datasets/lerobot/my_task \
  --exp_name=my_task_v1 \
  --output_dir=~/checkpoints/lerobot/ \
  --num_train_steps=50000 \
  --save_freq=10000

# 3. Serve (the subcommand selects the codec pipeline).
#    --pipeline.ee_frame states the EE frame the checkpoint speaks.
cd docker && docker compose run --rm --service-ports lerobot-0_3_3-server ee \
  --model.checkpoints_dir=~/checkpoints/lerobot/my_task_v1/ \
  --pipeline.ee_frame=@positronic.cfg.codecs.gripper_frame

# 4. Run inference
uv run positronic eval run --eval=.sim.positronic.stack_cubes \
  --policy=.remote \
  --policy.address.host=localhost --policy.address.port=8000
```

See [Training Workflow](../../../docs/training-workflow.md) for detailed step-by-step instructions.

## Available Codecs

LeRobot supports two primary codecs for different observation/action configurations.

| Codec | Observation | Action | Use Case |
|-------|-------------|--------|----------|
| `ee` | EE pose (7D quat) + grip (1D) + images | Absolute EE position (7D quat) + grip | Default codec for end-effector control, task-space manipulation |
| `joints` | Joint positions (7D) + grip (1D) + images | Absolute EE position (7D quat) + grip | Joint-space observations with task-space control |
| `ee_traj` | EE pose (7D quat) + grip + images | Absolute EE trajectory (7D quat) + grip (binarized) | Training on actual robot trajectory |
| `joints_traj` | Joint positions (7D) + grip + images | Absolute joint trajectory (7D) + grip (binarized) | Joint-space trajectory training |
| `ee_bimanual` | EE pose (7D quat) + grip of each arm, left arm first + the exterior and the two wrist images | Absolute EE position (7D quat) + grip of each arm, left arm first | The two-arm YAM. The server pipeline of the same name decodes the action with `PackedPoseAction` of [`codecs.py`](codecs.py) |

**Key features:**
- Uses `task_field='task'` (LerobotPolicy filters this before passing to ACT)
- Images resized to 224x224
- Quaternion rotation representation (7D)
- Absolute action space (not delta)

**Choosing a codec:**
- **Most tasks**: Use `ee` (task-space observations and control)
- **Want joint feedback**: Use `joints` (may improve performance with joint position information)
- **Trajectory training**: Use `ee_traj` or `joints_traj` (trains on actual robot trajectory with binarized grip)

See [Codecs Guide](../../policy/codecs/README.md) for comprehensive codec documentation.

## Configuration Reference

### Training Configuration

**Common parameters:**

| Parameter | Description | Default | Example |
|-----------|-------------|---------|---------|
| `--codec` | Override codec | `ee` | `joints` |
| `--exp_name` | Experiment name (unique ID) | Required | `my_task_v1` |
| `--num_train_steps` | Total training steps | `50000` | `100000` |
| `--save_freq` | Checkpoint save interval | `10000` | `5000` |
| `--resume` | Resume from existing checkpoint | `False` | `True` |
| `--output_dir` | Checkpoint destination | Required | `~/checkpoints/lerobot/` |

**WandB logging:** Enabled by default if `WANDB_API_KEY` is set in `docker/.env.wandb`.

### Inference Server Configuration

```bash
cd docker && docker compose run --rm --service-ports lerobot-0_3_3-server ee \
  --model.checkpoints_dir=~/checkpoints/lerobot/my_task_v1/ \
  --pipeline.ee_frame=@positronic.cfg.codecs.gripper_frame \
  --websocket.served_address.port=8000 \
  --websocket.served_address.host=0.0.0.0
```

**Server parameters:**

| Parameter | Description | Default | Example |
|-----------|-------------|---------|---------|
| subcommand | Named policy pipeline: the server-side codec (must match training) | `ee` | `joints` |
| `--model.checkpoints_dir` | Experiment directory (contains `checkpoints/` folder) | Required | `~/checkpoints/lerobot/my_task_v1/` |
| `--pipeline.ee_frame` | The EE frame the checkpoint speaks, as an offset from a site of the rig's model. `joints_traj` and the IK pipelines set `None` | Required on `ee`, `joints`, `ee_traj`, `ee_flip`, `ee_bimanual` | `@positronic.cfg.codecs.gripper_frame` |
| `--model.checkpoint` | Specific checkpoint step | Latest | `10000`, `20000` |
| `--websocket.served_address.port` | WebSocket wire port | `8000` | `8001` |
| `--websocket.served_address.host` | WebSocket wire host | `0.0.0.0` | Binds to all interfaces |
| `--websocket.served_address` | The address that wire binds; `@positronic.offboard.server.socket_at` binds a Unix socket instead, and takes `.uds` | host and port | `--websocket.served_address=@positronic.offboard.server.socket_at --websocket.served_address.uds=/run/policy.sock` |
| `--grpc` | Serve the gRPC wire beside the websocket one, and `--grpc.served_address.port` names its port | not served | `--grpc=@positronic.offboard.server.grpc --grpc.served_address.port=8001` |
| `--idle_timeout_min` | Shut down after this many idle minutes | `None` | `30` |

**Available pipelines:** `ee`, `joints`, `ee_traj`, `joints_traj`, `joints_ik`, `joints_ik_sim` (one per codec in [`codecs.py`](codecs.py)), plus `ee_flip` — the `ee` codec with `flip_grip=True`, for checkpoints trained on inverted-grip (1 = open) sim data.

**Session params:** clients can tune pipeline arguments per session via `--policy.address.query` — e.g. `--policy.address.query='fps=10'` on the inference CLI. Values must be JSON literals, and the model (checkpoints, device) is fixed at launch. See the [offboard README](../../offboard/README.md).

**Subcommands:** Every pipeline name is one (`lerobot-0_3_3-server joints_ik`), and `serve` is `ee`. `phail`, `sim_stack`, and `demo` serve a bound checkpoint through those pipelines (e.g. `lerobot-0_3_3-server phail`).

## Troubleshooting

See vendor-specific guides and [Model Selection Guide](../../../docs/model-selection.md) for issues.

## See Also

**Positronic Documentation:**
- [Model Selection Guide](../../../docs/model-selection.md) — When to use LeRobot vs GR00T vs OpenPI
- [Codecs Guide](../../policy/codecs/README.md) — Understanding observation/action encoding
- [Training Workflow](../../../docs/training-workflow.md) — Unified training steps across all models
- [Inference Guide](../../../docs/inference.md) — Deployment and evaluation patterns

**Other Models:**
- [OpenPI (π₀.₅)](../openpi/README.md) — Recommended for most tasks, most capable foundation model
- [GR00T](../gr00t/README.md) — NVIDIA's generalist robot policy

**External:**
- [HuggingFace LeRobot](https://github.com/huggingface/lerobot) — Official LeRobot repository
- [LeRobot Documentation](https://huggingface.co/docs/lerobot) — Training algorithms and datasets
