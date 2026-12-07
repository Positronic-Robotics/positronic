#!/usr/bin/env bash
# Submit a vendor training run as a Nebius Serverless Job.
#
# The bucket referenced by --input_path=s3://... is mounted via Mountpoint-S3
# (FUSE) at /mnt/input, and --input_path is rewritten to a path under that mount.
# This skips the dataset download into local cache and streams reads on demand.
#
# --output_dir stays as an s3:// URL handled by pos3 — vendor checkpoint savers
# tend to use symlinks, which Mountpoint-S3 does not support.
#
# Hardcoded: GPU platform. Vendor selects image + uv extra. Settings of its own,
# via env: WANDB_SECRET, NEBIUS_DISK_SIZE, NEBIUS_JOB_TIMEOUT, NEBIUS_PRESET.
# Everything shared with the other scripts here lives in common.sh.

set -euo pipefail

source "$(dirname "$0")/common.sh"

WANDB_SECRET="${WANDB_SECRET-positronic-serverless-wandb-api-key}"
# Local job disk. GR00T checkpoints are ~23GB each and the trainer keeps all of
# them (--save_total_limit 9999), so the 250Gi default fills mid-run for long runs.
# Default 750Gi holds a full keep-all gr00t run; override for small jobs.
DISK_SIZE="${NEBIUS_DISK_SIZE:-750Gi}"
# Job timeout. Bump for long runs (e.g. NEBIUS_JOB_TIMEOUT=48h for a full finetune).
JOB_TIMEOUT="${NEBIUS_JOB_TIMEOUT:-24h}"
# Nebius GPU preset. Default is one H100; multi-GPU presets must match the training preset's
# GPU count (a *_h100x8 preset runs torchrun --nproc_per_node=8, so it needs an 8-GPU preset).
PRESET="${NEBIUS_PRESET:-1gpu-16vcpu-200gb}"

if [ $# -lt 1 ]; then
  cat >&2 <<'EOF'
Usage: bash workflows/nebius/train.sh <vendor> [train args...]

Vendors: lerobot_0_3_3 | lerobot | openpi | gr00t | dreamzero

Forwards remaining arguments to positronic.vendors.<vendor>.train. Example:

  bash workflows/nebius/train.sh lerobot_0_3_3 \
    --input_path=s3://<your-bucket>/sim_stack_cubes_lerobot/ \
    --exp_name=act_sim_stack_v1 \
    --output_dir=s3://<your-bucket>/checkpoints/lerobot/ \
    --num_train_steps=50000 --save_freq=10000
EOF
  exit 1
fi

VENDOR="$1"
shift

UV_ARGS="run --python 3.13"
HF_FLAGS=()
case "$VENDOR" in
  lerobot_0_3_3) IMAGE="positro/positronic:${IMAGE_TAG}"; EXTRA="--extra lerobot_0_3_3 " ;;
  lerobot)       IMAGE="positro/positronic:${IMAGE_TAG}"; EXTRA="--extra lerobot " ;;
  openpi)        IMAGE="positro/openpi:${IMAGE_TAG}";     EXTRA="" ;;
  gr00t)         IMAGE="positro/gr00t:${IMAGE_TAG}";      EXTRA=""
                 UV_ARGS="$GR00T_UV_ARGS"; HF_FLAGS=("${HF_ENV_FLAGS[@]}") ;;
  dreamzero)     IMAGE="positro/dreamzero:${IMAGE_TAG}";  EXTRA="" ;;
  *)
    echo "Unknown vendor: '$VENDOR'. Supported: lerobot_0_3_3 | lerobot | openpi | gr00t | dreamzero" >&2
    exit 1
    ;;
esac

# Rewrite --input_path=s3://bucket/key/ → /mnt/input/key/, plan an S3 mount.
# Only lerobot_0_3_3 is validated to work with the read-only mount; other
# vendors (notably gr00t) write back into the dataset dir during training,
# which the RO mount blocks. For those, leave --input_path as s3:// and let
# pos3.download fetch into the local writable cache.
INPUT_BUCKET=""
NEW_ARGS=()
if [ "$VENDOR" = "lerobot_0_3_3" ]; then
  for arg in "$@"; do
    case "$arg" in
      --input_path=s3://*)
        val="${arg#--input_path=}"
        INPUT_BUCKET="${val#s3://}"
        INPUT_BUCKET="${INPUT_BUCKET%%/*}"
        key="${val#s3://${INPUT_BUCKET}}"
        key="${key#/}"
        NEW_ARGS+=("--input_path=/mnt/input/${key}")
        ;;
      *)
        NEW_ARGS+=("$arg")
        ;;
    esac
  done
else
  NEW_ARGS=("$@")
fi

VOLUME_FLAGS=()
if [ -n "$INPUT_BUCKET" ]; then
  VOLUME_FLAGS+=(--volume "s3://${INPUT_BUCKET}:/mnt/input:ro:default@positronic-serverless-s3-creds")
fi

JOB_NAME="${VENDOR//_/-}-train-$(date +%Y%m%d-%H%M%S)"

TRAIN_ARGS="${UV_ARGS} ${EXTRA}python -m positronic.vendors.${VENDOR}.train ${NEW_ARGS[*]}"

require_cache_fs
require_store_endpoint

WANDB_FLAGS=()
if [ -n "$WANDB_SECRET" ]; then
  WANDB_FLAGS+=(--env-secret "WANDB_API_KEY=$WANDB_SECRET")
fi

nebius ai job create \
  --parent-id "$PARENT_ID" \
  --subnet-id "$SUBNET_ID" \
  --name "$JOB_NAME" \
  --image "$IMAGE" \
  --container-command uv \
  --args "$TRAIN_ARGS" \
  --platform gpu-h100-sxm \
  --preset "$PRESET" \
  --disk-size "$DISK_SIZE" \
  --timeout "$JOB_TIMEOUT" \
  --working-dir /positronic \
  ${VOLUME_FLAGS[@]+"${VOLUME_FLAGS[@]}"} \
  --volume "${CACHE_FS}:/cache:rw" \
  --env UV_CACHE_DIR=/cache/uv \
  --env HF_HOME=/cache/hf \
  --env OPENPI_DATA_HOME=/cache/openpi \
  "${S3_ENV_FLAGS[@]}" \
  ${HF_FLAGS[@]+"${HF_FLAGS[@]}"} \
  ${WANDB_FLAGS[@]+"${WANDB_FLAGS[@]}"}
