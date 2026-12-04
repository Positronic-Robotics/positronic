#!/usr/bin/env bash
# Settings shared by every script in this directory. Sourced, never executed.
#
# What belongs here: a value the scripts must agree on, because they address the same cloud
# resource from different sides — the project a job is created in and an endpoint is looked up in,
# the secret `serve.sh` injects and `e2e.sh` reads back.
#
# What does not: a value each script sets for itself, such as NEBIUS_PRESET or NEBIUS_JOB_TIMEOUT.
# Those live beside the script that means them, so hoisting one script's default never becomes
# another's.

# Nebius project and VPC subnet every job and endpoint is created in. The defaults are
# Positronic-internal; external users must override both.
PARENT_ID="${NEBIUS_PARENT_ID:-project-e00f38wexevrr52b8j}"
SUBNET_ID="${NEBIUS_SUBNET_ID:-vpcsubnet-e00pk1j1x6hjmr4m92}"

# Shared filesystem (RWX) holding the uv / HF / openpi caches across cold starts. An ID, not a name
# — `--volume` rejects names. pos3's cache stays on local disk (~/.cache/positronic/s3).
CACHE_FS="${NEBIUS_CACHE_FS:-}"

require_cache_fs() {
  if [ -z "$CACHE_FS" ]; then
    echo "NEBIUS_CACHE_FS is not set. Create a shared filesystem (workflows/nebius/README.md" \
      "§ Shared cache filesystem) and export its ID." >&2
    exit 1
  fi
}

# The endpoint of the checkpoint store, which pos3 reaches as `s3://store@...`. No default: the deployment owns it.
STORE_ENDPOINT="${POSITRONIC_STORE_ENDPOINT:-}"

require_store_endpoint() {
  if [ -z "$STORE_ENDPOINT" ]; then
    echo "POSITRONIC_STORE_ENDPOINT is not set. Export the endpoint of your checkpoint store" \
      "(workflows/nebius/README.md § One-time setup)." >&2
    exit 1
  fi
}

# Docker image tag every job and endpoint pulls. `make push-*` only updates `:latest` under CI;
# locally it pushes `:<branch>`/`:<sha>`. To run a branch build: `make push-<x> IMAGE_TAG=<branch>`
# then `NEBIUS_IMAGE_TAG=<branch>`.
IMAGE_TAG="${NEBIUS_IMAGE_TAG:-latest}"

# The bearer token gating served endpoints: the MysteryBox secret holding it, and the payload key inside
# that secret. Nebius requires the key to equal the environment variable the value is injected as, so it
# is AUTH_TOKEN rather than a name of ours.
AUTH_TOKEN_SECRET="${NEBIUS_AUTH_TOKEN_SECRET:-positronic-serverless-inference-token}"
AUTH_TOKEN_KEY=AUTH_TOKEN

# The Hugging Face account must have access to the checkpoint's gated backbone.
HF_TOKEN_SECRET="${NEBIUS_HF_TOKEN_SECRET:-huggingface-read-token}"
HF_ENV_FLAGS=(--env-secret "HF_TOKEN=${HF_TOKEN_SECRET}")
GR00T_UV_ARGS="run --python 3.12"

# S3 credentials and endpoint for pos3, as `nebius ai job|endpoint create` flags. Expand into a
# create call with "${S3_ENV_FLAGS[@]}".
S3_ENV_FLAGS=(
  --env-secret AWS_ACCESS_KEY_ID=positronic-serverless-aws-access-key-id
  --env-secret AWS_SECRET_ACCESS_KEY=positronic-serverless-aws-secret-access-key
  --env AWS_ENDPOINT_URL=https://storage.eu-north1.nebius.cloud:443
  --env AWS_DEFAULT_REGION=eu-north1
  # The checkpoint store, which pos3 reaches as `s3://store@...`. `write_store_profile` in
  # `positronic_model_server.store_profile` writes the pos3 profile from these three variables.
  --env-secret POSITRONIC_STORE_ACCESS_KEY_ID=positronic-serverless-store-access-key-id
  --env-secret POSITRONIC_STORE_SECRET_ACCESS_KEY=positronic-serverless-store-secret-access-key
  --env "POSITRONIC_STORE_ENDPOINT=${STORE_ENDPOINT}"
)
