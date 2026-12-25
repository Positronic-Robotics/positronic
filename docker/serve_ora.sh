#!/usr/bin/env bash
# The start command of Dockerfile.serve-ora: Ora's model server on loopback, and positronic's server on port 8000.
# Each argument goes to positronic's server. The container ends when one of the two servers ends.
set -euo pipefail

ora=/opt/ora
ora_python=$ora/envs/sglang/.venv/bin/python
model_port=18060

trap 'trap - TERM INT; kill $(jobs -p); wait; exit 143' TERM INT

# The settings of Ora's `scripts/playground.sh` for `--precision mixed` on a Blackwell card, with
# `PLAYGROUND_ENGINE_PROFILE=fast`. Two sessions fit, so a new session does not wait for the end of the last one.
(
  # shellcheck source=/dev/null
  . "$ora/serving/loopback.sh"
  enable_loopback
  exec env -u PYTHONPATH PATH="$(dirname "$ora_python"):$PATH" SGLANG_PYTHON="$ora_python" OMNI_LOG_DIR=/tmp/ora-logs \
    OMNI_VISION_PREENCODE=0 OMNI_GDN_PREFILL_GRAPH=0 DFLASH_GUARD_V2=0 DFLASH_LIGHT_ACCEPT=1 DFLASH_ACTION_SKIP=1 \
    OMNI_ATTENTION_BACKEND=flashinfer OMNI_VISION_ATTENTION=fa4 DFLASH_TAIL_GRAPH=0 DFLASH_APPEND_GRAPH=0 \
    PLAYGROUND_PRECISION=mixed SGLANG_EXTERNAL_MODEL_PACKAGE=ora_sglang_mixed MIXED_DRAFT_CALIBRATION= \
    SGLANG_DISABLE_SILU_FP4_QUANT_FUSION=1 SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16=0 \
    SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=0 \
    "$ora/serving/sglang/cluster.sh" /weights/policy-nvfp4 0 "$model_port" - \
    --max-clients 2 --max-context-tokens 131072 --max-text-tokens 2048 --quantization modelopt_fp4 \
    --dflash /weights/dflash2-sglang --prefill-graph breakable --engine-json '{"enable_mixed_chunk":true}'
) &

/positronic/.venv/bin/python -m positronic.vendors.ora.server yam --model.url="ws://127.0.0.1:$model_port" \
  --model.ora_python="$ora_python" --model.ora_root="$ora" "$@" &

status=0
wait -n || status=$?
echo "A server of the image ended with status $status." >&2
tail -n 40 /tmp/ora-logs/*.log >&2 || true
trap - TERM INT
kill $(jobs -p) 2>/dev/null || true
exit "$((status == 0 ? 1 : status))"
