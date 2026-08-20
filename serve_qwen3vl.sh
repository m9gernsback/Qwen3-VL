#!/usr/bin/env bash
#
# Serve a Qwen3-VL model via vLLM's OpenAI-compatible API server.
# Tuned for a single RTX 5080 (16 GB) running under WSL2.
#
# Usage:
#   bash serve_qwen3vl.sh                          # 4B preset (default)
#   MODEL_PRESET=8b bash serve_qwen3vl.sh          # 8B FP8 preset (tighter VRAM settings)
#   MODEL_PRESET=4b LORA_PRESET=debias bash serve_qwen3vl.sh   # 4B + debias LoRA adapter
#   MODEL=/path/to/checkpoint bash serve_qwen3vl.sh            # explicit checkpoint
#
# Override any default via environment variable, e.g.:
#   PORT=8000 GPU_MEM_UTIL=0.85 bash serve_qwen3vl.sh
#   HOST=0.0.0.0 bash serve_qwen3vl.sh             # expose on LAN (see note below)

set -euo pipefail

# ---- Model presets -----------------------------------------------------------
# Each preset sets: checkpoint path, served id, max_model_len, gpu_mem_util.
# Individual knobs can still be overridden by the env vars below.
MODEL_PRESET="${MODEL_PRESET:-4b}"
REPO=/mnt/e/GitHub/Qwen3-VL

case "$MODEL_PRESET" in
    4b)
        PRESET_MODEL="$REPO/models/Qwen3-VL-4B-Instruct"
        PRESET_SERVED_NAME="Qwen/Qwen3-VL-4B-Instruct"   # matches addon default
        PRESET_MAX_LEN=8192      # 4B KV pool is plentiful (~18k tokens)
        ;;
    8b)
        PRESET_MODEL="$REPO/models/Qwen3-VL-8B-Instruct-FP8"
        PRESET_SERVED_NAME="Qwen/Qwen3-VL-8B-Instruct-FP8"
        PRESET_MAX_LEN=4096      # FP8 weights leave a small KV pool; keep short
        ;;
    *)
        if [ -z "${MODEL:-}" ]; then
            echo "ERROR: unknown MODEL_PRESET '$MODEL_PRESET' (use 4b|8b) and MODEL not set." >&2
            exit 1
        fi
        ;;
esac

# ---- LoRA presets ------------------------------------------------------------
# LORA_PRESET=debias registers the debias adapter as served id "debias".
# Or pass LORA_MODULES="name=path [name=path ...]" directly.
LORA_PRESET="${LORA_PRESET:-}"
case "$LORA_PRESET" in
    debias) PRESET_LORA_MODULES="debias=$REPO/debias/adapter" ;;
    "")     PRESET_LORA_MODULES="" ;;
    *)      echo "ERROR: unknown LORA_PRESET '$LORA_PRESET' (use debias)." >&2; exit 1 ;;
esac

# ---- Configuration (override via env) ---------------------------------------
CONDA_ENV="${CONDA_ENV:-Qwen3VL}"
MODEL="${MODEL:-${PRESET_MODEL:-}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-${PRESET_SERVED_NAME:-}}"
HOST="${HOST:-127.0.0.1}"          # 127.0.0.1 = local only. Set HOST=0.0.0.0 to expose on LAN.
PORT="${PORT:-22002}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-${PRESET_MAX_LEN:-8192}}"
LORA_MODULES="${LORA_MODULES:-$PRESET_LORA_MODULES}"
MAX_LORA_RANK="${MAX_LORA_RANK:-32}"   # our adapters are rank 32; vLLM default cap is 16
# NOTE: do not use ${VAR:-{...}} for JSON — the literal '}' in the default
# collides with bash's ${...} parameter-expansion terminator and corrupts the
# value (appends a stray '}'). Assign the default with an explicit guard.
if [ -z "${LIMIT_MM_PER_PROMPT:-}" ]; then
    LIMIT_MM_PER_PROMPT='{"image": 3, "video": 0}'   # 3 = compare payload (ctx + 2 parts)
fi
# Optional server-wide image resolution cap (tokens ≈ max_pixels/1024 for Qwen3-VL).
# The per-message max_pixels field is NOT honored by vLLM's OpenAI endpoint, so to
# bound image token cost you must set it here. Empty = model default (up to 16384
# tokens/image). Example: MM_MAX_PIXELS=1843200 caps each image at ~1800 tokens.
MM_MAX_PIXELS="${MM_MAX_PIXELS:-}"
# On 16 GB, CUDA graph capture can transiently demand ~6 GB and cause KV-cache
# OOM at startup (the amount is nondeterministic run-to-run). --enforce-eager
# skips graph capture for reliable startup, at a small decode-speed cost.
# Set ENFORCE_EAGER=0 to re-enable CUDA graphs if you have spare VRAM.
ENFORCE_EAGER="${ENFORCE_EAGER:-1}"

# ---- WSL2 fix: force vLLM V1 model runner ----------------------------------
# WSL2 lacks UVA (managed memory); the V2 GPU model runner requires it and
# crashes at startup with "RuntimeError: UVA is not available". Force V1.
export VLLM_USE_V2_MODEL_RUNNER=0

# ---- Activate conda env -----------------------------------------------------
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

# ---- Preflight checks --------------------------------------------------------
if ! command -v vllm >/dev/null 2>&1; then
    echo "ERROR: 'vllm' not found in conda env '$CONDA_ENV'." >&2
    exit 1
fi

if (ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null) | grep -q ":${PORT} "; then
    echo "ERROR: port ${PORT} is already in use. Set PORT=<other> or stop the process using it." >&2
    exit 1
fi

echo "Serving ${MODEL} (preset=${MODEL_PRESET})"
echo "  env=${CONDA_ENV}  host=${HOST}  port=${PORT}"
echo "  gpu_mem_util=${GPU_MEM_UTIL}  max_model_len=${MAX_MODEL_LEN}  enforce_eager=${ENFORCE_EAGER}"
[ -n "$SERVED_MODEL_NAME" ] && echo "  served_model_name=${SERVED_MODEL_NAME}"
[ -n "$LORA_MODULES" ] && echo "  lora_modules=${LORA_MODULES} (max_lora_rank=${MAX_LORA_RANK})"
echo "  VLLM_USE_V2_MODEL_RUNNER=${VLLM_USE_V2_MODEL_RUNNER} (WSL UVA workaround)"
echo "Startup takes ~2 min (model load + CUDA graph capture). Ready when you see"
echo "'Application startup complete'. Test with: curl http://${HOST}:${PORT}/v1/models"
echo

# ---- Launch ------------------------------------------------------------------
EAGER_FLAG=()
if [ "$ENFORCE_EAGER" = "1" ]; then
    EAGER_FLAG=(--enforce-eager)
fi

MM_KWARGS_FLAG=()
if [ -n "$MM_MAX_PIXELS" ]; then
    MM_KWARGS_FLAG=(--mm-processor-kwargs "{\"max_pixels\": ${MM_MAX_PIXELS}}")
fi

SERVED_NAME_FLAG=()
if [ -n "$SERVED_MODEL_NAME" ]; then
    SERVED_NAME_FLAG=(--served-model-name "$SERVED_MODEL_NAME")
fi

LORA_FLAG=()
if [ -n "$LORA_MODULES" ]; then
    # shellcheck disable=SC2206  # intentional word-split: "name=path name=path ..."
    LORA_FLAG=(--enable-lora --max-lora-rank "$MAX_LORA_RANK" --lora-modules $LORA_MODULES)
fi

exec vllm serve "$MODEL" \
    --host "$HOST" \
    --port "$PORT" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --limit-mm-per-prompt "$LIMIT_MM_PER_PROMPT" \
    "${MM_KWARGS_FLAG[@]}" \
    "${SERVED_NAME_FLAG[@]}" \
    "${LORA_FLAG[@]}" \
    "${EAGER_FLAG[@]}"
