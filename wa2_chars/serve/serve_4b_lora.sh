#!/bin/bash
# Serve Qwen3-VL-4B-Instruct + both WA2 persona adapters via vLLM.
# Model ids: "base" (no adapter), "touma", "setsuna".
# NOTE: --max-lora-rank must be >= adapter rank (64).

cd "$(dirname "$0")/../../qwen-vl-finetune"

VLLM_USE_V2_MODEL_RUNNER=0 vllm serve /mnt/e/GitHub/Qwen3-VL/models/Qwen3-VL-4B-Instruct \
    --host 127.0.0.1 --port 22003 \
    --gpu-memory-utilization 0.85 --max-model-len 8192 \
    --served-model-name base \
    --enable-lora --max-lora-rank 64 \
    --lora-modules \
        touma=/mnt/e/GitHub/Qwen3-VL/qwen-vl-finetune/output/wa2_touma_lora \
        setsuna=/mnt/e/GitHub/Qwen3-VL/qwen-vl-finetune/output/wa2_setsuna_lora
