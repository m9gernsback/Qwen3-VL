#!/bin/bash
# LoRA SFT of Qwen3-VL-4B-Instruct on the order-balanced Kimi-distilled
# mesh-part comparison dataset (debias_cmp, /mnt/e/GitHub/Qwen3-VL/debias/data/train.json).
# Adapter output is moved to /mnt/e/GitHub/Qwen3-VL/debias/adapter after training.
# Single RTX 5080 (16 GB): no DeepSpeed, no data_flatten (avoids flash-attn swap),
# batch 1 + grad accum 16, images capped at 768x768-equivalent pixels.

MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NNODES=${WORLD_SIZE:-1}

llm=/mnt/e/GitHub/Qwen3-VL/models/Qwen3-VL-4B-Instruct  # local copy (moved out of HF cache)
lr=1e-4
batch_size=1
grad_accum_steps=16

entry_file=qwenvl/train/train_qwen.py
datasets=debias_cmp

run_name="qwen3vl-4b-debias-lora"
output_dir=./output/debias_lora

args="
    --model_name_or_path "${llm}" \
    --dataset_use ${datasets} \
    --data_flatten False \
    --lora_enable True \
    --lora_r 32 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --bf16 \
    --output_dir ${output_dir} \
    --num_train_epochs 3 \
    --per_device_train_batch_size ${batch_size} \
    --gradient_accumulation_steps ${grad_accum_steps} \
    --max_pixels 602112 \
    --min_pixels 3136 \
    --eval_strategy "no" \
    --save_strategy "epoch" \
    --save_total_limit 3 \
    --learning_rate ${lr} \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --model_max_length 4096 \
    --gradient_checkpointing True \
    --dataloader_num_workers 2 \
    --run_name ${run_name} \
    --report_to none"

torchrun --nproc_per_node=${NPROC_PER_NODE:-1} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         ${entry_file} ${args}
