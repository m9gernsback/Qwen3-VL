# -*- coding: utf-8 -*-
"""Offline vLLM inference test for Qwen3-VL-8B-Instruct-FP8 on a single RTX 5080 (16 GB).

FP8 weights ~9 GB — nearly the same VRAM footprint as the 4B bf16 checkpoint (~8.5 GB),
leaving ~5 GB for KV cache at gpu_memory_utilization=0.85.
"""
import os
import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
# WSL2 lacks UVA (Unified Virtual Addressing / managed memory), which the V2 GPU
# model runner requires. Force the V1 runner (pinned memory) to run under WSL.
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"

CHECKPOINT = "/mnt/e/GitHub/Qwen3-VL/models/Qwen3-VL-8B-Instruct-FP8"


def prepare_inputs_for_vllm(messages, processor):
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages,
        image_patch_size=processor.image_processor.patch_size,
        return_video_kwargs=True,
        return_video_metadata=True,
    )
    mm_data = {}
    if image_inputs is not None:
        mm_data["image"] = image_inputs
    if video_inputs is not None:
        mm_data["video"] = video_inputs
    return {
        "prompt": text,
        "multi_modal_data": mm_data,
        "mm_processor_kwargs": video_kwargs,
    }


def main():
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
                },
                {"type": "text", "text": "Describe this image in detail."},
            ],
        }
    ]

    processor = AutoProcessor.from_pretrained(CHECKPOINT)
    inputs = [prepare_inputs_for_vllm(m, processor) for m in [messages]]

    # Single-GPU dense-model settings tuned for 16 GB VRAM.
    llm = LLM(
        model=CHECKPOINT,
        tensor_parallel_size=1,
        # 0.90: WSL/Windows holds ~1.3 GB, so only ~14.6 GiB is free at startup;
        # 0.92×15.92 = 14.65 GiB overshoots it, and at 0.85 the 8B FP8 weights
        # (~9 GB) + CUDA overhead leave nothing for KV blocks.
        gpu_memory_utilization=0.90,
        max_model_len=4096,
        # Skip CUDA-graph capture: the graph pool (~0.9 GiB estimated) is better spent
        # as KV cache on a 16 GB card. Slower decode, but KV pool grows from ~4.9k
        # to ~11k tokens, comfortably above max_model_len.
        enforce_eager=True,
        limit_mm_per_prompt={"image": 1, "video": 0},
        seed=0,
    )

    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=1024,
        top_k=-1,
    )

    outputs = llm.generate(inputs, sampling_params=sampling_params)
    for i, output in enumerate(outputs):
        print("\n" + "=" * 50)
        print(f"OUTPUT[{i}]:")
        print(output.outputs[0].text)


if __name__ == "__main__":
    main()
