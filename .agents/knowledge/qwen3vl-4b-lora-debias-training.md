# Qwen3-VL-4B LoRA Debiasing — Full Training / Serving / Eval Runbook

End-to-end recipe for distilling Kimi's swap-consistent mesh-part comparison verdicts into
`Qwen3-VL-4B-Instruct` via LoRA SFT, on a single RTX 5080 (16 GB, WSL2, conda env `Qwen3VL`).
Executed 2026-08-20; result: held-out swap-consistency 13.3% → 46.7%. Background and bias
mechanism: `qwen3vl-4b-position-bias.md`. LoRA internals (parameterization, masked loss,
init/update math, VRAM accounting): `qwen3vl-4b-lora-mechanics.md`. All artifacts live under
`/mnt/e/GitHub/Qwen3-VL/debias/` (code, data, images, results, adapter).

---

## 0. Pipeline at a glance

```
vlm_dump_kimi_cloth_cmp (AutoLOD dumps: 186 pairs x both orders, images + Kimi replies)
        │  debias/code/build_debias_dataset.py   (keep only Kimi-consistent pairs)
        ▼
debias/data/train.json  (141 pairs x 2 orders = 282 order-balanced examples)
debias/data/heldout.json + heldout_pairs.json  (30 pairs x 2 orders = 60 examples)
        │  qwen-vl-finetune  (LoRA r=32, q/k/v/o_proj, 3 epochs, ~1.7 h)
        ▼
debias/adapter/  (final + checkpoint-18/36/54)
        │  vllm serve --enable-lora --lora-modules debias=<path>
        ▼
debias/code/eval_debias_heldout.py  →  swap-consistency / slot-A / Kimi-agree
```

---

## 1. Dataset construction (`debias/code/build_debias_dataset.py`)

Source: the addon's compare dumps (both slot orders per pair, rendered context montage +
2 isolated-part montages per call, Kimi's raw JSON reply per call).

Selection rule: keep a pair only if Kimi's two directional verdicts name the **same
physical part** (171 of 186 pairs). Each surviving pair yields TWO examples, one per
direction, with the same physical winner mapped to different slot letters:

```
pair (i,j):  ex1: A=i,B=j → "more_important": "A"      (if i is the winner)
             ex2: A=j,B=i → "more_important": "B"      (same physical winner)
→ order-balanced by construction: P(slot A correct) = 0.5 exactly
```

This is the signal that cancels `position_prior` in `logit(verdict) = position_prior +
visual_evidence` — the prior term has zero correlation with the label across the dataset.

Example record (qwen-vl-finetune conversation format; absolute image paths, tags 1:1 with
the `image` list, tags only in the human turn):

```json
{
  "image": ["<abs>/cmp_6_vs_97_img0.png", "<abs>/cmp_6_vs_97_img1.png", "<abs>/cmp_6_vs_97_img2.png"],
  "conversations": [
    {"from": "human", "value": "<image>\n<image>\n<image>\n<COMPARE_PROMPT verbatim>"},
    {"from": "gpt",   "value": "{\"observe\": \"...\", \"more_important\": \"A\", \"reason\": \"...\"}"}
  ]
}
```

- Target = Kimi's reply re-serialized with fixed key order (observe, more_important,
  reason) so the model learns strict JSON, not just the label.
- Split BY PAIR (both directions together) — 141 train / 30 held-out, seed 0. Splitting by
  example would leak each pair's appearance into both splits.
- Held-out pairs are the eval set; never trained on.

## 2. Environment (conda `Qwen3VL` — same env as vLLM)

```
pip install peft        # 0.20.0; accelerate 1.14 / torch 2.11 / transformers 5.14.1 already present
```

The finetune framework pins old deps (transformers 4.57.dev, flash_attn, deepspeed) — do
NOT install them (torch 2.6-era wheels lack sm_120). Two small patches make the framework
run on the modern env, both confined to unused code paths:

1. `qwenvl/train/trainer.py` — lazy `flash_attn` import (guarded try/except, TypedDict
   fallback for the `Unpack[FlashAttentionKwargs]` annotations). Only the
   data_flatten/packing attention swap needs flash-attn; plain SFT never calls it.
2. `qwenvl/train/train_qwen.py` — `train(attn_implementation="sdpa")` instead of
   `"flash_attention_2"` (was hard-coded at the `__main__` call site).

No DeepSpeed: single GPU + LoRA doesn't need it (omit `--deepspeed`).

## 3. Dataset registration

`qwenvl/data/__init__.py`:

```python
DEBIAS_CMP = {
    "annotation_path": "/mnt/e/GitHub/Qwen3-VL/debias/data/train.json",
    "data_path": "",            # empty: absolute image paths pass through Path("") / abs
}
data_dict = {..., "debias_cmp": DEBIAS_CMP}
```

Selected at runtime via `--dataset_use debias_cmp` (append `%N` for sampling %).

## 4. Training (`qwen-vl-finetune/scripts/sft_qwen3_4b_lora_debias.sh`)

```
NPROC_PER_NODE=1 bash scripts/sft_qwen3_4b_lora_debias.sh    # from qwen-vl-finetune/
```

Key flags and why (16 GB budget):

| Flag | Value | Why |
|---|---|---|
| `--lora_enable --lora_r 32 --lora_alpha 64 --lora_dropout 0.05` | | Adapters on q/k/v/o_proj only; ViT + merger + embeddings frozen. r=32 is plenty for a logit-level behavior |
| `--per_device_train_batch_size 1 --gradient_accumulation_steps 16` | | 3 images/sample → ~2.2k tokens; batch 1 is all that fits. Effective batch 16 |
| `--max_pixels 602112` | = 768×768 | Caps each montage at 588 tokens (1536×1024 native = 1536). 3 imgs + prompt ≈ 2.2k < `model_max_length 4096` |
| `--gradient_checkpointing True` | | Trades ~30% speed for the activation memory that makes 16 GB possible |
| `--num_train_epochs 3 --lr 1e-4 --save_strategy epoch` | | 54 optimizer steps total; per-epoch checkpoints let us compare epochs post-hoc |
| `--data_flatten False`, no `--deepspeed`, `--report_to none` | | Avoids flash-attn swap, DeepSpeed, wandb |

Observed run: 54 steps, ~115 s/step, **1 h 43 m**, steady 15.8 GB VRAM. Loss 1.78 → ~0.87
by mid-epoch-1, then flat — converged at epoch 1; epochs 2-3 only refine. Final adapter in
`output/debias_lora/` (moved to `debias/adapter/`; checkpoints 18/36/54 = epochs 1/2/3).

Checkpoint-name gotcha: the framework picks the model class by string-matching the
checkpoint path — a local path ending in `Qwen3-VL-4B-Instruct` resolves the dense class
correctly (no `a` in the final segment → not MoE).

## 5. Serving base + adapter (`vllm serve`)

```bash
VLLM_USE_V2_MODEL_RUNNER=0 vllm serve /mnt/e/GitHub/Qwen3-VL/models/Qwen3-VL-4B-Instruct \
    --host 127.0.0.1 --port 22002 \
    --gpu-memory-utilization 0.85 --max-model-len 6144 \
    --limit-mm-per-prompt '{"image":3}' \
    --served-model-name Qwen/Qwen3-VL-4B-Instruct \
    --enable-lora --max-lora-rank 32 \
    --lora-modules debias=/mnt/e/GitHub/Qwen3-VL/debias/adapter
```

- `--max-lora-rank 32` is REQUIRED (default cap 16 < our rank 32 → `add_lora` fails).
- One server, two ids: `Qwen/Qwen3-VL-4B-Instruct` = base, `debias` = base+adapter.
  Point the addon's VLM model field at `debias` to use the adapter.
- Multiple checkpoints can be served side-by-side
  (`--lora-modules d18=.../checkpoint-18 d36=... d54=...`) — how the epoch comparison was run.
- WSL2 still needs `VLLM_USE_V2_MODEL_RUNNER=0`; 0.85 utilization needs ~13.5 GB free
  (watch Windows-side VRAM).

## 6. Evaluation (`debias/code/eval_debias_heldout.py`)

Replays the 30 held-out pairs in BOTH orders per model id, exact `_COMPARE_PROMPT` and
payload format, temp 0. Metrics per model: swap-consistency (verdict survives order
swap), slot-A win rate (50% = position-neutral), Kimi-agree on consistent pairs.

Result (2026-08-20):

| Model | Swap-consistency | Slot-A | Kimi-agree (consistent) |
|---|---|---|---|
| base 4B | 13.3% | 93.3% | 100% |
| +LoRA epoch 1 (d18) | **46.7%** | 76.7% | 100% |
| +LoRA epoch 2 (d36) | 46.7% | 76.7% | 100% |
| +LoRA epoch 3 (d54) | 46.7% | 76.7% | 100% |
| (Kimi reference, train set) | 91.9% | 52.6% | — |

Interpretation: one epoch triples consistency; all epochs identical → converged at epoch 1
(use d18 next time, 3× cheaper). When consistent, the model always matches the teacher —
the distilled judgment is right, the prior just isn't fully suppressed. Bottleneck is
DATA (282 examples, one character), not optimization.

## 7. Iterating

1. **More teacher data (the main lever).** Run the AutoLOD addon's compare ranking with
   the Kimi backend on more characters → new dump dirs → extend
   `build_debias_dataset.py` to glob multiple dump dirs → retrain with the same script.
2. Wider LoRA targets (gate/up_proj, merger) if more data alone plateaus.
3. Keep the held-out protocol untouched: split by pair, report swap-consistency, never
   tune on held-out pairs.

Artifact map:

```
debias/
├── code/      build_debias_dataset.py · replay_swap_test.py · eval_debias_heldout.py
├── data/      train.json · heldout.json · heldout_pairs.json
├── images/    Kimi cloth compare dumps (training image source)
├── results/   swap_replay_8b/ · heldout_eval/
└── adapter/   final adapter (= epoch 3) + checkpoint-18/36/54
```
