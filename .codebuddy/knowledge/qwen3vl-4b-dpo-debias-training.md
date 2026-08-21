# Qwen3-VL-4B DPO Debiasing — Full Training / Serving / Eval Runbook

End-to-end recipe for DPO on top of the SFT-debiased `Qwen3-VL-4B-Instruct`, on a single
RTX 5080 (16 GB, WSL2, conda env `Qwen3VL`). Executed 2026-08-21; result: held-out
swap-consistency 46.7% → 53.3% (plateau; epoch 2 shows first overfit crack). Design
rationale and reward/algorithm context: `qwen3vl-4b-rl-debias.md` §3a. SFT precursor
(produces the d18 adapter this starts from): `qwen3vl-4b-lora-debias-training.md`.
Bias mechanism: `qwen3vl-4b-position-bias.md`.

---

## 0. Pipeline at a glance

```
debias/data/train.json (282 order-balanced SFT examples, Kimi chosen replies)
        │  vllm serve base 4B
        │  debias/code/build_dpo_dataset.py   (harvest student's own wrong replies)
        ▼
debias/data/train_dpo.json  (282 preference pairs: chosen / rejected / source)
        │  debias/code/train_dpo_lora.py  (d18 merged into base + fresh LoRA,
        │                                  disable_adapter ref, 1 epoch, ~34 min)
        ▼
debias/adapter_dpo/epoch1  (or adapter_dpo_e2/{epoch1,epoch2})
        │  merge d18 into base → models/Qwen3-VL-4B-Instruct-d18merged  (ONE TIME)
        │  vllm serve <d18merged> --enable-lora --lora-modules dpo=...
        ▼
debias/code/eval_debias_heldout.py <model ids>  →  consistency / slot-A / Kimi-agree
```

Result table (30 held-out pairs, both orders, temp 0):

| Model | Swap-consistency | Slot-A | Kimi-agree |
|---|---|---|---|
| base 4B | 13.3% | 93.3% | 100% |
| d18 (SFT ep1) | 46.7% | 76.7% | 100% |
| dpo ep1 (`adapter_dpo/epoch1`) | **53.3%** | 73.3% | 100% |
| e2-run ep1 (`adapter_dpo_e2/epoch1`) | 50.0% | 75.0% | 100% |
| e2-run ep2 (`adapter_dpo_e2/epoch2`) | 53.3% | 73.3% | **93.8%** ← overfit crack |

All post-SFT consistency numbers are within n=30 noise (1 pair = 3.3pp): DPO on the fixed
282 pairs saturates at ~50%. Epoch 2 doubled train margins (+8 → +16) at 100% train
accuracy and produced the first Kimi-agree drop = memorization, not generalization.

---

## 1. Why DPO (vs more SFT)

SFT only pushes probability UP on Kimi's answers. DPO trains the contrast:

```
L = -log σ( β · [ Δ_chosen - Δ_rejected ] ),   Δ_y = log π(y|x) - log π_ref(y|x)
```

Chosen and rejected share the prompt and differ in the position-driven answer, so with
`logit(verdict) = position_prior + visual_evidence` the gradient directly subtracts the
prior term. Well-matched to logit-level behavioral bias with a few hundred pairs.

### 1a. The exact computation (verified numerically, `debias/code/demo_dpo_math.py`)

`log π(y|x)` is NOT sampled — it is teacher forcing over the concatenated sequence:

```
input  = [prompt tokens (3 imgs + _COMPARE_PROMPT)] ++ [completion tokens ++ <|im_end|>\n]
log π(y|x) = Σ_t log softmax(logits[t-1])[y_t]        # sum over COMPLETION positions only
```

Per pair: policy forward (adapter enabled, grads → LoRA only) and ref forward
(`model.disable_adapter()` + `no_grad`, same weights — no second model copy, which is
what makes DPO fit in 16 GB alongside LoRA grads + AdamW states (~190 MB for 23.6M
params) and activations). In training, chosen+rejected share ONE batch-of-2 forward
(identical prompt → pixel_values duplicated).

Real numbers from one pair (policy = d18-merged + trained adapter, ref = d18-merged):

```
chosen    (62 tok):  Σ logp_ref = -52.40   Σ logp_pi = -53.63   →  Δ_chosen   = -1.24
rejected  (57 tok):  Σ logp_ref = -58.66   Σ logp_pi = -65.87   →  Δ_rejected = -7.22
β(Δ_c - Δ_r) = 0.1 × 5.98 = +0.598   →   loss = -log σ(0.598) = 0.438
```

Three non-obvious facts this exposes:

1. **Both Δs are negative** — the trained policy lowered BOTH completions; it suppressed
   the rejected ~6× harder. The margin is relative by construction; never read Δ_chosen
   alone.
2. **Pressure lands on content tokens, not scaffolding**: JSON structure tokens
   (`observe`, `":`, `<|im_end|>`) have Δ≈0.0000 (near-deterministic either way); the big
   deltas concentrate on the biased rationale ('larger' -1.25, 'silhouette' -0.58).
   Debiasing acts across the reasoning text, not just the verdict token — consistent with
   "the bias infects perception, not just the verdict".
3. **At init Δ_chosen = Δ_rejected = 0 exactly** (zero-init LoRA ⇒ policy == ref), so
   loss = ln 2 = 0.6931 — the live check that policy == ref at step 0 (both runs printed
   exactly this).

## 2. Preference data (`debias/code/build_dpo_dataset.py`)

chosen   = Kimi's reply (gpt turn of `train.json` — already order-balanced).
rejected = the STUDENT'S OWN reply when it disagrees with Kimi (on-policy error: realistic
           slot-anchored observe/reason, not just a flipped label), harvested from a
           running vLLM server; fallback when the model is already right on that
           direction: label-flipped copy of Kimi's reply.

```bash
# server up (runbook §5 of the SFT doc; base id suffices), then:
conda run -n Qwen3VL python debias/code/build_dpo_dataset.py \
    --model Qwen/Qwen3-VL-4B-Instruct          # or a later adapter id for iterative DPO
```

- Replies cached in `results/dpo_gen/<model>/cmp_a_vs_b.txt` (replay-dump format) —
  reruns are free; `--no-gen` consumes cache only. ~7.5 min for 282 calls.
- Guards: asserts no held-out pair leaks in (rechecked against `heldout_pairs.json`);
  chosen ≠ rejected enforced by construction.
- Observed harvest from base 4B: 138 model / 144 flip. The ~50/50 split IS the bias
  signature: a 93% slot-A model only disagrees with Kimi when the answer is B.
  Rejected letter came out exactly 50% A (order-balanced — DPO can't learn "push down A").

Output record:

```json
{"image": [3 abs paths],
 "conversations": [{"from": "human", "value": "<prompt>"}],
 "chosen": "<canonical json>", "rejected": "<canonical json>",
 "rejected_source": "model|flip"}
```

## 3. Training (`debias/code/train_dpo_lora.py`)

Custom ~150-line loop, NOT TRL (TRL's VLM-DPO path is untested against this env's
transformers 5.14.1). Reuses `_build_messages` + `get_rope_index_3` + the 768×768 pixel
caps from qwen-vl-finetune, so the data path is identical to the validated SFT one.
No torchrun/DeepSpeed; plain `python`, single GPU.

**Reference model for free**: merge d18 into the base in memory (`merge_and_unload`), add
a FRESH LoRA (zero-init → policy == ref at step 0), ref logps via peft
`model.disable_adapter()` context (verified in peft 0.20.0). No second model copy —
this is what makes DPO fit in 16 GB.

```bash
conda run -n Qwen3VL python debias/code/train_dpo_lora.py \
    [--epochs 1] [--beta 0.1] [--lr 5e-6] [--grad-accum 8] \
    [--out /mnt/e/GitHub/Qwen3-VL/debias/adapter_dpo]
```

| Knob | SFT | DPO | Why |
|---|---|---|---|
| lr | 1e-4 | 5e-6 | DPO drifts/degenerates fast at high lr |
| β | — | 0.1 | max movement from ref; higher = more conservative |
| epochs | 3 | 1 | 282 pairs; epoch 2 = margin inflation + Kimi-agree crack (see §0) |
| tokens/step | 1 seq | 2 seqs (chosen+rejected share the prompt/images) | accum 8 pairs/step |

Per-step log: loss (0.693 = ln 2 start), reward margin (Δ_chosen − Δ_rejected; starts at
EXACTLY +0.000 — validates policy==ref init), preference accuracy. Adapters saved per
epoch (~94 MB, rank-32, vLLM-servable). Observed: 36 steps/epoch, ~55 s/step, 34 min,
no OOM at 13.5 GB free. Margin 0 → ~+4, acc 1.00 from step 10.

## 4. Serving — the merge gotcha

The DPO adapter is trained on the d18-MERGED base. Serving it on the RAW base
(`--lora-modules dpo=...` against `Qwen3-VL-4B-Instruct`) measures the wrong thing.
Materialize the merged base ONCE:

```python
model = Qwen3VLForConditionalGeneration.from_pretrained(BASE, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, "debias/adapter/checkpoint-18")
model.merge_and_unload().save_pretrained("models/Qwen3-VL-4B-Instruct-d18merged")
AutoProcessor.from_pretrained(BASE).save_pretrained(same_dir)
```

```bash
VLLM_USE_V2_MODEL_RUNNER=0 vllm serve models/Qwen3-VL-4B-Instruct-d18merged \
    --host 127.0.0.1 --port 22002 --gpu-memory-utilization 0.85 --max-model-len 6144 \
    --limit-mm-per-prompt '{"image":3}' --served-model-name d18-merged \
    --enable-lora --max-lora-rank 32 \
    --lora-modules dpo=debias/adapter_dpo/epoch1 [e22=... ...]
```

Control worth the 2 minutes: eval `d18-merged` itself — it must reproduce the d18 row
(46.7/76.7/100) exactly. It did.

## 5. Evaluation (`debias/code/eval_debias_heldout.py`)

Now takes model ids as argv (default = base/d18/d36/d54) and MERGES into
`results/heldout_eval/summary.json` instead of overwriting:

```bash
conda run -n Qwen3VL python debias/code/eval_debias_heldout.py d18-merged dpo
```

30 held-out pairs × 2 orders per model, ~2 min/model. Success = consistency ↑ with
Kimi-agree at 100%; consistency ↑ + Kimi-agree ↓ = margin won the wrong way (epoch 2
hit exactly this: 93.8%).

## 6. Where this leaves the campaign

DPO confirmed preference-style optimization moves the bias (and saturates instantly on
fixed pairs). Remaining levers, in order of information value:

1. **Iterative/on-policy DPO** — re-harvest rejected from the CURRENT dpo model
   (`build_dpo_dataset.py --model dpo` against a server with the adapter), mix with the
   old set, 1 epoch. The new harvest targets what is still broken.
2. **GRPO with the consistency reward on unlabeled pairs** — the real scaling lever
   (no teacher needed; see `qwen3vl-4b-rl-debias.md` §2–3). This is what breaks the
   282-pair data ceiling.

Artifact map (additions over the SFT runbook):

```
debias/
├── code/      + build_dpo_dataset.py · train_dpo_lora.py · demo_dpo_math.py (§1a)
├── data/      + train_dpo.json
├── results/   + dpo_gen/<model>/ (harvested rejected replies) · heldout_eval/summary.json
├── adapter_dpo/      epoch1           (1-epoch run)
└── adapter_dpo_e2/   epoch1 · epoch2  (2-epoch run; epoch2 = overfit reference point)
models/Qwen3-VL-4B-Instruct-d18merged/  (d18 folded into base; serve DPO adapters on THIS)
```
