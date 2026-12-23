# LoRA Mechanics for the 4B Debias Adapter — Loss, Init, Update Math

How the debias LoRA is actually trained, with numbers from the 2026-08-20 run
(`r=32, α=64, q/k/v/o_proj`, `qwen-vl-finetune`, single RTX 5080). Companion to
`qwen3vl-4b-lora-debias-training.md` (runbook) and `llm-alignment-math.md` (general
SFT math).

---

## 1. Parameterization — what is learned

Every targeted projection matrix keeps its frozen base weights and gains a parallel
low-rank branch:

```
h = W₀x + ΔW x = W₀x + (α/r)·BAx

W₀ ∈ R^{d_out×d_in}   frozen (bf16)
A  ∈ R^{r×d_in}       trainable, init ~ kaiming-uniform  (peft default)
B  ∈ R^{d_out×r}      trainable, init = 0
```

**Zero-init consequence:** `B=0` ⇒ `ΔW=0` at step 0 — the adapter is an exact no-op,
so the initial model IS the base model and the first logged loss (1.78) is simply the
base model's loss on this data. (Random-init B would inject noise into a working
checkpoint; zero-init makes training a pure perturbation away from it.)

**Parameter count, our config** (hidden 2560; q: 2560→4096, k/v: 2560→1024, o: 4096→2560;
36 layers; GQA dims from `qwen3vl-4b-serving-internals.md`):

```
per layer:  A: 32×(2560+2560+2560+4096) = 376,832
            B: 32×(4096+1024+1024+2560) = 278,528
×36 layers                              = 23.6M trainable = 0.59% of 4B
×4 bytes (fp32 on save)                 = 94.4 MB  ← exactly adapter_model.safetensors
```

The 94 MB upload size matching `params×4` confirms only q/k/v/o adapters were saved.

## 2. Loss — masked causal LM cross-entropy

One teacher-forced forward pass over the full sequence (3 images + prompt + target
JSON); each position predicts the next token. `data_processor.py:221-237` masks labels
to the assistant span only:

```
labels = -100 (IGNORE_INDEX) everywhere
         EXCEPT [assistant-turn marker + 2 .. <|im_end|> + 1]  →  labels = input_ids

loss = -(1/N) Σ_{t ∈ answer} log p(x_t | x_{<t})      (vocab 151,936)
```

The model is never penalized for how it encodes images or prompt — only for Kimi's
reply tokens (`observe` / `more_important` / `reason`).

**Why this loss shape debiases:** every pair appears in BOTH slot orders with the same
physical winner, so P(correct = slot A) = 0.5 exactly. Position carries zero mutual
information with the label ⇒ a position-following function cannot get below chance-level
loss; minimizing the loss REQUIRES an order-invariant function of the visual content.
The dataset construction, not any loss trick, is what cancels `position_prior` in
`logit(verdict) = position_prior + visual_evidence`.

## 3. Update rule — AdamW over the 23.6M adapter params only

```
train_qwen.py:167   for p in model.parameters(): p.requires_grad = False
peft                re-enables requires_grad on A, B only
→ backward() allocates grads for A, B only; everything else is grad-free
→ AdamW:  θ ← θ − lr · m̂/(√v̂ + ε),  θ ∈ {A, B}     (lr 1e-4, cosine, wd 0,
                                                     accum 16 micro-batches)
```

`W₀` receives no optimizer state at all. Gradients still FLOW THROUGH the frozen vision
encoder and base layers into the adapters — frozen means "not updated", not "detached";
the adapters learn to read the frozen visual features differently.

VRAM accounting (why it fits in 16 GB):

```
base weights (bf16, frozen)                     8.3 GB
grads + AdamW m,v (23.6M params only)           ~0.2 GB   (full FT of 4B would be ~48 GB)
activations (grad checkpointing, batch 1,
  ~2.2k tokens: 3×588 img + prompt)             ~3–4 GB
CUDA context + fragmentation                    ~2–3 GB
                              ─────────────────
observed peak                                   15.8 GB ✓
```

## 4. Why low-rank suffices here

The position prior lives in how attention projections route evidence into the verdict
position — a narrow, low-dimensional adjustment. Rank 32 = 32 independent correction
directions per projection. Empirically: swap-consistency 13.3% → 46.7% after ONE epoch
(18 steps), epochs 2–3 identical (saturated). The residual gap to the teacher (47% vs
92%) is a DATA-coverage gap (one character's geometry), not adapter capacity — scale
data before scaling rank.
