# RL Post-Training Plan for Position Bias — Qwen3-VL-4B

Design for reinforcement-learning debiasing of the mesh part-importance comparator, as the
follow-up to LoRA SFT distillation (which plateaued: held-out swap-consistency 13.3% → 46.7%,
converged at epoch 1, bottleneck = data). Background/mechanism: `qwen3vl-4b-position-bias.md`;
SFT recipe + artifacts: `qwen3vl-4b-lora-debias-training.md`. Plan agreed 2026-08-20;
DPO precursor executed 2026-08-21 (§3a). Updated same day with the **token-prior finding**
(color channel falsified — the bias is a prior on the "A" answer token): see §1a, which
reframes §3a's interpretation and inserts prompt-format probes into the execution order (§6).

---

## 1. Why RL sidesteps the data problem

SFT needed a Kimi label per pair (171 consistent pairs was all the teacher data available).
The failure mode being fixed is defined by a **behavioral invariant**, not by correctness:

```
pair (i,j):  run order (A=i,B=j) and order (A=j,B=i)
r_consistency = 1  if both runs name the same PHYSICAL part, else 0
```

No ground truth required. New training pairs are just renders from the AutoLOD addon —
thousands of unlabeled pairs from more characters, without touching Kimi. For the
consistency objective, "not enough unbiased results" doesn't apply: pairs, not verdicts,
are the input.

The degenerate shortcut is already blocked: a model that always answers "A" names a
*different physical part* under swap → consistency 0. Always-A scores zero on this reward.

## 1a. 2026-08-21 — what RL is actually fighting: the "A"-TOKEN prior

Channel localization (AutoLOD randomized-color test; full numbers in
`qwen3vl-4b-position-bias.md` §3, 2026-08-21 note): with the slot→color mapping randomized
per pair, warm-color win rate is 52.0% ≈ chance while slot-A win stays 88.3%; 199/199
inconsistent pairs pick their own slot A; 5/542 replies mention a color word. **The prior
sits on the "A" ANSWER TOKEN (text/decoder channel) — the 4B effectively does not read the
highlight colors.** Implications for this plan:

1. **Good news for GRPO**: the consistency reward penalizes exactly the degenerate policy
   (always-A → 0), and the within-pair advantage (order A-first vs B-first of the SAME pair)
   is precisely the contrast that isolates the prior term. RL optimizes the token logits
   where the prior lives — the channel SFT could barely reach (SFT mostly improved
   observe/reason TEXT; the verdict token barely moved cross-character: 23.1% consistency /
   88.1% slot-A on a fresh character dump vs 46.7% same-character).
2. **Reinterprets the DPO plateau** (§3a): not (only) capacity — the letter verdict gives
   the prior a direct one-token handle, and every gradient must fight through
   `logit("A") − logit("B")`. DPO's margin does subtract the prior, but 282 fixed pairs
   saturate before the subtraction completes. Contrast this with the earlier
   "representation/capacity bottleneck" reading (§3a) — the two are not mutually exclusive.
3. **Prompt-format levers are nearly free (prompt-only, no training) and change the channel
   the prior acts on** — probe them BEFORE GRPO and pick the GRPO payload accordingly:
   - **Answer-by-color**: `"more_important": "the red-orange one"`, parsed back to slot via
     the addon's de-slotted mapping (`_draw_compare_colors`). The verdict token starts
     UNBIASED (52% measured) → RL would only need to strengthen evidence, no prior to
     subtract.
   - **Neutral random labels** (Part KITE / Part MOSS, re-rolled per call): removes the
     pretrained letter prior outright; no fixed token can accumulate a consistent-win
     gradient because label↔slot assignment changes every call (always-KITE still scores 0
     on consistency).

## 2. Reward design (the crux)

Composite reward per pair:

```
r = w1 · r_consistency          # both orders agree on physical winner  (unlabeled, unlimited)
  + w2 · r_teacher              # matches Kimi verdict                   (only on the 171 pairs)
  + w3 · r_format               # strict JSON, fixed key order           (cheap)
  - β  · KL(π ‖ π_SFT)          # anchor to the d18 LoRA policy
```

- `r_consistency` is the main term; scales with unlabeled data.
- `r_teacher` (existing 171 Kimi-consistent pairs) is the **anchor against reward hacking**:
  consistency alone can be satisfied by a stable-but-wrong heuristic ("always pick the larger
  part" — perfectly consistent, possibly uncorrelated with importance). The teacher term plus
  held-out Kimi-agree monitoring is what detects that collapse.
- KL anchor to the d18 checkpoint (46.7% consistency, 100% Kimi-agree-when-consistent) keeps
  the already-distilled judgment — RL only needs to make the existing correct mode win more
  often, not teach new judgment.

## 3. Algorithm: GRPO maps naturally onto the pair structure

GRPO samples G completions per prompt and normalizes rewards within the group. Natural group:
**one pair = both orders × k samples each**. The advantage signal then directly encodes which
responses led to cross-order agreement — exactly the position-invariance gradient wanted.

Cheaper precursor: **DPO on data that already exists** — see §3a.

### 3a. DPO in detail (executed 2026-08-21: consistency 46.7% → 53.3%, saturated)

Full runbook (data build → training → merge gotcha → serving → eval → artifacts):
`qwen3vl-4b-dpo-debias-training.md`.

Why DPO over more SFT: SFT only pushes probability UP on Kimi's answers; DPO trains the
contrast. With `logit(verdict) = position_prior + visual_evidence`, chosen and rejected share
the prompt and differ in the position-driven answer, so the DPO gradient directly subtracts
the prior term:

```
L = -log σ( β · [ Δ_chosen - Δ_rejected ] ),   Δ_y = log π(y|x) - log π_ref(y|x)
```

**Preference-pair construction** (`debias/code/build_dpo_dataset.py` →
`debias/data/train_dpo.json`, 282 pairs = the SFT train set, order-balanced so the rejected
set is position-balanced too — DPO can't learn "push down A"):
- chosen = Kimi's reply (gpt turn of `train.json`).
- rejected = the STUDENT'S OWN reply when it disagrees with Kimi (on-policy error: realistic
  observe/reason, not just a flipped label), harvested from a running server (base 4B or d18)
  and cached as dump files under `results/dpo_gen/<model>/`. Fallback when the model is
  already right on that direction: label-flipped copy of Kimi's reply (weaker, ~1-token
  contrast). The script prints the model/flip ratio — with the 93%-biased base, most
  rejected samples should be genuine model errors.
- Guard: asserts no held-out pair leaks in (train.json is already pair-split; rechecked
  against `heldout_pairs.json`).

**Reference model for free**: merge the d18 adapter into the base (`merge_and_unload`), add a
FRESH LoRA (zero-init → policy == ref at step 0), and get ref logps via peft's
`model.disable_adapter()` context — no second model in memory, forward-only ref pass fits the
16 GB budget (SFT peaked at 15.8 GB WITH optimizer states).

**Training** (`debias/code/train_dpo_lora.py`, custom ~40-line loop — chosen over TRL
DPOTrainer because TRL's VLM-DPO path is untested against this env's transformers 5.14.1):
reuses `_build_messages` + `get_rope_index_3` + the 768×768 pixel caps so the data path is
identical to SFT. Chosen+rejected share one batch-of-2 forward (same prompt → same images,
pixel_values duplicated). Key deltas from SFT hyperparameters:

| Knob | SFT | DPO | Why |
|---|---|---|---|
| lr | 1e-4 | 5e-6 | DPO drifts/degenerates fast at high lr |
| β | — | 0.1 | max policy movement from ref; higher = more conservative |
| epochs | 3 | 1 (maybe 2) | 282 pairs; DPO overfits to formatting quirks quickly |
| tokens/step | 1 seq | 2 seqs (chosen+rejected) | accum 8 pairs/step |

Diagnostics printed per step: loss, reward margin (Δ_chosen − Δ_rejected), preference
accuracy (fraction margin > 0). Adapters saved per epoch; serve with
`--lora-modules dpo=<out>/epochN --enable-lora --max-lora-rank 32`, eval unchanged
(`eval_debias_heldout.py`). Success = consistency ↑ from 46.7% with Kimi-agree still 100%;
consistency ↑ + Kimi-agree ↓ = margin won in the wrong direction → inspect rejected samples.

Outcome interpretation: DPO moves the bias → build the GRPO pipeline (§2–3); DPO plateaus at
46.7% → bottleneck is representation/capacity, not the optimizer → wider LoRA targets
(gate/up_proj, merger) before RL. (2026-08-21 amendment: the plateau occurred — and the
token-prior finding offers a second reading: the letter-verdict format gives the prior a
one-token handle that 282 fixed pairs can't subtract away. Before wider LoRA targets, run
the cheap prompt-format probes in §6 step 2 — they cost no training.)

**Run outcome (2026-08-21).** Dataset: 282 pairs, 138 rejected from base-4B's own wrong
replies / 144 flip-synthesized — the ~50/50 split IS the bias signature (93% slot-A base
only disagrees with Kimi when the answer is B). Rejected letter exactly 50% A. Training:
36 steps, 34 min, no OOM at 13.5 GB free; margin +0.0 → ~+4, preference acc 1.00 from
step 10. Eval gotcha: the DPO adapter was trained on the d18-MERGED base, so serving it on
the raw base would measure the wrong thing — materialize the merged base first
(`models/Qwen3-VL-4B-Instruct-d18merged/`) and serve it with `--lora-modules dpo=...`.
Held-out (30 pairs): d18-merged control reproduced d18 exactly (46.7/76.7/100); **dpo =
53.3% consistency, 73.3% slot-A, 100% Kimi-agree** — real direction, modest magnitude
(+2 pairs, within n=30 noise), no collapse.

**Epoch-2 run (same day, `adapter_dpo_e2/`): plateau + first overfit crack.** A fresh
2-epoch run (72-step cosine) gave epoch1 = 50.0/75.0/100 and epoch2 = 53.3/73.3/**93.8**
Kimi-agree (15/16 consistent pairs). All post-SFT consistency numbers (46.7–53.3%) are
within n=30 noise; epoch 2's margin doubled (+8 → +16) on data already at 100% train
accuracy and produced the first Kimi-agree drop — the memorization signature. Conclusion:
DPO on the fixed 282 pairs saturates at ~50% consistency; further gains need NEW signal —
on-policy re-harvest (iterative DPO) or GRPO on unlabeled pairs. Use epoch-1-style stops
for any future DPO here.

## 4. Practical constraints (RTX 5080, 16 GB, WSL2, no flash-attn)

- TRL `GRPOTrainer` with LoRA r=32; vLLM colocate/sleep mode for generation, or pure
  transformers generation with small G (e.g. G=4: 2 orders × 2 samples). Sampling is the slow
  part; prompts are ~2.2k tokens with 3 images (768×768-equiv cap, as in SFT).
- Same framework patches as SFT: `attn_implementation="sdpa"`, lazy flash_attn import
  (`qwen3vl-4b-lora-debias-training.md` §2).
- Start from **d18** (epoch-1 LoRA), not base.
- Held-out protocol untouched: 30 pairs, split by pair, report swap-consistency + slot-A +
  Kimi-agree. The alarm signature is **consistency ↑ with Kimi-agree ↓** = heuristic collapse.

## 5. Failure modes to watch

1. **Heuristic collapse** — consistent but wrong (§2); guarded by teacher anchor + KL +
   held-out Kimi-agree.
2. **Format drift** under RL — mitigated by `r_format` and the KL anchor.
3. **Consistency on easy pairs only** — if mined pairs are mostly obvious, nothing is learned
   on hard ones; stratify pair difficulty (e.g. by face-count ratio) when mining new pairs.
4. **Format-locked debiasing / prior re-expression** (new, 2026-08-21) — a policy debiased on
   the letter-verdict payload may only be debiased FOR that payload and re-express the prior
   when the answer format changes. Eval every checkpoint under all three formats (letter,
   answer-by-color, neutral-label), not just the training format.
5. **New token prior under fixed neutral labels** — if neutral labels are NOT re-rolled per
   call (e.g. KITE permanently = slot A), RL can simply grow a fresh prior on the new token.
   Labels must be randomized per call so no token correlates with winning.

## 6. Execution order

1. ~~DPO on the existing 282 preference pairs~~ — DONE 2026-08-21, saturated at ~53% (§3a).
2. **Prompt-format probes (eval-only, ~free; NEW 2026-08-21)** — run base / d18 / dpo
   checkpoints on the held-out 30 pairs + a fresh-character set under three payloads:
   (a) letter verdict (current), (b) answer-by-color, (c) neutral random labels. Measure
   swap-consistency + slot-A + Kimi-agree per format. Pick the format with the weakest
   prior as the GRPO payload — if (b) or (c) already lifts consistency substantially, GRPO
   starts from a much better prior landscape at zero training cost.
3. GRPO with consistency reward on unlabeled pairs + teacher anchor (the real scaling lever)
   — on the payload chosen in step 2; mine pairs from MANY characters (attacks the
   cross-character generalization gap, §1a.1).
4. Only if GRPO plateaus: wider LoRA targets (gate/up_proj, merger), as with SFT.
