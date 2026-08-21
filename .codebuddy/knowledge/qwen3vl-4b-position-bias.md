# Position (Primacy) Bias in VLM Comparison Prompts — Qwen3-VL-4B Finding & Fixes

Findings from the user's mesh part-importance comparison task (2026-08): judging which of two
sub-parts of a whole 3D mesh is more important, by feeding multi-view renders to Qwen3-VL and
asking for an A/B verdict. Symptom observed on `Qwen3-VL-4B-Instruct` (local vLLM offline setup,
conda env `Qwen3VL`); generalizes to small-VLM comparison/judgment prompts. Companion to the
serving/weights notes in this directory. The full LoRA debiasing runbook (dataset build →
training → serving → eval) is in `qwen3vl-4b-lora-debias-training.md`; the RL follow-up plan
(consistency-reward GRPO/DPO, unlabeled pairs) is in `qwen3vl-4b-rl-debias.md`.

---

## 1. Symptom

The model's verdict **always favored the part presented first**: descriptions differed
("A is a small ..., B is a bigger ...") but the conclusion was invariant — "A is important" —
regardless of which part was actually more important.

---

## 2. Diagnosis methodology (reuse these tests)

Two cheap controls that separate the failure modes:

| Test | Procedure | Interpretation |
|---|---|---|
| **Swap test** | Swap presentation order (image order AND mention order), rerun | Verdict follows *position* → **order bias (primacy)**. Verdict sticks to the *label* ("A") regardless of order → **label prior**; model isn't using visual input at all |
| **Identical-part control** | Feed the same part as both options | Still confidently picks one → answer is decoupled from visual evidence |
| Grounding probe | Ask "what color/shape is part A?" | Wrong → the parts aren't visually marked well enough (fix rendering before debugging bias) |

Result here: verdict followed position → **order/position bias (primacy)**, the more common and
more fixable of the two biases.

---

## 3. Mechanism — why it happens

There is **no comparison operation inside the model**. The verdict is one autoregressive token,
and its logit decomposes roughly as:

```
logit("first part wins") = position_prior + visual_evidence
```

- **Position prior is strong**: SFT/RLHF comparison data is not order-balanced — first-mentioned
  options are disproportionately often correct/preferred, and RLHF reward models carry the same
  skew, distilling it into the policy. The model has learned "when in doubt, pick the first one."
- **Causal attention amplifies it**: the first-described item anchors the context (primacy /
  attention-sink effect); later items are encoded *relative* to it, so the first part's
  representation is more salient at the verdict position.
- **The evidence term scales with model capability**: at 4B, with multi-view images of subtle
  geometry, visual evidence is too weak/noisy to override the prior. (Low `max_pixels` starves it
  further — see Image → Token Accounting in CODEBUDDY.md.)
- **Greedy decoding makes a tilt look absolute**: a 55/45 logit preference becomes 100% of
  outputs under argmax. The underlying bias is usually weaker than it appears.

**Observed resolution: switching to a stronger (larger) model eliminated the bias** — the
evidence term grows enough to beat the prior. Treat in-context A/B verdicts from ~4B-class VLMs
as unreliable for this task.

### 2026-08-19 update — Qwen3-VL-8B-Instruct-FP8 does NOT fix it (replay experiment)

Replayed the exact dumped payloads (images + `_COMPARE_PROMPT`, temp 0, same OpenAI request
format) against the 8B FP8 server (`/mnt/e/GitHub/Qwen3-VL/debias/code/replay_swap_test.py`, results in
`/mnt/e/GitHub/Qwen3-VL/debias/results/swap_replay_8b/`):

| Model | Payloads | Swap-consistency | Slot-A win rate |
|---|---|---|---|
| Qwen3-VL-4B (bf16) | `vlm_dump_cmp` (171 calls, single dir) | n/a | 55.0%* |
| **Qwen3-VL-8B-FP8** | same 4B payloads | n/a | **93.6%** |
| **Qwen3-VL-8B-FP8** | `vlm_dump_kimi_cloth_cmp` (186 pairs, both dirs) | **14.0%** | 93.0% |
| Kimi (K2.5-class) | same cloth pairs | **91.9%** | 52.6% |

*The 55% figure came from a different dump set (different character/run) and is NOT
comparable — see the 2026-08-20 correction below.

Still-valid observations from that experiment:
- **The bias infects perception, not just the verdict**: in both directions of a pair the 8B
  describes *slot A* as "the main torso/central structure" — the `observe` field flips with
  position. Mitigation #4 (evidence-before-verdict format) can't help; the "evidence" is
  slot-anchored.
- **When the 8B IS swap-consistent, it's right**: 96.2% agreement with Kimi on the 26
  consistent pairs. The evidence term exists but loses to the prior ~86% of the time.
- Practical consequence for the addon: with the 8B backend, `rank_swap_check` would flag ~86%
  of pairs as disagreements and fall back to face-count — VLM ranking effectively disabled.
- FP8-vs-bf16 confound not isolated, but a uniform precision drop shouldn't selectively
  amplify a *position* prior.

### 2026-08-20 correction + LoRA distillation experiment

Controlled both-direction replay of the base 4B on the SAME cloth payloads shows the 4B is
just as biased as the 8B — "8B worse than 4B" was a cross-dataset artifact:

| Model | Swap-consistency (30 held-out pairs) | Slot-A wins |
|---|---|---|
| Qwen3-VL-4B base | 13.3% | 93.3% |
| Qwen3-VL-8B-FP8 (train-set replay, 186 pairs) | 14.0% | 93.0% |

**4B and 8B are equally position-biased (~93% slot-A).** Scale within Qwen3-VL doesn't move
the prior; Kimi's 91.9% consistency comes from training, not size.

**LoRA distillation (Kimi teacher → 4B) works, partially.** Dataset: 171 Kimi-consistent
pairs × both orders = 342 order-balanced examples (141 train pairs / 30 held out), built by
`/mnt/e/GitHub/Qwen3-VL/debias/code/build_debias_dataset.py` from `vlm_dump_kimi_cloth_cmp`. Training: LoRA r=32
(q/k/v/o_proj), 3 epochs, lr 1e-4, bf16, batch 1 × accum 16, images capped at 768×768-equiv,
sdpa (no flash-attn in env), `qwen-vl-finetune/scripts/sft_qwen3_4b_lora_debias.sh` (~1.7 h
on the RTX 5080, 15.8 GB VRAM). Held-out eval (`/mnt/e/GitHub/Qwen3-VL/debias/code/eval_debias_heldout.py`):

| Checkpoint | Swap-consistency | Slot-A | Kimi-agree (consistent) |
|---|---|---|---|
| base | 13.3% | 93.3% | 100% |
| epoch 1 (d18) | **46.7%** | 76.7% | 100% |
| epoch 2 (d36) | 46.7% | 76.7% | 100% |
| epoch 3 (d54) | 46.7% | 76.7% | 100% |

Takeaways:
1. **One epoch triples consistency** (13% → 47%) and cuts the position prior by a third;
   epochs 2-3 add nothing (converged at epoch 1, loss plateaued ~0.87).
2. **When the model escapes position, it matches the teacher 100%** — the distilled signal is
   correct, just not yet strong enough to win every time.
3. Bottleneck is **data, not training**: 282 examples from ONE character. Next levers:
   more characters through the addon+Kimi pipeline; wider LoRA targets (gate/up, merger).
4. Framework patches needed in this env (torch 2.11, no flash-attn): lazy flash_attn import
   in `qwenvl/train/trainer.py`, `attn_implementation="sdpa"` in `train_qwen.py`.
5. vLLM serving of adapters: `--enable-lora --max-lora-rank 32` (default rank cap is 16)
   with `--lora-modules name=path`; base + all checkpoints servable simultaneously.

Env note: peft 0.20 installed into conda `Qwen3VL`; training runs in the same env as vLLM
(transformers 5.14.1 works with the framework after the two patches above).

---

## 4. Mitigations, ranked (when stuck with a small model)

1. **Independent scoring (best).** One call per part, scored against an explicit rubric
   (e.g. 1–10 on structural load / functional role / failure impact); compare numbers offline.
   With only one part in context there is no position to be biased toward.
2. **Permutation-averaged logprob margins.** Don't read the generated verdict — read
   probabilities. Constrain the answer to one token and average across both orders:
   ```
   score(X) = ½ · [ logp("X wins" | X first) + logp("X wins" | X second) ]
   ```
   Averaging cancels the position term, leaving the evidence term. With local offline vLLM:
   append each candidate completion (`... the more important part is A`) to the prompt and score
   it with `prompt_logprobs` — 4 forward passes per decision, no sampling. (Remember
   `VLLM_USE_V2_MODEL_RUNNER=0` under WSL2, per CODEBUDDY.md.)
3. **Ground labels perceptually.** Color-highlight the parts (red vs blue) in every render and
   refer to them **by color**, not letters — color binds to pixels, letters bind to the language
   prior. Keep both descriptions structurally parallel; interleave views A,B,A,B… instead of
   all-A-then-all-B to reduce chunk-level primacy.
4. **Evidence-before-verdict output format.** Require "describe part 1 → describe part 2 → then
   verdict", so the verdict conditions on generated observations. Verdict-first-then-justify is
   the worst structure.
5. **Order-balanced few-shot.** 2–4 example comparisons with the correct answer first half the
   time. Recalibrates the local prior; doesn't beat #1/#2.
6. **Fine-tune it away (recurring production use).** A few hundred comparison examples with
   **order-balanced labels** (each pair in both orders), LoRA SFT via `qwen-vl-finetune`
   (`--lora_enable`). Cancels the position term in the weights.

---

## 5. What does NOT work

- **Temperature / sampling** — samples the same biased distribution; only hides determinism.
- **"Answer without bias" instructions** — prompt injunctions don't move logit-level priors.

---

## 6. Validation hygiene

Keep a small **balanced test set** (~30 pairs; true answer equally often first/second) and track:

- **Swap-consistency**: fraction of pairs whose verdict is invariant under order swap.
- **Accuracy** on the balanced set (50% = the model is only reading the prior).

Any mitigation that doesn't move swap-consistency toward 1.0 isn't working — don't eyeball it.
