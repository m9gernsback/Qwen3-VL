# WA2 Character LoRA — Persona Adapters for 冬马和纱 / 小木曾雪菜

Runbook-in-progress for training per-character LoRA adapters so a local model role-plays
WHITE ALBUM 2 characters in Chinese with only a minimal system prompt (`你是冬马和纱。`).
Motivation: long character-card prompts eat context and dilute attention at
`max_model_len ~8192`; LoRA bakes persona into weights and frees the context for
conversation history. Split of concerns: **LoRA carries style/voice/behavior, a short
(~100-300 token) fact card in the system prompt carries hard facts** — a r=64 adapter
at 4B-9B scale will not reliably memorize a biography.

Dual base-model experiment, decided by one shared persona eval:
- **Qwen3-VL-4B-Instruct** (local, `models/Qwen3-VL-4B-Instruct`) — existing
  qwen-vl-finetune path, bf16 LoRA. Reference: `qwen3vl-4b-lora-debias-training.md`.
- **Qwen3.5-9B** (`/mnt/e/GitHub/Qwen3.8/models/Qwen3.5-9B`) — standalone QLoRA script
  (framework does not support this arch; see §4).

Personal local use only: scraped script text is copyrighted fan translation
(澄空学园/SumiSora). `wa2_chars/raw/` and `wa2_chars/data/` are gitignored; never commit
or redistribute.

---

## 0. Pipeline at a glance

```
Zhihu column c_2056818189317755098 (IC/CC/Coda 提取文本, named speakers)   ← MANUAL DROP
GitHub xhyf2666/WhiteAlbum2SpecialCHS   (side stories, 原文/译文, NO speaker names)
        │  wa2_chars/scripts/fetch_sources.py        (github clone ✓; zhihu 403 ✗)
        ▼
wa2_chars/raw/  (gitignored)
        │  wa2_chars/scripts/parse_script.py         (unit-tested on fabricated sample)
        ▼
data/<char>_dialogue.jsonl   system + multi-turn human/gpt, scene-segmented, ≤7000 tok

moegirl wiki (curl OK; WebFetch blocked by local network policy)
        │  distilled by hand → data/facts_{touma,setsuna}.md  (~60 facts each) ✓
        │  wa2_chars/scripts/gen_facts.py  (Kimi K2.6, MOONSHOT_API_KEY — NOT YET RUN)
        ▼
data/<char>_facts.jsonl    4 phrasings/fact, in-character answers, +~10% OOC deflection
        │  mixture ~65% dialogue / ~25% fact-QA / ~10-15% generic chat
        ▼
data/{touma,setsuna}_train.json
        ├─► qwen-vl-finetune LoRA (4B, r=64/α=128, system-role PATCH required, §3)
        └─► wa2_chars/train/train_qlora.py (9B, 4-bit nf4 + PEFT, §4)  ← NOT WRITTEN YET
        ▼
serve: 4B = vllm --enable-lora · 9B = merge + vllm fp8
        ▼
judge_eval.py: 20-30 held-out probes × {base,lora} × {4B,9B}, Kimi-as-judge → pick base
```

---

## 1. Data acquisition (task 7 — Zhihu SOLVED via console snippets, awaiting parse)

- **GitHub** ✓ — 49 `*_mix.txt` side-story scripts fetched (~1.5 MB, Extended Edition
  Special Contents). Format: alternating `原文：`/`译文：` lines; dialogue in `「」` but
  **no speaker attribution** → parse yields context only, 0 gpt turns. Optional later
  lever: Kimi-based speaker-attribution pass to recover ~15k lines.
- **Zhihu** ✓ — anonymous fetch impossible (API/curl 403), solved with the two-snippet
  DevTools-console recipe in `zhihu-column-scraping.md`: enumerate column via list API on
  the www origin, download article bodies same-origin on zhuanlan. Output:
  `wa2_zhihu_column.txt`, articles separated by `===== title =====` lines → drop into
  `wa2_chars/raw/_manual/`. Parser needs a small extension to split those sections.
- Zhihu extraction format (verified via WebFetch analysis): named lines
  `角色名: 「台词」`, narration paragraphs (trailing-comma artifacts), engine markup
  `<F16...>` / `<R base|ruby>` / `<W7>`, asset lines (`B990000.tga`, `bak`, `mv10`,
  year stamps) = scene boundaries.

## 2. Parser design (`wa2_chars/scripts/parse_script.py`) ✓ written + unit-tested

```
raw text ──► events:  ('say', speaker, text) | ('narr', text) | ('scene',)
             alias table: 和纱/冬马/冬馬/かずさ→touma · 雪菜/小木曾→setsuna · 春希→haruki
             markup: <R base|ruby>→base, <F\d+>→inner, <W7>→drop
events   ──► windows: narration → human turn prefixed `春希(独白): `
                      other speakers → human turn `名字: 台词`
                      target-char lines → gpt turns (consecutive merged)
             segment at ('scene',) · hard cap 7000 tok (real tokenizer, 4B tokenizer
             used as proxy) split ONLY at gpt boundaries · drop windows <2 gpt turns
windows  ──► {"conversations": [{"from":"system","value":"你是X。"}, human, gpt, ...]}
```

Unit test (fabricated 10-line script) verified: alias resolution, narration join,
asset-line scene split, min-gpt-turns filter. NOT yet validated on real Zhihu text
(none available yet).

## 3. 4B path: system-role patch (DONE)

`qwenvl/data/data_processor.py::_build_messages` mapped every non-`human` turn to
`assistant` — including `system` — so a system prompt would have received loss. Patch
(adds 3 lines before the role assignment):

```python
if turn["from"] == "system":
    messages.append({"role": "system", "content": [{"type": "text", "text": turn["value"]}]})
    continue
```

Verified safe: the loss-mask loop in `preprocess_qwen_visual` unmasks spans starting at
token id **77091 = literal `'assistant'`** through **151645 = `<|im_end|>`**; system
blocks never contain 77091 → stay masked. (Confirmed by decoding both ids and rendering
a 3-role template.) Datasets registered in `qwenvl/data/__init__.py` as
`wa2_touma` / `wa2_setsuna` → annotation `wa2_chars/data/<char>_train.json` (not yet
assembled).

## 4. 9B path: why the framework can't do it (trainer NOT yet written)

`/mnt/e/GitHub/Qwen3.8/models/Qwen3.5-9B` = `Qwen3_5ForConditionalGeneration`:
hybrid arch, 32 layers, 3:1 Gated-DeltaNet linear-attention : full-attention,
hidden 4096, bf16 ≈ 18-19 GB > 16 GB VRAM.

```
qwen-vl-finetune incompatibilities:
  name routing   "qwen3.5-9b" contains "qwen3" → misroutes to Qwen3VLForConditionalGeneration
  loss masking   hardcoded ids 77091/151645 are Qwen3-VL vocab — 9B vocab_size 248320 differs
  rope2d         get_rope_index_3 is Qwen-VL MRoPE; 9B uses interleaved mrope + partial rotary
  → standalone wa2_chars/train/train_qlora.py instead (HF Trainer + PEFT)
```

Verified env facts (conda `Qwen3VL`): transformers 5.14.1 ✓ supports the arch incl.
**`Qwen3_5ForCausalLM` text-only class** (skip the ViT entirely); vLLM 0.25.1 ✓ lists
`Qwen3_5ForConditionalGeneration` (+ MTP); bitsandbytes 0.50.2 installed ✓; `fla`
(flash-linear-attention) missing — optional speedup. 9B chat template supports system
role but has **no `{% generation %}` markers** → mask assistant spans manually
(`<|im_start|>assistant` … `<|im_end|>` search).

Planned QLoRA config: 4-bit nf4 base (~5.5 GB) + LoRA r=64/α=128/dropout 0.05 on
q/k/v/o_proj (full-attn layers) + linear-attn in/out proj (confirm names at runtime);
grad checkpointing; lr 1e-4 cosine; batch 1 × accum 16; max_len 8192. Serving: merge
adapter on CPU → vLLM fp8 (~10 GB); vLLM native LoRA on hybrid arch unverified —
merge is the fallback. **Smoke-test one training step before full runs** (bnb + hybrid
arch compat is the top untested risk).

## 5. Fact Q&A generation (DONE)

- `data/facts_{touma,setsuna}.md` ✓ ~60 distilled one-line facts each, user-reviewed.
- `gen_facts.py` ✓ run via taiji proxy (key in ~/.bashrc, loaded with
  `eval "$(grep '^export MOONSHOT' ~/.bashrc)"` since non-interactive shells skip
  .bashrc). **Proxy cap: 2 req/min → min_interval=31s throttle in call_api.**
  K2.6 quirk: ~4% of answers come back in Japanese → kana-ratio filter in
  dedup_check.py. Result: touma 260 kept, setsuna 216 kept (+30 OOC each before filter).
- `gen_generic.py` ✓ 96 persona-free chat samples (no system prompt) for
  anti-forgetting. `assemble_train.py` ✓ → touma 468 / setsuna 436 samples
  (by count ~25/55/20 dlg/fact/generic; by loss tokens dialogue dominates ~84%).

## 6. TODO checklist

```
[✓] wa2_chars/ skeleton + .gitignore + sources.yaml
[✓] Zhihu raw text (two-snippet console recipe, zhihu-column-scraping.md)
[✓] parse real Zhihu text: touma 6352 lines→114 windows, setsuna 5039→124
    (extensions: ===== splitting, bare 名字：台词 speakers via known-name registry,
    promo/translator-note/ad-line filters, consecutive gpt-turn merge, alternation=0;
    token cap fixed to split at ANY turn once ≥2 gpt turns + drop oversized → max 7462 tok)
[✓] facts_{touma,setsuna}.md (user reviewed) + gen_facts.py + dedup + assemble
[✓] data_processor.py system patch + dataset registration (4B path)
[✓] train 4B touma (52 min, loss 4.8→~2.5) + 4B setsuna (41 min, ~2.5);
    outputs in qwen-vl-finetune/output/wa2_{touma,setsuna}_lora (+epoch checkpoints)
[✓] serve_4b_lora.sh (port 22003, ids base/touma/setsuna, --max-lora-rank 64) +
    chat_test.py — smoke test: personas clearly on
[ ] judge_eval.py runs: eval_probes.json (17 probes/char: 6 fact/7 style/4 OOC),
    one judge call per probe scores all variants side-by-side → eval_<char>.md
[ ] train_qlora.py (9B) + optional pip install flash-linear-attention
[ ] train: 9B touma (QLoRA smoke first) → 9B setsuna; serve 9B via merge+fp8
[ ] 4-way comparison (base/lora × 4B/9B) → report → pick base model
[ ] (optional) Kimi speaker-attribution pass on GitHub side stories → +15k lines
```

Gotcha carried over from debias run: vLLM `--max-lora-rank` must be ≥ adapter rank
(64 this time, debias needed 32 vs default cap 16). WSL2 serving still needs
`VLLM_USE_V2_MODEL_RUNNER=0`. Output/checkpoint dir names are irrelevant; only
`--model_name_or_path` is string-matched for class routing (keep `qwen3`, no `a`).
