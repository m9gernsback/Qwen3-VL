# Qwen3-VL Interleaved-MRoPE Primer — 3D Position Ids and the Frequency-Spectrum Split

How Qwen3-VL encodes (time, height, width) into rotary position embeddings, read directly from
code: training side in this repo (`qwen-vl-finetune/qwenvl/data/rope2d.py`), inference side in the
installed transformers 5.14.1 (`~/miniconda3/envs/Qwen3VL/lib/python3.12/site-packages/transformers/
models/qwen3_vl/modeling_qwen3_vl.py`). Companion to `qwen3vl-4b-serving-internals.md` (which covers
the attention/KV-cache side of the same forward pass).

MRoPE has TWO halves that live in different files:
```
half 1: build 3 position ids per token (t, h, w)   → rope2d.py  /  get_rope_index
half 2: decide WHICH rotary frequencies each axis   → Qwen3VLTextRotaryEmbedding
        gets to rotate (the "interleaved" trick)       + apply_interleaved_mrope
```

---

## 1. 1D RoPE in 60 seconds

RoPE encodes position by **rotating** pairs of channels in q/k by an angle that grows with position:

```
head_dim d = 128  →  64 channel pairs (2i, 2i+1),  i = 0..63
frequency of pair i:   freq_i = 1 / Θ^(2i/d)        Θ = 5,000,000  (rope_theta)
rotation angle:        θ_i(pos) = pos · freq_i

i = 0   → freq ≈ 1          highest frequency, spins fastest  → fine/local detail
i = 63  → freq ≈ Θ^(-126/128) ≈ 1e-6   lowest frequency, spins slowest → long range
```

- Rotation is applied as `(q_{2i}, q_{2i+1}) · R(θ_i(pos))` per pair; cos/sin tables are
  precomputed from `inv_freq` and the position ids.
- **Relative property:** after rotation, `q_m · k_n` depends only on `m − n` — attention sees
  *distance*, not absolute index. All 3D machinery below preserves this per-axis.
- The spectrum of 64 frequencies is the resource MRoPE allocates across axes. Slot index i IS a
  frequency band — keep that in mind for Section 3.

---

## 2. Half 1 — constructing 3D position ids (`rope2d.py`)

`get_rope_index_3` (`rope2d.py:5-122`, selected for `model_type == "qwen3vl"` in
`data_processor.py:260-265`, called at `:416`) returns `position_ids` of shape **(3, B, S)** —
three rows (t, h, w) per token instead of the usual one.

| Token type | t row | h row | w row |
|---|---|---|---|
| text (`:84`) | `arange(len)` | same (copied) | same (copied) |
| image (`:87-90`) | all **0** | meshgrid row | meshgrid col |
| video frame | frame's t index | meshgrid row | meshgrid col |

```
text:   t = h = w = k  (k-th token)   → degenerates to ordinary 1D RoPE
image:  (0,  r,  c)  over grid (grid_h/2, grid_w/2)   (//2 = spatial_merge_size)
video:  (f,  r,  c)  f = frame index  → temporal axis finally used
```

Key details:
- **Image t ≡ 0 is deliberate** (`:86`): in Qwen3-VL temporal grounding is carried by *text
  timestamps* in the prompt (`<t1> <vision_start> frame <vision_end> <t2> ...`), not by position
  ids — the README's "Text–Timestamp Alignment". Video input is therefore split per frame-group
  first (`:16-18`, `repeat_interleave` by t) so each frame segments like an image.
- Position ids continue **monotonically across segments**: each image/frame/text block starts at
  `max(prev_ids)+1`, so ids never collide and text after an image knows "how far" it came.
- Also returns `mrope_position_deltas = max(pos)+1 − seq_len` (`:100`): at generation time the
  model reverts to 1D ids `seq_len + delta`, which reproduces exactly the next (t,h,w) triple.
- Contrast within the same file: `get_rope_index_25` (Qwen2.5-VL, `:268`) scales t by
  `second_per_grid_t * 2` (absolute-time ids); `get_rope_index_2` (Qwen2-VL) uses raw `0..t−1`.
- Inference twin: `Qwen3VLModel.get_rope_index` (`modeling_qwen3_vl.py:927-1018`) groups tokens by
  `mm_token_type_ids` (text=0/image=1/video=2) via `get_vision_position_ids` (`:875-925`);
  `compute_3d_position_ids` (`:1105-1152`) caches `rope_deltas` for decode.

---

## 3. Half 2 — the "interleaved" frequency→axis assignment

`Qwen3VLTextRotaryEmbedding` (`modeling_qwen3_vl.py:302-390`):
1. Build standard `inv_freq` (64 pairs, `head_dim=128`, `Θ=5e6`) (`:342-351`).
2. `forward` (`:355-373`): batched-matmul `inv_freq` against the **(3, B, S)** position ids →
   `freqs` shape **(3, B, S, 64)** — one full cos/sin spectrum per axis.
3. `apply_interleaved_mrope` (`:375-390`) picks, **per frequency slot**, which axis's spectrum to
   use — start from T everywhere, then overwrite stride-3 slots:

```
slot:   0   1   2   3   4   5  ...  57  58  59  | 60  61  62  63
axis:   T   H   W   T   H   W  ...  T   H   W  |  T   T   T   T
        ◄────────── round-robin T,H,W ─────────►  ◄── T-only ──►
        high frequency ─────────────────────────►  low frequency

counts: T = 24, H = 20, W = 20   ==  mrope_section: [24, 20, 20]  (config.json)
```

- H slots: `slice(1, 3*20, 3)` → 1,4,…,58. W slots: `slice(2, 3*20, 3)` → 2,5,…,59.
- T keeps 0,3,…,57 **plus the entire lowest-frequency tail 60–63**.
- Then the usual `cat((freqs, freqs), dim=-1)` → (B, S, 128) cos/sin tables consumed by
  `rotate_half`-style application in the attention layers.
- In transformers 5.14.1 this path is **hard-coded for `qwen3_vl`** (called unconditionally at
  `:368`); config only supplies the section sizes.

### vs Qwen2-VL — contiguous blocks

`apply_multimodal_rotary_pos_emb` (`modeling_qwen2_vl.py:190-232`): split the channel dim into
`mrope_section`-sized **contiguous chunks**, assign chunk k to axis `k % 3`:

```
Qwen2-VL:   [T T T … T][H H H … H][W W W … W]     contiguous, e.g. [16,24,24]×2
Qwen3-VL:   [T H W T H W … T H W][T T T T]         interleaved + T-only low-freq tail
```

Why interleave ("preserving frequency continuity" per the docstring `:377-378`):
- Under Qwen2-VL each axis is confined to ONE frequency band — e.g. W might own only mid
  frequencies, so horizontal distance has no high-frequency (fine-grained) *and* no
  low-frequency (very long-range) representation.
- Round-robin gives **every axis the full spectrum**: each of t/h/w gets fast-spinning slots
  (fine local detail) and slow ones (long range), which is what enables long-video extrapolation
  and fine h/w discrimination simultaneously.
- The T-only low-frequency tail reserves the longest wavelengths for the temporal axis —
  a dedicated channel for "how far apart are two events in a long video."

Analogy: 1D RoPE already gives one axis a full orchestra of frequencies; interleaved MRoPE
lets all three axes share the orchestra by alternating chairs, instead of giving each axis only
the strings or only the brass.

---

## 4. The vision encoder's private 2D RoPE

Separate from the LLM's 3D scheme — the ViT only needs space, no time:

- `Qwen3VLVisionRotaryEmbedding` (`modeling_qwen3_vl.py:100-111`), built with `head_dim // 2`
  (`:631`): each head's spectrum is **half h-frequencies, half w-frequencies**.
- Position ids from `get_vision_position_ids` (`transformers/vision_utils.py:53-99`): per-image
  h/w meshgrid, reshaped **block-major over 2×2 spatial-merge blocks** (`:90-92`) so that the four
  patches of one merge block get consecutive ids in the right spatial order; repeated t times for
  video. Returns (N, 2).
- Vision forward (`:698-710`): `(N,2) ⊗ inv_freq → (N, 2·d/2)`, then `cat(emb, emb)` → full
  head_dim cos/sin; applied by `apply_rotary_pos_emb_vision` (`:137-148`) with `rotate_half`.

```
LLM text attn:   64 slots, axes T/H/W interleaved     ← 3D, the thing this doc is about
ViT attn:        d/2 slots per axis, [H … H | W … W]  ← plain 2D, no temporal axis
```

So a patch is localized twice: by the ViT's own 2D RoPE inside the vision tower, and again by the
3D ids once its merged token enters the LLM sequence.

---

## 5. Config surface & practical notes

Checkpoint `config.json` (verified locally for `Qwen3-VL-4B-Instruct`):
```
rope_theta:          5,000,000
mrope_section:       [24, 20, 20]     → T/H/W slot counts of the interleave
mrope_interleaved:   true
```
In transformers 5.x these live under `Qwen3VLTextConfig.rope_parameters`
(`configuration_qwen3_vl.py:93`; `mrope_section`/`mrope_interleaved` are exempt from rope
validation via `ignore_keys_at_rope_validation`, `:79`).

- Head_dim must satisfy `3 * section ≤ d/2` bookkeeping: 24+20+20 = 64 = 128/2 ✓.
- Fine-tuning: if you pass packed/flattened sequences, position ids must still be the (3,B,S)
  from `get_rope_index_3` — the collator handles it; don't substitute 1D ids.
- vLLM re-implements the same construction server-side (`vllm/model_executor/models/qwen3_vl.py`);
  the numbers above (θ, sections) come from the checkpoint config, so server and HF agree.
- Debugging tip: a wrong `mrope_position_deltas` shows up as the model instantly losing track of
  *where it was* on the first generated token (positions jump backwards); a wrong interleave
  pattern instead degrades spatial/temporal reasoning diffusely while short-text behavior
  stays normal — text exercises all three rows identically, so it can't detect an axis mix-up.

---

## 6. One-paragraph summary

Qwen3-VL gives every token three positions — (t, h, w) — built in `rope2d.py::get_rope_index_3`
(text: all three equal; image: t=0 plus h/w grid; video: per-frame t), then computes three full
RoPE spectra and **interleaves** them across the 64 frequency slots in round-robin order
(T,H,W,T,H,W,…, with the lowest 4 slots reserved for T) inside
`apply_interleaved_mrope`. Versus Qwen2-VL's contiguous blocks, each axis now spans the whole
frequency spectrum — fine local detail and long-range extrapolation on every axis — and the
temporal axis gets a dedicated low-frequency channel for long-video modeling. The ViT keeps its
own simpler 2D (h,w) RoPE. "Interleaved-MRoPE" = this frequency-spectrum round-robin; it is the
position-encoding third of the architecture upgrades, alongside DeepStack and Text–Timestamp
Alignment.
