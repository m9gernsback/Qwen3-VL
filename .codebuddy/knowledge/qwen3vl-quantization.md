# Qwen3-VL Quantization Schemes — What's Available and What Fits on 16 GB

Reference for picking a quantized Qwen3-VL checkpoint for local serving
(WSL2 + RTX 5080 16 GB, conda env `Qwen3VL`, vLLM 0.25.1). Checkpoint availability
verified against the HF `Qwen` org (2026-08). Companion to
`qwen3vl-4b-serving-internals.md` (VRAM/KV-cache accounting) — the budget math there
carries over unchanged; only the weights line shrinks.

---

## 1. What "quantization" changes

Weights are stored at lower precision than bf16 (2 bytes/param). Serving stack
dequantizes (or computes natively) at matmul time.

```
bytes/weight:  bf16 = 2   fp8 = 1   int8 = 1   int4 ≈ 0.5 (+ scales/zero-points overhead)
weights GB   ≈  params × bytes/weight   (4B bf16 = 8.3 GB matches index.json total_size)
```

Two orthogonal axes:
- **Weight-only** (W4A16: int4 weights, bf16 activations) — matmul dequantizes weights on
  the fly. Saves memory, activations stay precise. GPTQ / AWQ / GGUF live here.
- **Weight+activation** (W8A8: fp8 weights AND fp8 matmul inputs) — needs hardware fp8
  tensor cores (sm_89 Ada, sm_90 Hopper, sm_120 Blackwell) to be *faster*, but runs
  (slower) via dequant fallback elsewhere. Qwen's official FP8 lives here.

Rule of thumb: **weight-only int4 → max memory savings; fp8 W8A8 → near-lossless quality
with ~2× memory savings + speed on supported GPUs.**

---

## 2. Scheme taxonomy

| Scheme | Type | Bits | Runtime | Notes |
|---|---|---|---|---|
| **FP8 (block-wise)** | W8A8 | 8 | vLLM, SGLang | Official for every Qwen3-VL size. Fine-grained: one scale per 128×128 weight block (DeepSeek-style), which is why accuracy loss is only ~1–2%. |
| **GGUF (Q2–Q8)** | weight-only | 2–8 | llama.cpp | Official for every size. Per-block scales; k-quants (Q4_K_M etc.) mix precisions per tensor. Needs separate `mmproj` file for the ViT. CPU offload possible. |
| **GPTQ-Int4** | weight-only | 4 | vLLM (Marlin), AutoGPTQ | Calibration-data PTQ, layerwise error minimization. Official for Qwen2-VL era; **none published for Qwen3-VL** — roll your own with llm-compressor. |
| **AWQ** | weight-only | 4 | vLLM (Marlin), AutoAWQ | Activation-aware: protects the ~1% salient weight channels. Same story: official for Qwen2-VL, **not published for Qwen3-VL**. |
| **NVFP4** | W4A4 | 4 | vLLM (sm_120+) | Blackwell-native 4-bit floating point with micro-scaling. Best speed on RTX 5080 in principle, but no official Qwen3-VL NVFP4 checkpoints; self-quantize via llm-compressor. |
| **bitsandbytes NF4** | weight-only | 4 | transformers | QLoRA format. Convenient for transformers backend, not a vLLM serving path. |

Key fact: **for Qwen3-VL the official quantized releases are FP8 and GGUF only.**
No AWQ/GPTQ/INT4 checkpoints from Qwen this generation — if you want INT4 in vLLM you
must quantize yourself (llm-compressor, ~1–2 h calibration on a 8B).

---

## 3. What fits on the RTX 5080 (16 GB)

Budget: `0.85 × 16 GB ≈ 13.6 GB` usable → weights + ~1–2 GB CUDA/activations + KV pool
(see serving-internals doc §5; KV = 144 KiB/token for 4B, scales with L×Hkv×d).

| Checkpoint | Weights | Verdict |
|---|---|---|
| 4B bf16 (current) | 8.3 GB | fits, ~5 GB KV pool |
| **8B-Instruct-FP8** | ~9 GB | **fits — same footprint as 4B bf16, 2× params** |
| 8B-Instruct-GGUF Q4_K_M | ~5 GB | fits trivially, but llama.cpp stack |
| 30B-A3B-Instruct-FP8 | ~31 GB | no |
| 30B-A3B-GGUF Q4_K_M | ~18 GB | full-GPU no; partial CPU offload yes (MoE: 3B active/token keeps it usable) |
| 30B-A3B-GGUF Q3 | ~14 GB | tight full-offload, little KV headroom |
| 32B FP8 / 32B GGUF Q4 | ~33 / ~20 GB | no |
| 235B-A22B anything | ≥120 GB | no |

Sweet spots:
1. **8B FP8 on vLLM** — drop-in for the existing `test_qwen3vl_4b.py` flow; only the
   checkpoint string changes (`test_qwen3vl_8b_fp8.py`). Near-lossless, keeps vLLM
   throughput and the whole qwen-vl-utils preprocessing path.
2. **30B-A3B GGUF on llama.cpp** — only route to >8B on this card. MoE means decode cost
   is ~3B-active even with some expert layers parked on CPU; expect single-digit tok/s
   with partial offload. Different serving stack, different prompt plumbing.

---

## 4. FP8 specifics on this machine (sm_120 Blackwell)

- Official FP8 = **block-wise fp8** (`quant_method: fp8`, `weight_block_size: [128,128]`
  in the checkpoint's config.json). vLLM picks the kernel; on sm_120 it uses the same
  path as Ada/Hopper-class blockwise FP8 (Marlin/cutlass depending on version).
- ViT is typically **left in bf16** in these checkpoints (only the LM is quantized) —
  visual encoder is small and quality-sensitive.
- Instruct vs Thinking are **separate checkpoints with separate weights**
  (`Qwen3-VL-8B-Instruct-FP8` ≠ `Qwen3-VL-8B-Thinking-FP8`); not a runtime toggle.
  Download each variant you want.
- MoE caveat from CODEBUDDY.md (no DeepSpeed ZeRO-3, no load-balancing loss) is a
  *training* constraint — irrelevant to FP8 inference of the dense 8B.

### Verified run: 8B-Instruct-FP8 on the RTX 5080 (2026-08-19, vLLM 0.25.1)

Measured startup lines from `test_qwen3vl_8b_fp8.py`:
```
model loading           10.4 GiB   (fp8 LM + bf16 ViT + buffers)
budget  0.90 × 15.92    14.3 GiB   (WSL/Windows holds ~1.3 GiB → ~14.6 free at startup)
CUDA graphs (estimated)  0.89 GiB  (actual 0.38 GiB — the estimate is what's reserved)
KV cache remaining       0.68–0.71 GiB ≈ 4,928–5,120 tokens
```
Settings that made it fit (`test_qwen3vl_8b_fp8.py`):
- `gpu_memory_utilization=0.90` — 0.85 leaves **zero** KV blocks; 0.92 overshoots free VRAM.
- `max_model_len=4096` — KV pool must exceed this or init fails.
- `enforce_eager=True` — trades decode speed for the ~0.9 GiB CUDA-graph pool; without it
  the KV pool (≈5k tokens) barely clears `max_model_len`. On this card, eager is the
  right default for 8B FP8.
- `HF_HUB_DISABLE_XET=1` for the download — the HF xet CDN transfer died mid-shard
  ("File reconstruction error: CAS Client Error"); plain HTTP resume worked. Keep this
  env var for any large HF download on this connection.

---

## 5. Self-quantization recipe (if INT4-for-vLLM is ever wanted)

```
pip install llm-compressor
# oneshot GPTQ/AWQ-style: calibration set (~512 samples) → W4A16 packed checkpoint
# output loads in vLLM via quantization="gptq_marlin" / "awq_marlin"
```
8B int4 ≈ 4.5 GB weights — would free ~8 GB of KV headroom vs FP8, at a small quality
cost. Only worth the calibration effort if long-context/multiple concurrent requests
become the bottleneck; FP8's ~1–2 % loss beats int4's for single-request quality work
(e.g. the mesh part-comparison runs).
