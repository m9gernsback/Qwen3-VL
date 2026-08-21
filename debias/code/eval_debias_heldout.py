# -*- coding: utf-8 -*-
"""Held-out swap-consistency eval for the debias LoRA adapter(s).

Replays the 30 held-out pairs (never seen in training) in BOTH slot orders
against a vLLM server, for each served model id. Reports per model:
  - swap-consistency (both orders name the same physical part)
  - slot-A win rate (~50% = position-neutral)
  - agreement with Kimi's physical winners

Expects the server on 127.0.0.1:22002 with model ids:
  base 4B = "Qwen/Qwen3-VL-4B-Instruct", adapters = d18/d36/d54
"""
import json
import os
import sys
import time

sys.path.insert(0, "/mnt/e/GitHub/Qwen3-VL/debias/code")
import replay_swap_test as R

DUMP = "/mnt/e/GitHub/Qwen3-VL/debias/images"
OUT = "/mnt/e/GitHub/Qwen3-VL/debias/results/heldout_eval"
MODELS = ["Qwen/Qwen3-VL-4B-Instruct", "d18", "d36", "d54"]


def kimi_winners():
    winners = {}
    for f in os.listdir(DUMP):
        if f.endswith(".txt"):
            r = R.load_dump_winner(os.path.join(DUMP, f))
            if r:
                winners[(r[0], r[1])] = r[3]
    return winners


def run_model(model, pairs, kimi_w):
    R.MODEL = model
    out_dir = os.path.join(OUT, model.replace("/", "_"))
    os.makedirs(out_dir, exist_ok=True)
    results = []
    for (a, b) in pairs:
        r1 = R.replay_call(DUMP, a, b, out_dir)
        r2 = R.replay_call(DUMP, b, a, out_dir)
        if r1 is None or r2 is None:
            continue
        results.append((a, b, r1[1], r2[1]))
    n = len(results)
    cons = [r for r in results if r[2] == r[3] and r[2] is not None]
    agree = sum(1 for r in cons if r[2] == kimi_w.get((r[0], r[1])))
    slotA = sum((r[2] == r[0]) + (r[3] == r[1]) for r in results)
    return {
        "pairs": n,
        "consistency": 100.0 * len(cons) / max(n, 1),
        "kimi_agree": 100.0 * agree / max(len(cons), 1),
        "slot_a": 100.0 * slotA / max(2 * n, 1),
    }


def main():
    pairs = [tuple(p[0]) for p in json.load(open("/mnt/e/GitHub/Qwen3-VL/debias/data/heldout_pairs.json"))]
    kimi_w = kimi_winners()
    print("held-out pairs: %d" % len(pairs))
    summary_path = os.path.join(OUT, "summary.json")
    summary = {}
    if os.path.exists(summary_path):
        summary = json.load(open(summary_path))
    for model in (sys.argv[1:] or MODELS):
        t0 = time.time()
        try:
            s = run_model(model, pairs, kimi_w)
        except Exception as exc:
            print("%-30s FAILED: %s" % (model, str(exc)[:200]))
            continue
        summary[model] = s
        print("%-30s consistency %5.1f%%  slot-A %5.1f%%  kimi-agree %5.1f%%  (%.1f min)" % (
            model, s["consistency"], s["slot_a"], s["kimi_agree"], (time.time() - t0) / 60))
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)

if __name__ == "__main__":
    main()
