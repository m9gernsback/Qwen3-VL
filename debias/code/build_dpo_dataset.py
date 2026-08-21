# -*- coding: utf-8 -*-
"""Build the DPO preference dataset for the position-bias debias run.

chosen   = Kimi's reply (the gpt turn of debias/data/train.json — already
           order-balanced and swap-consistent by construction).
rejected = the student model's OWN reply when it disagrees with Kimi (on-policy
           error: realistic observe/reason text, not just a flipped label),
           generated against a running vLLM server and cached as dump files;
           falls back to a label-flipped copy of Kimi's reply when the model
           is already correct on that direction.

Usage:
  # 1) start the server, e.g. base 4B (or d18) per the runbook §5
  # 2) python build_dpo_dataset.py --model Qwen/Qwen3-VL-4B-Instruct
  #    (reruns reuse cached replies in --cache-dir; use --no-gen to only
  #     consume an existing cache)

Output: debias/data/train_dpo.json
  {"image": [3 abs paths],
   "conversations": [{"from": "human", "value": "<prompt>"}],
   "chosen": "<json str>", "rejected": "<json str>", "rejected_source": "model|flip"}
"""
import argparse
import base64
import json
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEBIAS = os.path.dirname(HERE)
TRAIN_JSON = os.path.join(DEBIAS, "data", "train.json")
HELDOUT_PAIRS = os.path.join(DEBIAS, "data", "heldout_pairs.json")
OUT_JSON = os.path.join(DEBIAS, "data", "train_dpo.json")
CACHE_DIR = os.path.join(DEBIAS, "results", "dpo_gen")
TIMEOUT = 300


def png_data_url(path):
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode("ascii")


def query_server(base_url, model, prompt, image_paths):
    """One /chat/completions call, same payload format as replay_swap_test.py."""
    content = [{"type": "text", "text": prompt}]
    for p in image_paths:
        content.append({"type": "image_url", "image_url": {"url": png_data_url(p)}})
    payload = {"model": model,
               "messages": [{"role": "user", "content": content}],
               "temperature": 0.0}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    return result["choices"][0]["message"]["content"]


def parse_letter(text):
    m = re.search(r'"more_important"\s*:\s*"([AB])"', text)
    return m.group(1) if m else None


def canonicalize(raw):
    """Model raw reply -> canonical key-ordered JSON str, or None if unparseable."""
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        reply = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    letter = str(reply.get("more_important", "")).strip().upper()
    if letter not in ("A", "B"):
        return None
    return json.dumps({
        "observe": str(reply.get("observe", "")),
        "more_important": letter,
        "reason": str(reply.get("reason", "")),
    }, ensure_ascii=False)


def flip(chosen):
    reply = json.loads(chosen)
    reply["more_important"] = "B" if reply["more_important"] == "A" else "A"
    return json.dumps(reply, ensure_ascii=False)


def cache_path(cache_dir, a, b):
    return os.path.join(cache_dir, "cmp_%d_vs_%d.txt" % (a, b))


def read_cache(path):
    if not os.path.exists(path):
        return None
    txt = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"raw_reply:\s*(.*?)\s*\n\s*\n\s*winner:", txt, re.S)
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-json", default=TRAIN_JSON)
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--base-url", default="http://127.0.0.1:22002/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct",
                    help="served model id to harvest rejected samples from "
                         "(e.g. the base id, or 'debias' for d18)")
    ap.add_argument("--cache-dir", default=None,
                    help="default: results/dpo_gen/<model id with _ for />")
    ap.add_argument("--no-gen", action="store_true",
                    help="only consume the cache; flip-fallback for cache misses")
    args = ap.parse_args()

    cache_dir = args.cache_dir or os.path.join(
        CACHE_DIR, args.model.replace("/", "_"))
    os.makedirs(cache_dir, exist_ok=True)

    # Guard: never build preferences over held-out pairs.
    held = {frozenset(p[0]) for p in json.load(open(HELDOUT_PAIRS))}

    examples = json.load(open(args.train_json))
    out, stats = [], {"model": 0, "flip": 0, "model_correct_flip": 0,
                      "cache_miss_flip": 0, "skipped_heldout": 0}
    for i, ex in enumerate(examples):
        m = re.search(r"cmp_(\d+)_vs_(\d+)_img0\.png$", ex["image"][0])
        assert m, "unexpected image path: %s" % ex["image"][0]
        a, b = int(m.group(1)), int(m.group(2))
        if frozenset((a, b)) in held:
            stats["skipped_heldout"] += 1
            continue

        prompt = ex["conversations"][0]["value"]
        chosen = ex["conversations"][1]["value"]
        chosen_letter = json.loads(chosen)["more_important"]

        raw = read_cache(cache_path(cache_dir, a, b))
        if raw is None and not args.no_gen:
            raw = query_server(args.base_url, args.model, prompt, ex["image"])
            with open(cache_path(cache_dir, a, b), "w", encoding="utf-8") as fh:
                fh.write("compare: A=part %d  B=part %d\n" % (a, b))
                fh.write("images_sent: %d\n\nraw_reply:\n %s\n\nwinner: part %s\n"
                         % (len(ex["image"]), raw, "?"))
            if (i + 1) % 20 == 0:
                print("  generated %d/%d" % (i + 1, len(examples)), flush=True)

        cand = canonicalize(raw) if raw else None
        if cand and json.loads(cand)["more_important"] != chosen_letter:
            rejected, src = cand, "model"
        else:
            rejected, src = flip(chosen), "flip"
            stats["model_correct_flip" if cand else "cache_miss_flip"] += 1
        stats[src] += 1

        out.append({"image": ex["image"],
                    "conversations": [ex["conversations"][0]],
                    "chosen": chosen, "rejected": rejected,
                    "rejected_source": src})

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote %d preference pairs -> %s" % (len(out), args.out))
    print("rejected source: %s" % stats)
    if stats["flip"] > 0:
        print("note: 'model_correct_flip' examples have synthetic rejected samples "
              "(model already right there); 'cache_miss_flip' had no usable reply.")


if __name__ == "__main__":
    sys.exit(main())
