# -*- coding: utf-8 -*-
"""Replay the AutoLOD VLM compare dumps against a new backend (8B FP8 server).

Reproduces the exact _COMPARE_PROMPT and request format of
character_lod_tool/core/vlm_classifier.py (OpenAI /chat/completions, temp 0,
images as PNG data URLs, in dumped order).

Datasets:
  A) vlm_dump_kimi_cloth_cmp — 186 pairs with BOTH slot orders dumped.
     Main swap test: swap-consistency + agreement with Kimi's physical winners.
  B) vlm_dump_cmp — 171 single-direction 4B calls. Fidelity check: agreement
     with the 4B winners on identical payloads + slot-A win rate.

Results written to /mnt/e/GitHub/Qwen3-VL/debias/results/swap_replay_8b/ (same dump format) + summary.
"""
import base64
import json
import os
import re
import sys
import time
import urllib.request

BASE_URL = "http://127.0.0.1:22002/v1"
MODEL = "Qwen/Qwen3-VL-8B-Instruct-FP8"
OUT_DIR = "/mnt/e/GitHub/Qwen3-VL/debias/results/swap_replay_8b"
TIMEOUT = 300

# Exact copy of _COMPARE_PROMPT from vlm_classifier.py:210
COMPARE_PROMPT = (
    "You are a 3D asset analyst helping a game LOD (level-of-detail) pipeline.\n"
    "You are comparing TWO connected parts (A and B) of the same game character mesh.\n"
    "The FIRST image shows the whole character with part A tinted BRIGHT RED-ORANGE "
    "and part B tinted BRIGHT CYAN, so you can see where each sits on the body.\n"
    "The SECOND image is part A alone from several angles (tiled grid).\n"
    "The THIRD image is part B alone from several angles (tiled grid).\n\n"
    "Question: which part is MORE visually important to the character's overall "
    "silhouette / hero read? Consider size, prominence, and how much it defines the "
    "character's shape — not surface detail. Answer 'A' or 'B'.\n\n"
    "Reply with STRICT JSON ONLY — no prose, no markdown fences. Exactly these keys:\n"
    '{"observe": "<one sentence comparing the two parts>", '
    '"more_important": "A|B", '
    '"reason": "<short justification>"}'
)


def png_data_url(path):
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode("ascii")


def query(prompt, image_paths):
    content = [{"type": "text", "text": prompt}]
    for p in image_paths:
        content.append({"type": "image_url", "image_url": {"url": png_data_url(p)}})
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        BASE_URL + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    return result["choices"][0]["message"]["content"]


def parse_letter(raw_text):
    m = re.search(r'"more_important"\s*:\s*"([AB])"', raw_text)
    return m.group(1) if m else None


def load_dump_winner(txt_path):
    """(slot_a, slot_b, letter, physical_winner) from an existing dump file."""
    txt = open(txt_path, encoding="utf-8", errors="replace").read()
    m = re.search(r"compare: A=part (\d+)\s+B=part (\d+)", txt)
    l = re.search(r'"more_important"\s*:\s*"([AB])"', txt)
    if not (m and l):
        return None
    a, b, letter = int(m.group(1)), int(m.group(2)), l.group(1)
    return a, b, letter, (a if letter == "A" else b)


def call_images(dump_dir, a, b):
    paths = []
    for k in range(3):
        p = os.path.join(dump_dir, "cmp_%d_vs_%d_img%d.png" % (a, b, k))
        if not os.path.exists(p):
            return None
        paths.append(p)
    return paths


def replay_call(dump_dir, a, b, out_dir):
    """Replay one dumped call against the server. Returns (letter, winner, raw)."""
    images = call_images(dump_dir, a, b)
    if images is None:
        return None
    raw = query(COMPARE_PROMPT, images)
    letter = parse_letter(raw)
    winner = (a if letter == "A" else b) if letter else None
    with open(os.path.join(out_dir, "cmp_%d_vs_%d.txt" % (a, b)), "w", encoding="utf-8") as fh:
        fh.write("compare: A=part %d  B=part %d\n" % (a, b))
        fh.write("images_sent: %d\n\nraw_reply:\n %s\n\nwinner: part %s\n" % (len(images), raw, winner))
    return letter, winner, raw


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- Dataset A: bidirectional kimi cloth pairs = the swap test ----
    if only in ("all", "swap"):
        d = "/mnt/e/GitHub/Qwen3-VL/debias/images"
        calls = {}
        for f in os.listdir(d):
            if f.endswith(".txt"):
                r = load_dump_winner(os.path.join(d, f))
                if r:
                    calls[(r[0], r[1])] = r[3]  # kimi physical winner
        pairs = [(a, b) for (a, b) in calls if (b, a) in calls and a < b]
        pairs.sort()
        print("swap test: %d bidirectional pairs" % len(pairs))
        results = []  # (a, b, winner_fwd, winner_rev, kimi_agree)
        t0 = time.time()
        for i, (a, b) in enumerate(pairs):
            r1 = replay_call(d, a, b, OUT_DIR)
            r2 = replay_call(d, b, a, OUT_DIR)
            if r1 is None or r2 is None:
                print("  skip %d vs %d (missing images)" % (a, b))
                continue
            w1, w2 = r1[1], r2[1]
            kimi_w = calls[(a, b)]
            results.append((a, b, w1, w2, kimi_w))
            if (i + 1) % 10 == 0:
                cons = sum(1 for r in results if r[2] == r[3] and r[2] is not None)
                print("  %d/%d pairs, %.1f min, swap-consistent so far: %d/%d" % (
                    i + 1, len(pairs), (time.time() - t0) / 60, cons, len(results)))
        n = len(results)
        cons = sum(1 for r in results if r[2] == r[3] and r[2] is not None)
        agree = sum(1 for r in results if r[2] == r[3] == r[4])
        slotA = 0
        nletters = 0
        for (a, b, w1, w2, _) in results:
            for (w, s) in ((w1, a), (w2, b)):
                if w is not None:
                    nletters += 1
                    if w == s:
                        slotA += 1
        print("\n== 8B FP8 swap test (cloth, %d pairs) ==" % n)
        print("swap-consistency: %d/%d = %.1f%%   (Kimi was 91.9%%)" % (cons, n, 100.0 * cons / max(n, 1)))
        print("agreement with Kimi winners (consistent pairs): %d/%d = %.1f%%" % (
            agree, cons, 100.0 * agree / max(cons, 1)))
        print("slot-A win rate: %d/%d = %.1f%%" % (slotA, nletters, 100.0 * slotA / max(nletters, 1)))
        with open(os.path.join(OUT_DIR, "summary_swap.json"), "w") as fh:
            json.dump({"pairs": n, "consistent": cons, "kimi_agree": agree,
                       "slot_a_wins": slotA, "calls": nletters,
                       "results": results}, fh, indent=1)

    # ---- Dataset B: 4B forward calls, agreement on identical payloads ----
    if only in ("all", "fwd"):
        d = "/mnt/c/tmp/vlm_dump_cmp"
        calls = {}
        for f in os.listdir(d):
            if f.endswith(".txt"):
                r = load_dump_winner(os.path.join(d, f))
                if r:
                    calls[(r[0], r[1])] = r[3]  # 4b physical winner
        keys = sorted(calls)
        print("\nforward replay: %d 4B calls" % len(keys))
        agree = slotA = done = 0
        t0 = time.time()
        for i, (a, b) in enumerate(keys):
            out = os.path.join(OUT_DIR, "fwd_%d_vs_%d.txt" % (a, b))
            if os.path.exists(out):
                r = load_dump_winner(out)
                w = r[3] if r else None
            else:
                r1 = replay_call(d, a, b, OUT_DIR)
                if r1 is None:
                    continue
                os.rename(os.path.join(OUT_DIR, "cmp_%d_vs_%d.txt" % (a, b)), out)
                w = r1[1]
            if w is None:
                continue
            done += 1
            slotA += (w == a)
            agree += (w == calls[(a, b)])
            if (i + 1) % 20 == 0:
                print("  %d/%d, %.1f min" % (i + 1, len(keys), (time.time() - t0) / 60))
        print("\n== 8B FP8 on 4B payloads (%d calls) ==" % done)
        print("agreement with 4B winners: %d/%d = %.1f%%" % (agree, done, 100.0 * agree / max(done, 1)))
        print("slot-A win rate: %d/%d = %.1f%%  (4B was 55.0%%)" % (slotA, done, 100.0 * slotA / max(done, 1)))
        with open(os.path.join(OUT_DIR, "summary_fwd.json"), "w") as fh:
            json.dump({"calls": done, "agree_4b": agree, "slot_a_wins": slotA}, fh, indent=1)


if __name__ == "__main__":
    main()
