# -*- coding: utf-8 -*-
"""Build order-balanced LoRA SFT dataset from the Kimi cloth compare dumps.

Teacher: Kimi's replies in /mnt/e/GitHub/Qwen3-VL/debias/images (both slot orders
per pair). Only pairs where Kimi is swap-consistent are used; each pair yields
TWO examples (one per direction) with the same physical winner -> order-balanced
by construction, the exact signal that cancels the position prior.

Split: by PAIR (both directions of a pair go to the same split) —
~30 pairs held out for post-training swap-consistency eval.

Output: /mnt/e/GitHub/Qwen3-VL/debias/data/{train,heldout}.json  (absolute image paths)
"""
import json
import os
import random
import re

DUMP = "/mnt/e/GitHub/Qwen3-VL/debias/images"
OUT = "/mnt/e/GitHub/Qwen3-VL/debias/data"
HELDOUT_PAIRS = 30
SEED = 0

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


def load_call(a, b):
    """Parse one dump file -> (images[3], reply_json_str, letter) or None."""
    txt_path = os.path.join(DUMP, "cmp_%d_vs_%d.txt" % (a, b))
    if not os.path.exists(txt_path):
        return None
    images = []
    for k in range(3):
        p = os.path.join(DUMP, "cmp_%d_vs_%d_img%d.png" % (a, b, k))
        if not os.path.exists(p):
            return None
        images.append(p)
    txt = open(txt_path, encoding="utf-8", errors="replace").read()
    m = re.search(r"raw_reply:\s*(\{.*?\})\s*\n\s*\n\s*winner:", txt, re.S)
    if not m:
        return None
    try:
        reply = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    letter = str(reply.get("more_important", "")).strip().upper()
    if letter not in ("A", "B"):
        return None
    # Re-serialize canonically so the target is strict, key-ordered JSON.
    target = json.dumps({
        "observe": str(reply.get("observe", "")),
        "more_important": letter,
        "reason": str(reply.get("reason", "")),
    }, ensure_ascii=False)
    return images, target, letter


def main():
    random.seed(SEED)
    pairs = {}
    for f in os.listdir(DUMP):
        m = re.match(r"cmp_(\d+)_vs_(\d+)\.txt$", f)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            pairs.setdefault(frozenset((a, b)), []).append((a, b))

    examples_train, examples_held, skipped = [], [], 0
    consistent_pairs = []
    for pair, directions in pairs.items():
        if len(directions) != 2:
            continue
        (a, b), (b2, a2) = directions[0], directions[1]
        c1, c2 = load_call(a, b), load_call(b2, a2)
        if c1 is None or c2 is None:
            skipped += 1
            continue
        w1 = a if c1[2] == "A" else b
        w2 = b2 if c2[2] == "A" else a2
        if w1 != w2:
            skipped += 1
            continue  # teacher not self-consistent on this pair
        consistent_pairs.append(((a, b), c1, c2))

    random.shuffle(consistent_pairs)
    held = consistent_pairs[:HELDOUT_PAIRS]
    train = consistent_pairs[HELDOUT_PAIRS:]

    def to_example(a, b, call):
        images, target, _ = call
        return {
            "image": images,
            "conversations": [
                {"from": "human", "value": "<image>\n<image>\n<image>\n" + COMPARE_PROMPT},
                {"from": "gpt", "value": target},
            ],
        }

    for (a, b), c1, c2 in train:
        examples_train.append(to_example(a, b, c1))
        examples_train.append(to_example(b, a, c2))
    for (a, b), c1, c2 in held:
        examples_held.append(to_example(a, b, c1))
        examples_held.append(to_example(b, a, c2))

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "train.json"), "w", encoding="utf-8") as fh:
        json.dump(examples_train, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "heldout.json"), "w", encoding="utf-8") as fh:
        json.dump(examples_held, fh, ensure_ascii=False, indent=1)
    # Held-out pair list for the eval replay (direction -> images mapping).
    with open(os.path.join(OUT, "heldout_pairs.json"), "w", encoding="utf-8") as fh:
        json.dump([[(a, b)] for (a, b), _, _ in held], fh)

    print("consistent pairs: %d (skipped %d)" % (len(consistent_pairs), skipped))
    print("train: %d pairs / %d examples" % (len(train), len(examples_train)))
    print("heldout: %d pairs / %d examples" % (len(held), len(examples_held)))


if __name__ == "__main__":
    main()
