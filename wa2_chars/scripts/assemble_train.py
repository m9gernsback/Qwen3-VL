#!/usr/bin/env python3
"""Assemble final training JSON for one character.

Mixture: dialogue windows + fact Q&A (+ optional generic-chat preservation).
Input JSONL files -> single JSON array file (qwen-vl-finetune format).

  python scripts/assemble_train.py --char touma [--generic data/generic_chat.jsonl]
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path):
    if not path or not Path(path).exists():
        return []
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", required=True, choices=["touma", "setsuna"])
    ap.add_argument("--generic", default=None, help="generic-chat JSONL (no persona system)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dialogue = load_jsonl(ROOT / "data" / f"{args.char}_dialogue.jsonl")
    facts = load_jsonl(ROOT / "data" / f"{args.char}_facts.jsonl")
    generic = load_jsonl(args.generic) if args.generic else []

    samples = dialogue + facts + generic
    random.Random(args.seed).shuffle(samples)

    out = ROOT / "data" / f"{args.char}_train.json"
    out.write_text(json.dumps(samples, ensure_ascii=False, indent=1), encoding="utf-8")
    n = len(samples)
    print(f"{args.char}: dialogue={len(dialogue)} facts={len(facts)} generic={len(generic)}")
    print(f"  total={n}  ({100*len(dialogue)//max(n,1)}% / "
          f"{100*len(facts)//max(n,1)}% / {100*len(generic)//max(n,1)}%)")
    print(f"  -> {out}")


if __name__ == "__main__":
    sys.exit(main())
