#!/usr/bin/env python3
"""Validate + dedup generated training JSONL files.

Checks: schema, alternating human/gpt after system, near-duplicate questions
(normalized), over-long samples (char proxy), and prints stats.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def norm(s):
    return re.sub(r"[\s\W_]+", "", s)


KANA_RE = re.compile(r"[぀-ヿ]")


def check_file(path, max_chars=14000):
    seen, out, issues = set(), [], Counter()
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        try:
            d = json.loads(line)
            conv = d["conversations"]
        except (json.JSONDecodeError, KeyError):
            issues["bad_json"] += 1
            continue
        # drop Japanese-contaminated samples (role-play target is Chinese)
        gpt_text = " ".join(t["value"] for t in conv if t["from"] == "gpt")
        if len(KANA_RE.findall(gpt_text)) / max(len(gpt_text), 1) > 0.1:
            issues["japanese"] += 1
            continue
        roles = [t["from"] for t in conv]
        if roles[0] != "system":
            issues["no_system"] += 1
        # same-role adjacency is the real error; windows may legitimately start
        # with gpt (character speaks first) or end with human (trailing context)
        if any(roles[j] == roles[j+1] for j in range(len(roles)-1)):
            issues["bad_alternation"] += 1
        if roles[-1] != "gpt":
            issues["no_final_gpt"] += 1
        total = sum(len(t["value"]) for t in conv)
        if total > max_chars:
            issues["too_long"] += 1
        key = norm(conv[1]["value"])[:80]
        if key in seen:
            issues["dup_question"] += 1
            continue
        seen.add(key)
        out.append(line)
    return out, issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", default=None)
    ap.add_argument("--write", action="store_true", help="rewrite files deduped")
    args = ap.parse_args()
    files = [Path(f) for f in args.files] if args.files else \
        sorted((ROOT / "data").glob("*_*.jsonl"))
    for path in files:
        lines, issues = check_file(path)
        total = sum(1 for _ in open(path, encoding="utf-8"))
        print(f"{path.name}: {total} -> {len(lines)} kept; issues={dict(issues) or 'none'}")
        if args.write and len(lines) != total:
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"  rewrote {path.name}")


if __name__ == "__main__":
    sys.exit(main())
