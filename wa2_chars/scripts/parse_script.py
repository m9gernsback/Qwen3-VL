#!/usr/bin/env python3
"""Parse raw WA2 script text into per-character multi-turn conversations JSONL.

Two input formats:
  - Zhihu extraction (raw/zhihu/*.txt, raw/_manual/*.txt):
      named dialogue lines `角色名: 「台词」` + first-person (Haruki) narration,
      with engine markup artifacts (<F16..>, <R base|ruby>, <W7>, asset names).
  - GitHub mix files (raw/github/**/scripts/*_mix.txt):
      原文/译文 pairs; 译文 only; dialogue `「...」` has NO speaker name
      -> context-only (never becomes a gpt turn).

Output: data/<char>_dialogue.jsonl, one sample per line:
  {"conversations": [{"from": "system", ...}, {"from": "human"/"gpt", ...}]}
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_TOKENS = 7000          # hard cap per sample (model_max_length 8192)
MIN_GPT_TURNS = 2          # drop windows with fewer target-character turns

ALIASES = {
    "touma": ["冬马和纱", "冬马", "和纱", "冬馬和紗", "冬馬", "かずさ"],
    "setsuna": ["小木曾雪菜", "小木曽雪菜", "小木曾", "小木曽", "雪菜", "せつな"],
    "haruki": ["北原春希", "北原", "春希"],
}
CANON = {"touma": "冬马和纱", "setsuna": "小木曾雪菜", "haruki": "春希"}
SYSTEM_PROMPT = {
    "touma": "你是冬马和纱。",
    "setsuna": "你是小木曾雪菜。",
}

SPEAKER_RE = re.compile(r"^([^:「」\s]{1,10})\s*[:：]\s*「(.*)」\s*$")
BARE_SPEAKER_RE = re.compile(r"^([^:「」\s：]{1,10})：(.+)$")   # 名字：台词 (no 「」)
SECTION_RE = re.compile(r"^===== .+ =====$")
URL_RE = re.compile(r"^https?://")
PROMO_RE = re.compile(r"^(群宣|群号|QQ群|翻译[:：]|译者|注[:：]|校对)")
RUBY_RE = re.compile(r"<R([^|<>]*)\|([^<>]*)>")
TAG_RE = re.compile(r"</?[A-Za-z]\d*>")
EMPH_RE = re.compile(r"<F\d+([^<>]*)>")
ASSET_RE = re.compile(
    r"^(?:[\w\-]+\.(?:tga|AMP|amp|png|jpg|jpeg|grp|osd)|bak|mv\d+|CATCH\d*|\d{4})$")

def canonical_speaker(name):
    name = name.strip()
    for canon, aliases in ALIASES.items():
        if name in aliases:
            return canon
    return name  # keep as-is (e.g. 武也, 千晶)


def clean_text(t):
    t = RUBY_RE.sub(r"\1", t)          # <R base|ruby> -> base
    t = EMPH_RE.sub(r"\1", t)          # <F16 text> -> text
    t = TAG_RE.sub("", t)              # <W7> etc.
    return t.strip(" 「」\n")


def _split_sections(lines):
    """Split a combined column dump on '===== title =====' lines; drop the
    title line itself and the URL line that follows it. Files without section
    markers pass through as a single section."""
    sections, cur = [], []
    for line in lines:
        if SECTION_RE.match(line):
            if cur:
                sections.append(cur)
            cur = []
        elif URL_RE.match(line) and not cur:
            continue  # URL directly after a section header
        else:
            cur.append(line)
    if cur:
        sections.append(cur)
    return sections


def parse_zhihu(path):
    """Yield events: ('say', speaker, text) | ('narr', text) | ('scene',)."""
    raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    sections = _split_sections(raw_lines)

    # Pass 1: register speaker names seen in the canonical 「」 format, so the
    # bare `名字：台词` variant only triggers on known names (limits false
    # positives on narration containing colons).
    known = set()
    for canon, aliases in ALIASES.items():
        known.update(aliases)
    for line in raw_lines:
        m = SPEAKER_RE.match(line.strip())
        if m:
            known.add(m.group(1).strip())

    pending_narr = []

    def flush():
        if pending_narr:
            text = "".join(pending_narr)
            pending_narr.clear()
            text = clean_text(text)
            if text:
                return ("narr", text)
        return None

    for section in sections:
        ev = flush()
        if ev:
            yield ev
        yield ("scene",)  # article boundary = scene boundary
        for raw in section:
            line = raw.strip()
            if not line:
                ev = flush()
                if ev:
                    yield ev
                continue
            if PROMO_RE.match(line):
                continue
            if ASSET_RE.match(line):
                ev = flush()
                if ev:
                    yield ev
                yield ("scene",)
                continue
            m = SPEAKER_RE.match(line)
            if m:
                ev = flush()
                if ev:
                    yield ev
                text = clean_text(m.group(2))
                if text:
                    yield ("say", canonical_speaker(m.group(1)), text)
                continue
            mb = BARE_SPEAKER_RE.match(line)
            if mb and mb.group(1).strip() in known:
                text = clean_text(mb.group(2))
                # skip misattributed title/ad lines (e.g. "WHITE ALBUM 2 SPECIAL
                # ENCORE …(开头语&广告)"): mostly-ASCII or ad-marked
                ascii_ratio = sum(c.isascii() for c in text) / max(len(text), 1)
                if text and "广告" not in text and ascii_ratio < 0.5:
                    ev = flush()
                    if ev:
                        yield ev
                    yield ("say", canonical_speaker(mb.group(1)), text)
                continue
            else:
                pending_narr.append(line)
    ev = flush()
    if ev:
        yield ev


def parse_github_mix(path):
    """译文 lines only; dialogue unattributed -> ('say', None, text)."""
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if line.startswith("译文："):
            t = clean_text(line[3:])
            if not t:
                continue
            if t.startswith("「") and t.endswith("「") or ("「" in line and "」" in line):
                yield ("say", None, t.strip("「」"))
            else:
                yield ("narr", t)


def build_windows(events, target):
    """Events -> conversation windows. Narration is Haruki first-person."""
    windows, cur, gpt_turns = [], [], 0

    def close():
        nonlocal cur, gpt_turns
        if gpt_turns >= MIN_GPT_TURNS and cur:
            windows.append(cur)
        cur, gpt_turns = [], 0

    def toks(turns):
        return sum(len(t[1]) for t in turns)  # char proxy; refined by caller

    for ev in events:
        if ev[0] == "scene":
            close()
            continue
        if ev[0] == "say" and ev[1] == target:
            if cur and cur[-1][0] == "gpt":
                cur[-1] = ("gpt", cur[-1][1] + "\n" + ev[2])  # merge consecutive lines
            else:
                cur.append(("gpt", ev[2]))
            gpt_turns += 1
        else:
            text = f"春希(独白): {ev[1]}" if ev[0] == "narr" \
                else (f"{CANON.get(ev[1], ev[1] or '？？')}: {ev[2]}")
            if cur and cur[-1][0] == "human":
                cur[-1] = ("human", cur[-1][1] + "\n" + text)
            else:
                cur.append(("human", text))
        if toks(cur) > MAX_TOKENS * 2:  # char-proxy safety; real cap applied later
            close()
    close()
    return windows


def enforce_token_cap(windows, tokenizer):
    """Split windows over MAX_TOKENS (real tokens). A window closes once it has
    >= MIN_GPT_TURNS gpt turns and the next turn would exceed the cap; the next
    turn starts a new window. Windows still over cap afterwards (a single
    oversized merged turn) are dropped."""
    def count(turns):
        return sum(len(tokenizer(t, add_special_tokens=False).input_ids)
                   for _, t in turns)

    out = []
    for turns in windows:
        counts = [len(tokenizer(t, add_special_tokens=False).input_ids)
                  for _, t in turns]
        cur, cur_turns, total = [], 0, 0
        for (role, text), n in zip(turns, counts):
            if total + n > MAX_TOKENS and cur_turns >= MIN_GPT_TURNS:
                out.append(cur)
                cur, cur_turns, total = [], 0, 0
            cur.append((role, text))
            total += n
            if role == "gpt":
                cur_turns += 1
        if cur_turns >= MIN_GPT_TURNS:
            out.append(cur)
    return [w for w in out if count(w) <= MAX_TOKENS + 500]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="/mnt/e/GitHub/Qwen3-VL/models/Qwen3-VL-4B-Instruct")
    ap.add_argument("--dump-samples", type=int, default=0, help="print N samples per char")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    sources = []
    for pat, parser in [("raw/zhihu/*.txt", parse_zhihu),
                        ("raw/_manual/*.txt", parse_zhihu),
                        ("raw/github/**/scripts/*_mix.txt", parse_github_mix)]:
        for p in sorted(ROOT.glob(pat)):
            if any(".git_clone" in part for part in p.parts):
                continue
            sources.append((p, parser))
    print(f"{len(sources)} source files")
    for p, _ in sources:
        print(f"  {p.relative_to(ROOT)}")

    (ROOT / "data").mkdir(exist_ok=True)
    for target in ("touma", "setsuna"):
        all_windows, stats = [], Counter()
        for p, parser in sources:
            evs = list(parser(p))
            stats["events"] += len(evs)
            stats[f"say_{target}"] += sum(1 for e in evs if e[0] == "say" and e[1] == target)
            all_windows.extend(build_windows(evs, target))
        before = len(all_windows)
        all_windows = enforce_token_cap(all_windows, tok)
        out = ROOT / "data" / f"{target}_dialogue.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for turns in all_windows:
                conv = [{"from": "system", "value": SYSTEM_PROMPT[target]}]
                conv += [{"from": r, "value": t} for r, t in turns]
                f.write(json.dumps({"conversations": conv}, ensure_ascii=False) + "\n")
        print(f"\n[{target}] events={stats['events']} target_lines={stats[f'say_{target}']} "
              f"windows={before}->{len(all_windows)} -> {out}")
        if args.dump_samples:
            for turns in all_windows[:args.dump_samples]:
                print("=" * 60)
                for r, t in turns:
                    print(f"[{r}] {t[:200]}")

if __name__ == "__main__":
    sys.exit(main())
