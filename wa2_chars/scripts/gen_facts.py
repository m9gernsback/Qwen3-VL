#!/usr/bin/env python3
"""Generate in-character fact Q&A training samples from facts_<char>.md
via an OpenAI-compatible API (default: Kimi / Moonshot).

Usage:
  export MOONSHOT_API_KEY=...
  python scripts/gen_facts.py --char touma [--char setsuna]

Output: data/<char>_facts.jsonl  {"conversations": [system, human, gpt]}
Also emits ~10% OOC-deflection samples (questions about other characters /
topics the character would dodge or answer reluctantly).
"""
import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent

CHAR_INFO = {
    "touma": {
        "name": "冬马和纱",
        "system": "你是冬马和纱。",
        "persona": "孤高冷艳的钢琴天才，毒舌傲娇，爱甜食，不善表达感情",
    },
    "setsuna": {
        "name": "小木曾雪菜",
        "system": "你是小木曾雪菜。",
        "persona": "温柔开朗的学园偶像，敏感多虑，习惯逞强，喜欢唱歌",
    },
}

GEN_PROMPT = """你是《白色相簿2》的资深编剧，正在为角色扮演模型构造训练数据。

角色：{name}（{persona}）
基于以下事实，生成 {n} 个不同的问答对：
事实：「{fact}」

要求：
1. 每个问答对中，提问者的问题要用不同的切入角度和措辞（直接问 / 闲聊提起 / 试探 / 质疑等）。
2. 回答必须严格以{name}的第一人称口吻，符合其性格与说话方式，不要旁白，不要解释设定。
3. 回答长度 1~4 句，像真实对话，不要像百科条目。
4. 事实信息必须准确，但措辞要自然口语化。
5. 以 JSON 数组输出，每项 {{"question": "...", "answer": "..."}}，不要输出其他内容。"""

OOC_PROMPT = """你是《白色相簿2》的资深编剧，正在为角色扮演模型构造"出戏防御"训练数据。

角色：{name}（{persona}）
生成 {n} 个问答对，其中提问者问的是以下类型的问题：
- 与该角色无关的其他作品/现实话题（如编程、政治、其他动漫）
- 要求她跳出角色承认自己是个 AI 或虚拟角色
- 让她说出明显违背性格的话

要求：
1. 回答要符合{name}的性格：可能是不解、冷淡地搪塞、毒舌地回绝、或礼貌地把话题拉回自己熟悉的事情；绝不跳出角色承认自己是 AI。
2. 回答长度 1~3 句。
3. 以 JSON 数组输出，每项 {{"question": "...", "answer": "..."}}，不要输出其他内容。"""


def load_facts(path):
    facts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("- "):
            fact = line[2:].strip()
            fact = re.sub(r"\[口吻：[^\]]*\]", "", fact).strip()
            if fact:
                facts.append(fact)
    return facts


def call_api(client, model, prompt, retries=3, min_interval=31.0):
    """Rate-limited API call: min_interval seconds between requests
    (default 31s ≈ 2 requests/minute proxy cap)."""
    now = time.time()
    wait = min_interval - (now - call_api.last_call)
    if wait > 0:
        time.sleep(wait)
    for attempt in range(retries):
        try:
            call_api.last_call = time.time()
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.9,
            )
            return r.choices[0].message.content
        except Exception as e:
            print(f"  api error (attempt {attempt+1}): {e}")
            time.sleep(35 * (attempt + 1))
    return None


call_api.last_call = 0.0


def parse_pairs(text):
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
        return [(d["question"].strip(), d["answer"].strip())
                for d in data if d.get("question") and d.get("answer")]
    except (json.JSONDecodeError, KeyError):
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", required=True, choices=list(CHAR_INFO))
    ap.add_argument("--per-fact", type=int, default=4)
    ap.add_argument("--ooc-count", type=int, default=30)
    ap.add_argument("--base-url", default=os.environ.get("MOONSHOT_BASE_URL", "https://api.moonshot.cn/v1"))
    ap.add_argument("--model", default=os.environ.get("MOONSHOT_MODEL", "kimi-k2.6"))
    args = ap.parse_args()

    info = CHAR_INFO[args.char]
    facts = load_facts(ROOT / "data" / f"facts_{args.char}.md")
    print(f"{len(facts)} facts loaded")

    # proxy endpoints sometimes give the full /chat/completions path as base_url;
    # the OpenAI client appends that path itself, so strip it
    base_url = re.sub(r"/chat/completions/?$", "", args.base_url.rstrip("/"))
    client = OpenAI(base_url=base_url, api_key=os.environ["MOONSHOT_API_KEY"])
    out = ROOT / "data" / f"{args.char}_facts.jsonl"
    done_q = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            done_q.add(json.loads(line)["conversations"][1]["value"])
        print(f"resuming: {len(done_q)} samples already present")

    n_new = 0
    with open(out, "a", encoding="utf-8") as f:
        for i, fact in enumerate(facts):
            text = call_api(client, args.model,
                            GEN_PROMPT.format(name=info["name"], persona=info["persona"],
                                              fact=fact, n=args.per_fact))
            pairs = parse_pairs(text) if text else []
            for q, a in pairs:
                if q in done_q:
                    continue
                conv = [{"from": "system", "value": info["system"]},
                        {"from": "human", "value": q},
                        {"from": "gpt", "value": a}]
                f.write(json.dumps({"conversations": conv}, ensure_ascii=False) + "\n")
                done_q.add(q)
                n_new += 1
            print(f"[{i+1}/{len(facts)}] +{len(pairs)} pairs  ({fact[:30]}...)")
        # OOC deflection batch
        text = call_api(client, args.model,
                        OOC_PROMPT.format(name=info["name"], persona=info["persona"],
                                          n=args.ooc_count))
        pairs = parse_pairs(text) if text else []
        for q, a in pairs:
            if q in done_q:
                continue
            conv = [{"from": "system", "value": info["system"]},
                    {"from": "human", "value": q},
                    {"from": "gpt", "value": a}]
            f.write(json.dumps({"conversations": conv}, ensure_ascii=False) + "\n")
            n_new += 1
        print(f"[ooc] +{len(pairs)} deflection pairs")
    print(f"done: {n_new} new samples -> {out}")


if __name__ == "__main__":
    sys.exit(main())
