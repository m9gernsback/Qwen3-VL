#!/usr/bin/env python3
"""Generate generic Chinese daily-chat Q&A (NO persona system prompt) to
preserve general assistant behavior during persona LoRA. Small batch by design.

  python scripts/gen_generic.py --calls 8 --per-call 12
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

TOPICS = ["天气与出行", "美食推荐", "学习问题", "工作压力", "电影音乐闲聊", "运动健康",
          "科技产品", "旅行计划", "节日安排", "宠物", "读书", "生活小常识"]

PROMPT = """生成 {n} 个中文日常闲聊问答对，话题：{topic}。
要求：
1. 问题是普通用户随手会问的短句，口语化，各不相同。
2. 回答是一个友善的 AI 助手的正常回答，简洁自然，1~3 句，没有任何角色扮演口吻。
3. 以 JSON 数组输出，每项 {{"question": "...", "answer": "..."}}，不要输出其他内容。"""

_last_call = 0.0


def call_api(client, model, prompt, min_interval=31.0):
    global _last_call
    wait = min_interval - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.time()
    r = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}], temperature=1.0)
    return r.choices[0].message.content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=8)
    ap.add_argument("--per-call", type=int, default=12)
    args = ap.parse_args()

    base_url = re.sub(r"/chat/completions/?$", "",
                      os.environ["MOONSHOT_BASE_URL"].rstrip("/"))
    client = OpenAI(base_url=base_url, api_key=os.environ["MOONSHOT_API_KEY"])
    model = os.environ["MOONSHOT_MODEL"]

    out = ROOT / "data" / "generic_chat.jsonl"
    rng = random.Random(0)
    n_new = 0
    with open(out, "a", encoding="utf-8") as f:
        for i in range(args.calls):
            text = call_api(client, model,
                            PROMPT.format(n=args.per_call, topic=rng.choice(TOPICS)))
            m = re.search(r"\[.*\]", text or "", re.S)
            pairs = []
            if m:
                try:
                    pairs = [(d["question"].strip(), d["answer"].strip())
                             for d in json.loads(m.group(0))
                             if d.get("question") and d.get("answer")]
                except json.JSONDecodeError:
                    pass
            for q, a in pairs:
                conv = [{"from": "human", "value": q}, {"from": "gpt", "value": a}]
                f.write(json.dumps({"conversations": conv}, ensure_ascii=False) + "\n")
                n_new += 1
            print(f"[{i+1}/{args.calls}] +{len(pairs)}")
    print(f"done: {n_new} -> {out}")


if __name__ == "__main__":
    sys.exit(main())
