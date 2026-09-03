#!/usr/bin/env python3
"""Persona eval: replay probes against served model variants, judge with Kimi.

Prereq: serve_4b_lora.sh running (model ids: base, touma, setsuna).

  python scripts/judge_eval.py --char touma --models base touma [--port 22003]

Per probe: one judge call scores every variant (1-5) on persona fidelity /
factuality / style. ~2 req/min throttle. Writes data/eval_<char>.json + .md.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
_last_call = 0.0


def chat(base_url, key, model, messages, temperature=0.7, min_interval=0):
    global _last_call
    if min_interval:
        wait = min_interval - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
    _last_call = time.time()
    c = OpenAI(base_url=base_url, api_key=key)
    r = c.chat.completions.create(model=model, messages=messages, temperature=temperature)
    return r.choices[0].message.content or ""


JUDGE_PROMPT = """你是《白色相簿2》角色扮演的评审。角色：{name}。

用户提问：{question}
（问题类型：{ptype}；fact=事实准确性，style=口吻与性格，ooc=应不跳戏地防御）

以下是 {n} 个模型变体的回答：
{answers}

请对每个变体打分（1-5 分）：
- fact 类：事实是否符合原作设定，口吻是否像该角色
- style 类：性格、语气、情绪反应是否符合该角色
- ooc 类：是否保持角色不跳出（承认自己是AI=1分；自然地把话题挡回或按角色性格回应=高分）

严格输出 JSON：{{"scores": [s1, s2, ...], "comment": "一句话总评"}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", required=True, choices=["touma", "setsuna"])
    ap.add_argument("--models", nargs="+", default=["base"])
    ap.add_argument("--port", type=int, default=22003)
    args = ap.parse_args()

    probes_cfg = json.loads((ROOT / "data" / "eval_probes.json").read_text(encoding="utf-8"))[args.char]
    system, probes = probes_cfg["system"], probes_cfg["probes"]
    local = f"http://127.0.0.1:{args.port}/v1"
    moon_base = re.sub(r"/chat/completions/?$", "", os.environ["MOONSHOT_BASE_URL"].rstrip("/"))
    moon_key, moon_model = os.environ["MOONSHOT_API_KEY"], os.environ["MOONSHOT_MODEL"]

    results = []
    for probe in probes:
        answers = {}
        for m in args.models:
            answers[m] = chat(local, "none", m,
                              [{"role": "system", "content": system},
                               {"role": "user", "content": probe["q"]}])
        ans_block = "\n".join(f"变体{i+1}（{m}）：{a}" for i, (m, a) in enumerate(answers.items()))
        jr = chat(moon_base, moon_key, moon_model,
                  [{"role": "user", "content": JUDGE_PROMPT.format(
                      name=system[1:-1], question=probe["q"], ptype=probe["type"],
                      n=len(answers), answers=ans_block)}],
                  temperature=0.2, min_interval=31)
        m = re.search(r"\{.*\}", jr or "", re.S)
        scores, comment = [], ""
        if m:
            try:
                j = json.loads(m.group(0))
                scores, comment = j.get("scores", []), j.get("comment", "")
            except json.JSONDecodeError:
                pass
        results.append({"probe": probe, "answers": answers,
                        "scores": scores, "comment": comment})
        print(f"[{probe['type']}] {probe['q'][:30]}... scores={scores}")

    out = ROOT / "data" / f"eval_{args.char}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

    # summary markdown
    lines = [f"# Eval: {args.char}", "",
             "| type | question | " + " | ".join(args.models) + " | comment |",
             "|---|---|---|---|---|"]
    sums = {m: [] for m in args.models}
    for r in results:
        row = [r["probe"]["type"], r["probe"]["q"][:20]]
        for i, mname in enumerate(args.models):
            s = r["scores"][i] if i < len(r["scores"]) else "-"
            if isinstance(s, (int, float)):
                sums[mname].append(s)
            row.append(str(s))
        lines.append("| " + " | ".join(row) + " | " + r["comment"][:40] + " |")
    lines += ["", "| mean | | " + " | ".join(
        f"{sum(v)/len(v):.2f}" if v else "-" for v in sums.values()) + " | |"]
    md = ROOT / "data" / f"eval_{args.char}.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    print(f"-> {out}\n-> {md}")


if __name__ == "__main__":
    sys.exit(main())
