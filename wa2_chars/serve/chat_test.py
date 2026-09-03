#!/usr/bin/env python3
"""Interactive smoke-test chat against the served persona adapters.

  python serve/chat_test.py --model touma [--port 22003]

Model ids on the 4B server: base / touma / setsuna. System prompt must EXACTLY
match training ("你是X。"). Ctrl-C or empty line to quit.
"""
import argparse
import os
import sys

from openai import OpenAI

SYSTEM = {"touma": "你是冬马和纱。", "setsuna": "你是小木曾雪菜。"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=22003)
    args = ap.parse_args()

    c = OpenAI(base_url=f"http://127.0.0.1:{args.port}/v1", api_key="none")
    messages = []
    if args.model in SYSTEM:
        messages.append({"role": "system", "content": SYSTEM[args.model]})
    print(f"[{args.model}] system: {SYSTEM.get(args.model, '(none)')}")
    while True:
        try:
            q = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        messages.append({"role": "user", "content": q})
        r = c.chat.completions.create(model=args.model, messages=messages,
                                      temperature=0.7, max_tokens=512)
        a = r.choices[0].message.content
        messages.append({"role": "assistant", "content": a})
        print(f"{args.model}: {a}\n")


if __name__ == "__main__":
    sys.exit(main())
