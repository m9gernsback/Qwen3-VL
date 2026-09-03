#!/usr/bin/env python3
"""Fetch WA2 script-text sources listed in sources.yaml.

- GitHub repos: cloned (shallow) and include_globs copied out.
- Zhihu articles: fetched with an optional cookie; on failure the article is
  queued for manual drop into raw/_manual/.

Personal local use only. Fetched content stays in gitignored raw/.
"""
import argparse
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")


def load_config():
    with open(ROOT / "sources.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_github(cfg):
    for repo in cfg.get("github_repos", []):
        dest = ROOT / repo["dest"]
        clone_dir = dest.with_suffix(".git_clone")
        if not clone_dir.exists():
            print(f"[github] cloning {repo['url']}")
            subprocess.run(
                ["git", "clone", "--depth", "1", repo["url"], str(clone_dir)],
                check=True)
        else:
            print(f"[github] already cloned: {clone_dir}")
        dest.mkdir(parents=True, exist_ok=True)
        n = 0
        for glob in repo.get("include_globs", ["**/*"]):
            for src in clone_dir.glob(glob):
                if src.is_file():
                    rel = src.relative_to(clone_dir)
                    out = dest / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, out)
                    n += 1
        print(f"[github] copied {n} files -> {dest}")


def zhihu_article_text(html_text):
    """Extract article body text from Zhihu article HTML (initial-state JSON)."""
    m = re.search(r'<script id="js-initialData" type="text/json">(.*?)</script>',
                  html_text, re.S)
    if not m:
        return None
    data = json.loads(html.unescape(m.group(1)))
    # entities.articles -> content (HTML body)
    articles = data.get("initialState", {}).get("entities", {}).get("articles", {})
    for art in articles.values():
        body = art.get("content", "")
        if not body:
            continue
        text = re.sub(r"<br\s*/?>", "\n", body)
        text = re.sub(r"</p>", "\n", text)
        text = re.sub(r"<[^>]+>", "", text)
        return html.unescape(text).strip()
    return None


def fetch_zhihu(cfg, cookie):
    sess = requests.Session()
    sess.headers.update({"User-Agent": UA, "Referer": "https://www.zhihu.com/"})
    if cookie:
        sess.headers["Cookie"] = cookie
    manual_needed = []
    out_dir = ROOT / "raw/zhihu"
    out_dir.mkdir(parents=True, exist_ok=True)
    for art in cfg.get("zhihu_articles", []):
        out = out_dir / f"{art['name']}.txt"
        if out.exists():
            print(f"[zhihu] already have {out.name}")
            continue
        try:
            r = sess.get(art["url"], timeout=30)
        except requests.RequestException as e:
            print(f"[zhihu] {art['name']}: request failed: {e}")
            manual_needed.append(art)
            continue
        if r.status_code != 200:
            print(f"[zhihu] {art['name']}: HTTP {r.status_code}")
            manual_needed.append(art)
            continue
        text = zhihu_article_text(r.text)
        if not text or len(text) < 1000:
            print(f"[zhihu] {art['name']}: content extraction failed/too short")
            manual_needed.append(art)
            continue
        out.write_text(text, encoding="utf-8")
        print(f"[zhihu] {art['name']}: {len(text)} chars -> {out}")
    if manual_needed:
        print("\n=== MANUAL DROP NEEDED ===")
        print("Save the full text of each article below as "
              f"{cfg.get('manual_dir', 'raw/_manual')}/<name>.txt :")
        for art in manual_needed:
            print(f"  {art['name']}: {art['url']}")


def report_stats():
    print("\n=== raw/ stats ===")
    for p in sorted((ROOT / "raw").rglob("*")):
        if p.is_file() and p.suffix in (".txt", ".csv", ".tsv", ".json"):
            try:
                n_lines = sum(1 for _ in open(p, encoding="utf-8", errors="ignore"))
            except OSError:
                n_lines = -1
            print(f"  {p.relative_to(ROOT)}: {p.stat().st_size} bytes, {n_lines} lines")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zhihu-cookie", type=Path,
                    help="file containing zhihu.com Cookie header string")
    args = ap.parse_args()
    cfg = load_config()
    fetch_github(cfg)
    cookie = args.zhihu_cookie.read_text(encoding="utf-8").strip() \
        if args.zhihu_cookie and args.zhihu_cookie.exists() else None
    fetch_zhihu(cfg, cookie)
    report_stats()


if __name__ == "__main__":
    sys.exit(main())
