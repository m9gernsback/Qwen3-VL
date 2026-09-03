# Zhihu Column Scraping via DevTools Console (logged-in session)

Recipe for bulk-downloading all articles of a Zhihu column (专栏) as plain text, using the
browser's own session cookies from the DevTools console. Developed 2026-08-27 for the WA2
script-text acquisition (`wa2-character-lora.md`); generalizes to any Zhihu column.

**Why not plain HTTP**: anonymous access is fully blocked — `api/v4/columns/.../items` →
403 `need_login`, article HTML via curl → 403. WebFetch-style proxies return
model-processed text, not faithful raw text (unsuitable as data). But a logged-in browser
session can call the same APIs via `fetch(..., {credentials:'include'})`.

## Key facts that shape the approach

```
list API    GET www.zhihu.com/api/v4/columns/<col_id>/items?limit=50&offset=N   ✓ works logged-in
content API GET www.zhihu.com/api/v4/articles/<article_id>                      ✗ 403 even logged-in
article HTML  zhuanlan.zhihu.com/p/<id>                                         ✓ works logged-in,
              but CORS-blocked from the www origin → must run snippet on zhuanlan origin
column page HTML (zhuanlan.zhihu.com/c_<id>) is JS-rendered, no article links in DOM source
```

So: enumerate on the **www** origin, download content on the **zhuanlan** origin, hand the
list between them via a downloaded JSON file + file-picker.

## Step 1 — enumerate the column (run on `www.zhihu.com/column/<col_id>`)

```js
(async () => {
  const COL = 'c_XXXXXXXXXXX';                      // column id
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  let items = [], offset = 0;
  while (true) {
    const r = await fetch(`/api/v4/columns/${COL}/items?limit=50&offset=${offset}`, {credentials: 'include'});
    const j = await r.json();
    items.push(...j.data.map(d => ({id: d.id, title: d.title, url: d.url})));
    if (j.paging?.is_end || !j.data.length) break;
    offset += j.data.length;
    await sleep(400);
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(items, null, 1)], {type: 'application/json'}));
  a.download = 'column_list.json';
  a.click();
  console.log('list saved:', items.length, 'articles');
})()
```

## Step 2 — download all article bodies (run on ANY `zhuanlan.zhihu.com` article page)

Must be the **zhuanlan** origin (check `location.origin` first) or every fetch fails CORS.
The snippet opens a file picker — select the `column_list.json` from step 1.

```js
(async () => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const items = await new Promise(res => {
    const inp = document.createElement('input');
    inp.type = 'file'; inp.accept = '.json';
    inp.onchange = async () => res(JSON.parse(await inp.files[0].text()));
    inp.click();
  });
  const strip = html => {
    const doc = new DOMParser().parseFromString(html, 'text/html');
    const el = doc.querySelector('.Post-RichText') || doc.querySelector('.RichText');
    if (!el) return '';
    // innerText on a DETACHED (DOMParser) document does NOT compute rendered block
    // breaks — paragraphs collapse into one line. Convert block tags to \n manually.
    el.querySelectorAll('br').forEach(br => br.replaceWith('\n'));
    el.querySelectorAll('p,div,li,h1,h2,h3,h4,blockquote,section,figure')
      .forEach(b => b.append('\n'));
    return el.textContent.replace(/\n{3,}/g, '\n\n').trim();
  };
  let out = [], failed = [];
  for (const [i, it] of items.entries()) {
    try {
      const r = await fetch(it.url, {credentials: 'include'});
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const text = strip(await r.text());
      if (text.length < 500) throw new Error('too short: ' + text.length);
      out.push(`===== ${it.title} =====\n${it.url}\n\n${text}\n`);
      console.log(`[${i+1}/${items.length}] ${it.title} — ${text.length} chars`);
    } catch (e) { console.warn('FAILED:', it.title, e.message); failed.push(it); }
    await sleep(600);                              // polite; bump to ~1500 on 429s
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([out.join('\n')], {type: 'text/plain'}));
  a.download = 'zhihu_column.txt';
  a.click();
  console.log('DONE:', out.length, 'ok,', failed.length, 'failed', failed);
})()
```

Output: one combined `.txt`, articles separated by `===== title =====` + URL lines.

## Single-article fallback (run on the article's own page)

```js
(() => {
  const el = document.querySelector('.Post-RichText') || document.querySelector('.RichText');
  const title = document.title.replace(/[\\/:*?"<>|]/g, '_').slice(0, 60);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([el.innerText], {type: 'text/plain'}));
  a.download = title + '.txt';
  a.click();
})()
```

## Failure modes seen

| Symptom | Cause | Fix |
|---|---|---|
| `GET /api/v4/articles/<id> 403` | content API is restricted even logged-in | use article-page HTML (step 2), not the content API |
| `CORS ... from origin 'https://www.zhihu.com'` | step 2 run on www origin | run it on a `zhuanlan.zhihu.com` page; check `location.origin` |
| 403 on everything | not logged in / expired session | log in, refresh, rerun |
| 429 mid-run | rate limit | wait a minute, rerun step 2 (re-fetch is cheap; note console progress) |
| empty text for an article | SSR variant without `.Post-RichText` | save it with the single-article fallback |

## Alternative considered: CDP / Playwright MCP

Driving Edge via `--remote-debugging-port=9222` + CDP works but Chrome/Edge ≥136 refuse
CDP on the default profile — requires `--user-data-dir=<fresh>` and re-login. Heavier
than the console snippets for ≤ a few hundred articles; only worth it for recurring jobs.
