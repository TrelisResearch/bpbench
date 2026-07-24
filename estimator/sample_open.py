"""Principled estimator run (OPEN). All docs, 3 slices, K=3 evenly-spaced positions/doc, n=32,
chat AND completions. Per-slice ratio -> macro (matches leaderboard); bootstrap over DOCUMENTS.
Saves tmp/open_full/<model>.json (chat_macro, comp_macro + doc-bootstrap CIs)."""
import json, os, math, re, random, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
load_dotenv()
KEY = os.environ["FIREWORKS_API_KEY"]
COMP = "https://api.fireworks.ai/inference/v1/completions"
CHAT = "https://api.fireworks.ai/inference/v1/chat/completions"
OUT = "tmp/open_full"; os.makedirs(OUT, exist_ok=True)
N = 32
K = 3
SLICES = ["hansard_2026-07", "congressional_2026-07"]
import os as _os
if _os.environ.get("EXTRA_SLICE"):          # optionally add your own third slice
    SLICES.append(_os.environ["EXTRA_SLICE"])
MODELS = ["deepseek-v4-pro", "kimi-k2p6", "deepseek-v4-flash", "glm-5p2", "glm-5p1",
          "kimi-k2p7-code", "qwen3p7-plus"]
SYS = "Continue the text. Output only the continuation itself — no preamble, no quotes, nothing else."
R = random.Random(0)


def norm(w): return re.sub(r"[^\w']", "", w).lower()


def post(url, body):
    for a in range(4):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
                "Authorization": f"Bearer {KEY}", "Content-Type": "application/json", "User-Agent": "x"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2 ** a); continue
            if e.code == 400 and "reasoning_effort" in body:
                body.pop("reasoning_effort", None); continue
            return None
        except Exception:
            time.sleep(2 ** a); continue
    return None


def first_words(url, model, prefix, extra):
    words, need = [], N
    while need > 0:
        chunk = min(16, need)
        body = {"model": f"accounts/fireworks/models/{model}", "temperature": 1, "n": chunk,
                "max_tokens": 4 if url == COMP else 6, **extra}
        if url == COMP:
            body["prompt"] = prefix
        else:
            body["messages"] = [{"role": "system", "content": SYS}, {"role": "user", "content": prefix}]
        o = post(url, body)
        if o is None:
            break
        for c in o["choices"]:
            t = (c.get("text") if url == COMP else c["message"].get("content")) or ""
            if t.strip():
                words.append(norm(t.strip().split()[0]))
        need -= chunk
    return words


def positions():
    out = []  # (slice, doc_id, prefix, word)
    for slc in SLICES:
        docs = [json.loads(l) for l in open(f"data/slices/{slc}.jsonl")]
        for di, d in enumerate(docs):
            parts = [p for p in d["text"].split(" ") if p != ""]
            if len(parts) < 50:
                continue
            for frac in (0.30, 0.55, 0.80):
                i = max(15, int(len(parts) * frac))
                if i + 1 < len(parts):
                    out.append((slc, di, " ".join(parts[:i]) + " ", parts[i]))
    return out


def macro_and_ci(perdoc, B=1500):
    # perdoc: slice -> doc_id -> [(bits, bytes), ...]
    def one(sample):
        vals = []
        for slc in SLICES:
            docs = sample[slc]
            bits = sum(b for d in docs for b, _ in d); byts = sum(y for d in docs for _, y in d)
            if byts:
                vals.append(bits / byts)
        return sum(vals) / len(vals)
    point = one({slc: list(perdoc[slc].values()) for slc in SLICES})
    boots = []
    for _ in range(B):
        samp = {}
        for slc in SLICES:
            ids = list(perdoc[slc].keys()); k = len(ids)
            samp[slc] = [perdoc[slc][ids[R.randrange(k)]] for _ in range(k)]
        boots.append(one(samp))
    boots.sort()
    return point, point - boots[int(.025 * B)], boots[int(.975 * B)] - point


PB = positions()
print(f"positions={len(PB)} (K={K}, all docs, 3 slices)  N={N}\n" + "=" * 66, flush=True)
for model in MODELS:
    fp = f"{OUT}/{model}.json"
    if os.path.exists(fp):
        print(f"  cached {model}"); continue
    def work(item):
        slc, di, prefix, word = item
        nb = len(word.encode()) + 1; nw = norm(word); r = {}
        for tag, url, extra in [("comp", COMP, {}), ("chat", CHAT, {"reasoning_effort": "none"})]:
            fw = first_words(url, model, prefix, extra)
            if fw:
                mf = sum(1 for w in fw if w == nw) / len(fw)
                r[tag] = -math.log2(max(mf, 1.0 / (2 * len(fw))))
        return slc, di, r, nb
    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(work, PB))
    pd = {tag: {slc: {} for slc in SLICES} for tag in ("comp", "chat")}
    for slc, di, r, nb in rows:
        for tag in ("comp", "chat"):
            if tag in r:
                pd[tag][slc].setdefault(di, []).append((r[tag], nb))
    out = {"model": model, "positions": len(PB), "K": K, "n_samples": N, "slices": SLICES}
    for tag in ("comp", "chat"):
        m, lo, hi = macro_and_ci(pd[tag])
        out[f"{tag}_macro"] = m; out[f"{tag}_ci"] = [lo, hi]
    json.dump(out, open(fp, "w"))
    print(f"{model:18s} comp={out['comp_macro']:.3f}(±{sum(out['comp_ci'])/2:.3f})  "
          f"chat={out['chat_macro']:.3f}(±{sum(out['chat_ci'])/2:.3f})", flush=True)
print("done")
