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
OUT = "tmp/open_echo_v2"; os.makedirs(OUT, exist_ok=True)
N = 32
K = 3
SLICES = ["hansard_2026-07", "congressional_2026-07"]
import os as _os
if _os.environ.get("EXTRA_SLICE"):          # optionally add your own third slice
    SLICES.append(_os.environ["EXTRA_SLICE"])
MODELS = ["deepseek-v4-pro", "kimi-k2p6", "deepseek-v4-flash", "glm-5p2", "glm-5p1",
          "kimi-k2p7-code", "qwen3p7-plus"]
SYS = ("You continue texts. Begin your reply EXACTLY with the quoted string shown after the "
       "text, then continue the text naturally. Output nothing else — no quotes around your reply.")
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


def echo_words(model, prefix):
    """n samples of the echo protocol; return list of normalized word-lists (full outputs)."""
    anchor_str = " ".join([x for x in prefix.split(" ") if x][-8:])
    user = prefix + "\n\nBegin exactly with: \"" + anchor_str + "\""
    outs, need = [], N
    while need > 0:
        chunk = min(16, need)
        body = {"model": f"accounts/fireworks/models/{model}", "temperature": 1, "n": chunk,
                "max_tokens": 28, "reasoning_effort": "none",
                "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}]}
        o = post(CHAT, body)
        if o is None:
            break
        for c in o["choices"]:
            t = (c["message"].get("content") or "").strip()
            if t:
                outs.append([norm(x) for x in t.split() if norm(x)])
        need -= chunk
    return outs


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
        anchor_str = " ".join([x for x in prefix.split(" ") if x][-8:])
        anchor = [norm(x) for x in anchor_str.split() if norm(x)]
        fw = echo_words(model, prefix)
        good = []
        for wlist in fw:
            if len(wlist) > len(anchor) and wlist[:len(anchor)] == anchor:
                good.append(wlist[len(anchor)])
        r["_adh"] = (len(good), max(sum(len(w) > 0 for w in fw), 1))
        if len(good) >= 16:                      # MIN-ADHERENT RULE: floor comparable to n=32
            mf = sum(1 for w in good if w == nw) / len(good)
            r["echo"] = -math.log2(max(mf, 1.0 / (2 * len(good))))
        return slc, di, r, nb
    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(work, PB))
    pd = {tag: {slc: {} for slc in SLICES} for tag in ("echo",)}
    adh_g = adh_t = 0
    for slc, di, r, nb in rows:
        if "_adh" in r:
            adh_g += r["_adh"][0]; adh_t += r["_adh"][1]
        for tag in ("echo",):
            if tag in r:
                pd[tag][slc].setdefault(di, []).append((r[tag], nb))
    adh_num = sum(v[0] for s2 in pd.get("_adh", {}).values() for docl in s2.values() for v in docl) if False else None
    out = {"model": model, "positions": len(PB), "K": K, "n_samples": N, "slices": SLICES}
    out["adherence"] = round(adh_g / max(adh_t, 1), 3)
    out["coverage"] = round(sum(len(v) for s2 in pd["echo"].values() for v in s2.values()) / len(PB), 3)
    for tag in ("echo",):
        m, lo, hi = macro_and_ci(pd[tag])
        out[f"{tag}_macro"] = m; out[f"{tag}_ci"] = [lo, hi]
    json.dump(out, open(fp, "w"))
    out["adherence"] = round(adh_g / max(adh_t, 1), 3)
    kept = sum(len(v) for s2 in pd["echo"].values() for v in s2.values())
    out["coverage"] = round(kept / len(PB), 3)
    print(f"{model:18s} echo={out['echo_macro']:.3f}(±{sum(out['echo_ci'])/2:.3f})  "
          f"adherence={out['adherence']:.0%}  coverage={out['coverage']:.0%}", flush=True)
print("done")
