"""Closed-model sampled-BPB (echo-free continuation, NO reasoning) via OpenRouter.
n=32 samples/position via 32 separate calls (models ignore `n`), full growing context,
~100 word positions across 5 docs. No true BPB (closed) — estimate only + bootstrap CI.
Live cost tracking with a hard cap. Saves results/closed_sampled/<label>.json."""
import json, os, math, re, random, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
load_dotenv()
KEY = os.environ["OPENROUTER_API_KEY"]
URL = "https://openrouter.ai/api/v1/chat/completions"
OUT = "results/closed_sampled"; os.makedirs(OUT, exist_ok=True)
N = 32
DOCS, PER_DOC, STRIDE, START = 5, 20, 7, 30       # 100 positions
COST_CAP = 75.0                                    # hard $ ceiling across all models
MODELS = [
    ("gpt-5.6-sol", "openai/gpt-5.6-sol", {"enabled": False}),
    ("claude-fable-5", "anthropic/claude-fable-5", {"effort": "minimal"}),
    ("gemini-3.6-flash", "google/gemini-3.6-flash", {"effort": "minimal"}),
]
SYS = "Continue the text. Output only the continuation itself — no preamble, no quotes, nothing else."
R = random.Random(0)
_cost = [0.0]


def norm(w): return re.sub(r"[^\w']", "", w).lower()


def one_sample(mid, reasoning, prefix):
    body = {"model": mid, "temperature": 1, "n": 1, "max_tokens": 6, "usage": {"include": True},
            "reasoning": reasoning,
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": prefix}]}
    for a in range(5):
        try:
            req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
                "Authorization": f"Bearer {KEY}", "Content-Type": "application/json", "User-Agent": "x"})
            with urllib.request.urlopen(req, timeout=120) as r:
                o = json.load(r)
            _cost[0] += (o.get("usage", {}) or {}).get("cost", 0) or 0
            t = (o["choices"][0]["message"].get("content") or "").strip()
            return norm(t.split()[0]) if t else None
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2 ** a + 1); continue
            if e.code == 400:  # reasoning payload rejected -> drop it
                body.pop("reasoning", None); continue
            return None
        except Exception:
            time.sleep(2 ** a); continue
    return None


def positions():
    docs = [json.loads(l) for l in open("data/slices/hansard_2026-07.jsonl")]
    docs = [d for d in docs if len(d["text"]) >= 3000]
    R.shuffle(docs); out = []
    for d in docs[:DOCS]:
        parts = [p for p in d["text"].split(" ") if p != ""]
        for k in range(PER_DOC):
            i = START + k * STRIDE
            if i + 1 >= len(parts): break
            out.append((" ".join(parts[:i]) + " ", parts[i]))
    return out


def boot(per_doc, B=1500):
    n = len(per_doc); pt = sum(d[0] for d in per_doc) / sum(d[1] for d in per_doc)
    vals = sorted((lambda s: sum(x[0] for x in s) / sum(x[1] for x in s))(
        [per_doc[R.randrange(n)] for _ in range(n)]) for _ in range(B))
    return pt, pt - vals[int(.025 * B)], vals[int(.975 * B)] - pt


PB = positions()
print(f"positions={len(PB)}  N={N}  cap=${COST_CAP}\n" + "=" * 66)
for label, mid, reasoning in MODELS:
    if _cost[0] > COST_CAP:
        print(f"COST CAP hit (${_cost[0]:.2f}) — skipping {label}"); continue
    per_pos = []
    for pi, (prefix, word) in enumerate(PB):
        if _cost[0] > COST_CAP:
            print(f"  cap hit mid-{label} at pos {pi} (${_cost[0]:.2f})"); break
        with ThreadPoolExecutor(max_workers=8) as pool:
            fw = [w for w in pool.map(lambda _: one_sample(mid, reasoning, prefix), range(N)) if w]
        if not fw: continue
        mf = sum(1 for w in fw if w == norm(word)) / len(fw)
        pe = max(mf, 1.0 / (2 * len(fw)))
        per_pos.append((-math.log2(pe), len(word.encode()) + 1))
    if len(per_pos) < 20:
        print(f"{label:18s} too few positions ({len(per_pos)}) — skip"); continue
    bpb, lo, hi = boot(per_pos)
    json.dump({"model": label, "model_id": mid, "n_samples": N, "positions": len(per_pos),
               "est_bpb": bpb, "ci95": [lo, hi], "cost_running": round(_cost[0], 2)},
              open(f"{OUT}/{label}.json", "w"))
    print(f"{label:18s} est-BPB={bpb:.3f} (+{hi:.3f}/-{lo:.3f})  pos={len(per_pos)}  "
          f"running-cost=${_cost[0]:.2f}", flush=True)
print(f"\nTOTAL COST ${_cost[0]:.2f}")
