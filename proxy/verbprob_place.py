"""Closed-model verbprob (blind next-word distribution, high reasoning) via OpenRouter.
Per-probe surprisal + word bytes saved (for CIs + corpus-weighting). Cached per (model,slice).
Usage: uv run tmp/verbprob_closed.py <slice>   e.g. hansard_2026-07 (default)"""
import json, os, re, math, sys, random, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
load_dotenv()
KEY = os.environ["OPENROUTER_API_KEY"]
URL = "https://openrouter.ai/api/v1/chat/completions"
SLICE = sys.argv[1] if len(sys.argv) > 1 else "hansard_2026-07"
PREFIX_CHARS, DOCS, PROBES, STRIDE = 1000, 8, 5, 4
OUT = f"tmp/vp_closed/{SLICE}"; os.makedirs(OUT, exist_ok=True)
MODELS = ["openai/gpt-5.6-sol", "openai/gpt-5.6-terra", "openai/gpt-5.6-luna",
          "anthropic/claude-opus-4.8", "anthropic/claude-sonnet-5", "anthropic/claude-haiku-4.5",
          "anthropic/claude-fable-5", "google/gemini-3.5-flash", "google/gemini-3.1-pro-preview",
          "moonshotai/kimi-k3", "qwen/qwen3.7-max"]
SYS = ("You are given a text that stops mid-sentence. Estimate the probability distribution "
       "over the VERY NEXT WORD. Reason if helpful, but END with ONLY a JSON object mapping "
       "the ~15 most likely next words to probabilities in [0,1]. Nothing after the JSON.")


def norm(w): return re.sub(r"[^\w']", "", w).lower()


def call(mid, prefix):
    body = {"model": mid, "temperature": 0, "max_tokens": 6000, "reasoning": {"effort": "high"},
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": prefix}]}
    for a in range(5):
        try:
            req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
                "Authorization": f"Bearer {KEY}", "Content-Type": "application/json", "User-Agent": "x"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)["choices"][0]["message"].get("content") or ""
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                import time; time.sleep(2 ** a + 2); continue
            return ""
        except Exception:
            return ""
    return ""


def parse(text):
    for blk in reversed(list(re.finditer(r"\{[^{}]*\}", text.replace("\n", " ")))):
        try:
            d = json.loads(blk.group(0))
            if isinstance(d, dict) and d and all(isinstance(v, (int, float)) for v in d.values()):
                return {norm(k): float(v) for k, v in d.items() if norm(k)}
        except Exception:
            continue
    return None


def probes():
    docs = [json.loads(l) for l in open(f"data/slices/{SLICE}.jsonl")]
    docs = [d for d in docs if len(d["text"]) >= PREFIX_CHARS + 2000]
    random.Random(0).shuffle(docs); out = []
    for d in docs[:DOCS]:
        cut = d["text"].find(" ", PREFIX_CHARS)
        if cut == -1: continue
        tail = d["text"][cut:].split(" ")
        for j in range(PROBES):
            w = j * STRIDE
            if w + 1 >= len(tail): break
            out.append({"prefix": d["text"][:cut] + " ".join(tail[:w + 1]) + " ", "truth": tail[w + 1]})
    return [p for p in out if p["truth"]]


PB = probes()
print(f"slice={SLICE} probes={len(PB)}")
for mid in MODELS:
    label = mid.split("/")[-1]
    fp = f"{OUT}/{label}.json"
    if os.path.exists(fp):
        print(f"  cached {label}"); continue
    with ThreadPoolExecutor(max_workers=4) as pool:
        outs = list(pool.map(lambda p: (p, call(mid, p["prefix"])), PB))
    surps, byts, samples = [], [], []
    for p, txt in outs:
        d = parse(txt)
        if not d: continue
        tw = norm(p["truth"])
        pr = d.get(tw)
        pr = pr if (pr and pr > 0) else (min(d.values())/2 if d else 0.004)
        surps.append(-math.log2(max(pr, 1e-4))); byts.append(len(p["truth"].encode("utf-8")) + 1)
        if len(samples) < 8:
            samples.append({"truth": tw, "p_true": round(pr, 3),
                            "top": sorted(d.items(), key=lambda kv: -kv[1])[:4]})
    if not surps:
        print(f"  {label:22s} NO DATA"); continue
    json.dump({"model": label, "slice": SLICE, "surps": surps, "byts": byts,
               "verbSurp": sum(surps)/len(surps), "n": len(surps), "samples": samples}, open(fp, "w"))
    print(f"  {label:22s} verbSurp={sum(surps)/len(surps):.3f} n={len(surps)}", flush=True)
print("done", SLICE)
