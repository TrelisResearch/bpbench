"""Wider-range verbprob calibration (OPEN models only; no closed spend).
Blind next-word distribution -> verbalized surprisal on the true word, vs known BPB.
Cached per-model (resume past 429s). Spans BPB ~0.56-0.72 with ~14 points."""
import json, os, re, math, random, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
load_dotenv()
FW = ("https://api.fireworks.ai/inference/v1/chat/completions", os.environ["FIREWORKS_API_KEY"])
OR = ("https://openrouter.ai/api/v1/chat/completions", os.environ["OPENROUTER_API_KEY"])
PREFIX_CHARS, DOCS, PROBES, STRIDE = 1000, 8, 5, 4
OUT = "tmp/verbprob_wide"; os.makedirs(OUT, exist_ok=True)
# (label, model_id, provider, known_BPB_hansard)
MODELS = [
    ("deepseek-v4-pro", "deepseek-v4-pro", "fw", 0.560),
    ("glm-5p2", "glm-5p2", "fw", 0.594),
    ("kimi-k2p6", "kimi-k2p6", "fw", 0.568),
    ("minimax-m2p7", "minimax-m2p7", "fw", 0.692),
    ("nemotron", "nemotron-3-ultra-nvfp4", "fw", 0.574),
    ("deepseek-v4-flash", "deepseek-v4-flash", "fw", 0.592),
    ("glm-5p1", "glm-5p1", "fw", 0.595),
    ("kimi-k2p7-code", "kimi-k2p7-code", "fw", 0.596),
    ("qwen3p7-plus", "qwen3p7-plus", "fw", 0.597),
    ("gemma-3-27b", "google/gemma-3-27b-it", "or", 0.703),
    ("gemma-3-12b", "google/gemma-3-12b-it", "or", 0.721),
    ("gemma-2-27b", "google/gemma-2-27b-it", "or", 0.655),
    ("qwen2.5-7b", "qwen/qwen-2.5-7b-instruct", "or", 0.661),
    ("llama-3.1-8b", "meta-llama/llama-3.1-8b-instruct", "or", 0.658),
]
SYS = ("You are given a text that stops mid-sentence. Estimate the probability distribution "
       "over the VERY NEXT WORD. Reason if helpful, but END with ONLY a JSON object mapping "
       "the ~15 most likely next words to probabilities in [0,1]. Nothing after the JSON.")


def norm(w): return re.sub(r"[^\w']", "", w).lower()


def call(mid, prefix, provider):
    url, key = FW if provider == "fw" else OR
    m = f"accounts/fireworks/models/{mid}" if provider == "fw" else mid
    body = {"model": m, "temperature": 0, "max_tokens": 6000,
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": prefix}]}
    if provider == "fw":
        body["reasoning_effort"] = "high"
    else:
        body["reasoning"] = {"effort": "high"}
    for a in range(5):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "x"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)["choices"][0]["message"].get("content") or ""
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                import time; time.sleep(2 ** a + 2); continue
            if e.code == 400 and ("reasoning_effort" in body or "reasoning" in body):
                body.pop("reasoning_effort", None); body.pop("reasoning", None); continue  # model rejects reasoning param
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
    docs = [json.loads(l) for l in open("data/slices/hansard_2026-07.jsonl")]
    docs = [d for d in docs if len(d["text"]) >= PREFIX_CHARS + 2000]
    random.Random(0).shuffle(docs); out = []
    for d in docs[:DOCS]:
        cut = d["text"].find(" ", PREFIX_CHARS)
        if cut == -1: continue
        tail = d["text"][cut:].split(" ")
        for j in range(PROBES):
            w = j * STRIDE
            if w + 1 >= len(tail): break
            out.append({"prefix": d["text"][:cut] + " ".join(tail[:w + 1]) + " ", "truth": norm(tail[w + 1])})
    return [p for p in out if p["truth"]]


PB = probes()
print(f"probes: {len(PB)}")
for label, mid, prov, bpb in MODELS:
    fp = f"{OUT}/{label}.json"
    if os.path.exists(fp):
        v = json.load(open(fp)); print(f"  cached {label:18s} verbSurp={v['verbSurp']:.3f}"); continue
    workers = 6 if prov == "fw" else 3
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outs = list(pool.map(lambda p: (p, call(mid, p["prefix"], prov)), PB))
    surps = []
    for p, txt in outs:
        d = parse(txt)
        if not d: continue
        pr = d.get(p["truth"])
        pr = pr if (pr and pr > 0) else (min(d.values())/2 if d else 0.004)
        surps.append(-math.log2(max(pr, 1e-4)))
    if not surps:
        print(f"  {label:18s} NO DATA (skip)"); continue
    vs = sum(surps)/len(surps)
    json.dump({"label": label, "bpb": bpb, "verbSurp": vs, "n": len(surps), "surps": surps}, open(fp, "w"))
    print(f"  {label:18s} bpb={bpb:.3f} verbSurp={vs:.3f} n={len(surps)}", flush=True)
print("done")
