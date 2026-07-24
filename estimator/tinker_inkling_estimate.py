"""Inkling sampled-BPB estimate via Tinker — BOTH channels, matching the Fireworks design.

- completions channel: raw prefix tokens -> sample (no template)  [= Fireworks /v1/completions]
- chat channel: HF chat template, reasoning_effort="none", same SYS prompt as the closed models
  [= Fireworks /v1/chat/completions with reasoning disabled]
- Design: all docs x 3 slices, K=3 positions/doc (fracs .30/.55/.80), n=32, T=1;
  per-slice ratio -> macro; bootstrap over documents. Identical to estimator/sample_open.py.
- Tokenizer: HF AutoTokenizer("thinkingmachines/Inkling") — bypasses the private tml_tokenizers
  that tinker's get_tokenizer() needs.
- Transport: forces httpx (tinker 0.23.2's pyqwest stalls at JWT exchange in agent shells).

Modes:
  uv run estimator/tinker_inkling_estimate.py pilot   # 4 positions, print raw decoded samples
  uv run estimator/tinker_inkling_estimate.py run     # full run, saves results/inkling/estimate.json
"""
import json, math, os, re, sys, random
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
load_dotenv()
import httpx
import tinker
import tinker._base_client
tinker._base_client._default_pyqwest_transport = lambda: httpx.AsyncHTTPTransport(http2=True)
from transformers import AutoTokenizer

MODEL = "thinkingmachines/Inkling"
SLICES = ["hansard_2026-07", "congressional_2026-07"]
import os as _os
if _os.environ.get("EXTRA_SLICE"):          # optionally add your own third slice
    SLICES.append(_os.environ["EXTRA_SLICE"])
N, K = 32, 3
SYS = "Continue the text. Output only the continuation itself — no preamble, no quotes, nothing else."
R = random.Random(0)
mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"

cl = tinker.ServiceClient().create_sampling_client(base_model=MODEL)
tok = AutoTokenizer.from_pretrained(MODEL)
print("client + tokenizer OK", flush=True)


def norm(w): return re.sub(r"[^\w']", "", w).lower()


def sample_ids(ids, n=N, max_tokens=8):
    resp = cl.sample(prompt=tinker.ModelInput.from_ints(ids), num_samples=n,
                     sampling_params=tinker.SamplingParams(max_tokens=max_tokens, temperature=1.0)).result()
    return [tok.decode(s.tokens, skip_special_tokens=True) for s in resp.sequences]


def comp_ids(prefix):
    return tok.encode(prefix)


def chat_ids(prefix):
    ids = tok.apply_chat_template(
        [{"role": "system", "content": SYS}, {"role": "user", "content": prefix}],
        tokenize=True, add_generation_prompt=True, reasoning_effort="none")
    return ids["input_ids"] if hasattr(ids, "keys") else ids   # BatchEncoding -> plain list


def positions():
    out = []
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


PB = positions()

if mode == "pilot":
    print(f"PILOT — 4 positions of {len(PB)}; inspect raw decoded samples per channel\n" + "=" * 70)
    for slc, di, prefix, word in PB[:2] + PB[len(PB)//2:len(PB)//2+2]:
        print(f"\n[{slc} doc{di}] TRUE next word: {word!r}  (prefix tail: ...{prefix[-60:]!r})")
        for tag, ids in [("comp", comp_ids(prefix)), ("chat", chat_ids(prefix))]:
            outs = sample_ids(ids, n=8)
            fw = [norm(t.strip().split()[0]) for t in outs if t.strip()]
            mf = sum(1 for w in fw if w == norm(word)) / max(len(fw), 1)
            print(f"  {tag}: match={mf:.2f}  raw[:4]={[o[:28] for o in outs[:4]]}")
    sys.exit(0)

# full run
def work(item):
    slc, di, prefix, word = item
    nb = len(word.encode()) + 1; nw = norm(word); r = {}
    for tag, ids in [("comp", comp_ids(prefix)), ("chat", chat_ids(prefix))]:
        try:
            outs = sample_ids(ids)
        except Exception:
            continue
        fw = [norm(t.strip().split()[0]) for t in outs if t.strip()]
        if fw:
            mf = sum(1 for w in fw if w == nw) / len(fw)
            r[tag] = -math.log2(max(mf, 1.0 / (2 * len(fw))))
    return slc, di, r, nb


def macro_ci(perdoc, B=1500):
    def one(sample):
        vals = []
        for slc in SLICES:
            ds = sample[slc]
            bt = sum(b for d in ds for b, _ in d); by = sum(y for d in ds for _, y in d)
            if by:
                vals.append(bt / by)
        return sum(vals) / len(vals)
    pt = one({s: list(perdoc[s].values()) for s in SLICES})
    boots = []
    for _ in range(B):
        samp = {}
        for s in SLICES:
            ids_ = list(perdoc[s].keys()); k = len(ids_)
            samp[s] = [perdoc[s][ids_[R.randrange(k)]] for _ in range(k)]
        boots.append(one(samp))
    boots.sort()
    return pt, pt - boots[int(.025 * B)], boots[int(.975 * B)] - pt


print(f"FULL RUN — {len(PB)} positions x 2 channels, n={N}", flush=True)
pd = {t: {s: {} for s in SLICES} for t in ("comp", "chat")}
with ThreadPoolExecutor(max_workers=8) as pool:
    for j, (slc, di, r, nb) in enumerate(pool.map(work, PB)):
        for t in ("comp", "chat"):
            if t in r:
                pd[t][slc].setdefault(di, []).append((r[t], nb))
        if (j + 1) % 200 == 0:
            print(f"  {j+1}/{len(PB)}", flush=True)
out = {"model": "inkling", "model_id": MODEL, "positions": len(PB), "K": K, "n_samples": N,
       "slices": SLICES, "chat_sys": SYS, "chat_reasoning": "none"}
for t in ("comp", "chat"):
    m, lo, hi = macro_ci(pd[t])
    out[f"{t}_macro"] = m; out[f"{t}_ci"] = [lo, hi]
    print(f"inkling {t}: {m:.3f} (+{hi:.3f}/-{lo:.3f})", flush=True)
os.makedirs("results/inkling", exist_ok=True)
json.dump(out, open("results/inkling/estimate.json", "w"))
print("saved results/inkling/estimate.json")
