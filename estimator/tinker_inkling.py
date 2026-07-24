"""Inkling (Thinking Machines) via Tinker — true BPB + sampled-BPB estimate.

Tinker 0.23.2's server-selected pyqwest transport can stall in managed agent
shells during JWT exchange. This script forces Tinker's supported httpx
transport instead. Agent shells still need external network permission.
Requires TINKER_API_KEY in .env.

Three modes:
  uv run estimator/tinker_inkling.py smoke     # client + two-token inference
  uv run estimator/tinker_inkling.py bpb       # exact BPB via compute_logprobs (full docs)
  uv run estimator/tinker_inkling.py estimate  # sampled-BPB estimate (K positions/doc, n samples)

NOTE: Inkling on Tinker is a BASE model, so `sample` is completions-style (flat), NOT chat —
its sampled estimate belongs with the *completions* channel, not the chat channel used for
closed-model placement. On first run, print one SampleResponse to confirm the .sequences/.tokens
attribute names for your tinker version (0.23.2 here) and adjust `first_word` if needed.
"""
import json, math, os, re, sys, random
from dotenv import load_dotenv
load_dotenv()
import httpx
import tinker
import tinker._base_client

# The initial config request already uses httpx. The server currently enables
# pyqwest for later requests, but pyqwest stalls in managed agent shells.
# Preserve the server config while replacing only its transport implementation.
tinker._base_client._default_pyqwest_transport = (
    lambda: httpx.AsyncHTTPTransport(http2=True)
)

MODEL = "thinkingmachines/Inkling"
SLICES = ["hansard_2026-07", "congressional_2026-07"]
import os as _os
if _os.environ.get("EXTRA_SLICE"):          # optionally add your own third slice
    SLICES.append(_os.environ["EXTRA_SLICE"])
N, K = 32, 3
R = random.Random(0)
mode = sys.argv[1] if len(sys.argv) > 1 else "estimate"

cl = tinker.ServiceClient().create_sampling_client(base_model=MODEL)
if mode == "smoke":
    response = cl.sample(
        prompt=tinker.ModelInput.from_ints([0]),
        num_samples=1,
        sampling_params=tinker.SamplingParams(max_tokens=2, temperature=1.0),
    ).result()
    print(f"Tinker/Inkling OK: sampled {len(response.sequences[0].tokens)} tokens")
    raise SystemExit

tok = cl.get_tokenizer()
LN2 = math.log(2)


def norm(w): return re.sub(r"[^\w']", "", w).lower()


def bits_full_doc(text):
    """Exact BPB contribution for one doc: -sum(logprob)/ln2 over its tokens."""
    ids = tok.encode(text)
    lp = cl.compute_logprobs(tinker.ModelInput.from_ints(ids)).result()
    bits = -sum(x for x in lp[1:] if x is not None) / LN2   # drop BOS (no context)
    return bits, len(text.encode("utf-8"))


def first_words(prefix):
    ids = tok.encode(prefix)
    resp = cl.sample(prompt=tinker.ModelInput.from_ints(ids), num_samples=N,
                     sampling_params=tinker.SamplingParams(max_tokens=6, temperature=1.0)).result()
    seqs = getattr(resp, "sequences", None) or getattr(resp, "samples", None) or []
    out = []
    for s in seqs:
        toks = getattr(s, "tokens", None) or getattr(s, "token_ids", None) or []
        t = tok.decode(toks).strip()
        if t:
            out.append(norm(t.split()[0]))
    return out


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
            ids = list(perdoc[s].keys()); k = len(ids)
            samp[s] = [perdoc[s][ids[R.randrange(k)]] for _ in range(k)]
        boots.append(one(samp))
    boots.sort()
    return pt, pt - boots[int(.025 * B)], boots[int(.975 * B)] - pt


pd = {s: {} for s in SLICES}
for slc in SLICES:
    docs = [json.loads(l) for l in open(f"data/slices/{slc}.jsonl")]
    for di, d in enumerate(docs):
        if mode == "bpb":
            b, by = bits_full_doc(d["text"])
            pd[slc][di] = [(b, by)]
        else:
            parts = [p for p in d["text"].split(" ") if p != ""]
            if len(parts) < 50:
                continue
            for frac in (0.30, 0.55, 0.80):
                i = max(15, int(len(parts) * frac))
                if i + 1 >= len(parts):
                    continue
                fw = first_words(" ".join(parts[:i]) + " ")
                if not fw:
                    continue
                w = parts[i]; mf = sum(1 for x in fw if x == norm(w)) / len(fw)
                pd[slc].setdefault(di, []).append((-math.log2(max(mf, 1.0 / (2 * len(fw)))), len(w.encode()) + 1))
    print(f"{slc}: {len(pd[slc])} docs", flush=True)

m, lo, hi = macro_ci(pd)
tag = "bpb" if mode == "bpb" else "chat_est"   # NB: 'estimate' is base/completions-channel
out = {"model": "inkling", "model_id": MODEL, "mode": mode, f"{tag}_macro": m, "ci": [lo, hi]}
os.makedirs("results/inkling", exist_ok=True)
json.dump(out, open(f"results/inkling/inkling_{mode}.json", "w"))
print(f"inkling {mode}: {m:.3f} (+{hi:.3f}/-{lo:.3f})")
