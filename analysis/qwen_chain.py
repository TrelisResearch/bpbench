"""Same-size open-weights chain: Qwen 7-9B base models, Jan 2024 -> Feb 2026, exact BPB
(self-hosted vLLM, teacher-forced logprobs) on every November 2026 corpus.

Questions:
  1. At (roughly) fixed parameter count, how much does BPB fall per generation, and
     is the fall the same on every corpus?
  2. How big is the base -> instruct shift compared with one generation (H3)?
  3. How much of a generation's gain does halving the model size cost (4B vs 8/9B)?

All corpora post-date every model in the chain, so nothing here can be memorised.
Caveat: "same size" drifts 7.6B -> 9.7B across the chain.

Usage: uv run analysis/qwen_chain.py [--tag 2026-11]
"""
import argparse
import json
import random
from pathlib import Path

RAW = Path("results/raw")
CHAIN = [  # (label, display, release date, params B)
    ("vllm--Qwen1.5-7B", "Qwen1.5-7B", "2024-01-22", 7.7),
    ("vllm--Qwen2-7B", "Qwen2-7B", "2024-06-04", 7.6),
    ("vllm--Qwen2.5-7B", "Qwen2.5-7B", "2024-09-15", 7.6),
    ("vllm--Qwen3-8B-Base", "Qwen3-8B", "2025-04-28", 8.2),
    ("vllm--Qwen3.5-9B-Base", "Qwen3.5-9B", "2026-02-26", 9.7),
]
INSTRUCT = {  # base label -> instruct label
    "vllm--Qwen1.5-7B": "vllm--Qwen1.5-7B-Chat",
    "vllm--Qwen2-7B": "vllm--Qwen2-7B-Instruct",
    "vllm--Qwen2.5-7B": "vllm--Qwen2.5-7B-Instruct",
    "vllm--Qwen3-8B-Base": "vllm--Qwen3-8B",
    "vllm--Qwen3.5-9B-Base": "vllm--Qwen3.5-9B",
}
SMALL = {"vllm--Qwen3-8B-Base": "vllm--Qwen3-4B-Base", "vllm--Qwen3.5-9B-Base": "vllm--Qwen3.5-4B-Base"}
CORPORA = [  # (slice stem, label, kind)
    ("hansard", "Hansard (UK speech)", "prose"),
    ("congressional", "Congress (US speech)", "prose"),
    ("private_prose", "Prose (private)", "prose"),
    ("arxiv", "arXiv abstracts", "prose"),
    ("private_code", "Code (private)", "code"),
    ("code_linux", "Linux kernel (C)", "code"),
    ("code_cpython", "CPython", "code"),
    ("code_rust", "Rust compiler", "code"),
    ("code_transformers", "Transformers (Py)", "code"),
    ("code_vscode", "VS Code (TS)", "code"),
    ("code_gentoo", "Gentoo (ebuilds)", "code"),
]

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="2026-11")
a = ap.parse_args()


def bpb(label, stem):
    p = RAW / f"{label}__{stem}_{a.tag}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    if d.get("chunks_failed", 0) > 0.05 * max(d.get("chunks_scored", 1), 1):
        return None
    return d["bpb"]


def per_doc(label, stem):
    p = RAW / f"{label}__{stem}_{a.tag}.json"
    return json.loads(p.read_text()).get("per_doc") if p.exists() else None


def gain_ci(new_label, old_label, stem, n_boot=2000):
    """95% CI of the % BPB reduction old -> new, paired bootstrap over documents."""
    n, o = per_doc(new_label, stem), per_doc(old_label, stem)
    if not n or not o or len(n) != len(o) or any(x["bytes"] != y["bytes"] for x, y in zip(n, o)):
        return None
    rng = random.Random(0)
    k, boots = len(n), []
    for _ in range(n_boot):
        idx = [rng.randrange(k) for _ in range(k)]
        boots.append(100 * (1 - sum(n[i]["bits"] for i in idx) / sum(o[i]["bits"] for i in idx)))
    boots.sort()
    return [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]]


def pct(new, old):
    return None if new is None or old is None else 100 * (old - new) / old


def fmt(v, w=8, spec="+.1f"):
    sign, body = ("+", spec[1:]) if spec.startswith("+") else ("", spec)
    return f"{'…':>{w}s}" if v is None else f"{v:{sign}{w}{body}}"


out = {"tag": a.tag, "bpb": {}, "gain_first_to_last_pct": {}, "gain_first_to_last_ci95": {},
       "instruct_shift_pct": {}, "small_penalty_pct": {}}

print(f"1. Exact BPB, base models ({a.tag}); lower = better\n")
print(f"{'corpus':24s}" + "".join(f"{d:>12s}" for _, d, _, _ in CHAIN) + f"{'total gain':>12s}{'95% CI':>16s}")
for stem, label, kind in CORPORA:
    vals = [bpb(m, stem) for m, *_ in CHAIN]
    out["bpb"][stem] = {m: v for (m, *_), v in zip(CHAIN, vals)}
    g = pct(vals[-1], vals[0])
    out["gain_first_to_last_pct"][stem] = g
    ci = gain_ci(CHAIN[-1][0], CHAIN[0][0], stem)
    out["gain_first_to_last_ci95"][stem] = ci
    print(f"{label:24s}" + "".join(fmt(v, 12, ".4f") for v in vals) + fmt(g, 11) + "%"
          + (f"{ci[0]:8.1f} … {ci[1]:.1f}" if ci else ""))

print("\n2. Gain per generation step (% BPB reduction vs previous model)\n")
print(f"{'corpus':24s}" + "".join(f"{'->' + d:>14s}" for _, d, _, _ in CHAIN[1:]))
for stem, label, kind in CORPORA:
    vals = [bpb(m, stem) for m, *_ in CHAIN]
    print(f"{label:24s}" + "".join(fmt(pct(vals[i + 1], vals[i]), 13) + "%" for i in range(len(vals) - 1)))

for kind in ("prose", "code"):
    gains = [out["gain_first_to_last_pct"][s] for s, _, k in CORPORA if k == kind and out["gain_first_to_last_pct"][s] is not None]
    if gains:
        print(f"\n   {kind}: total gain {min(gains):.1f}% … {max(gains):.1f}% (mean {sum(gains) / len(gains):.1f}%)")

print("\n3. Base -> instruct shift (% BPB change; positive = instruct model is WORSE at predicting text)\n")
print(f"{'corpus':24s}" + "".join(f"{d:>12s}" for _, d, _, _ in CHAIN))
for stem, label, kind in CORPORA:
    row = []
    for m, *_ in CHAIN:
        b, i = bpb(m, stem), bpb(INSTRUCT[m], stem)
        v = None if b is None or i is None else 100 * (i - b) / b
        out["instruct_shift_pct"].setdefault(stem, {})[m] = v
        row.append(v)
    print(f"{label:24s}" + "".join(fmt(v, 11) + "%" for v in row))

print("\n4. Size control: BPB penalty of the ~4B model vs its 8/9B sibling (%), next to the generation gain\n")
print(f"{'corpus':24s}{'Qwen3 4B vs 8B':>16s}{'Qwen3.5 4B vs 9B':>18s}{'gen gain 3->3.5 (8/9B)':>24s}{'gen gain 3->3.5 (4B)':>22s}")
for stem, label, kind in CORPORA:
    cells = []
    for big, small in SMALL.items():
        b, s = bpb(big, stem), bpb(small, stem)
        v = None if b is None or s is None else 100 * (s - b) / b
        out["small_penalty_pct"].setdefault(stem, {})[big] = v
        cells.append(v)
    g_big = pct(bpb("vllm--Qwen3.5-9B-Base", stem), bpb("vllm--Qwen3-8B-Base", stem))
    g_small = pct(bpb("vllm--Qwen3.5-4B-Base", stem), bpb("vllm--Qwen3-4B-Base", stem))
    print(f"{label:24s}{fmt(cells[0], 15)}%{fmt(cells[1], 17)}%{fmt(g_big, 23)}%{fmt(g_small, 21)}%")

Path(f"results/qwen_chain_{a.tag}.json").write_text(json.dumps(out, indent=2))
