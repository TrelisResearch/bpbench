"""Model-vs-anchor BPB ratio on every November corpus.

ratio = BPB_model / BPB_anchor (anchor = GLM-5.2 on Together, released before any
corpus window). If "how much better is model X" were a property of the models
alone, the ratio would be the same on every corpus. The spread across corpora is
how much a single-corpus loss curve can mislead.

Also converts each ratio into an implied "effective compute" multiplier under a
plain power law L ∝ C^-alpha (alpha=0.05, Kaplan et al. 2020; no loss floor) —
a back-of-envelope illustration of how sensitive effective-compute estimates
are to the corpus.

Usage: uv run analysis/lead_by_corpus.py [--tag 2026-11] [--anchor together--GLM-5.2]
"""
import argparse
import json
from pathlib import Path

RAW = Path("results/raw")
CORPORA = [  # (slice stem, label, kind)
    ("hansard", "Hansard (UK speech)", "prose"),
    ("congressional", "Congress (US speech)", "prose"),
    ("private_prose", "Prose (private)", "prose"),
    ("arxiv", "arXiv abstracts", "prose"),
    ("private_code", "Code (private)", "code"),
    ("code_linux", "Linux kernel (C)", "code"),
    ("code_cpython", "CPython (C/Python)", "code"),
    ("code_rust", "Rust compiler", "code"),
    ("code_transformers", "Transformers (Python)", "code"),
    ("code_vscode", "VS Code (TS, 92% AI-coauthored)", "code"),
    ("code_gentoo", "Gentoo (ebuilds, AI banned)", "code"),
]
ALPHA = 0.05

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="2026-11")
ap.add_argument("--anchor", default="together--GLM-5.2")
ap.add_argument("--models", nargs="*", default=["kimi-k3", "qwen4-max", "qwen3p8-max", "glm-5p3", "minimax-m3",
                                                 "together--Inkling"])
a = ap.parse_args()


def bpb(label, stem):
    p = RAW / f"{label}__{stem}_{a.tag}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return d["bpb"] if d.get("chunks_failed", 0) <= 0.05 * max(d.get("chunks_scored", 1), 1) else None


out = {}
print(f"BPB ratio to {a.anchor} ({a.tag}); lower = bigger lead\n")
print(f"{'corpus':34s} {'anchor':>7s} " + " ".join(f"{m.replace('together--', '')[:11]:>11s}" for m in a.models))
for stem, label, kind in CORPORA:
    base = bpb(a.anchor, stem)
    if base is None:
        continue
    cells = []
    for m in a.models:
        v = bpb(m, stem)
        out.setdefault(m, {})[stem] = None if v is None else v / base
        cells.append(f"{v / base:11.3f}" if v else f"{'…':>11s}")
    print(f"{label:34s} {base:7.3f} " + " ".join(cells))

print(f"\nSpread across corpora, and implied effective-compute multiplier vs {a.anchor} (L ∝ C^-{ALPHA}):")
for m in a.models:
    r = {k: v for k, v in out.get(m, {}).items() if v}
    if len(r) < 3:
        continue
    lo_k, hi_k = min(r, key=r.get), max(r, key=r.get)
    mult = {k: (1 / v) ** (1 / ALPHA) for k, v in r.items()}
    print(f"  {m:20s} ratio {r[hi_k]:.3f} ({hi_k}) … {r[lo_k]:.3f} ({lo_k});  "
          f"implied compute ×{mult[hi_k]:,.1f} … ×{mult[lo_k]:,.0f}")
Path(f"results/lead_by_corpus_{a.tag}.json").write_text(json.dumps({"anchor": a.anchor, "ratios": out}, indent=2))
