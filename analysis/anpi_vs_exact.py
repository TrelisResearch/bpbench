"""Independent check of the Anpaure Pretraining Index (ANPI v2) against our exact BPB.

ANPI estimates pretraining loss for any chat model from two black-box tests
(fill-in-the-blank + pick-the-real-continuation), mapped onto OpenAI's loss scale.
We never tuned anything on ANPI, and ANPI was not calibrated on our corpus, so
our exact teacher-forced BPB on fresh parliamentary speech / AI-ban code is an
independent test: how well does the black-box estimate predict exact BPB?

ANPI values: OpenAI-scale estimate, read from anpaure.github.io/pretraining-index
on 2026-12-05 (ANPI v2). Only models where the served checkpoint clearly matches.

Usage: uv run analysis/anpi_vs_exact.py [--tag 2026-07]
"""
import argparse
import json
from pathlib import Path

import numpy as np

RAW = Path("results/raw")
ANPI = {  # our results label -> (ANPI name, OpenAI-scale estimate)
    "kimi-k3": ("Kimi K3", 0.849),
    "qwen4-max": ("Qwen4 Max", 0.857),
    "kimi-k2p6": ("Kimi K2.6", 0.884),
    "glm-5p1": ("GLM-5.1", 0.895),
    "glm-5p2": ("GLM-5.2", 0.896),
    "glm-5p3": ("GLM-5.3", 0.899),
    "qwen3p7-plus": ("Qwen3.7-Plus", 0.908),
    "together--Inkling": ("Inkling", 0.919),
    "qwen3.6-27b": ("Qwen3.6-27B", 0.922),
    "minimax-m3": ("MiniMax M3", 0.937),
    "gpt-oss-120b": ("gpt-oss-120b", 0.982),
    "gpt-oss-20b": ("gpt-oss-20b", 1.001),
}
# ANPI itself flags these: raw-text BPB is unusable for gpt-oss (chat-only weights),
# and small models are under-predicted. Reported separately from the in-range fit.
OUT_OF_RANGE = {"gpt-oss-120b", "gpt-oss-20b", "qwen3.6-27b"}
DOMAINS = {"prose": ["hansard", "congressional"], "code": ["code_gentoo", "private_code"]}


def domain_bpb(label, slices, tag):
    vals = []
    for s in slices:
        p = RAW / f"{label}__{s}_{tag}.json"
        if not p.exists():
            return None
        vals.append(json.loads(p.read_text())["bpb"])
    return float(np.mean(vals))


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def loo_error(x, y):
    """Leave-one-out mean abs % error of a log-linear fit ln(y) = a + b*ln(x)."""
    errs = []
    for i in range(len(x)):
        m = np.ones(len(x), bool)
        m[i] = False
        b, a = np.polyfit(np.log(x[m]), np.log(y[m]), 1)
        errs.append(abs(np.exp(a + b * np.log(x[i])) / y[i] - 1))
    return float(np.mean(errs)), float(np.max(errs))


ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="2026-07")
tag = ap.parse_args().tag

for dom, slices in DOMAINS.items():
    rows = [(lab, name, est, domain_bpb(lab, slices, tag)) for lab, (name, est) in ANPI.items()]
    rows = [r for r in rows if r[3] is not None]
    print(f"\n=== {dom} ({tag}) — exact BPB vs ANPI estimate ===")
    for lab, name, est, bpb in sorted(rows, key=lambda r: r[2]):
        print(f"  {name:14s} ANPI {est:.3f}   exact {bpb:.4f}" + ("   (out of range)" if lab in OUT_OF_RANGE else ""))
    inr = [r for r in rows if r[0] not in OUT_OF_RANGE]
    if len(inr) >= 4:
        x, y = np.array([r[2] for r in inr]), np.array([r[3] for r in inr])
        mean_e, max_e = loo_error(x, y)
        print(f"  in-range (n={len(inr)}): Pearson {np.corrcoef(x, y)[0, 1]:+.3f}  Spearman {spearman(x, y):+.3f}  "
              f"LOO error {mean_e:.1%} (worst {max_e:.1%})")
        print(f"  spread of exact BPB in range: {y.min():.3f}–{y.max():.3f} ({y.max() / y.min() - 1:.0%})")
        b, a = np.polyfit(np.log(x), np.log(y), 1)
        for lab, name, est, bpb in rows:
            if lab in OUT_OF_RANGE:
                pred = np.exp(a + b * np.log(est))
                print(f"  out-of-range {name:14s} predicted {pred:.3f} vs exact {bpb:.3f} ({pred / bpb - 1:+.0%})")
