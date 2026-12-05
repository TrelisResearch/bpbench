"""Within-repository test of H2: is the newer model's gain larger on commits that carry an
AI-assistance trailer than on commits that do not?

Same repo, same language, same month — only the trailer differs. Trailers undercount AI
use (no trailer does NOT mean human-written), so a null result is weak evidence.

Per-doc scores carry no ids, so docs are aligned to the slice by position and the
alignment is verified by byte length; a model/slice pair that does not align is skipped.

Usage: uv run analysis/ai_trailer_split.py [--tag 2026-11]
"""
import argparse
import json
import random
from pathlib import Path

RAW = Path("results/raw")
REPOS = ["code_transformers", "code_cpython", "code_linux", "code_vscode"]
PAIRS = [  # (newer, older, label)
    ("vllm--Qwen3.5-9B-Base", "vllm--Qwen1.5-7B", "Qwen1.5 -> Qwen3.5 (base, same size)"),
    ("vllm--Qwen2.5-7B", "vllm--Qwen2-7B", "Qwen2 -> Qwen2.5 (base)"),
    ("kimi-k3", "together--GLM-5.2", "Kimi K3 vs GLM-5.2"),
    ("qwen4-max", "together--GLM-5.2", "Qwen4-Max vs GLM-5.2"),
]
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="2026-11")
a = ap.parse_args()


def per_doc(model, stem, docs):
    p = RAW / f"{model}__{stem}_{a.tag}.json"
    if not p.exists():
        return None
    pd = json.loads(p.read_text()).get("per_doc")
    if not pd or len(pd) != len(docs):
        return None
    if any(x["bytes"] != len(d["text"].encode("utf-8")) for x, d in zip(pd, docs)):
        return None
    return [x["bits"] for x in pd]


def gain(new, old, idx):
    return 100 * (1 - sum(new[i] for i in idx) / sum(old[i] for i in idx))


share = {}
for stem in ["code_linux", "code_rust", "code_cpython", "code_transformers", "code_vscode"]:
    f = Path(f"data/slices/{stem}_{a.tag}.jsonl")
    if f.exists():
        rows = [json.loads(l) for l in f.open()]
        share[stem] = {"n": len(rows), "ai_tagged": sum(bool(r.get("ai_trailer")) for r in rows)}
Path(f"results/ai_trailer_share_{a.tag}.json").write_text(json.dumps(share, indent=2))

rng = random.Random(0)
for stem in REPOS:
    docs = [json.loads(l) for l in open(f"data/slices/{stem}_{a.tag}.jsonl")]
    ai = [i for i, d in enumerate(docs) if d.get("ai_trailer")]
    no = [i for i, d in enumerate(docs) if not d.get("ai_trailer")]
    print(f"\n{stem}: {len(ai)} commits with an AI trailer, {len(no)} without")
    if min(len(ai), len(no)) < 10:
        print("  too few in one group — skipped")
        continue
    for newer, older, label in PAIRS:
        n, o = per_doc(newer, stem, docs), per_doc(older, stem, docs)
        if n is None or o is None:
            print(f"  {label:38s} per-doc scores missing or misaligned — skipped")
            continue
        g_ai, g_no = gain(n, o, ai), gain(n, o, no)
        diffs = []
        for _ in range(2000):
            b_ai = [rng.choice(ai) for _ in ai]
            b_no = [rng.choice(no) for _ in no]
            diffs.append(gain(n, o, b_ai) - gain(n, o, b_no))
        diffs.sort()
        print(f"  {label:38s} gain with trailer {g_ai:5.1f}%   without {g_no:5.1f}%   "
              f"difference {g_ai - g_no:+5.1f} pts (95% CI {diffs[50]:+.1f} … {diffs[1949]:+.1f})")
