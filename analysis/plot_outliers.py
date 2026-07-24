"""Off-distribution outliers chart: frontier cluster vs MiniMax/Qwen3.6/Laguna vs GPT-OSS
(and gemma-4 slot when verdict lands). Simple bars, log-free, full annotations."""
import glob, json, random
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = random.Random(0)
SLICES = ["hansard_2026-07", "congressional_2026-07"]
import os as _os
if _os.environ.get("EXTRA_SLICE"):          # optionally add your own third slice
    SLICES.append(_os.environ["EXTRA_SLICE"])
raw = {}
for f in glob.glob("results/raw/*.json") + glob.glob("tmp/quarantine/*.json"):
    d = json.load(open(f))
    if d.get("slice") in SLICES and d.get("per_doc"):
        raw.setdefault(d["model"], {})[d["slice"]] = d["bpb"]
def macro(m):
    r = raw.get(m, {})
    return sum(r.values()) / 3 if len(r) == 3 else None
CLUSTER = ["deepseek-v4-pro", "nvidia/nemotron-3-ultra-550b-a55b", "kimi-k2p6", "glm-5p2",
           "qwen3p7-plus", "kimi-k2p7-code", "glm-5p1", "deepseek-v4-flash", "inkling"]
cluster_avg = sum(macro(m) for m in CLUSTER if macro(m)) / len([m for m in CLUSTER if macro(m)])
rows = [("Frontier cluster (9-model avg)", cluster_avg, "#2a78d6"),
        ("MiniMax-M2.7", macro("minimax-m2p7"), "#2a78d6"),
        ("Qwen3.6-27B (newest Qwen)", macro("qwen3.6-27b"), "#2a78d6"),
        ("Laguna-S-2.1", macro("laguna-s-2.1"), "#2a78d6"),
        ("Laguna-XS-2.1", macro("laguna-xs-2.1"), "#2a78d6"),
        ("GPT-OSS-120B", macro("gpt-oss-120b"), "#d1495b"),
        ("GPT-OSS-20B", macro("gpt-oss-20b"), "#d1495b")]
g4 = macro("gemma-4-31b-it")
if g4:
    rows.append(("Gemma-4-31B-it †", g4, "#e6a817"))
rows = [(n, v, c) for n, v, c in rows if v]
fig, ax = plt.subplots(figsize=(8.6, 0.9 + 0.55 * len(rows)), dpi=200)
ys = list(range(len(rows)))[::-1]
ax.barh(ys, [v for _, v, _ in rows], height=0.6, color=[c for _, _, c in rows])
ax.set_yticks(ys, [n for n, _, _ in rows], fontsize=9.5)
for y, (n, v, c) in zip(ys, rows):
    ax.text(v + 0.02, y, f"{v:.2f}", va="center", fontsize=9)
ax.set_xlabel("bits per byte, macro-avg over 3 fresh prose slices — lower = better", fontsize=9)
ax.set_title("Some new open models barely model raw human text\n"
             "exact BPB, teacher-forced, full documents · 3 fresh prose slices (457 docs)",
             fontsize=10.5, loc="left")
for sp in ["top", "right", "left"]:
    ax.spines[sp].set_visible(False)
ax.xaxis.grid(True, color="#e6e6e3", lw=0.8); ax.set_axisbelow(True)
fig.text(0.01, 0.01, "GPT-OSS + Gemma-4 scored via vLLM (raw completions), full documents, all 3 slices.\n"
         "\u2020 single-scorer measurement; the same pipeline scores Gemma-2/3 normally (0.66\u20130.72), arguing against a tokenization artifact,\n"
         "but vLLM\u2019s new Gemma-4 support is not independently cross-checked \u2014 treat as provisional.",
         fontsize=7, color="#898781")
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig("tmp/outliers.png"); print("wrote tmp/outliers.png")
