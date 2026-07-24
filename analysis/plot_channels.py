"""FINAL channels chart — true BPB vs completions vs chat vs echo, all 9 open models.
All-docs design (K=3, n=32, doc-bootstrap CI). Writes tmp/final_channels.png."""
import glob, json, os, random
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = random.Random(0)
SLICES = ["hansard_2026-07", "congressional_2026-07"]
import os as _os
if _os.environ.get("EXTRA_SLICE"):          # optionally add your own third slice
    SLICES.append(_os.environ["EXTRA_SLICE"])
PRETTY = {"deepseek-v4-pro": "DeepSeek-V4-Pro", "kimi-k2p6": "Kimi-K2.6",
          "deepseek-v4-flash": "DeepSeek-V4-Flash", "glm-5p2": "GLM-5.2", "glm-5p1": "GLM-5.1",
          "kimi-k2p7-code": "Kimi-K2.7-Code", "qwen3p7-plus": "Qwen3.7-Plus",
          "laguna-s-2.1": "Laguna-S-2.1", "laguna-xs-2.1": "Laguna-XS-2.1", "inkling": "Inkling"}

raw = {}
for f in glob.glob("results/raw/*.json"):
    d = json.load(open(f))
    if d.get("slice") in SLICES and d.get("per_doc"):
        raw.setdefault(d["model"], {})[d["slice"]] = [(x["bits"], x["bytes"]) for x in d["per_doc"]]


def macro_x(m, B=1200):
    pds = raw.get(m, {})
    if len(pds) < 3:
        return None
    def one(sample):
        return sum(sum(b for b, _ in s) / sum(y for _, y in s) for s in sample) / len(sample)
    pt = one([pds[s] for s in SLICES])
    boots = sorted(one([[pds[s][R.randrange(len(pds[s]))] for _ in pds[s]] for s in SLICES])
                   for _ in range(B))
    return pt, pt - boots[int(.025 * B)], boots[int(.975 * B)] - pt


est = {}
for f in glob.glob("tmp/open_full/*.json") + glob.glob("tmp/vllm_full/*.json"):
    d = json.load(open(f))
    if d.get("positions") == 1365 and "comp_macro" in d:
        est.setdefault(d["model"], {}).update(
            comp=(d["comp_macro"], d["comp_ci"]), chat=(d["chat_macro"], d["chat_ci"]))
if os.path.exists("results/inkling/estimate.json"):
    d = json.load(open("results/inkling/estimate.json"))
    est.setdefault("inkling", {}).update(comp=(d["comp_macro"], d["comp_ci"]),
                                         chat=(d["chat_macro"], d["chat_ci"]))
for f in glob.glob("tmp/open_echo/*.json"):
    d = json.load(open(f))
    if "echo_macro" in d:
        est.setdefault(d["model"], {})["echo"] = (d["echo_macro"], d["echo_ci"], d.get("adherence"))

models = sorted([m for m in est if macro_x(m) and "comp" in est[m]], key=lambda m: macro_x(m)[0])
fig, ax = plt.subplots(figsize=(9.2, 1.2 + 0.82 * len(models)), dpi=200)
ys = list(range(len(models)))[::-1]
SPEC = [("echo", "#16a085", "o", "echo-chat est."), ("chat", "#e6a817", "o", "plain-chat est."),
        ("comp", "#2a78d6", "o", "completions est."), ]
first = True
for y, m in zip(ys, models):
    t, tl, th = macro_x(m)
    vals = [t]
    for key, col, mk, lab in SPEC:
        if key in est[m]:
            v = est[m][key]
            vals.append(v[0])
            ax.errorbar(v[0], y, xerr=[[v[1][0]], [v[1][1]]], fmt=mk, ms=7, color=col, ecolor=col,
                        elinewidth=0.9, capsize=2, alpha=0.9, zorder=3, label=lab if first else "")
    ax.plot([min(vals), max(vals)], [y, y], "-", color="#e2e2e2", lw=1.4, zorder=1)
    ax.errorbar(t, y, xerr=[[tl], [th]], fmt="D", ms=8, color="#111", ecolor="#111",
                elinewidth=0.9, capsize=2, zorder=4, label="true BPB (logprobs)" if first else "")
    first = False
labels = []
for m in models:
    lab = PRETTY.get(m, m)
    if "echo" in est[m] and est[m]["echo"][2] is not None and est[m]["echo"][2] < 0.9:
        lab += f"  (echo adh {est[m]['echo'][2]:.0%})"
    labels.append(lab)
ax.set_yticks(ys, labels, fontsize=9.5)
for tk in ax.get_yticklabels():
    tk.set_fontweight("bold")
ax.set_xlabel("bits per byte — lower = better · all error bars: 95% CI over documents", fontsize=9)
ax.set_title(f"True BPB vs three sampled estimators — {len(models)} open models",
             fontsize=11.5, loc="left", color="#111", pad=34)
fig.text(0.005, 0.955,
         "Data: 3 fresh prose slices (Hansard 147 + Congress 259 + private 51 docs) · true BPB: every token, full docs\n"
         "Estimators: 3 positions/doc = 1,365 positions × 32 samples · reasoning disabled (verified)",
         fontsize=8, color="#52514e", ha="left", va="top")
ax.legend(loc="upper right", fontsize=8, framealpha=0.95, ncol=1)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#bcbcbc"); ax.xaxis.grid(True, color="#e6e6e3", lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("tmp/final_channels.png")
print(f"wrote tmp/final_channels.png with {len(models)}: {models}")
