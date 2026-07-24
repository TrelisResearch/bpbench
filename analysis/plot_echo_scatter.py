"""Echo scatter — echo-chat estimate (y) vs true BPB (x), open models; plain-chat ghosted
for contrast. Fit line through echo points. Writes tmp/echo_scatter.png."""
import glob, json, os, random
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from adjustText import adjust_text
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


echo, chat = {}, {}
# v1 as base, v2 (min-adherent rule) overrides per model as it lands; laguna separate
for f in glob.glob("tmp/open_echo/*.json") + glob.glob("tmp/laguna_echo/*.json") + glob.glob("tmp/echo_final/*.json") + glob.glob("tmp/open_echo_v2/*.json"):
    d = json.load(open(f))
    key = "echo_macro" if "echo_macro" in d else "echo_bpb"
    if key in d:
        ci = d.get("echo_ci", d.get("ci95"))
        echo[d["model"]] = (d[key], ci, d.get("adherence"))
if os.path.exists("results/inkling/echo.json"):   # n=32 redo — comparable now
    d = json.load(open("results/inkling/echo.json"))
    if d.get("n_samples") == 32:
        echo["inkling"] = (d["echo_macro"], d["echo_ci"], d.get("adherence"))
for f in glob.glob("tmp/open_full/*.json") + glob.glob("tmp/vllm_full/*.json"):
    d = json.load(open(f))
    if "chat_macro" in d:
        chat[d["model"]] = d["chat_macro"]
if os.path.exists("results/inkling/estimate.json"):
    chat["inkling"] = json.load(open("results/inkling/estimate.json"))["chat_macro"]

models = sorted([m for m in echo if macro_x(m)], key=lambda m: macro_x(m)[0])
fig, ax = plt.subplots(figsize=(8.6, 8.2), dpi=150)
xs_all = [macro_x(m)[0] for m in models]; ys_all = [echo[m][0] for m in models]
ghost = [chat[m] for m in models if m in chat]
lo = min(ys_all + ghost + [0.45]) - 0.04; hi = max(xs_all + [0.7]) + 0.05
ax.plot([lo, hi], [lo, hi], "--", color="#bbb", lw=1, zorder=1, label="y = x")
texts = []
# THREE-BAND ADHERENCE POLICY (derived from measured selection bias ~0.15 bits/byte per
# unit non-adherence, calibrated on GLM-5.1; tolerance = half our placement CI):
#   clean >=90% | marginal 75-90%: square marker + one-sided upward bias allowance
#   0.15*(1-adh) added to the upper error | excluded <75%: grey, out of fit
ADH_MIN, ADH_CLEAN, BIAS_SLOPE = 0.75, 0.90, 0.15
for m in models:
    (x, xl, xh) = macro_x(m); (y, ci, adh) = echo[m]
    band = "clean" if (adh is None or adh >= ADH_CLEAN) else ("marginal" if adh >= ADH_MIN else "excluded")
    col = {"clean": "#16a085", "marginal": "#0e7a66", "excluded": "#b9c4c1"}[band]
    mk = {"clean": "o", "marginal": "s", "excluded": "o"}[band]
    yerr_hi = ci[1] + (BIAS_SLOPE * (1 - adh) if band == "marginal" else 0)
    ax.errorbar(x, y, xerr=[[xl], [xh]], yerr=[[ci[0]], [yerr_hi]], fmt=mk, ms=7.5,
                color=col, ecolor=col, elinewidth=1, alpha=0.75, capsize=2, zorder=4)
    lab = PRETTY.get(m, m) + (f" ({adh:.0%} adh)" if adh is not None and adh < ADH_CLEAN else "")
    texts.append(ax.text(x, y, lab, fontsize=7.5, color=("#8a9490" if band == "excluded" else "#0a5c4a")))
# fit through echo points (adherent-only)
fitm = [m for m in models if not (echo[m][2] is not None and echo[m][2] < ADH_MIN)]
xs_f = [macro_x(m)[0] for m in fitm]; ys_f = [echo[m][0] for m in fitm]
n = len(xs_f); sx = sum(xs_f); sy = sum(ys_f)
sxx = sum(v*v for v in xs_f); sxy = sum(a*b for a, b in zip(xs_f, ys_f))
if n >= 4 and (max(xs_f) - min(xs_f)) > 0.05:
    a_ = (n*sxy - sx*sy) / (n*sxx - sx*sx); b_ = (sy - a_*sx) / n
    ax.plot([lo, hi], [a_*lo + b_, a_*hi + b_], ":", color="#16a085", lw=1.3, zorder=2,
            label="echo fit")
adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#999", lw=0.5), expand=(1.3, 1.7))
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
ax.set_xlabel("true BPB — macro over 3 slices (457 docs, all tokens, teacher-forced)")
ax.set_ylabel("echo-chat sampled estimate — 1,365 positions (3/doc, all 457 docs), n=32, no reasoning")
ax.set_title(f"Echo-chat estimator vs true BPB — {len(models)} open models\n"
             "echo protocol: full context + 'Begin exactly with: \"<last 8 words>\"' · "
             "extract word after anchor\nsquare + widened upper bar = adherence 75-90% "
             "(one-sided bias allowance) · grey = <75%, excluded from fit",
             fontsize=9.5, loc="left")
ax.legend(loc="lower right", fontsize=8); ax.grid(True, alpha=0.22)
fig.tight_layout(); fig.savefig("tmp/echo_scatter.png")
print(f"wrote tmp/echo_scatter.png with {len(models)}: {models}")
