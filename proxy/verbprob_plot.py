"""Open verbprob calibration WITH error bars (bootstrap over probes on the proxy axis).
Demonstrates verbprob->BPB on 2025-26 open models; confounds (small/nemotron) flagged."""
import glob, json, random
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = random.Random(0)
SMALL = {"qwen2.5-7b", "llama-3.1-8b"}
rows = [json.load(open(f)) for f in glob.glob("tmp/verbprob_wide/*.json")]


def ci(xs):
    m = sum(xs)/len(xs)
    boot = sorted(sum(xs[R.randrange(len(xs))] for _ in xs)/len(xs) for _ in range(2000))
    return m, m - boot[50], boot[1949] - m


def spearman(xs, ys):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0]*len(v)
        for k, i in enumerate(o): r[i] = k
        return r
    rx, ry = rk(xs), rk(ys); n = len(xs)
    return 1 - 6*sum((a-b)**2 for a, b in zip(rx, ry))/(n*(n*n-1))


clean = [r for r in rows if r["label"] != "nemotron" and r["label"] not in SMALL]
rho = spearman([r["verbSurp"] for r in clean], [r["bpb"] for r in clean])
xs = [r["verbSurp"] for r in clean]; ys = [r["bpb"] for r in clean]
n = len(xs); sx = sum(xs); sy = sum(ys); sxx = sum(x*x for x in xs); sxy = sum(x*y for x, y in zip(xs, ys))
a = (n*sxy - sx*sy)/(n*sxx - sx*sx); b = (sy - a*sx)/n

fig, ax = plt.subplots(figsize=(9.5, 6.5), dpi=150)
gx = [min(xs)-0.1, max(xs)+0.3]
ax.plot(gx, [a*x+b for x in gx], "--", color="#999", lw=1.1, label=f"fit on clean set (Spearman {rho:+.2f}, n={n})")
for r in rows:
    m, lo, hi = ci(r["surps"])
    lab = r["label"]
    if lab == "nemotron": c, tag = "#d62728", " (outlier, excl.)"
    elif lab in SMALL: c, tag = "#eb6834", " (small→excl.)"
    elif "gemma" in lab: c, tag = "#2ca02c", ""
    else: c, tag = "#2a78d6", ""
    ax.errorbar(m, r["bpb"], xerr=[[lo], [hi]], fmt="o", ms=8, color=c, ecolor=c, capsize=3, zorder=3)
    ax.annotate(lab + tag, (m, r["bpb"]), xytext=(6, 3), textcoords="offset points", fontsize=8, color=c)
ax.set_xlabel("verbprob: verbalized next-word surprisal (bits) — blind, high-reasoning — 95% CI over probes")
ax.set_ylabel("exact BPB (Hansard)")
ax.set_title(f"Open-weight calibration: ask-the-model next-word probabilities vs true BPB\n"
             f"clean 2025-26 models Spearman {rho:+.2f}; blue=frontier green=gemma  orange=small(excl) red=nemotron(excl)")
ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
fig.tight_layout(); fig.savefig("tmp/open_calib_ci.png"); print(f"wrote tmp/open_calib_ci.png  clean Spearman={rho:+.2f}")
