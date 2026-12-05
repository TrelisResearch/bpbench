"""Charts for the November 2026 follow-up (corpus dependence of BPB progress).

Reads results/qwen_chain_<tag>.json (analysis/qwen_chain.py) and
results/lead_by_corpus_<tag>.json (analysis/lead_by_corpus.py); writes PNGs to
results/charts_<tag>/.

Conventions carried over from analysis/make_charts.py: same palette; private
sources are never named (DATASETS.md disclosure policy). Colour means the same
thing on every chart: blue = prose corpus, orange = code corpus.

Usage: uv run analysis/make_charts_nov.py [--tag 2026-11]
"""
import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SURFACE = "#fcfcfb"
INK, SUB, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASE = "#e1e0d9", "#c3c2b7"
KIND_COLOR = {"prose": "#2a78d6", "code": "#eb6834"}  # validated: dataviz validate_palette.js, light mode
ALPHA, ALPHA_LO, ALPHA_HI = 0.05, 0.04, 0.08

CORPORA = [  # (slice stem, public label, kind) — private sources are not named
    ("hansard", "UK Parliament speech", "prose"),
    ("congressional", "US Congress speech", "prose"),
    ("private_prose", "Prose (private)", "prose"),
    ("arxiv", "arXiv abstracts", "prose"),
    ("private_code", "Code (private)", "code"),
    ("code_linux", "Linux kernel", "code"),
    ("code_cpython", "CPython", "code"),
    ("code_rust", "Rust compiler", "code"),
    ("code_transformers", "HF Transformers", "code"),
    ("code_vscode", "VS Code", "code"),
    ("code_gentoo", "Gentoo ebuilds", "code"),
]
LABEL = {s: l for s, l, _ in CORPORA}
KIND = {s: k for s, _, k in CORPORA}
CHAIN = [  # (results label, display, HF release date, params)
    ("vllm--Qwen1.5-7B", "Qwen1.5-7B", date(2024, 1, 22), "7.7B"),
    ("vllm--Qwen2-7B", "Qwen2-7B", date(2024, 6, 4), "7.6B"),
    ("vllm--Qwen2.5-7B", "Qwen2.5-7B", date(2024, 9, 15), "7.6B"),
    ("vllm--Qwen3-8B-Base", "Qwen3-8B", date(2025, 4, 28), "8.2B"),
    ("vllm--Qwen3.5-9B-Base", "Qwen3.5-9B", date(2026, 2, 26), "9.7B"),
]

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="2026-11")
ap.add_argument("--exclude", nargs="*", default=[], help="slice stems to leave out, e.g. code_gentoo")
ap.add_argument("--suffix", default="", help="appended to output file names, e.g. _no_gentoo")
a = ap.parse_args()
OUT = Path(f"results/charts_{a.tag}")
OUT.mkdir(parents=True, exist_ok=True)
CORPORA = [c for c in CORPORA if c[0] not in a.exclude]
N_WORD = {9: "nine", 10: "ten", 11: "eleven"}.get(len(CORPORA), str(len(CORPORA)))

SHARE_FILE = Path(f"results/ai_trailer_share_{a.tag}.json")
AI_NOTE = ""
if SHARE_FILE.exists():
    sh = json.loads(SHARE_FILE.read_text())
    parts = []
    for stem, v in sh.items():
        if stem in LABEL and stem not in a.exclude:
            pc = 100 * v["ai_tagged"] / v["n"]
            parts.append(f"{LABEL[stem]} {'<1' if 0 < pc < 1 else round(pc)}%")
    AI_NOTE = "Commits carrying an AI-assistance tag (a lower bound on AI use): " + ", ".join(parts) + "."
STAMP = "Trelis Research, 5 Dec 2026."

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "text.color": INK, "axes.edgecolor": BASE, "axes.labelcolor": SUB,
    "xtick.color": SUB, "ytick.color": SUB, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def style_ax(ax, grid="x"):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    getattr(ax, f"{grid}axis").grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def titles(fig, title, subtitle):
    fig.text(0.02, 0.965, title, fontsize=13.5, fontweight="bold", ha="left", va="top")
    fig.text(0.02, 0.905, subtitle, fontsize=9.5, color=SUB, ha="left", va="top")


def footer(fig, note):
    fig.text(0.02, 0.015, note, fontsize=7.5, color=MUTED, ha="left", va="bottom")


def kind_legend(target, loc, bars=False, **kw):
    """Prose/code legend on an Axes or a Figure. bars=True draws square swatches."""
    style = dict(lw=0, marker="s", markersize=8) if bars else dict(lw=2, marker="o", markersize=6)
    handles = [Line2D([0], [0], color=KIND_COLOR[k], label=lab, **style)
               for k, lab in (("prose", "Prose corpus"), ("code", "Code corpus"))]
    target.legend(handles=handles, loc=loc, frameon=False, fontsize=9, labelcolor=SUB, **kw)


def spread(positions, gap):
    """Nudge label y-positions apart so neighbours are at least `gap` apart (order preserved)."""
    order = sorted(range(len(positions)), key=lambda i: positions[i])
    ys = [positions[i] for i in order]
    for _ in range(200):
        moved = False
        for i in range(len(ys) - 1):
            d = ys[i + 1] - ys[i]
            if d < gap - 1e-9:
                shift = (gap - d) / 2
                ys[i] -= shift
                ys[i + 1] += shift
                moved = True
        if not moved:
            break
    out = [0.0] * len(positions)
    for rank, i in enumerate(order):
        out[i] = ys[rank]
    return out


# 1 — same-size open-weights chain: BPB indexed to the oldest model, per corpus ------------
qc = json.loads(Path(f"results/qwen_chain_{a.tag}.json").read_text())
fig, ax = plt.subplots(figsize=(9, 5.8), dpi=200)
fig.subplots_adjust(left=0.07, right=0.76, top=0.84, bottom=0.19)
xs = [d for _, _, d, _ in CHAIN]
ends, stems = [], []
for stem, label, kind in CORPORA:
    vals = [qc["bpb"][stem][m] for m, *_ in CHAIN]
    if any(v is None for v in vals):
        continue
    idx = [100 * v / vals[0] for v in vals]
    ax.plot(xs, idx, color=KIND_COLOR[kind], lw=2, marker="o", markersize=5.5,
            markeredgecolor=SURFACE, markeredgewidth=1.2, alpha=0.95, zorder=3)
    ends.append(idx[-1])
    stems.append(stem)
label_y = spread(ends, 2.25)
x_text = mdates.date2num(xs[-1]) + 30
for stem, y_end, y_lab in zip(stems, ends, label_y):
    ax.plot([mdates.date2num(xs[-1]) + 6, x_text - 5], [y_end, y_lab], color=BASE, lw=0.7, clip_on=False)
    ax.text(x_text, y_lab, f"{LABEL[stem]}  −{100 - y_end:.0f}%", fontsize=8.6, color=INK, va="center",
            ha="left", clip_on=False)
ax.axhline(100, color=BASE, lw=1)
ax.set_xticks(xs, [f"{name}\n{d.strftime('%b %Y')}" for _, name, d, _ in CHAIN], fontsize=8.4)
ax.set_xlim(mdates.date2num(xs[0]) - 25, mdates.date2num(xs[-1]) + 20)
ax.set_ylim(5 * int((min(ends) - 3) // 5), 103)
ax.set_ylabel("Bits per byte, Qwen1.5-7B = 100 (lower = better)", fontsize=9)
ax.tick_params(axis="y", labelsize=8.5)
style_ax(ax, grid="y")
kind_legend(ax, "lower left")
drop = {k: [100 - e for e, st in zip(ends, stems) if KIND[st] == k] for k in ("prose", "code")}
titles(fig, "Same-size open models over two years: prose loss fell "
            f"{min(drop['prose']):.0f}–{max(drop['prose']):.0f}%, code loss "
            f"{min(drop['code']):.0f}–{max(drop['code']):.0f}%",
       "Qwen 7–9B base (pretrained-only) models, each scored on the same text written in Nov 2026 — after every model's cutoff")
footer(fig, "Exact bits per byte from teacher-forced logprobs (self-hosted vLLM), ~1 MB per corpus (private prose: 0.1 MB). "
            "Sizes: 7.7B, 7.6B, 7.6B, 8.2B, 9.7B parameters.\n"
            "Code = commit messages + diffs sampled from each repository. "
            f"Private corpora are held-out sources and are not named. {STAMP}\n" + AI_NOTE)
fig.savefig(OUT / f"qwen_chain_by_corpus{a.suffix}.png")
plt.close(fig)

# 2 — lead over the anchor model, by corpus ---------------------------------------------
lead = json.loads(Path(f"results/lead_by_corpus_{a.tag}.json").read_text())["ratios"]
PANELS = [("kimi-k3", "Kimi K3"), ("qwen4-max", "Qwen4-Max")]
rows = sorted([s for s, _, _ in CORPORA if lead["kimi-k3"].get(s)], key=lambda s: -lead["kimi-k3"][s])
fig, axes = plt.subplots(1, 2, figsize=(9, 5.4), dpi=200, sharey=True)
fig.subplots_adjust(left=0.19, right=0.97, top=0.80, bottom=0.20, wspace=0.08)
ys = list(range(len(rows)))[::-1]
XMAX = 10 * int(max(100 * (1 - lead[m][s]) for m, _ in PANELS for s in rows) // 10 + 1)
for ax, (m, name) in zip(axes, PANELS):
    vals = [100 * (1 - lead[m][s]) for s in rows]
    ax.barh(ys, vals, height=0.6, color=[KIND_COLOR[KIND[s]] for s in rows])
    for y, v in zip(ys, vals):
        ax.text(v + 0.6, y, f"{v:.0f}%", va="center", fontsize=8.5, color=SUB)
    ax.set_xlim(0, XMAX + 2)
    ax.set_xticks(range(0, XMAX + 1, 10), ["0"] + [f"{t}%" for t in range(10, XMAX + 1, 10)], fontsize=8.5)
    ax.set_title(name, fontsize=10.5, fontweight="bold", loc="left", color=INK, pad=6)
    ax.set_xlabel("Bits per byte below GLM-5.2", fontsize=9)
    style_ax(ax)
axes[0].set_yticks(ys, [LABEL[s] for s in rows], fontsize=9)
kind_legend(fig, "upper right", bars=True, ncol=2, bbox_to_anchor=(0.975, 0.875), columnspacing=1.6, handletextpad=0.3)
titles(fig, "How far ahead is the newer model? It depends which text you score",
       f"Lead over GLM-5.2 in exact bits per byte, on {N_WORD} corpora all written in Nov 2026 (after every model's release)")
footer(fig, "Exact bits per byte from provider-returned teacher-forced logprobs (served models, not pretraining checkpoints). "
            f"Same documents for every model.\nPrivate corpora are held-out sources and are not named. {STAMP}\n" + AI_NOTE)
fig.savefig(OUT / f"lead_by_corpus{a.suffix}.png")
plt.close(fig)

# 3 — the same lead converted to "effective compute" ------------------------------------
fig, ax = plt.subplots(figsize=(9, 5.4), dpi=200)
fig.subplots_adjust(left=0.19, right=0.95, top=0.82, bottom=0.19)
for y, s in zip(ys, rows):
    r = lead["kimi-k3"][s]
    mid, lo, hi = ((1 / r) ** (1 / e) for e in (ALPHA, ALPHA_HI, ALPHA_LO))
    ax.plot([lo, hi], [y, y], color=KIND_COLOR[KIND[s]], lw=2, alpha=0.45, solid_capstyle="round", zorder=2)
    ax.plot([mid], [y], marker="o", markersize=7.5, color=KIND_COLOR[KIND[s]], markeredgecolor=SURFACE,
            markeredgewidth=1.4, zorder=3)
    shown = round(mid, -2) if mid >= 1000 else round(mid, -1) if mid >= 100 else round(mid)  # ~2 sig. figures
    ax.text(hi * 1.35, y, f"×{shown:,.0f}", va="center", fontsize=8.8, color=INK)
ax.set_xscale("log")
TICKS = [(10, "×10"), (100, "×100"), (1e3, "×1,000"), (1e4, "×10,000"), (1e5, "×100,000"), (1e6, "×1,000,000")]
top = max((1 / lead["kimi-k3"][s]) ** (1 / ALPHA_LO) for s in rows)
TICKS = [t for t in TICKS if t[0] <= top * 30]
ax.set_xlim(3, TICKS[-1][0] * 1.2)
ax.set_xticks([t for t, _ in TICKS], [l for _, l in TICKS], fontsize=8.5)
ax.set_yticks(ys, [LABEL[s] for s in rows], fontsize=9)
ax.set_xlabel("Implied compute multiplier, Kimi K3 vs GLM-5.2 (log scale)", fontsize=9)
ax.minorticks_off()
style_ax(ax)
kind_legend(ax, "upper right")
titles(fig, f"One pair of models, {N_WORD} answers to “how much effective compute?”",
       "Kimi K3's loss lead over GLM-5.2 on each corpus, converted to a compute multiplier with a standard scaling law")
footer(fig, f"Back-of-envelope: loss proportional to compute^(−α), no loss floor. Dot: α = {ALPHA} (Kaplan et al. 2020); "
            f"bar: α from {ALPHA_HI} to {ALPHA_LO}. Illustrates sensitivity to the corpus,\nnot a measurement of "
            f"anyone's training compute. Same lead-by-corpus data as the previous chart. {STAMP}")
fig.savefig(OUT / f"effective_compute_by_corpus{a.suffix}.png")
plt.close(fig)

print(f"wrote 3 charts to {OUT}/")
