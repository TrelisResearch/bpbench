"""Fit proxy(sim) -> exact BPB on open models; place closed models with CIs.

Pooled prose (headline) + per-slice fits. Bootstrap: resample calibration
models (outer) and each model's positions (inner) so intervals reflect both
fit and sampling noise.

Reads exact-BPB summaries from results/raw/*.json (open models, teacher-forced
via bpb/score.py) and proxy summaries from results/proxy/*.json (zero-CoT
continuation via proxy/continuation.py). Writes results/closed_placements.json.

Conventions:
- Labels are normalized ('--' -> '/'); '@nothink' stays a distinct condition.
- A model that leaks reasoning into its content stream (uncountable test-time
  thinking; thought_rate falsely reads 0) should be added to EXCLUDE_FIT: its
  point is still printed for reference but never enters a fit.
- Empty continuations (silent refusals) score sim=0 in direct mode — a
  compliance confound, material on code slices. Estimated per pair as
  mode==direct & sim==0 and reported alongside.
- Models whose scoreable rate is below MIN_ECHO on a slice are dropped from
  that slice's fit (self-selected sample).
"""
import glob
import json
import random
from pathlib import Path

MIN_ECHO = 0.10
PROSE = {"hansard_2026-07", "congressional_2026-07"}
SLICES = ["congressional_2026-07", "hansard_2026-07", "code_gentoo_2026-07"]
EXCLUDE_FIT = set()  # add labels of models that leak reasoning into content


def norm(model: str) -> str:
    return model.replace("--", "/")


def mean(xs):
    return sum(xs) / len(xs)


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0] * len(v)
    for k, i in enumerate(order):
        r[i] = k
    return r


def spearman(xs, ys):
    n = len(xs)
    rx, ry = ranks(xs), ranks(ys)
    return 1 - 6 * sum((a - b) ** 2 for a, b in zip(rx, ry)) / (n * (n * n - 1))


def ols(px, py):
    mx, my = mean(px), mean(py)
    b = sum((a - mx) * (c - my) for a, c in zip(px, py)) / sum((a - mx) ** 2 for a in px)
    return my - b * mx, b


# exact BPB per (model, slice) for open models
bpb = {}
for f in glob.glob("results/raw/*.json"):
    s = json.load(open(f))
    bpb.setdefault(s["model"], {})[s["slice"]] = s["bpb"]
prose_bpb = {m: mean([v[s] for s in PROSE]) for m, v in bpb.items()
             if PROSE <= v.keys()}

# proxy detail per (model, slice): sims (scoreable only), rates
sims, scoreable, positions, empties = {}, {}, {}, {}
for f in glob.glob("results/proxy/*.json"):
    s = json.load(open(f))
    m, sl = norm(s["model"]), s["slice"]
    if sl not in SLICES:
        continue
    key = (m, sl)
    det = s["detail"]
    sims[key] = [r["sim"] for r in det if r["echo_ok"]]
    scoreable[key] = s["echo_ok"]
    positions[key] = s["positions"]
    empties[key] = sum(1 for r in det if r.get("mode") == "direct" and r["sim"] == 0.0)

models = sorted({m for m, _ in sims})
open_models = [m for m in models if m in prose_bpb]
closed_models = [m for m in models if m not in bpb and m not in EXCLUDE_FIT]


def slice_sims(m, slcs):
    pooled = []
    for sl in slcs:
        pooled.extend(sims.get((m, sl), []))
    return pooled


def rates(m, slcs):
    sc = sum(scoreable.get((m, sl), 0) for sl in slcs)
    n = sum(positions.get((m, sl), 0) for sl in slcs)
    em = sum(empties.get((m, sl), 0) for sl in slcs)
    return (sc / n if n else 0.0), (em / n if n else 0.0), n


def calibrate(slcs, bpb_of, tag):
    """Fit open models on pooled sims over slcs; place closed models."""
    fit_models = []
    for m in open_models:
        if m in EXCLUDE_FIT or m not in bpb_of:
            continue
        sc_rate, _, n = rates(m, slcs)
        if n == 0 or sc_rate < MIN_ECHO:
            if n:
                print(f"  excluded {m}: scoreable {sc_rate:.2f} < {MIN_ECHO}")
            continue
        fit_models.append(m)
    xs = [mean(slice_sims(m, slcs)) for m in fit_models]
    ys = [bpb_of[m] for m in fit_models]
    n = len(fit_models)
    rho = spearman(xs, ys)
    a0, b0 = ols(xs, ys)
    print(f"\n== {tag}: n={n} open models, Spearman(sim, BPB) = {rho:.3f}, "
          f"fit BPB = {a0:.3f} + {b0:.3f}*sim")
    for m in sorted(fit_models, key=lambda m: bpb_of[m]):
        sc, em, _ = rates(m, slcs)
        print(f"  {m:<22} sim={mean(slice_sims(m, slcs)):.4f} bpb={bpb_of[m]:.3f} "
              f"scoreable={sc:.2f} empty={em:.2f}")

    rng = random.Random(0)
    placements = {}
    detail_by_m = {m: slice_sims(m, slcs) for m in fit_models}
    for m in closed_models + sorted(EXCLUDE_FIT & set(models)):
        target_sims = slice_sims(m, slcs)
        if not target_sims:
            continue
        preds = []
        for _ in range(4000):
            idx = [rng.randrange(n) for _ in range(n)]
            bx = []
            for i in idx:
                d = detail_by_m[fit_models[i]]
                bx.append(mean([d[rng.randrange(len(d))] for _ in range(len(d))]))
            by = [bpb_of[fit_models[i]] for i in idx]
            try:
                a, b = ols(bx, by)
            except ZeroDivisionError:
                continue
            preds.append(a + b * mean([target_sims[rng.randrange(len(target_sims))]
                                       for _ in range(len(target_sims))]))
        preds.sort()
        lo, mid, hi = (preds[int(0.025 * len(preds))], preds[len(preds) // 2],
                       preds[int(0.975 * len(preds))])
        sc, em, npos = rates(m, slcs)
        placements[m] = dict(sim=mean(target_sims), bpb_est=mid, lo=lo, hi=hi,
                             scoreable=sc, empty=em, n=npos,
                             extrapolated=mean(target_sims) > max(xs),
                             excluded_from_fit=m in EXCLUDE_FIT)
    print(f"  -- placements ({tag}) --")
    for m, p in sorted(placements.items(), key=lambda kv: -kv[1]["sim"]):
        flags = ("[EXTRAP]" if p["extrapolated"] else "") + \
                ("[NOFIT]" if p["excluded_from_fit"] else "")
        print(f"  {m:<38} sim={p['sim']:.4f} scoreable={p['scoreable']:.2f} "
              f"empty={p['empty']:.2f} BPB ~ {p['bpb_est']:.3f} "
              f"[{p['lo']:.3f}, {p['hi']:.3f}] {flags}")
    return dict(spearman=rho, n_calibration=n, fit=[a0, b0],
                calibration_models=fit_models, placements=placements)


out = {"pooled_prose": calibrate(sorted(PROSE), prose_bpb, "pooled prose")}
for sl in SLICES:
    bpb_sl = {m: v[sl] for m, v in bpb.items() if sl in v}
    out[sl] = calibrate([sl], bpb_sl, sl)

Path("results/closed_placements.json").write_text(json.dumps(out, indent=2))
print("\nwrote results/closed_placements.json")
