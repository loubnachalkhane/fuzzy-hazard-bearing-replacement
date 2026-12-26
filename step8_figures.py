"""
Fuzzy bearing replacement - Step 8: paper figures as PNG.

Reads only the result files already produced (steps 1-7); nothing is recomputed
except the rule map (fig07), which evaluates the frozen fuzzy_A rules directly.
Each figure is made independently: if one input file is missing, that figure is
skipped with a message and the others are still produced.

Output: results_fuzzy/figures/
  fig02_memberships.png          membership functions (abnormality, trend, persistence)
  fig05_indicators.png           abnormality, trend, persistence over life, 4 XJTU-SY bearings
  fig06_lead_times.png           warning lead time per bearing, both rigs
  fig07_rule_map.png             affordable wait of each fitted fuzzy rule (interpretability)
  fig08_hmax_xjtu.png            affordable wait vs true remaining life, 4 XJTU-SY bearings
  fig08_hmax_pronostia.png       same, 4 PRONOSTIA bearings (complete test recordings)
  fig09_coverage.png             safe-wait coverage vs the 6 % target, both rigs
  fig10_reliability.png          reliability diagram, 60-minute horizon, both rigs
  fig11_tradeoff.png             failures vs wasted life, per model and preparation time
  fig12_cost.png                 cost per operating hour vs failure/planned cost ratio
  fig13_forest.png               pooled bootstrap (26 bearings): differences with 95 % CI
  fig15_truncated_vs_full.png    where the truncated PRONOSTIA recordings stop

Run:   python step8_figures.py
"""

import argparse
import json
import os
import traceback

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RHO = 0.06
DPI = 300
# Okabe-Ito colour-blind-safe palette, identical in every figure
COL = {"fuzzy_A": "#0072B2", "crisp_A": "#E69F00", "phm": "#009E73", "weibull_lp": "#CC79A7"}
LAB = {"fuzzy_A": "Fuzzy (proposed)", "crisp_A": "Crisp rules", "phm": "Weibull PH (prior art)",
       "weibull_lp": "Weibull, age only"}
MODELS = ["fuzzy_A", "crisp_A", "phm", "weibull_lp"]
XJTU_SHOW = ["Bearing1_1", "Bearing2_2", "Bearing3_3", "Bearing3_5"]
PRON_SHOW = ["Bearing1_3", "Bearing1_7", "Bearing2_4", "Bearing3_3"]
IND_SHOW = [("Bearing2_3", "gradual"), ("Bearing2_1", "late"), ("Bearing3_2", "noisy"),
            ("Bearing1_4", "no warning")]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight"})


def path(d, f):
    return os.path.join(d, f)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=DPI)
    plt.close(fig)
    print(f"saved {name}")


def tri3(u):
    u = np.clip(np.asarray(u, float), 0, 1)
    low = np.clip(1 - 2 * u, 0, 1)
    high = np.clip(2 * u - 1, 0, 1)
    return low, 1 - low - high, high


# ----------------------------------------------------------------------------
def fig02(d, out):
    sc = json.load(open(path(d, "indicator_scales.json")))
    z, f = sc["trend_rising_zero"], sc["trend_rising_full"]
    fig, ax = plt.subplots(1, 3, figsize=(7.5, 2.4))
    u = np.linspace(0, 1, 301)
    for a, name, xl in [(ax[0], "Abnormality Ã", "Ã = ln(x/m) / ln 10"), (ax[2], "Persistence P",
                                                                           "share of last 10 min above 1.25 m")]:
        lo, mo, hi = tri3(u)
        a.plot(u, lo, label="low")
        a.plot(u, mo, label="moderate")
        a.plot(u, hi, label="high")
        a.set_title(name)
        a.set_xlabel(xl)
        a.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.42), fontsize=7)
    T = np.linspace(-1.3 * f, 1.3 * f, 401)
    rise = np.clip((T - z) / (f - z), 0, 1)
    fall = np.clip((-T - z) / (f - z), 0, 1)
    ax[1].plot(T, fall, label="falling")
    ax[1].plot(T, 1 - rise - fall, label="stable")
    ax[1].plot(T, rise, label="rising")
    ax[1].set_title("Trend T")
    ax[1].set_xlabel("ln-ratio per hour")
    ax[1].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.42), fontsize=7)
    ax[0].set_ylabel("membership")
    fig.tight_layout()
    save(fig, out, "fig02_memberships.png")


def fig05(d, out):
    dp = pd.read_csv(path(d, "decision_points_v4.csv"))
    dp = dp[dp.dataset == "XJTU-SY"]
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.4), sharey=True)
    for ax, (b, kind) in zip(axes, IND_SHOW):
        s = dp[dp.bearing == b].sort_values("t_h")
        if s.empty:
            ax.set_visible(False)
            continue
        x = -s.rul_h * 60
        ax.plot(x, s.Atil, lw=1, label="Ã abnormality", color="#0072B2")
        ax.plot(x, s.P, lw=1, label="P persistence", color="#D55E00")
        ax.plot(x, s.mu_rising, lw=0.7, label="μ rising (trend)", color="0.5")
        ax.set_title(f"XJTU-SY {b} ({kind})")
        ax.set_xlabel("minutes to failure")
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("indicator / membership")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, out, "fig05_indicators.png")


def fig06(d, out):
    lt = pd.read_csv(path(d, "lead_times_v4.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), gridspec_kw=dict(width_ratios=[15, 6]))
    for ax, ds in zip(axes, ["XJTU-SY", "PRONOSTIA"]):
        s = lt[lt.dataset == ds]
        x = np.arange(len(s))
        ax.bar(x - 0.2, s.lead_sustained_min_h_only, 0.4, color="0.7", label="horizontal RMS only")
        ax.bar(x + 0.2, s.lead_sustained_min, 0.4, color="#0072B2", label="both channels (used)")
        ax.set_xticks(x)
        ax.set_xticklabels([b.replace("Bearing", "") for b in s.bearing], rotation=90)
        ax.set_title(ds)
    axes[0].set_ylabel("sustained warning before failure (min)\n(abnormality ≥ 0.3 until failure)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save(fig, out, "fig06_lead_times.png")


def fig07(d, out):
    p = json.load(open(path(d, "step3_params_full_v3.json")))["fuzzy_A"]
    lv = np.array([0, 1, 2])
    c = -np.log(1 - RHO)
    tau = np.exp(p["log_tau"])

    def hmax(a, b):
        lo, hi = 0.0, 200.0
        H = lambda s: a * tau * (1 - np.exp(-s / tau)) + b * s
        if H(hi) < c:
            return hi
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if H(mid) < c else (lo, mid)
        return 0.5 * (lo + hi)

    names_ap = ["low", "moderate", "high"]
    names_t = ["falling", "stable", "rising"]
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.8), sharey=True)
    grids = []
    for kT in lv:
        g = np.zeros((3, 3))
        for i, kA in enumerate(lv):
            for j, kP in enumerate(lv):
                a = np.exp(p["alpha0"] + p["alphaA"] * kA + p["alphaT"] * kT + p["alphaP"] * kP)
                b = np.exp(p["beta0"] + p["betaA"] * kA + p["betaT"] * kT + p["betaP"] * kP)
                g[i, j] = hmax(a, b) * 60
        grids.append(g)
    vmax = max(g.max() for g in grids)
    vmin = max(min(g.min() for g in grids), 0.1)
    from matplotlib.colors import LogNorm
    for ax, g, tn in zip(axes, grids, names_t):
        im = ax.imshow(g, origin="lower", cmap="viridis", norm=LogNorm(vmin=vmin, vmax=vmax))
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{g[i, j]:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if g[i, j] < np.sqrt(vmin * vmax) else "black")
        ax.set_xticks(range(3))
        ax.set_xticklabels(names_ap)
        ax.set_yticks(range(3))
        ax.set_yticklabels(names_ap)
        ax.set_xlabel("persistence")
        ax.set_title(f"trend: {tn}")
    axes[0].set_ylabel("abnormality")
    cb = fig.colorbar(im, ax=axes, shrink=0.85)
    cb.set_label(f"affordable wait (min) at ρ = {RHO:.0%}")
    fig.suptitle("Fitted fuzzy rules (XJTU-SY, reference load and speed): affordable wait per rule", y=1.02)
    save(fig, out, "fig07_rule_map.png")


def _hmax_panels(pred, bearings, cols, title, out, name):
    fig, axes = plt.subplots(1, len(bearings), figsize=(9, 2.6), sharey=True)
    for ax, b in zip(np.atleast_1d(axes), bearings):
        s = pred[(pred.bearing == b) & (pred.rul_min <= 180)].sort_values("rul_min", ascending=False)
        if s.empty:
            ax.set_visible(False)
            continue
        for m, col in cols.items():
            if col in s:
                ax.plot(-s.rul_min, s[col], lw=1, color=COL[m], label=LAB[m])
        ax.plot(-s.rul_min, s.rul_min, "k--", lw=0.8, label="true remaining life")
        ax.set_yscale("log")
        ax.set_ylim(0.3, 300)
        ax.set_title(b)
        ax.set_xlabel("minutes to failure")
    np.atleast_1d(axes)[0].set_ylabel("affordable wait h_max (min)")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(title + "  (above the dashed line = unsafe)", y=1.02)
    fig.tight_layout()
    save(fig, out, name)


def fig08(d, out):
    p = pd.read_csv(path(d, "step3_predictions_v3.csv"))
    p["rul_min"] = p.rul_h * 60
    _hmax_panels(p, XJTU_SHOW, {m: f"{m}_hmax_min" for m in MODELS},
                 "XJTU-SY, held out", out, "fig08_hmax_xjtu.png")
    q = pd.read_csv(path(d, "step6_predictions_full.csv"))
    if "rul_min" not in q:
        q["rul_min"] = q.rul_h * 60
    _hmax_panels(q, PRON_SHOW, {m: f"{m}_rescaled_hmax_min" for m in MODELS},
                 "PRONOSTIA, complete test recordings, frozen models recalibrated", out,
                 "fig08_hmax_pronostia.png")


def fig09(d, out):
    a = pd.read_csv(path(d, "step4_ablation.csv")).set_index("model")
    s = pd.read_csv(path(d, "step6_summary_full.csv")).set_index("model")
    fig, ax = plt.subplots(figsize=(6, 2.8))
    groups = [("XJTU-SY\n(held out)", lambda m: a.loc[m, "cov_last3h"] if m in a.index else np.nan),
              ("PRONOSTIA\nfrozen", lambda m: s.loc[f"{m}_frozen", "cov_last3h"]
               if f"{m}_frozen" in s.index else np.nan),
              ("PRONOSTIA\nrecalibrated", lambda m: s.loc[f"{m}_rescaled", "cov_last3h"]
               if f"{m}_rescaled" in s.index else np.nan)]
    w = 0.2
    for k, m in enumerate(MODELS):
        vals = [100 * g(m) for _, g in groups]
        ax.bar(np.arange(3) + (k - 1.5) * w, vals, w, color=COL[m], label=LAB[m])
    ax.axhline(100 * RHO, color="k", ls="--", lw=0.8, label=f"target {RHO:.0%}")
    ax.set_xticks(range(3))
    ax.set_xticklabels([g for g, _ in groups])
    ax.set_ylabel("failures before h_max ran out (%)\nlast 3 hours")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    save(fig, out, "fig09_coverage.png")


def _reliability(ax, pred, cols, title):
    w = 1.0 / pred.bearing.map(pred.bearing.value_counts()).values
    y = (pred.rul_min <= 60).values.astype(float)
    bins = np.linspace(0, 1, 11)
    for m, col in cols.items():
        if col not in pred:
            continue
        pv = pred[col].values
        idx = np.clip(np.digitize(pv, bins) - 1, 0, 9)
        xs, ys = [], []
        for k in range(10):
            sel = idx == k
            if w[sel].sum() > 0:
                xs.append(np.average(pv[sel], weights=w[sel]))
                ys.append(np.average(y[sel], weights=w[sel]))
        ax.plot(xs, ys, marker="o", ms=3, lw=1, color=COL[m], label=LAB[m])
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("predicted P(failure within 60 min)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def fig10(d, out):
    p = pd.read_csv(path(d, "step3_predictions_v3.csv"))
    p["rul_min"] = p.rul_h * 60
    q = pd.read_csv(path(d, "step6_predictions_full.csv"))
    if "rul_min" not in q:
        q["rul_min"] = q.rul_h * 60
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), sharey=True)
    _reliability(axes[0], p, {m: f"{m}_p_60" for m in MODELS}, "XJTU-SY, held out")
    _reliability(axes[1], q, {m: f"{m}_rescaled_p_60" for m in MODELS}, "PRONOSTIA, recalibrated")
    axes[0].set_ylabel("observed frequency (bearing-weighted)")
    axes[1].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, out, "fig10_reliability.png")


def fig11(d, out):
    a = pd.read_csv(path(d, "step4_ablation.csv")).set_index("model")
    s = pd.read_csv(path(d, "step6_summary_full.csv")).set_index("model")
    marks = {5: "o", 10: "s", 20: "^", 30: "D"}
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3), sharey=False)
    for m in MODELS:
        for D, mk in marks.items():
            if m in a.index:
                axes[0].scatter(a.loc[m, f"median_waste_D{D}"], a.loc[m, f"fail_D{D}"],
                                color=COL[m], marker=mk, s=28)
            r = f"{m}_rescaled"
            if r in s.index:
                axes[1].scatter(s.loc[r, f"D{D}_median_waste"], s.loc[r, f"D{D}_failure"],
                                color=COL[m], marker=mk, s=28)
    for ax, t, n in [(axes[0], "XJTU-SY (15 bearings)", 15), (axes[1], "PRONOSTIA (11 bearings)", 11)]:
        ax.set_title(t)
        ax.set_xlabel("median wasted life (min)")
        ax.set_ylabel(f"failures before replacement (of {n})")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL[m], marker="o", ls="", label=LAB[m]) for m in MODELS] + \
        [Line2D([], [], color="0.3", marker=mk, ls="", label=f"D = {D} min") for D, mk in marks.items()]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.14))
    fig.suptitle("Replacement trade-off (lower left is better); D = preparation time", y=1.02)
    fig.tight_layout()
    save(fig, out, "fig11_tradeoff.png")


def fig12(d, out):
    t = pd.read_csv(path(d, "step5_cost_table.csv"))
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.6), sharey=True)
    for ax, D in zip(axes, [5, 10, 20, 30]):
        for m in MODELS:
            s = t[(t.model == m) & (t.prep_min == D)].sort_values("ratio")
            if len(s):
                ax.plot(s.ratio, s.cost_per_hour, marker="o", ms=2.5, lw=1, color=COL[m], label=LAB[m])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"D = {D} min")
        ax.set_xlabel("failure / planned cost ratio")
    axes[0].set_ylabel("cost per operating hour\n(units of planned replacement)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Long-run maintenance cost, XJTU-SY held out (lower is better)", y=1.03)
    fig.tight_layout()
    save(fig, out, "fig12_cost.png")


def fig13(d, out):
    b = pd.read_csv(path(d, "step7_pooled_bootstrap.csv"))
    b = b[b.subset == b.subset.iloc[0]]
    metrics = [("fail_short", "failures, D = 5 + 10 (per bearing)"),
               ("waste_10", "wasted life, D = 10 (min)"),
               ("brier_60_last3h", "Brier 60 min, last 3 h"),
               ("loglik", "log-likelihood (higher = better)")]
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.2))
    for ax, (met, lab) in zip(axes, metrics):
        for k, (comp, m) in enumerate([("fuzzy_A vs crisp_A", "crisp_A"), ("fuzzy_A vs phm", "phm")]):
            r = b[(b.comparison == comp) & (b.metric == met)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.errorbar(r.mean_diff, k, xerr=[[r.mean_diff - r.ci_low], [r.ci_high - r.mean_diff]],
                        fmt="o", color=COL[m], capsize=3, ms=4)
        ax.axvline(0, color="k", lw=0.7)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["vs crisp rules", "vs Weibull PH"] if ax is axes[0] else ["", ""])
        ax.set_ylim(-0.6, 1.6)
        ax.set_title(lab)
        ax.set_xlabel("fuzzy − other")
    fig.suptitle("Pooled paired bootstrap, 26 bearings (15 XJTU-SY + 11 PRONOSTIA): mean difference and 95 % CI",
                 y=1.05)
    fig.tight_layout()
    save(fig, out, "fig13_forest.png")


def fig15(d, out):
    tr = pd.read_csv(path(d, "pronostia_snapshots.csv"))
    tr = tr[tr.split == "truncated"]
    fu = pd.read_csv(path(d, "pronostia_full_snapshots.csv"))
    bearings = sorted(fu.bearing.unique())
    fig, axes = plt.subplots(3, 4, figsize=(10, 6))
    for ax, b in zip(axes.flat, bearings):
        f = fu[fu.bearing == b].sort_values("k")
        t_end = tr[tr.bearing == b].t_h.max()
        ax.plot(f.t_h, f.rms_v, lw=0.6, color="0.6", label="vertical RMS")
        ax.plot(f.t_h, f.rms_h, lw=0.6, color="#0072B2", label="horizontal RMS")
        ax.axvspan(t_end, f.t_h.max(), color="#D55E00", alpha=0.15, label="missing in truncated set")
        ax.set_title(f"{b}: {60 * (f.t_h.max() - t_end):.0f} min missing", fontsize=8)
        ax.set_xlabel("t (h)")
    for ax in axes.flat[len(bearings):]:
        ax.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower right", frameon=False, bbox_to_anchor=(0.98, 0.08))
    fig.suptitle("PRONOSTIA test bearings: the truncated recordings stop before the final degradation phase")
    fig.tight_layout()
    save(fig, out, "fig15_truncated_vs_full.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_fuzzy")
    args = ap.parse_args()
    out = os.path.join(args.dir, "figures")
    os.makedirs(out, exist_ok=True)
    for fn in (fig02, fig05, fig06, fig07, fig08, fig09, fig10, fig11, fig12, fig13, fig15):
        try:
            fn(args.dir, out)
        except FileNotFoundError as e:
            print(f"skipped {fn.__name__}: missing file {e.filename}")
        except Exception:
            print(f"skipped {fn.__name__}: error")
            traceback.print_exc()
    print(f"\n== Done. Figures in {os.path.abspath(out)}")


if __name__ == "__main__":
    main()