"""
Fuzzy bearing replacement - Step 4 (v2): evaluate the ablation of step 3 (v3),
select the final variant with a PRE-DECLARED rule, and test the differences
with a paired bootstrap over bearings.

Input : results_fuzzy/step3_predictions_v3.csv, results_fuzzy/step3_fold_loglik_v3.csv
Output: results_fuzzy/step4_ablation.csv        all metrics, all variants
        results_fuzzy/step4_policy_v2.csv       replacement policy, all variants, all D
        results_fuzzy/step4_bootstrap.csv       paired bootstrap of the key differences
        results_fuzzy/step4_selection.txt       which variant the rule selected, and why
        results_fuzzy/step4_hmax_last3h_v2.png  selected fuzzy vs crisp vs weibull_lp
        results_fuzzy/step4_reliability_60min_v2.png

Every metric is computed per held-out bearing, then averaged over the 15 bearings.

Metrics (as in v1):
  loglik         held-out log-likelihood (step 3)
  brier_<h>      Brier score of "fails within h min", whole life and last 3 h
  cov_last3h     safe-wait coverage in the last 3 h: share of points where the
                 bearing failed before h_max ran out (target RHO = 6 %)
  policy (D)     order a replacement when h_max <= D, replace D minutes later:
                 failures (out of 15) and median wasted life (min)
  stability      minute-to-minute change of h_max and number of on/off switches of
                 the signal h_max <= 10 min, in the last 3 h

PRE-DECLARED SELECTION RULE (fixed before seeing the v3 results), among the four
FUZZY variants A, B, C, D:
  1. fewest failures at D = 10 min
  2. then coverage in the last 3 h closest to 6 %
  3. then smallest median wasted life at D = 10 min
The crisp counterpart of the selected variant is its comparison partner.

PAIRED BOOTSTRAP (10 000 resamples of the 15 bearings, with replacement):
  for selected fuzzy vs its crisp partner, and vs weibull_lp, the difference in
  loglik, brier_60_last3h, |cov_last3h - 6 %|, failure at D = 10, waste at D = 10.
  Reported: mean difference, 95 % interval, and the share of resamples in which
  fuzzy is better. An interval that excludes 0 means the difference is unlikely
  to be chance with these 15 bearings.
"""

import argparse
import os

import numpy as np
import pandas as pd

RHO = 0.06
HORIZONS = [10, 30, 60, 120]
PREP_MIN = [5, 10, 20, 30]
SEL_D = 10
FLIP_D = 10
LAST_MIN = 180
N_BOOT = 10_000
SEED = 2026
FUZZY_VARIANTS = ["fuzzy_A", "fuzzy_B", "fuzzy_C", "fuzzy_D"]


def models_in(pred):
    return [c[:-len("_hmax_min")] for c in pred.columns if c.endswith("_hmax_min")]


def policy_one(d, m, D):
    d = d.sort_values("t_h")
    life = d.life_h.iloc[0] * 60
    trig = d[d[f"{m}_hmax_min"] <= D]
    if trig.empty:
        return 1, np.nan, 0.0
    t_star = trig.t_h.iloc[0] * 60
    failed = int(life < t_star + D)
    return failed, (np.nan if failed else life - t_star - D), life - t_star


def per_bearing(pred, fl, m):
    """One row per bearing with every metric for model m."""
    rows = []
    for b, d in pred.groupby("bearing"):
        d = d.sort_values("t_h")
        last = d[d.rul_min <= LAST_MIN]
        r = dict(bearing=b, model=m, loglik=float(fl.loc[fl.held_out == b, f"loglik_{m}"].iloc[0]))
        for h in HORIZONS:
            y = (d.rul_min <= h).astype(float)
            r[f"brier_{h}"] = float(np.mean((d[f"{m}_p_{h}"] - y) ** 2))
            yl = (last.rul_min <= h).astype(float)
            r[f"brier_{h}_last3h"] = float(np.mean((last[f"{m}_p_{h}"] - yl) ** 2))
        r["cov_all"] = float(np.mean(d.rul_min < d[f"{m}_hmax_min"]))
        r["cov_last3h"] = float(np.mean(last.rul_min < last[f"{m}_hmax_min"]))
        hl = last[f"{m}_hmax_min"].values
        dh = np.abs(np.diff(hl)) if len(hl) > 1 else np.array([0.0])
        r["mean_abs_change_last3h"] = float(dh.mean())
        r["max_abs_change_last3h"] = float(dh.max())
        st = hl <= FLIP_D
        r["flips_last3h"] = int(np.sum(st[1:] != st[:-1]))
        for D in PREP_MIN:
            f, w, warn = policy_one(d, m, D)
            r[f"fail_D{D}"], r[f"waste_D{D}"], r[f"warning_D{D}"] = f, w, warn
        rows.append(r)
    return pd.DataFrame(rows)


def summarize(pb):
    s = dict(model=pb.model.iloc[0])
    for c in pb.columns:
        if c in ("bearing", "model"):
            continue
        if c.startswith("fail_D"):
            s[c] = int(pb[c].sum())
        elif c.startswith("waste_D"):
            s[c.replace("waste", "median_waste")] = float(pb[c].median())
        elif c.startswith("warning_D"):
            continue
        else:
            s[c] = float(pb[c].mean())
    return s


def bootstrap(pb_f, pb_o, label, rng):
    a = pb_f.set_index("bearing").sort_index()
    b = pb_o.set_index("bearing").sort_index()
    n = len(a)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    out = []
    metrics = [
        ("loglik", a.loglik.values - b.loglik.values, "higher"),
        ("brier_60_last3h", a.brier_60_last3h.values - b.brier_60_last3h.values, "lower"),
        ("|cov_last3h - 6%|", np.abs(a.cov_last3h.values - RHO) - np.abs(b.cov_last3h.values - RHO), "lower"),
        (f"failure at D={SEL_D}", a[f"fail_D{SEL_D}"].values - b[f"fail_D{SEL_D}"].values, "lower"),
        # waste is only defined where the bearing did not fail; compare on bearings
        # where neither model failed (NaN elsewhere, ignored in the means)
        (f"waste at D={SEL_D} (min), both replaced in time",
         a[f"waste_D{SEL_D}"].values - b[f"waste_D{SEL_D}"].values, "lower"),
    ]
    for name, diff, better in metrics:
        boot = np.nanmean(diff[idx], axis=1)
        boot = boot[np.isfinite(boot)]
        if len(boot) == 0:
            continue
        lo, hi = np.percentile(boot, [2.5, 97.5])
        share = float(np.mean(boot > 0) if better == "higher" else np.mean(boot < 0))
        out.append(dict(comparison=label, metric=name, better_if=better,
                        mean_diff=float(np.nanmean(diff)), ci_low=float(lo), ci_high=float(hi),
                        share_resamples_fuzzy_better=share,
                        interval_excludes_0=bool(lo > 0 or hi < 0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_fuzzy")
    args = ap.parse_args()
    pred = pd.read_csv(os.path.join(args.dir, "step3_predictions_v3.csv"))
    fl = pd.read_csv(os.path.join(args.dir, "step3_fold_loglik_v3.csv"))
    pred["rul_min"] = pred.rul_h * 60
    models = models_in(pred)

    pbs = {m: per_bearing(pred, fl, m) for m in models}
    abl = pd.DataFrame([summarize(pbs[m]) for m in models]).set_index("model")
    abl.to_csv(os.path.join(args.dir, "step4_ablation.csv"))
    pd.concat(pbs.values()).to_csv(os.path.join(args.dir, "step4_policy_v2.csv"), index=False)

    pd.set_option("display.width", 200)
    print("== Ablation: fit and calibration (macro over 15 bearings)")
    print(abl[["loglik", "brier_10_last3h", "brier_30_last3h", "brier_60_last3h",
               "brier_120_last3h"]].round(4).to_string())
    print(f"\n== Safe-wait coverage (target {RHO:.0%})")
    print(abl[["cov_all", "cov_last3h"]].round(3).to_string())
    print("\n== Replacement policy: failures out of 15 / median wasted life (min)")
    print(abl[[f"fail_D{D}" for D in PREP_MIN] + [f"median_waste_D{D}" for D in PREP_MIN]]
          .round(0).to_string())
    print("\n== Stability of h_max in the last 3 hours")
    print(abl[["mean_abs_change_last3h", "max_abs_change_last3h", "flips_last3h"]].round(2).to_string())

    # ---------- pre-declared selection ----------
    cand = abl.loc[[m for m in FUZZY_VARIANTS if m in abl.index]].copy()
    cand["cov_gap"] = (cand.cov_last3h - RHO).abs()
    cand = cand.sort_values([f"fail_D{SEL_D}", "cov_gap", f"median_waste_D{SEL_D}"])
    sel = cand.index[0]
    partner = sel.replace("fuzzy", "crisp")
    lines = ["Pre-declared rule among fuzzy_A..D: (1) fewest failures at D=10, "
             "(2) coverage last 3 h closest to 6 %, (3) smallest median waste at D=10.",
             cand[[f"fail_D{SEL_D}", "cov_last3h", "cov_gap", f"median_waste_D{SEL_D}"]]
             .round(3).to_string(), f"SELECTED: {sel}   (comparison partner: {partner})"]
    with open(os.path.join(args.dir, "step4_selection.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n== Selection\n" + "\n".join(lines))

    # ---------- paired bootstrap ----------
    rng = np.random.default_rng(SEED)
    rows_b = (bootstrap(pbs[sel], pbs[partner], f"{sel} vs {partner}", rng)
              + bootstrap(pbs[sel], pbs["weibull_lp"], f"{sel} vs weibull_lp", rng))
    if "phm" in pbs:
        rows_b += bootstrap(pbs[sel], pbs["phm"], f"{sel} vs phm (prior art)", rng)
    boot = pd.DataFrame(rows_b)
    boot.to_csv(os.path.join(args.dir, "step4_bootstrap.csv"), index=False)
    print(f"\n== Paired bootstrap over bearings ({N_BOOT} resamples): difference = fuzzy - other")
    print(boot.round(4).to_string(index=False))

    # ---------- figures ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    main_models = [sel, partner, "weibull_lp"] + (["phm"] if "phm" in pbs else [])

    fig, ax = plt.subplots(figsize=(5.2, 5))
    bins = np.linspace(0, 1, 11)
    w = 1.0 / pred.bearing.map(pred.bearing.value_counts()).values
    y = (pred.rul_min <= 60).values.astype(float)
    for m in main_models:
        p = pred[f"{m}_p_60"].values
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        xs, ys = [], []
        for k in range(10):
            s = idx == k
            if w[s].sum() > 0:
                xs.append(np.average(p[s], weights=w[s]))
                ys.append(np.average(y[s], weights=w[s]))
        ax.plot(xs, ys, marker="o", lw=1.2, label=m)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect calibration")
    ax.set_xlabel("predicted probability of failure within 60 min")
    ax.set_ylabel("observed frequency (bearing-weighted)")
    ax.set_title("Reliability, 60-minute horizon (held out)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.dir, "step4_reliability_60min_v2.png"), dpi=150)
    plt.close(fig)

    last = pred[pred.rul_min <= LAST_MIN]
    fig, axes = plt.subplots(3, 5, figsize=(17, 9), squeeze=False)
    for ax, b in zip(axes.flat, pred.bearing.unique()):
        d = last[last.bearing == b].sort_values("rul_min", ascending=False)
        for m in main_models:
            ax.plot(-d.rul_min, d[f"{m}_hmax_min"], lw=0.9, label=m)
        ax.plot(-d.rul_min, d.rul_min, "k--", lw=0.8, label="true remaining life")
        ax.set_yscale("log")
        ax.set_ylim(0.3, 300)
        ax.set_title(b, fontsize=9)
        ax.set_xlabel("minutes to failure", fontsize=8)
        ax.tick_params(labelsize=7)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=9)
    fig.suptitle(f"Affordable wait h_max (min, log scale), last 3 hours: selected {sel}; "
                 "above the dashed line = unsafe")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(os.path.join(args.dir, "step4_hmax_last3h_v2.png"), dpi=150)
    plt.close(fig)
    print(f"\n== Done. Files in {os.path.abspath(args.dir)}: step4_ablation.csv, step4_policy_v2.csv, "
          "step4_bootstrap.csv, step4_selection.txt, step4_hmax_last3h_v2.png, "
          "step4_reliability_60min_v2.png")


if __name__ == "__main__":
    main()