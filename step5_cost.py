"""
Fuzzy bearing replacement - Step 5: maintenance cost of the replacement decisions.

No refitting: this script only re-weighs the outcomes that step 4 already saved
(failure or timely replacement, and when), so steps 1-4 stay unchanged.

Input : results_fuzzy/step4_policy_v2.csv        per bearing x model: fail_D*, waste_D*
        results_fuzzy/step3_predictions_v3.csv   life of every bearing
        results_fuzzy/step4_selection.txt        selected fuzzy variant (pre-declared rule)
Output: results_fuzzy/step5_cost_table.csv       cost per hour, every model x D x cost ratio
        results_fuzzy/step5_break_even.csv       failure/planned cost ratio where fuzzy = other
        results_fuzzy/step5_cost_bootstrap.csv   paired bootstrap of the cost difference
        results_fuzzy/step5_cost_curves.png

Cost measure: long-run cost per operating hour (renewal-reward theorem, the standard
objective of age/condition-based replacement). Each bearing is one life cycle:
    replaced in time : cost = C_P, cycle length = time of the replacement
    failed first     : cost = C_F, cycle length = time of the failure
    cost per hour    = sum of cycle costs / sum of cycle lengths (over the 15 bearings)
Failures raise the cost per event; wasted life shortens the cycles, so bearings are
replaced more often per operating hour. Both sides of the trade-off are counted.

Costs are normalised: C_P = 1 and C_F = r * C_P, for a sweep of ratios r, because the
real ratio depends on the plant (downtime, secondary damage, safety).
Because cost per hour is linear in r for each model, the break-even ratio between two
models has a closed form:
    cost_m(r) = (f_m r + o_m) / T_m     (f = failures, o = timely replacements, T = hours)
    r* = (o_2/T_2 - o_1/T_1) / (f_1/T_1 - f_2/T_2)

Run:   python step5_cost.py
"""

import argparse
import os
import re

import numpy as np
import pandas as pd

RATIOS = [1.5, 2, 3, 5, 10, 20, 50, 100]
BOOT_RATIOS = [5, 10, 20, 50]
PREP_MIN = [5, 10, 20, 30]
MAIN_D = 10
N_BOOT = 10_000
SEED = 2026


def cycles(pol, life, m, D):
    """Per bearing: failed (0/1) and cycle length in hours, for model m and prep time D."""
    d = pol[pol.model == m].set_index("bearing").sort_index()
    L = life.loc[d.index].values * 60.0                      # minutes
    failed = d[f"fail_D{D}"].values.astype(int)
    waste = np.nan_to_num(d[f"waste_D{D}"].values)
    length_h = np.where(failed == 1, L, L - waste) / 60.0
    return d.index.values, failed, length_h


def cost_per_hour(failed, length_h, r):
    return (np.sum(failed * r + (1 - failed) * 1.0)) / np.sum(length_h)


def break_even(f1, T1, o1, f2, T2, o2):
    den = f1 / T1 - f2 / T2
    if abs(den) < 1e-12:
        return np.nan
    return (o2 / T2 - o1 / T1) / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_fuzzy")
    ap.add_argument("--selected", default=None, help="fuzzy variant (default: from step4_selection.txt)")
    args = ap.parse_args()

    pol = pd.read_csv(os.path.join(args.dir, "step4_policy_v2.csv"))
    pred = pd.read_csv(os.path.join(args.dir, "step3_predictions_v3.csv"),
                       usecols=["bearing", "life_h"])
    life = pred.groupby("bearing").life_h.first()

    sel = args.selected
    if sel is None:
        txt = open(os.path.join(args.dir, "step4_selection.txt")).read()
        sel = re.search(r"SELECTED:\s*(\S+)", txt).group(1)
    partner = sel.replace("fuzzy", "crisp")
    main_models = [sel, partner, "weibull_lp"] + (["phm"] if "phm" in set(pol.model) else [])
    others = [m for m in main_models if m != sel]
    models = list(pol.model.unique())

    # ---------------- cost table ----------------
    rows = []
    for m in models:
        for D in PREP_MIN:
            _, failed, length_h = cycles(pol, life, m, D)
            for r in RATIOS:
                rows.append(dict(model=m, prep_min=D, ratio=r, failures=int(failed.sum()),
                                 total_hours=float(length_h.sum()),
                                 cost_per_hour=cost_per_hour(failed, length_h, r)))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(args.dir, "step5_cost_table.csv"), index=False)

    pd.set_option("display.width", 200)
    print(f"== Cost per operating hour (C_P = 1, C_F = ratio x C_P), preparation time D = {MAIN_D} min")
    piv = (tab[tab.prep_min == MAIN_D].pivot(index="model", columns="ratio", values="cost_per_hour")
           .loc[main_models + [m for m in models if m not in main_models]])
    print(piv.round(3).to_string())
    print("\n== Cheapest model at each ratio and preparation time (main models only)")
    def cheapest(g):
        m = g.cost_per_hour.min()
        return " = ".join(g.model[np.isclose(g.cost_per_hour, m)])
    best = (tab[tab.model.isin(main_models)].groupby(["prep_min", "ratio"])
            .apply(cheapest).unstack("ratio"))
    print(best.to_string())

    # ---------------- break-even ----------------
    be = []
    for other in others:
        for D in PREP_MIN:
            _, f1, T1 = cycles(pol, life, sel, D)
            _, f2, T2 = cycles(pol, life, other, D)
            F1, F2, H1, H2 = f1.sum(), f2.sum(), T1.sum(), T2.sum()
            O1, O2 = len(f1) - F1, len(f2) - F2
            r_star = break_even(F1, H1, O1, F2, H2, O2)
            slope = F1 / H1 - F2 / H2                 # d(cost_sel - cost_other)/dr
            if np.isnan(r_star):
                a_, b_ = O1 / H1, O2 / H2
                verdict = ("same failure rate: " + ("identical cost" if np.isclose(a_, b_) else
                           (f"{sel} always cheaper" if a_ < b_ else f"{other} always cheaper")))
            elif slope < 0:
                verdict = (f"{sel} cheaper when C_F/C_P > {r_star:.2f}" if r_star > 1
                           else f"{sel} cheaper for every ratio > 1")
            else:
                verdict = (f"{sel} cheaper when C_F/C_P < {r_star:.2f}" if r_star > 1
                           else f"{other} cheaper for every ratio > 1")
            be.append(dict(comparison=f"{sel} vs {other}", prep_min=D, failures_sel=int(F1),
                           failures_other=int(F2), hours_sel=round(H1, 2), hours_other=round(H2, 2),
                           break_even_ratio=r_star, verdict=verdict))
    be = pd.DataFrame(be)
    be.to_csv(os.path.join(args.dir, "step5_break_even.csv"), index=False)
    print("\n== Break-even failure/planned cost ratio")
    print(be.round(2).to_string(index=False))

    # ---------------- paired bootstrap ----------------
    rng = np.random.default_rng(SEED)
    boot_rows = []
    for other in others:
        for D in PREP_MIN:
            b1, f1, T1 = cycles(pol, life, sel, D)
            b2, f2, T2 = cycles(pol, life, other, D)
            assert (b1 == b2).all()
            idx = rng.integers(0, len(b1), size=(N_BOOT, len(b1)))
            for r in BOOT_RATIOS:
                c1 = (f1[idx] * r + (1 - f1[idx])).sum(1) / T1[idx].sum(1)
                c2 = (f2[idx] * r + (1 - f2[idx])).sum(1) / T2[idx].sum(1)
                diff = c1 - c2
                lo, hi = np.percentile(diff, [2.5, 97.5])
                boot_rows.append(dict(
                    comparison=f"{sel} vs {other}", prep_min=D, ratio=r,
                    cost_diff_per_hour=cost_per_hour(f1, T1, r) - cost_per_hour(f2, T2, r),
                    relative_diff_pct=100 * (cost_per_hour(f1, T1, r) / cost_per_hour(f2, T2, r) - 1),
                    ci_low=lo, ci_high=hi, share_resamples_fuzzy_cheaper=float(np.mean(diff < 0)),
                    interval_excludes_0=bool(lo > 0 or hi < 0)))
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(os.path.join(args.dir, "step5_cost_bootstrap.csv"), index=False)
    print(f"\n== Paired bootstrap of the cost difference ({sel} - other; negative = fuzzy cheaper), "
          f"D = {MAIN_D} min")
    print(boot[boot.prep_min == MAIN_D].round(3).to_string(index=False))

    # ---------------- figure ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(PREP_MIN), figsize=(4.2 * len(PREP_MIN), 3.8), sharey=True)
    rr = np.logspace(np.log10(1.5), 2, 100)
    for ax, D in zip(axes, PREP_MIN):
        for m in main_models:
            _, f, T = cycles(pol, life, m, D)
            ax.plot(rr, [cost_per_hour(f, T, r) for r in rr], lw=1.4,
                    label=f"{m} ({int(f.sum())} failures)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"preparation time D = {D} min", fontsize=10)
        ax.set_xlabel("failure / planned replacement cost ratio")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("cost per operating hour (units of C_P)")
    fig.suptitle("Long-run maintenance cost per operating hour, XJTU-SY held out (lower is better)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.dir, "step5_cost_curves.png"), dpi=150)
    plt.close(fig)
    print(f"\n== Done. Files in {os.path.abspath(args.dir)}: step5_cost_table.csv, step5_break_even.csv, "
          "step5_cost_bootstrap.csv, step5_cost_curves.png")


if __name__ == "__main__":
    main()