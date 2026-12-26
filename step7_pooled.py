"""
Fuzzy bearing replacement - Step 7: pooled test over both rigs (26 bearings).

Question: is the "more cautious" behaviour of the fuzzy model (fewer failures at short
preparation times, more unused life) a real effect, against BOTH the crisp rule base
and the prior-art proportional hazards model (phm)?

Bearings pooled:
  XJTU-SY   15 bearings, leave-one-bearing-out predictions      (step4_policy_v2.csv)
  PRONOSTIA 11 bearings, complete test recordings, models frozen
            from XJTU-SY with one recalibrated scale             (step6_policy_full.csv)
Models: fuzzy_A vs crisp_A, fuzzy_A vs phm (rescaled versions on PRONOSTIA).

PRE-DECLARED (fixed before running):
  Primary metric : failures per bearing summed over D = 5 and D = 10 min (0, 1 or 2).
  Bootstrap      : 10 000 resamples, stratified by rig (15 XJTU-SY + 11 PRONOSTIA
                   bearings drawn with replacement within each rig), paired.
  Wording rule   : the paper may state "fuzzy weighting yields significantly fewer
                   failures at short preparation times" ONLY IF the 95 % interval of the
                   primary metric excludes 0 against BOTH crisp_A and phm.
                   Otherwise: "consistently fewer failures across rigs and baselines,
                   not statistically significant".
  Secondary (descriptive, no wording rule): failures at D = 5 and D = 10 separately,
                   wasted life at D = 5 and D = 10 (bearings where both models replaced
                   in time), Brier 60 min last 3 h, log-likelihood.
  Sensitivity    : everything repeated without PRONOSTIA Bearing1_4, whose full
                   recording is inconsistent with its official remaining life.

Input : results_fuzzy/step4_policy_v2.csv, results_fuzzy/step6_policy_full.csv
Output: results_fuzzy/step7_pooled_bootstrap.csv, results_fuzzy/step7_verdict.txt

Run:   python step7_pooled.py
"""

import argparse
import os

import numpy as np
import pandas as pd

N_BOOT = 10_000
SEED = 2026
DS_SHORT = [5, 10]
EXCLUDE_SENS = ("PRONOSTIA", "Bearing1_4")


def load(dirpath):
    x = pd.read_csv(os.path.join(dirpath, "step4_policy_v2.csv"))
    x = x[x.model.isin(["fuzzy_A", "crisp_A", "phm"])].copy()
    x["rig"] = "XJTU-SY"
    for D in DS_SHORT:
        x[f"fail_{D}"] = x[f"fail_D{D}"].astype(float)
        x[f"waste_{D}"] = x[f"waste_D{D}"]

    p = pd.read_csv(os.path.join(dirpath, "step6_policy_full.csv"))
    p = p[p.model.isin(["fuzzy_A_rescaled", "crisp_A_rescaled", "phm_rescaled"])].copy()
    p["model"] = p.model.str.replace("_rescaled", "", regex=False)
    p["rig"] = "PRONOSTIA"
    for D in DS_SHORT:
        oc = p[f"outcome_D{D}"]
        if (oc == "undetermined").any():
            raise SystemExit("Undetermined outcomes found: step6 must be run with --test full_test.")
        p[f"fail_{D}"] = (oc == "failure").astype(float)
        p[f"waste_{D}"] = p[f"waste_D{D}"]

    cols = ["rig", "bearing", "model", "loglik", "brier_60_last3h"] + \
           [f"fail_{D}" for D in DS_SHORT] + [f"waste_{D}" for D in DS_SHORT]
    d = pd.concat([x[cols], p[cols]], ignore_index=True)
    d["fail_short"] = d.fail_5 + d.fail_10
    return d


def wide(d, model):
    return d[d.model == model].set_index(["rig", "bearing"]).sort_index()


def boot_diff(a, b, col, better, rng, label, subset):
    diff = (a[col] - b[col]).values
    rigs = a.index.get_level_values("rig").values
    groups = [np.where(rigs == r)[0] for r in np.unique(rigs)]
    samples = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        samples[i] = np.nanmean(diff[idx])
    samples = samples[np.isfinite(samples)]
    lo, hi = np.percentile(samples, [2.5, 97.5])
    share = float(np.mean(samples > 0) if better == "higher" else np.mean(samples < 0))
    return dict(subset=subset, comparison=label, metric=col, better_if=better,
                fuzzy_total=float(np.nansum(a[col])) if col.startswith("fail") else np.nan,
                other_total=float(np.nansum(b[col])) if col.startswith("fail") else np.nan,
                mean_diff=float(np.nanmean(diff)), ci_low=float(lo), ci_high=float(hi),
                share_resamples_fuzzy_better=share, interval_excludes_0=bool(lo > 0 or hi < 0),
                n_bearings=int(np.sum(np.isfinite(diff))))


def run(d, subset, rng):
    f = wide(d, "fuzzy_A")
    rows = []
    for other in ("crisp_A", "phm"):
        o = wide(d, other)
        assert f.index.equals(o.index)
        for col, better in [("fail_short", "lower"), ("fail_5", "lower"), ("fail_10", "lower"),
                            ("waste_5", "lower"), ("waste_10", "lower"),
                            ("brier_60_last3h", "lower"), ("loglik", "higher")]:
            rows.append(boot_diff(f, o, col, better, rng, f"fuzzy_A vs {other}", subset))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_fuzzy")
    args = ap.parse_args()
    d = load(args.dir)
    rng = np.random.default_rng(SEED)

    rows = run(d, "all 26 bearings", rng)
    sens = d[~((d.rig == EXCLUDE_SENS[0]) & (d.bearing == EXCLUDE_SENS[1]))]
    rows += run(sens, "without PRONOSTIA Bearing1_4", rng)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.dir, "step7_pooled_bootstrap.csv"), index=False)

    pd.set_option("display.width", 220)
    print("== Totals per model (failures summed over bearings)")
    tot = d.groupby(["model", "rig"])[["fail_5", "fail_10"]].sum().unstack("rig")
    print(tot.to_string())

    for subset in res.subset.unique():
        print(f"\n== Pooled paired bootstrap, {subset} (stratified by rig; difference = fuzzy - other)")
        print(res[res.subset == subset].drop(columns="subset").round(4).to_string(index=False))

    lines = []
    for subset in res.subset.unique():
        r = res[(res.subset == subset) & (res.metric == "fail_short")].set_index("comparison")
        ok = bool(r.interval_excludes_0.all() and (r.mean_diff < 0).all())
        lines.append(f"[{subset}] primary metric (failures at D = 5 + D = 10):")
        for comp, row in r.iterrows():
            lines.append(f"   {comp}: fuzzy {row.fuzzy_total:.0f} vs other {row.other_total:.0f} failures, "
                         f"mean diff {row.mean_diff:+.3f} per bearing, 95% CI [{row.ci_low:+.3f}, "
                         f"{row.ci_high:+.3f}], excludes 0: {row.interval_excludes_0}")
        lines.append("   WORDING: " + (
            "\"fuzzy weighting yields significantly fewer failures at short preparation times\""
            if ok else
            "\"consistently fewer failures across rigs and baselines, not statistically significant\""
            if (r.mean_diff < 0).all() else
            "fuzzy does NOT have fewer failures than every baseline: drop the caution claim"))
    verdict = "\n".join(lines)
    with open(os.path.join(args.dir, "step7_verdict.txt"), "w") as fh:
        fh.write(verdict + "\n")
    print("\n== Verdict (pre-declared wording rule)\n" + verdict)
    print(f"\n== Done. Files in {os.path.abspath(args.dir)}: step7_pooled_bootstrap.csv, step7_verdict.txt")


if __name__ == "__main__":
    main()