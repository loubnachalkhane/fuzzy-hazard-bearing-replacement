"""
Fuzzy bearing replacement - Step 6: external test on PRONOSTIA (FEMTO).

Pre-declared design (fixed before running):
  1. FREEZE the models fitted on all 15 XJTU-SY bearings (step3_params_full_v3.json):
     fuzzy_A and crisp_A (rules, memberships, alpha, beta, tau) and weibull_lp (shape k).
     The trend memberships come from XJTU-SY (step 2), as do all indicator settings.
  2. The XJTU-SY load-speed factor cannot transfer (different bearing type and loads),
     so it is replaced by ONE scale factor kappa per model:
         rule models : lambda(s) = kappa * (a_t exp(-s/tau) + b_t)
         weibull     : H(s|t) = ((t+s)/eta)^k - (t/eta)^k, k frozen, eta refitted
     fitted on the 6 PRONOSTIA run-to-failure bearings only.
     Also reported: FROZEN (kappa = 1, eta from XJTU-SY, i.e. the XJTU-SY reference
     condition), to show how much the rescaling matters.
  3. TEST on the 11 truncated PRONOSTIA bearings (true failure time known from the
     IEEE PHM 2012 ground truth), same metrics and paired bootstrap as step 4.
  Data adjustments, also fixed in advance:
  * PRONOSTIA records every 10 s: one decision point per minute is used (as XJTU-SY).
  * Truncated bearings have no data after the cut-off. If a model has not ordered
    a replacement before the cut-off, the policy outcome is UNDETERMINED (not counted
    as failure or success). Calibration metrics are unaffected (failure time known).

Input : results_fuzzy/decision_points_v4.csv, results_fuzzy/step3_params_full_v3.json
        step3_fit.py (same folder; its functions are reused)
Output: results_fuzzy/step6_predictions.csv, step6_summary.csv, step6_policy.csv,
        step6_bootstrap.csv, step6_hmax_last3h.png

Run:   python step6_pronostia.py                   (truncated test recordings, run 1)
       python step6_pronostia.py --test full_test  (complete recordings from step 1b)
For full_test, policy outcomes are never "undetermined" (data reach the failure).
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import step3_fit as s3

DS = "PRONOSTIA"
RHO = s3.RHO
HORIZONS = s3.HORIZONS_MIN
PREP_MIN = [5, 10, 20, 30]
FLIP_D = 10
LAST_MIN = 180
N_BOOT = 10_000
SEED = 2026
HALF_STEP_H = 5.0 / 3600.0          # failure observed at a 10-s snapshot


# ----------------------------------------------------------------------------
# Frozen models with one scale parameter
# ----------------------------------------------------------------------------
def rule_base(theta_xjtu, W):
    """Hazard of the frozen rule model without any condition factor (f = 1)."""
    th = np.array(theta_xjtu, float).copy()
    th[9] = 0.0                       # gamma irrelevant: ln_n = ln_P = 0 below
    n = W.shape[0]
    return s3.rule_H_lam(th, W, np.zeros(n), np.zeros(n), np.zeros(n))


def weib_base(log_k, log_eta, t):
    k, eta = np.exp(log_k), np.exp(log_eta)
    H = lambda s: ((t + s) / eta) ** k - (t / eta) ** k
    lam = lambda s: k / eta * ((t + s) / eta) ** (k - 1)
    return H, lam


def phm_base(log_k, log_eta, b, t, X):
    """Frozen prior-art proportional hazards model without the load-speed factor."""
    k, eta = np.exp(log_k), np.exp(log_eta)
    f = np.exp(X @ np.asarray(b, float))
    H = lambda s: f * (((t + s) / eta) ** k - (t / eta) ** k)
    lam = lambda s: f * k / eta * ((t + s) / eta) ** (k - 1)
    return H, lam


def fit_log_eta_phm(log_k, b, t, X, L, wgt):
    obj = lambda le: s3.nll(*phm_base(log_k, le, b, t, X), L, wgt)
    return minimize_scalar(obj, bounds=(-8, 12), method="bounded").x


def scaled(H, lam, log_kappa):
    c = np.exp(log_kappa)
    return (lambda s: c * H(s)), (lambda s: c * lam(s))


def fit_log_kappa(H, lam, L, wgt):
    obj = lambda lk: s3.nll(*scaled(H, lam, lk), L, wgt)
    return minimize_scalar(obj, bounds=(-15, 15), method="bounded").x


def fit_log_eta(log_k, t, L, wgt):
    obj = lambda le: s3.nll(*weib_base(log_k, le, t), L, wgt)
    return minimize_scalar(obj, bounds=(-8, 10), method="bounded").x


# ----------------------------------------------------------------------------
# Evaluation (per bearing, then averaged over bearings)
# ----------------------------------------------------------------------------
def policy_truncated(d, m, D):
    d = d.sort_values("t_h")
    life = d.life_h.iloc[0] * 60
    trig = d[d[f"{m}_hmax_min"] <= D]
    if trig.empty:
        return "undetermined", np.nan
    t_star = trig.t_h.iloc[0] * 60
    if life < t_star + D:
        return "failure", np.nan
    return "timely", life - t_star - D


def per_bearing(pred, m):
    rows = []
    for b, d in pred.groupby("bearing"):
        d = d.sort_values("t_h")
        last = d[d.rul_min <= LAST_MIN]
        r = dict(bearing=b, model=m, loglik=float(d[f"{m}_ll"].mean()))
        for h in HORIZONS:
            y = (d.rul_min <= h).astype(float)
            r[f"brier_{h}"] = float(np.mean((d[f"{m}_p_{h}"] - y) ** 2))
            if len(last):
                yl = (last.rul_min <= h).astype(float)
                r[f"brier_{h}_last3h"] = float(np.mean((last[f"{m}_p_{h}"] - yl) ** 2))
            else:
                r[f"brier_{h}_last3h"] = np.nan
        r["cov_all"] = float(np.mean(d.rul_min < d[f"{m}_hmax_min"]))
        r["cov_last3h"] = float(np.mean(last.rul_min < last[f"{m}_hmax_min"])) if len(last) else np.nan
        hl = last[f"{m}_hmax_min"].values
        dh = np.abs(np.diff(hl)) if len(hl) > 1 else np.array([0.0])
        r["mean_abs_change_last3h"] = float(dh.mean())
        r["max_abs_change_last3h"] = float(dh.max())
        st = hl <= FLIP_D
        r["flips_last3h"] = int(np.sum(st[1:] != st[:-1])) if len(st) > 1 else 0
        for D in PREP_MIN:
            r[f"outcome_D{D}"], r[f"waste_D{D}"] = policy_truncated(d, m, D)
        rows.append(r)
    return pd.DataFrame(rows)


def boot_rows(a, b, label, rng):
    a, b = a.set_index("bearing").sort_index(), b.set_index("bearing").sort_index()
    n = len(a)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    mets = [("loglik", a.loglik.values - b.loglik.values, "higher"),
            ("brier_60", a.brier_60.values - b.brier_60.values, "lower"),
            ("brier_60_last3h", a.brier_60_last3h.values - b.brier_60_last3h.values, "lower"),
            ("|cov_last3h - 6%|", np.abs(a.cov_last3h.values - RHO) - np.abs(b.cov_last3h.values - RHO),
             "lower")]
    out = []
    for name, diff, better in mets:
        bs = np.nanmean(diff[idx], axis=1)
        bs = bs[np.isfinite(bs)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out.append(dict(comparison=label, metric=name, better_if=better, mean_diff=float(np.nanmean(diff)),
                        ci_low=float(lo), ci_high=float(hi),
                        share_resamples_fuzzy_better=float(np.mean(bs > 0) if better == "higher"
                                                           else np.mean(bs < 0)),
                        interval_excludes_0=bool(lo > 0 or hi < 0)))
    return out


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_fuzzy")
    ap.add_argument("--test", default="truncated", choices=["truncated", "full_test"],
                    help="truncated recordings (run 1) or complete recordings (step 1b)")
    args = ap.parse_args()
    sfx = "" if args.test == "truncated" else "_full"

    params = json.load(open(os.path.join(args.dir, "step3_params_full_v3.json")))
    th_f = [params["fuzzy_A"][n] for n in s3.RULE_NAMES]
    th_c = [params["crisp_A"][n] for n in s3.RULE_NAMES]
    wp = params["weibull_lp"]

    dp = pd.read_csv(os.path.join(args.dir, "decision_points_v4.csv"))
    pro = dp[dp.dataset == DS].copy()
    pro = pro[(pro.k - 1) % 6 == 0].sort_values(["unit", "t_h"]).reset_index(drop=True)
    pro["L"] = pro.rul_h + HALF_STEP_H
    pro["rul_min"] = pro.rul_h * 60
    W_f, W_c, _, _ = s3.inputs(pro, "Atil")
    tr = (pro.split == "run_to_failure").values
    te = (pro.split == args.test).values
    if te.sum() == 0:
        raise SystemExit(f"No decision points with split = {args.test}: run step 1b and step 2 first.")
    wgt = s3.bearing_weights(pro[tr].unit)
    t_all, L = pro.t_h.values, pro.L.values

    fitted = {}
    for m, th, W in (("fuzzy_A", th_f, W_f), ("crisp_A", th_c, W_c)):
        H, lam = rule_base(th, W)
        H_tr, lam_tr = rule_base(th, W[tr])
        lk = fit_log_kappa(H_tr, lam_tr, L[tr], wgt)
        fitted[f"{m}_rescaled"] = scaled(H, lam, lk)
        fitted[f"{m}_frozen"] = (H, lam)
        print(f"{m}: refitted scale kappa = {np.exp(lk):.3g}  (frozen model: kappa = 1)")
    log_eta_new = fit_log_eta(wp["log_k"], t_all[tr], L[tr], wgt)
    fitted["weibull_lp_rescaled"] = weib_base(wp["log_k"], log_eta_new, t_all)
    fitted["weibull_lp_frozen"] = weib_base(wp["log_k"], wp["log_eta"], t_all)
    if "phm" in params:
        pp = params["phm"]
        bvec = [pp["b_Atil"], pp["b_T"], pp["b_P"]]
        Xp = s3.phm_covariates(pro)
        le_new = fit_log_eta_phm(pp["log_k"], bvec, t_all[tr], Xp[tr], L[tr], wgt)
        fitted["phm_rescaled"] = phm_base(pp["log_k"], le_new, bvec, t_all, Xp)
        fitted["phm_frozen"] = phm_base(pp["log_k"], pp["log_eta"], bvec, t_all, Xp)
        print(f"phm (prior art): eta XJTU-SY reference {np.exp(pp['log_eta']):.2f} h -> PRONOSTIA "
              f"{np.exp(le_new):.2f} h (k and covariate effects frozen)")
    print(f"weibull_lp: eta XJTU-SY reference {np.exp(wp['log_eta']):.2f} h -> PRONOSTIA {np.exp(log_eta_new):.2f} h "
          f"(shape k = {np.exp(wp['log_k']):.2f} frozen)")

    test = pro[te].copy()
    n_te = len(test)
    for m, (H, lam) in fitted.items():
        # evaluate on all PRONOSTIA points, then keep the test rows
        full_n = len(pro)
        for h in HORIZONS:
            test[f"{m}_p_{h}"] = (1 - np.exp(-H(np.full(full_n, h / 60.0))))[te]
        test[f"{m}_hmax_min"] = (s3.affordable_wait(H, full_n) * 60.0)[te]
        test[f"{m}_ll"] = (np.log(lam(L) + 1e-300) - H(L))[te]
    test.to_csv(os.path.join(args.dir, f"step6_predictions{sfx}.csv"), index=False)

    models = list(fitted)
    pbs = {m: per_bearing(test, m) for m in models}
    pd.concat(pbs.values()).to_csv(os.path.join(args.dir, f"step6_policy{sfx}.csv"), index=False)

    summ = []
    for m in models:
        pb = pbs[m]
        s = dict(model=m)
        for c in ["loglik", "brier_10", "brier_60", "brier_120", "brier_10_last3h", "brier_60_last3h",
                  "cov_all", "cov_last3h", "mean_abs_change_last3h", "max_abs_change_last3h", "flips_last3h"]:
            s[c] = float(pb[c].mean())
        for D in PREP_MIN:
            oc = pb[f"outcome_D{D}"]
            s[f"D{D}_failure"] = int((oc == "failure").sum())
            s[f"D{D}_timely"] = int((oc == "timely").sum())
            s[f"D{D}_undetermined"] = int((oc == "undetermined").sum())
            s[f"D{D}_median_waste"] = float(pb.loc[oc == "timely", f"waste_D{D}"].median())
        summ.append(s)
    summ = pd.DataFrame(summ).set_index("model")
    summ.to_csv(os.path.join(args.dir, f"step6_summary{sfx}.csv"))

    pd.set_option("display.width", 200)
    print(f"\n== PRONOSTIA, 11 test bearings, recordings = {args.test} ({n_te} decision points, 1 per minute)")
    print("-- Fit and calibration (macro over bearings; Brier lower is better)")
    print(summ[["loglik", "brier_10", "brier_60", "brier_120", "brier_10_last3h", "brier_60_last3h"]]
          .round(4).to_string())
    print(f"\n-- Safe-wait coverage (target {RHO:.0%})")
    print(summ[["cov_all", "cov_last3h"]].round(3).to_string())
    print("\n-- Replacement policy (failure / timely / undetermined out of 11), median waste of timely (min)")
    for D in PREP_MIN:
        print(f"   D = {D} min")
        print(summ[[f"D{D}_failure", f"D{D}_timely", f"D{D}_undetermined", f"D{D}_median_waste"]]
              .round(1).to_string())
    print("\n-- Stability of h_max in the last 3 hours")
    print(summ[["mean_abs_change_last3h", "max_abs_change_last3h", "flips_last3h"]].round(2).to_string())

    rng = np.random.default_rng(SEED)
    rows_b = (boot_rows(pbs["fuzzy_A_rescaled"], pbs["crisp_A_rescaled"], "fuzzy_A vs crisp_A (rescaled)", rng)
              + boot_rows(pbs["fuzzy_A_rescaled"], pbs["weibull_lp_rescaled"],
                          "fuzzy_A vs weibull_lp (rescaled)", rng))
    if "phm_rescaled" in pbs:
        rows_b += boot_rows(pbs["fuzzy_A_rescaled"], pbs["phm_rescaled"], "fuzzy_A vs phm (rescaled, prior art)", rng)
    boot = pd.DataFrame(rows_b)
    boot.to_csv(os.path.join(args.dir, f"step6_bootstrap{sfx}.csv"), index=False)
    print(f"\n== Paired bootstrap over the 11 test bearings ({N_BOOT} resamples): difference = fuzzy - other")
    print(boot.round(4).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    main_m = ["fuzzy_A_rescaled", "crisp_A_rescaled", "weibull_lp_rescaled"] + \
             (["phm_rescaled"] if "phm_rescaled" in fitted else [])
    bearings = test.bearing.unique()
    fig, axes = plt.subplots(3, 4, figsize=(15, 9), squeeze=False)
    for ax, b in zip(axes.flat, bearings):
        d = test[(test.bearing == b) & (test.rul_min <= LAST_MIN)].sort_values("rul_min", ascending=False)
        for m in main_m:
            ax.plot(-d.rul_min, d[f"{m}_hmax_min"], lw=0.9, label=m.replace("_rescaled", ""))
        ax.plot(-d.rul_min, d.rul_min, "k--", lw=0.8, label="true remaining life")
        ax.set_yscale("log")
        ax.set_ylim(0.3, 300)
        ax.set_xlim(-LAST_MIN, 0)
        ax.set_title(f"{b} (data end at -{d.rul_min.min():.0f} min)" if args.test == "truncated"
                     else b, fontsize=9)
        ax.set_xlabel("minutes to failure", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(bearings):]:
        ax.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower right", ncol=1, fontsize=9)
    fig.suptitle("PRONOSTIA test bearings: affordable wait h_max (min, log scale), rescaled models; "
                 "above the dashed line = unsafe")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(args.dir, f"step6_hmax_last3h{sfx}.png"), dpi=150)
    plt.close(fig)
    print(f"\n== Done. Files in {os.path.abspath(args.dir)}: step6_*{sfx}.csv, step6_hmax_last3h{sfx}.png")


if __name__ == "__main__":
    main()