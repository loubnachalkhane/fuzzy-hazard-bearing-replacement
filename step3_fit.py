"""
Fuzzy bearing replacement - Step 3 (v3): ablation of three pre-declared improvements,
fitted on XJTU-SY with leave-one-bearing-out (LOBO) validation.

Input : results_fuzzy/decision_points_v4.csv   (step 2, v4)
Output: results_fuzzy/step3_predictions_v3.csv (held-out predictions, every point)
        results_fuzzy/step3_fold_loglik_v3.csv (held-out log-likelihood per fold)
        results_fuzzy/step3_params_full_v3.json(all variants refit on all 15 bearings)

Variants (each for FUZZY and CRISP, so the comparison stays fair):
  A  = v2 model: load-speed factor f(n,P) = (n/n0)(P/P0)^gamma on the WHOLE hazard
  B  = A, but the factor acts on the HEALTHY state only:
         f_eff = f(n,P) ^ mu_low(Atil)        (mu_low = membership of "low abnormality";
                                               crisp: 1 if "low" is the winning label)
       -> load and speed set how long a bearing stays healthy; once damaged,
          the condition indicators drive the risk.
  C  = B + asymmetric smoothing of the affordable wait (decision quantity only):
         h_max_used(t) = min of h_max over the last SMOOTH_MIN minutes
       -> a deterioration shortens the wait at once; an upward blip is ignored.
       (Post-processing: same fitted model as B, so log-likelihood / Brier = B.)
  D  = C + kurtosis: abnormality input = max(RMS abnormality, kurtosis abnormality)
       (Atil_comb from step 2 v4), refit, then smoothed as in C.
Baselines: weibull_lp (age only x load-speed factor), as in v2, and
  phm = PRIOR-ART Weibull proportional hazards model (Jardine, Banjevic, Makis et al.:
        vibration-based replacement decisions) with the SAME indicators as covariates
        and the same load-speed factor:
          H(s | t, x) = f(n,P) exp(bA*Atil + bT*Tn + bP*P) [((t+s)/eta)^k - (t/eta)^k]
          Tn = clip(T / trend_rising_full, -3, 3)   (trend in units of the "rising" scale,
               clipped so one extreme minute cannot dominate; fixed in advance)
        The covariates only SCALE one baseline hazard; the fuzzy rules give each
        linguistic condition its own hazard curve. 6 parameters.

Model columns in the output: fuzzy_A, crisp_A, fuzzy_B, crisp_B, fuzzy_C, crisp_C,
fuzzy_D, crisp_D, weibull_lp; each with _p_10, _p_30, _p_60, _p_120, _hmax_min.

Run (needs scipy):   python step3_fit.py
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

DEV = "XJTU-SY"
RHO = 0.06
HORIZONS_MIN = [10, 30, 60, 120]
HALF_STEP_H = 0.5 / 60.0
HMAX_CAP_H = 200.0
SMOOTH_MIN = 10.0

CONDITIONS = {   # speed (rpm), radial load (kN); XJTU-SY condition 3 = 10 kN (published value)
    "XJTU-SY":   {1: (2100, 12.0), 2: (2250, 11.0), 3: (2400, 10.0)},
    "PRONOSTIA": {1: (1800, 4.0),  2: (1650, 4.2),  3: (1500, 5.0)},
}
N0, P0 = 2250.0, 11.0

LEVELS = np.array([0.0, 1.0, 2.0])
K_A, K_T, K_P = [g.ravel() for g in np.meshgrid(LEVELS, LEVELS, LEVELS, indexing="ij")]
RULE_NAMES = ["alpha0", "alphaA", "alphaT", "alphaP", "beta0", "betaA", "betaT", "betaP",
              "log_tau", "gamma"]


# ----------------------------------------------------------------------------
def tri3(u):
    u = np.clip(np.asarray(u, float), 0, 1)
    low = np.clip(1 - 2 * u, 0, 1)
    high = np.clip(2 * u - 1, 0, 1)
    return np.column_stack([low, 1 - low - high, high])


def inputs(df, atil_col):
    """Rule weights (fuzzy, crisp) and healthy-state weights (fuzzy, crisp)."""
    mA = tri3(df[atil_col].values)
    mT = df[["mu_falling", "mu_stable", "mu_rising"]].values
    mP = tri3(df.P.fillna(0).values)
    W_f = np.einsum("ni,nj,nk->nijk", mA, mT, mP).reshape(len(df), 27)
    winA = np.argmax(mA, 1)
    idx = winA * 9 + np.argmax(mT, 1) * 3 + np.argmax(mP, 1)
    W_c = np.zeros_like(W_f)
    W_c[np.arange(len(df)), idx] = 1.0
    return W_f, W_c, mA[:, 0], (winA == 0).astype(float)


def load_speed_logs(df):
    n = np.array([CONDITIONS[d][c][0] for d, c in zip(df.dataset, df.condition)], float)
    P = np.array([CONDITIONS[d][c][1] for d, c in zip(df.dataset, df.condition)], float)
    return np.log(n / N0), np.log(P / P0)


# ----------------------------------------------------------------------------
# Rule-hazard model: lambda(s) = f_eff * (a exp(-s/tau) + b),  f_eff = exp(h * (ln_n + gamma ln_P))
#   h = 1 everywhere (variant A) or h = healthy-state weight (variants B, D)
# ----------------------------------------------------------------------------
def rule_parts(theta):
    al, be = theta[0:4], theta[4:8]
    a_r = np.exp(al[0] + al[1] * K_A + al[2] * K_T + al[3] * K_P)
    b_r = np.exp(be[0] + be[1] * K_A + be[2] * K_T + be[3] * K_P)
    return a_r, b_r, np.exp(theta[8]), theta[9]


def rule_H_lam(theta, W, h, ln_n, ln_P):
    a_r, b_r, tau, gamma = rule_parts(theta)
    a, b = W @ a_r, W @ b_r
    f = np.exp(h * (ln_n + gamma * ln_P))
    H = lambda s: f * (a * tau * (1 - np.exp(-s / tau)) + b * s)
    lam = lambda s: f * (a * np.exp(-s / tau) + b)
    return H, lam


def nll(H, lam, L, wgt):
    return -np.sum(wgt * (np.log(lam(L) + 1e-300) - H(L)))


def fit_rule(W, h, ln_n, ln_P, L, wgt):
    theta0 = np.array([np.log(0.5), 0, 0, 0, np.log(0.05), 0, 0, 0, np.log(0.5), 3.0])
    bounds = [(-15, 8)] + [(-5, 5)] * 3 + [(-15, 8)] + [(-5, 5)] * 3 + [(-6, 5), (-10, 25)]
    obj = lambda th: nll(*rule_H_lam(th, W, h, ln_n, ln_P), L, wgt)
    best = None
    for shift in (0.0, 0.5):
        start = theta0.copy()
        start[[1, 2, 3, 5, 6, 7]] += shift
        r = minimize(obj, start, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=3000))
        if best is None or r.fun < best.fun:
            best = r
    return best


def weib_H_lam(theta, t, ln_n, ln_P):
    k, eta = np.exp(theta[0]), np.exp(theta[1])
    f = np.exp(ln_n + theta[2] * ln_P)
    H = lambda s: f * (((t + s) / eta) ** k - (t / eta) ** k)
    lam = lambda s: f * k / eta * ((t + s) / eta) ** (k - 1)
    return H, lam


PHM_TREND_SCALE = 3.4801367076863037      # trend_rising_full from step 2 (indicator_scales.json)


def phm_covariates(df):
    Tn = np.clip(df["T"].fillna(0).values / PHM_TREND_SCALE, -3, 3)
    return np.column_stack([df.Atil.values, Tn, df.P.fillna(0).values])


def phm_H_lam(theta, t, X, ln_n, ln_P):
    k, eta, gamma, b = np.exp(theta[0]), np.exp(theta[1]), theta[2], theta[3:6]
    f = np.exp(ln_n + gamma * ln_P + X @ b)
    H = lambda s: f * (((t + s) / eta) ** k - (t / eta) ** k)
    lam = lambda s: f * k / eta * ((t + s) / eta) ** (k - 1)
    return H, lam


def fit_phm(t, X, ln_n, ln_P, L, wgt):
    obj = lambda th: nll(*phm_H_lam(th, t, X, ln_n, ln_P), L, wgt)
    best = None
    for start in (np.array([np.log(1.5), np.log(5.0), 3.0, 0, 0, 0]),
                  np.array([np.log(1.0), np.log(10.0), 3.0, 2.0, 0.5, 0.5])):
        r = minimize(obj, start, method="L-BFGS-B",
                     bounds=[(-3, 3), (-5, 9), (-10, 25), (-10, 10), (-10, 10), (-10, 10)],
                     options=dict(maxiter=3000))
        if best is None or r.fun < best.fun:
            best = r
    return best


def fit_weibull(t, ln_n, ln_P, L, wgt):
    obj = lambda th: nll(*weib_H_lam(th, t, ln_n, ln_P), L, wgt)
    return minimize(obj, np.array([np.log(1.5), np.log(5.0), 3.0]), method="L-BFGS-B",
                    bounds=[(-3, 3), (-5, 7), (-10, 25)], options=dict(maxiter=3000))


# ----------------------------------------------------------------------------
def affordable_wait(H, n):
    c = -np.log(1 - RHO)
    lo, hi = np.zeros(n), np.full(n, HMAX_CAP_H)
    capped = H(hi) < c
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        up = H(mid) < c
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    h = 0.5 * (lo + hi)
    h[capped] = HMAX_CAP_H
    return h


def running_min(t_h, x, window_h):
    out = np.empty_like(x)
    start = 0
    for i in range(len(x)):
        while t_h[start] < t_h[i] - window_h + 1e-9:
            start += 1
        out[i] = x[start:i + 1].min()
    return out


def outputs(H, n, name):
    out = {f"{name}_p_{m}": 1 - np.exp(-H(np.full(n, m / 60.0))) for m in HORIZONS_MIN}
    out[f"{name}_hmax_min"] = affordable_wait(H, n) * 60.0
    return out


def bearing_weights(units):
    counts = units.map(units.value_counts())
    return (1.0 / counts).values * (len(units) / units.nunique())


# (name, rule weights key, healthy-state key, input set)
FITTED = [
    ("fuzzy_A", "Wf", "ones", "rms"), ("crisp_A", "Wc", "ones", "rms"),
    ("fuzzy_B", "Wf", "hf", "rms"),   ("crisp_B", "Wc", "hc", "rms"),
    ("fuzzy_Dfit", "Wf", "hf", "comb"), ("crisp_Dfit", "Wc", "hc", "comb"),
]
SMOOTHED = [("fuzzy_C", "fuzzy_B"), ("crisp_C", "crisp_B"),
            ("fuzzy_D", "fuzzy_Dfit"), ("crisp_D", "crisp_Dfit")]
REPORTED = ["fuzzy_A", "crisp_A", "fuzzy_B", "crisp_B", "fuzzy_C", "crisp_C",
            "fuzzy_D", "crisp_D", "weibull_lp", "phm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results_fuzzy/decision_points_v4.csv")
    ap.add_argument("--out", default="results_fuzzy")
    args = ap.parse_args()

    dp = pd.read_csv(args.inp)
    dev = dp[dp.dataset == DEV].sort_values(["bearing", "t_h"]).reset_index(drop=True)
    dev["L"] = dev.rul_h + HALF_STEP_H
    ln_n, ln_P = load_speed_logs(dev)
    Xphm = phm_covariates(dev)
    X = {}
    for key, col in (("rms", "Atil"), ("comb", "Atil_comb")):
        W_f, W_c, h_f, h_c = inputs(dev, col)
        X[key] = dict(Wf=W_f, Wc=W_c, hf=h_f, hc=h_c, ones=np.ones(len(dev)))

    preds, folds = [], []
    bearings = dev.bearing.unique()
    for i, b in enumerate(bearings, 1):
        tr, te = (dev.bearing != b).values, (dev.bearing == b).values
        d_tr, d_te = dev[tr], dev[te]
        wgt = bearing_weights(d_tr.unit)
        n_te = int(te.sum())
        w_te = np.ones(n_te) / n_te
        rec = d_te[["dataset", "unit", "bearing", "condition", "split", "k", "t_h", "rul_h",
                    "life_h", "Atil", "Atil_comb", "T", "P"]].copy()
        fold = dict(held_out=b, n_points=n_te)
        for name, wk, hk, xs in FITTED:
            x = X[xs]
            res = fit_rule(x[wk][tr], x[hk][tr], ln_n[tr], ln_P[tr], d_tr.L.values, wgt)
            H, lam = rule_H_lam(res.x, x[wk][te], x[hk][te], ln_n[te], ln_P[te])
            fold[f"loglik_{name}"] = -nll(H, lam, d_te.L.values, w_te)
            for col, v in outputs(H, n_te, name).items():
                rec[col] = v
        res = fit_weibull(d_tr.t_h.values, ln_n[tr], ln_P[tr], d_tr.L.values, wgt)
        H, lam = weib_H_lam(res.x, d_te.t_h.values, ln_n[te], ln_P[te])
        fold["loglik_weibull_lp"] = -nll(H, lam, d_te.L.values, w_te)
        for col, v in outputs(H, n_te, "weibull_lp").items():
            rec[col] = v
        res = fit_phm(d_tr.t_h.values, Xphm[tr], ln_n[tr], ln_P[tr], d_tr.L.values, wgt)
        H, lam = phm_H_lam(res.x, d_te.t_h.values, Xphm[te], ln_n[te], ln_P[te])
        fold["loglik_phm"] = -nll(H, lam, d_te.L.values, w_te)
        for col, v in outputs(H, n_te, "phm").items():
            rec[col] = v
        # smoothed variants (post-processing of the affordable wait)
        t = d_te.t_h.values
        for new, base in SMOOTHED:
            for m in HORIZONS_MIN:
                rec[f"{new}_p_{m}"] = rec[f"{base}_p_{m}"]
            rec[f"{new}_hmax_min"] = running_min(t, rec[f"{base}_hmax_min"].values, SMOOTH_MIN / 60)
            fold[f"loglik_{new}"] = fold[f"loglik_{base}"]
        preds.append(rec)
        folds.append(fold)
        print(f"[{i:2d}/{len(bearings)}] {b}: test log-lik  "
              + " | ".join(f"{m} {fold['loglik_' + m]:.3f}"
                           for m in ("fuzzy_A", "crisp_A", "fuzzy_B", "weibull_lp", "phm")),
              flush=True)

    pred = pd.concat(preds)
    keep = [c for c in pred.columns if not c.startswith(("fuzzy_Dfit", "crisp_Dfit"))]
    pred[keep].to_csv(os.path.join(args.out, "step3_predictions_v3.csv"), index=False)
    fl = pd.DataFrame(folds)
    fl[["held_out", "n_points"] + [f"loglik_{m}" for m in REPORTED]].to_csv(
        os.path.join(args.out, "step3_fold_loglik_v3.csv"), index=False)

    print("\n== Held-out log-likelihood per point (mean over 15 bearings; higher is better)")
    print(fl[[f"loglik_{m}" for m in REPORTED]].mean().round(3).to_string())

    # refit every fitted variant on all 15 bearings (frozen for the external tests)
    wgt = bearing_weights(dev.unit)
    params = {}
    for name, wk, hk, xs in FITTED:
        x = X[xs]
        res = fit_rule(x[wk], x[hk], ln_n, ln_P, dev.L.values, wgt)
        params[name] = dict(zip(RULE_NAMES, map(float, res.x)), converged=bool(res.success))
    res = fit_weibull(dev.t_h.values, ln_n, ln_P, dev.L.values, wgt)
    params["weibull_lp"] = dict(log_k=float(res.x[0]), log_eta=float(res.x[1]),
                                gamma=float(res.x[2]), converged=bool(res.success))
    res = fit_phm(dev.t_h.values, Xphm, ln_n, ln_P, dev.L.values, wgt)
    params["phm"] = dict(log_k=float(res.x[0]), log_eta=float(res.x[1]), gamma=float(res.x[2]),
                         b_Atil=float(res.x[3]), b_T=float(res.x[4]), b_P=float(res.x[5]),
                         trend_scale=PHM_TREND_SCALE, converged=bool(res.success))
    params["settings"] = dict(rho=RHO, smooth_min=SMOOTH_MIN, fitted_on=DEV,
                              reference_speed_rpm=N0, reference_load_kN=P0,
                              note="C = B smoothed, D = Dfit smoothed (same parameters)")
    with open(os.path.join(args.out, "step3_params_full_v3.json"), "w") as fh:
        json.dump(params, fh, indent=2)

    print("\n== Load exponent gamma (catalogue value 3) and tau, refit on all 15 bearings")
    for name in ("fuzzy_A", "fuzzy_B", "fuzzy_Dfit", "crisp_A", "crisp_B", "crisp_Dfit"):
        p = params[name]
        print(f"  {name:11s} gamma = {p['gamma']:6.2f}   tau = {np.exp(p['log_tau']) * 60:7.1f} min   "
              f"converged = {p['converged']}")
    print(f"  weibull_lp  gamma = {params['weibull_lp']['gamma']:6.2f}")
    p = params["phm"]
    print(f"  phm         gamma = {p['gamma']:6.2f}   shape k = {np.exp(p['log_k']):.2f}   "
          f"hazard x{np.exp(p['b_Atil']):.1f} per unit Atil, x{np.exp(p['b_T']):.2f} per unit trend, "
          f"x{np.exp(p['b_P']):.2f} per unit P   converged = {p['converged']}")
    print(f"\n== Done. Next: python step4_evaluate.py")


if __name__ == "__main__":
    main()