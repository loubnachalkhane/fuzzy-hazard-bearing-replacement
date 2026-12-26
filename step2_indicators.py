"""
Fuzzy bearing replacement - Step 2 (v4): condition indicators at every decision point.

v4 = v3 + a kurtosis-based abnormality (improvement 3 of the ablation).
Also reads results_fuzzy/pronostia_full_snapshots.csv if present (step 1b: the 11
PRONOSTIA test bearings recorded until failure, split = "full_test"); they never
influence the XJTU-SY trend scales or any XJTU-SY indicator.
All v3 columns are computed exactly as before; v4 only ADDS columns:
    ratio_k   max over channels of (smoothed kurtosis / healthy kurtosis level)
    Atil_k    clip( ln(ratio_k) / ln(R_FULL), 0, 1 )        same rule as RMS
    Atil_comb max(Atil, Atil_k)   (used by the "+kurtosis" variant in step 3)
Kurtosis healthy levels use the same own window and fallback rule as RMS.

v3 = v2 + two decisions fixed BEFORE any model fitting:
  (a) both vibration channels are used: the ratio is computed per channel
      (horizontal, vertical), each against its own healthy level, and the
      LARGER of the two ratios is kept at each snapshot (damage can show in
      either direction; XJTU-SY Bearing1_4 never rises horizontally);
  (b) the trend membership functions are fixed from XJTU-SY healthy data:
      rising  = clip((T - T_noise95) / (3*T_noise99 - T_noise95), 0, 1)
      falling = clip((-T - T_noise95) / (3*T_noise99 - T_noise95), 0, 1)
      stable  = 1 - rising - falling       (memberships sum to 1)
      and written to indicator_scales.json for step 3.
  The horizontal-only abnormality (Atil_h) is kept as a sensitivity column.

Version 2 replaces the z-score abnormality of Board 2 by a RATIO to the
bearing's own healthy level. Reason (from v1 on XJTU-SY / PRONOSTIA):
  * z = (x - m)/s saturated at a 1-2 % RMS change (per-bearing s is tiny), or
  * flagged healthy bearings as abnormal from the start when (m, s) came from
    other bearings (healthy RMS levels differ between bearings),
while real degradation takes RMS to 4-10 times its healthy level.

Indicators (x_k = causal median of the last 3 RMS snapshots, m = healthy level):
    r     ratio               x_k / m
    Atil  abnormality         clip( ln(r) / ln(R_FULL), 0, 1 )     R_FULL = 10
                              (0 at the healthy level, 0.30 at 2x, 0.70 at 5x, 1 at 10x)
    T     trend               least-squares slope of ln(r) over the last
                              TREND_MIN minutes, per hour
    P     persistence         share of the last PERS_MIN minutes with r > R_PERS

Healthy level m (no failure time is used):
    m_own   median of x over the bearing's own minutes 5-20
    m_cond  median of m_own of the OTHER bearings, same dataset and condition
    m = m_own, except when the own window is not a healthy reference:
        fallback to m_cond if  CV of the own window > CV_MAX
                           or  m_own > FALLBACK_RATIO * m_cond
    Both thresholds are fixed in advance (not tuned on results).

Trend scale for the membership functions (used in step 3):
    T_noise99 = 99th percentile of |T| at decision points that look healthy
    (Atil < 0.1), computed on the DEVELOPMENT dataset (XJTU-SY) only and saved
    to indicator_scales.json, so the external datasets stay untouched.

Lead-time report (failure times used ONLY for this report, never for indicators):
    lead_first_min      minutes before failure when Atil first reached 0.3
    lead_sustained_min  minutes before failure since Atil stayed >= 0.3 until failure

Run in VS Code's terminal, in the project folder:
    python step2_indicators.py
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Settings, fixed in advance
# ----------------------------------------------------------------------------
SMOOTH_N = 3                   # median of the last 3 snapshots
HEALTHY_WIN_MIN = (5.0, 20.0)  # own healthy window (minutes from start)
TREND_MIN = 10.0               # trend window (minutes)
PERS_MIN = 10.0                # persistence window (minutes)
R_FULL = 10.0                  # ratio at which abnormality reaches 1
R_PERS = 1.25                  # persistence threshold: 25 % above healthy
CV_MAX = 0.20                  # own window too unstable to be a reference
FALLBACK_RATIO = 3.0           # own level >3x the condition level: not healthy
LEAD_LEVEL = 0.3               # Atil level used in the lead-time report
DEV_DATASET = "XJTU-SY"        # scales are computed on this dataset only


def rolling_slope_per_hour(t_h, y, window_h):
    """Causal least-squares slope of y against t over the last window_h hours."""
    n = len(t_h)
    out = np.full(n, np.nan)
    start = 0
    for i in range(n):
        while t_h[start] < t_h[i] - window_h + 1e-9:
            start += 1
        tt = t_h[start:i + 1]
        yy = y[start:i + 1]
        if len(tt) >= 3:
            tc = tt - tt.mean()
            den = np.sum(tc ** 2)
            if den > 0:
                out[i] = np.sum(tc * (yy - yy.mean())) / den
    return out


def rolling_share(t_h, flag, window_h):
    n = len(t_h)
    out = np.full(n, np.nan)
    csum = np.concatenate([[0.0], np.cumsum(flag.astype(float))])
    start = 0
    for i in range(n):
        while t_h[start] < t_h[i] - window_h + 1e-9:
            start += 1
        out[i] = (csum[i + 1] - csum[start]) / (i + 1 - start)
    return out


def own_window(d, xcol):
    lo, hi = HEALTHY_WIN_MIN
    t_min = d.t_h.values * 60.0
    return d[xcol].values[(t_min >= lo) & (t_min < hi)]


def healthy_levels(df, xcol):
    """Healthy level per bearing for one channel (own window, with fallback)."""
    info = {}
    for u, d in df.groupby("unit"):
        w = own_window(d, xcol)
        m_own = float(np.median(w))
        cv = float(np.std(w) / m_own) if m_own > 0 else np.inf
        info[u] = dict(dataset=d.dataset.iloc[0], split=d.split.iloc[0],
                       bearing=d.bearing.iloc[0], condition=int(d.condition.iloc[0]),
                       m_own=m_own, cv_own=cv)
    for u, r in info.items():
        # other bearings of the same dataset and condition; a bearing recorded twice
        # (PRONOSTIA truncated and full test set) never serves as its own reference
        # Full-test recordings (step 1b) never serve as a reference for other bearings,
        # so every earlier indicator stays exactly as it was.
        others = [v["m_own"] for w_, v in info.items()
                  if v["bearing"] != r["bearing"] and v["dataset"] == r["dataset"]
                  and v["condition"] == r["condition"] and v["split"] != "full_test"]
        r["m_cond"] = float(np.median(others)) if others else np.nan
        r["own_over_cond"] = r["m_own"] / r["m_cond"] if others else np.nan
        r["fallback"] = bool(others) and (r["cv_own"] > CV_MAX
                                          or r["m_own"] > FALLBACK_RATIO * r["m_cond"])
        r["m"] = r["m_cond"] if r["fallback"] else r["m_own"]
    return info


def process(df):
    df = df.sort_values(["dataset", "split", "bearing", "k"]).copy()
    df["unit"] = df.dataset + "/" + df.split + "/" + df.bearing
    for ch in ("h", "v"):
        df[f"x_{ch}"] = (df.groupby("unit")[f"rms_{ch}"]
                           .transform(lambda s: s.rolling(SMOOTH_N, min_periods=1).median()))
    for ch in ("h", "v"):
        df[f"xk_{ch}"] = (df.groupby("unit")[f"kurt_{ch}"]
                            .transform(lambda s: s.rolling(SMOOTH_N, min_periods=1).median()))
    info = {ch: healthy_levels(df, f"x_{ch}") for ch in ("h", "v")}
    info_k = {ch: healthy_levels(df, f"xk_{ch}") for ch in ("h", "v")}

    parts = []
    for u, d in df.groupby("unit"):
        m_h, m_v = info["h"][u]["m"], info["v"][u]["m"]
        r_h = d.x_h.values / m_h
        r_v = d.x_v.values / m_v
        ratio = np.maximum(r_h, r_v)
        lnr = np.log(np.maximum(ratio, 1e-6))
        rk = np.maximum(d.xk_h.values / info_k["h"][u]["m"], d.xk_v.values / info_k["v"][u]["m"])
        atil_k = np.clip(np.log(np.maximum(rk, 1e-6)) / np.log(R_FULL), 0.0, 1.0)
        t = d.t_h.values
        parts.append(d.assign(
            ratio_k=rk, Atil_k=atil_k,
            m_h=m_h, m_v=m_v, ratio_h=r_h, ratio_v=r_v, ratio=ratio,
            channel=np.where(r_v > r_h, "v", "h"),
            Atil_h=np.clip(np.log(np.maximum(r_h, 1e-6)) / np.log(R_FULL), 0.0, 1.0),
            Atil=np.clip(lnr / np.log(R_FULL), 0.0, 1.0),
            T=rolling_slope_per_hour(t, lnr, TREND_MIN / 60.0),
            P=rolling_share(t, ratio > R_PERS, PERS_MIN / 60.0),
        ))
    out = pd.concat(parts)
    out["Atil_comb"] = np.maximum(out.Atil, out.Atil_k)
    first_t_h = max(HEALTHY_WIN_MIN[1], TREND_MIN, PERS_MIN) / 60.0
    out = out[out.t_h >= first_t_h - 1e-9].copy()

    rows = []
    for u in info["h"]:
        r = {"unit": u}
        for k in ("dataset", "split", "bearing", "condition"):
            r[k] = info["h"][u][k]
        for ch in ("h", "v"):
            for k in ("m_own", "cv_own", "m_cond", "own_over_cond", "fallback", "m"):
                r[f"{k}_{ch}"] = info[ch][u][k]
        rows.append(r)
    return out, pd.DataFrame(rows)


def lead_times(dp, col="Atil"):
    rows = []
    for u, d in dp.groupby("unit", sort=False):
        d = d.sort_values("t_h")
        life = d.life_h.iloc[0]
        above = d[col].values >= LEAD_LEVEL
        t = d.t_h.values
        first = (life - t[np.argmax(above)]) * 60 if above.any() else 0.0
        if above[-1]:
            below_idx = np.where(~above)[0]
            start_sust = t[below_idx[-1] + 1] if len(below_idx) else t[0]
            sust = (life - start_sust) * 60
        else:
            sust = 0.0
        rows.append(dict(dataset=d.dataset.iloc[0], split=d.split.iloc[0],
                         bearing=d.bearing.iloc[0], life_min=round(life * 60),
                         Atil_end=round(d[col].iloc[-1], 2),
                         lead_first_min=round(first), lead_sustained_min=round(sust)))
    return pd.DataFrame(rows)


def plot_bearings(dp, ds_name, out_dir, t_scale):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d_all = dp[dp.dataset == ds_name]
    units = d_all.unit.unique()
    ncol = 5
    nrow = int(np.ceil(len(units) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.6 * nrow), squeeze=False)
    for ax, u in zip(axes.flat, units):
        d = d_all[d_all.unit == u]
        ax.plot(d.t_h, d.Atil, lw=0.9, label="Ã (abnormality)")
        ax.plot(d.t_h, d.P, lw=0.9, label="P (persistence)")
        ax.plot(d.t_h, np.clip(d["T"] / t_scale, -1, 1), lw=0.6, color="gray", alpha=0.7,
                label="T / T_noise99 (clipped to ±1)")
        ax.axhline(0, color="black", lw=0.4)
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(f"{d.bearing.iloc[0]} ({d.split.iloc[0][:5]})", fontsize=9)
        ax.set_xlabel("t (h)", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(units):]:
        ax.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle(f"{ds_name}: ratio-based indicators, max of both channels (v4)")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = os.path.join(out_dir, f"indicators_v4_{ds_name}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results_fuzzy")
    ap.add_argument("--out", default="results_fuzzy")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    frames = []
    for f in ["xjtu_snapshots.csv", "pronostia_snapshots.csv", "pronostia_full_snapshots.csv"]:
        p = os.path.join(args.inp, f)
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
        else:
            print(f"(not found, skipped: {p})")
    dp, refs = process(pd.concat(frames, ignore_index=True))

    # trend noise scale from healthy-looking points of the development dataset only
    dev_healthy = dp[(dp.dataset == DEV_DATASET) & (dp.Atil < 0.1)]["T"].abs().dropna()
    t_noise99 = float(dev_healthy.quantile(0.99))
    t_noise95 = float(dev_healthy.quantile(0.95))
    scales = dict(R_FULL=R_FULL, R_PERS=R_PERS, TREND_MIN=TREND_MIN, PERS_MIN=PERS_MIN,
                  channels="max(horizontal, vertical) ratio",
                  T_noise99=t_noise99, T_noise95=t_noise95,
                  trend_rising_zero=t_noise95, trend_rising_full=3.0 * t_noise99,
                  computed_on=DEV_DATASET, n_points=int(len(dev_healthy)))
    span = scales["trend_rising_full"] - scales["trend_rising_zero"]
    dp["mu_rising"] = np.clip((dp["T"] - t_noise95) / span, 0, 1)
    dp["mu_falling"] = np.clip((-dp["T"] - t_noise95) / span, 0, 1)
    dp["mu_stable"] = 1.0 - dp.mu_rising - dp.mu_falling
    with open(os.path.join(args.out, "indicator_scales.json"), "w") as fh:
        json.dump(scales, fh, indent=2)

    cols = ["dataset", "unit", "bearing", "condition", "split", "k", "t_h", "rul_h",
            "life_h", "rms_h", "rms_v", "x_h", "x_v", "m_h", "m_v", "ratio_h", "ratio_v",
            "ratio", "channel", "Atil_h", "Atil", "T", "P", "mu_falling", "mu_stable", "mu_rising",
            "kurt_h", "kurt_v", "ratio_k", "Atil_k", "Atil_comb"]
    dp[cols].to_csv(os.path.join(args.out, "decision_points_v4.csv"), index=False)
    refs.to_csv(os.path.join(args.out, "healthy_levels_v4.csv"), index=False)

    pd.set_option("display.width", 170)
    print("\n== Healthy levels (m = own level unless fallback)")
    print(refs[["dataset", "split", "bearing", "condition", "m_h", "fallback_h", "m_v",
                "cv_own_v", "own_over_cond_v", "fallback_v"]].round(3).to_string(index=False))

    print("\n== Trend noise scale (XJTU-SY, healthy-looking points, |T| in ln-ratio per hour)")
    print(json.dumps(scales, indent=2))

    print("\n== Indicator distributions")
    q = [0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    for ds in dp.dataset.unique():
        d = dp[dp.dataset == ds]
        print(f"-- {ds}")
        print(pd.DataFrame({c: d[c].quantile(q) for c in ["ratio_h", "ratio_v", "ratio", "Atil", "T", "P"]})
                .round(3).to_string())

    print("\n== Share of decision points by abnormality level")
    bins = pd.cut(dp.Atil, [-0.01, 0.1, 0.3, 0.7, 1.0], labels=["<0.1", "0.1-0.3", "0.3-0.7", ">0.7"])
    print(pd.crosstab(dp.dataset, bins, normalize="index").round(3).to_string())

    print(f"\n== Lead time: minutes before failure with abnormality >= {LEAD_LEVEL} "
          f"(run-to-failure bearings): max of both channels vs horizontal only")
    rtf = dp[dp.split == "run_to_failure"]
    lt = lead_times(rtf, "Atil")
    lt_h = lead_times(rtf, "Atil_h")[["bearing", "dataset", "Atil_end", "lead_first_min", "lead_sustained_min"]]
    lt = lt.merge(lt_h, on=["dataset", "bearing"], suffixes=("", "_h_only"))
    print(lt.to_string(index=False))

    print("\n== Lead time with the kurtosis-combined abnormality (v4 addition)")
    lt_c = lead_times(rtf, "Atil_comb")[["dataset", "bearing", "Atil_end", "lead_first_min",
                                          "lead_sustained_min"]]
    lt_c = lt_c.merge(lt[["dataset", "bearing", "lead_sustained_min"]], on=["dataset", "bearing"],
                      suffixes=("_rms_plus_kurt", "_rms_only"))
    print(lt_c.to_string(index=False))
    print("\n== Share of decision points by abnormality level, RMS+kurtosis (v4)")
    bins_c = pd.cut(dp.Atil_comb, [-0.01, 0.1, 0.3, 0.7, 1.0], labels=["<0.1", "0.1-0.3", "0.3-0.7", ">0.7"])
    print(pd.crosstab(dp.dataset, bins_c, normalize="index").round(3).to_string())

    print("\n== Which channel gives the larger ratio (share of decision points)")
    print(pd.crosstab(dp.dataset, dp.channel, normalize="index").round(3).to_string())

    print("\n== Trend memberships: share of decision points with mu > 0.5")
    print(dp.groupby("dataset")[["mu_falling", "mu_stable", "mu_rising"]]
            .agg(lambda c: (c > 0.5).mean()).round(3).to_string())
    lt.to_csv(os.path.join(args.out, "lead_times_v4.csv"), index=False)

    for ds in dp.dataset.unique():
        plot_bearings(dp, ds, args.out, t_noise99)

    print(f"\n== Done. Files in {os.path.abspath(args.out)}: decision_points_v4.csv, "
          f"healthy_levels_v4.csv, indicator_scales.json, lead_times_v4.csv, indicators_v4_*.png")


if __name__ == "__main__":
    main()