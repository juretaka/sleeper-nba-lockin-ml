"""
v4 NBA Cup-Aware Anchor-Residual Hybrid + 60,000-Trial Matchup Simulator
========================================================================
Adds causal NBA Cup features (`is_nba_cup`, `cup_x_star`) trained on all 26,648 real 2025-26 games
(including exact 2025-26 Cup Group Play & Knockout dates), then recalculates:
  1. Week 6 Wed-Sun predictions & bench-adjusted DP Lock-In cutoffs for Team jiraka
  2. 60,000-trial Monte Carlo win probability & percentile outcomes vs BBB (with AD 36.00)
"""

import numpy as np
import pandas as pd
import sys
sys.path.append("/working_dir/c_d9520ba33615a140/artifacts/file_generation/ttl=63d/output")
from backtest_2025_26_v3 import engineer_causal_features, FEATURE_NAMES, FastGBDT, tier_bucket

NBA_CUP_DATES_25_26 = {
    "2025-10-31", "2025-11-07", "2025-11-14", "2025-11-21",
    "2025-11-25", "2025-11-26", "2025-11-28",
    "2025-12-09", "2025-12-10", "2025-12-13",
}

V4_FEATURES = FEATURE_NAMES + ["is_nba_cup", "cup_x_star"]


def train_and_evaluate_v4():
    path = "/working_dir/c_d9520ba33615a140/user_uploaded_files/ttl=63d/user_uploaded/game_logs_2025-26.parquet"
    df = engineer_causal_features(pd.read_parquet(path))
    df["is_nba_cup"] = df["game_date"].dt.strftime("%Y-%m-%d").isin(NBA_CUP_DATES_25_26).astype(float)
    df["cup_x_star"] = df["is_nba_cup"] * np.maximum(0.0, df["season_avg_fpts"] - 20.0)
    df = df[df["games_played_prior"] >= 2].reset_index(drop=True)

    # Report empirical NBA Cup effect on 2025-26 dataset
    sub_cup = df[(df["games_played_prior"] >= 3) & (df["is_nba_cup"] == 1.0)]
    sub_non = df[(df["games_played_prior"] >= 3) & (df["is_nba_cup"] == 0.0)]
    cup_22 = sub_cup[sub_cup["season_avg_fpts"] >= 22.0]
    non_22 = sub_non[sub_non["season_avg_fpts"] >= 22.0]
    print(f"=== 2025-26 EMPIRICAL NBA CUP EFFECT (n_cup={len(sub_cup):,}, n_22+={len(cup_22):,}) ===")
    print(f"  All Players -> Cup surprise: {(sub_cup['fpts']-sub_cup['season_avg_fpts']).mean():+.2f} | Non-Cup: {(sub_non['fpts']-sub_non['season_avg_fpts']).mean():+.2f}")
    print(f"  22+ Starters/Stars -> Cup surprise: {(cup_22['fpts']-cup_22['season_avg_fpts']).mean():+.2f} (min {cup_22['minutes'].mean():.2f}) | Non-Cup: {(non_22['fpts']-non_22['season_avg_fpts']).mean():+.2f} (min {non_22['minutes'].mean():.2f})")

    X = df[V4_FEATURES].to_numpy(dtype=float)
    y = df["fpts"].to_numpy(dtype=float)
    savg = df["season_avg_fpts"].to_numpy(dtype=float)
    ewma10 = df["ewma_10g_fpts"].to_numpy(dtype=float)
    rstd = df["rolling_std_10g"].to_numpy(dtype=float)
    anc = 0.55 * savg + 0.45 * ewma10

    split = int(0.85 * len(y))
    X_fit, y_fit, anc_fit = X[:split], y[:split], anc[:split]
    X_cal, y_cal, anc_cal = X[split:], y[split:], anc[split:]
    savg_fit, rstd_fit = savg[:split], rstd[:split]
    savg_cal, rstd_cal = savg[split:], rstd[split:]

    def make_debiased(Xa):
        Xd = Xa.copy()
        mom = Xa[:, 2] - Xa[:, 3]
        Xd[:, :4] = 0.0
        Xd[:, 2] = mom
        return Xd

    X_fit_d = make_debiased(X_fit)
    X_cal_d = make_debiased(X_cal)

    delta_fit = y_fit - anc_fit
    mu_x = X_fit_d.mean(axis=0)
    sd_x = np.maximum(1e-6, X_fit_d.std(axis=0))
    Xf_s = np.hstack([np.ones((len(X_fit_d), 1)), (X_fit_d - mu_x) / sd_x])
    Xc_s = np.hstack([np.ones((len(X_cal_d), 1)), (X_cal_d - mu_x) / sd_x])

    I = np.eye(Xf_s.shape[1]) * 45.0
    I[0, 0] = 0.0
    beta = np.linalg.solve(Xf_s.T @ Xf_s + I, Xf_s.T @ delta_fit)

    d_fit_ridge = Xf_s @ beta
    d_cal_ridge = Xc_s @ beta
    rem_fit = delta_fit - d_fit_ridge
    m_res = FastGBDT(n_estimators=55, max_depth=3, lr=0.05, min_leaf=50).fit(X_fit_d, rem_fit)
    hyb_cal = np.maximum(1.0, anc_cal + d_cal_ridge + m_res.predict(X_cal_d))

    scale_fit = np.maximum(3.5, 0.50 * rstd_fit + 0.14 * savg_fit)
    scale_cal = np.maximum(3.5, 0.50 * rstd_cal + 0.14 * savg_cal)
    z_fit = (y_fit - (anc_fit + d_fit_ridge + m_res.predict(X_fit_d))) / scale_fit
    q16_z = FastGBDT(n_estimators=50, max_depth=3, lr=0.07, quantile_alpha=0.16, min_leaf=45).fit(X_fit, z_fit)
    q84_z = FastGBDT(n_estimators=50, max_depth=3, lr=0.07, quantile_alpha=0.84, min_leaf=45).fit(X_fit, z_fit)

    raw_half_cal = np.maximum(0.4, 0.5 * (q84_z.predict(X_cal) - q16_z.predict(X_cal))) * scale_cal
    z_cal_scores = np.abs(y_cal - hyb_cal) / raw_half_cal
    cal_tiers = tier_bucket(savg_cal)
    tier_scales = {}
    global_scale = float(np.quantile(z_cal_scores, 0.683))
    for tb in (0, 1, 2, 3):
        mask_tb = cal_tiers == tb
        if tb == 3 and np.sum(mask_tb) < 25:
            mask_tb = cal_tiers >= 2
        tier_scales[tb] = float(np.quantile(z_cal_scores[mask_tb], 0.683)) if np.sum(mask_tb) >= 20 else global_scale
    if np.sum(cal_tiers == 3) < 25:
        tier_scales[3] *= 1.07

    def predict(X_new: np.ndarray):
        savg_n = X_new[:, 0]
        ewma10_n = X_new[:, 3]
        rstd_n = X_new[:, 4]
        anc_n = 0.55 * savg_n + 0.45 * ewma10_n
        Xd = make_debiased(X_new)
        Xn_s = np.hstack([np.ones((len(Xd), 1)), (Xd - mu_x) / sd_x])
        mu = np.maximum(1.0, anc_n + (Xn_s @ beta) + m_res.predict(Xd))
        scale_n = np.maximum(3.5, 0.50 * rstd_n + 0.14 * savg_n)
        mult_n = np.array([tier_scales[int(tb)] for tb in tier_bucket(savg_n)])
        down_sd = np.maximum(0.35, -q16_z.predict(X_new)) * scale_n * mult_n
        up_sd = np.maximum(0.40, q84_z.predict(X_new)) * scale_n * mult_n
        return mu, np.maximum(0.0, mu - down_sd), mu + up_sd, 0.5 * (down_sd + up_sd)

    return predict


def make_row(savg, ew5, ew10, rstd, emin, gp, home, rest, tb2b, ob2b, g7d, alt, defm, tpace, opace, vac, rim, cup):
    base = 0.65 * savg + 0.35 * ew10
    return [
        savg, max(0.0, savg - 24.0), ew5, ew10, rstd, emin, savg / max(1.0, emin),
        gp, home, rest, tb2b, ob2b, g7d, alt,
        defm, (defm - 1.0) * base, tpace, opace, vac, vac * np.sqrt(max(4.0, base)), rim,
        cup, cup * max(0.0, savg - 20.0),
    ]


if __name__ == "__main__":
    predict = train_and_evaluate_v4()

    # Team jiraka open slots (Tatum 42.50, Castle 34.00, Bridges 27.00, Burries 26.50, WCJ 25.00 = 155.00 LOCKED)
    jiraka_slate = {
        "K. Towns (F)": [
            ("Wed vsCLE [Cup]", make_row(31.4, 31.4, 31.4, 8.1, 32.6, 16, 1, 2, 0, 0, 3, 0, 1.032, 102.0, 103.5, 0.55, 0, 1.0)),
            ("Fri vsMIA [Cup]", make_row(31.4, 31.4, 31.4, 8.1, 32.6, 17, 1, 2, 0, 0, 3, 0, 1.062, 102.0, 104.0, 0.35, 0, 1.0)),
            ("Sun vsATL",       make_row(31.4, 31.4, 31.4, 8.1, 32.6, 18, 1, 2, 0, 0, 3, 0, 1.020, 102.0, 105.0, 0.00, 0, 0.0)),
        ],
        "L. Ball (G)": [
            ("Wed @OKC [Cup]",  make_row(20.28, 18.3, 19.8, 6.13, 29.0, 18, 0, 2, 0, 0, 3, 0, 0.955, 101.5, 102.0, 0.00, 0, 1.0)),
            ("Fri vsMEM [Cup]", make_row(20.28, 18.3, 19.8, 6.13, 29.0, 19, 1, 2, 0, 0, 3, 0, 0.991, 101.5, 103.0, 0.00, 0, 1.0)),
            ("Sun @SAC",        make_row(20.28, 18.3, 19.8, 6.13, 29.0, 20, 0, 2, 0, 0, 3, 0, 1.038, 101.5, 104.5, 0.00, 0, 0.0)),
        ],
        "I. Quickley (U2)": [
            ("Fri vsBKN [Cup]", make_row(19.5, 17.0, 18.8, 6.0, 31.8, 15, 1, 3, 0, 0, 2, 0, 1.045, 102.0, 101.5, 0.00, 0, 1.0)),
            ("Sun vsDEN",       make_row(19.5, 17.0, 18.8, 6.0, 31.8, 16, 1, 2, 0, 0, 2, 0, 1.005, 102.0, 103.0, 0.00, 0, 0.0)),
        ],
        "F. VanVleet (U1)": [
            ("Wed vsPHX [Cup]", make_row(17.7, 17.7, 17.7, 5.4, 32.0, 16, 1, 2, 0, 0, 3, 0, 1.015, 100.5, 102.0, 0.00, 0, 1.0)),
            ("Sat vsPHI",       make_row(17.7, 17.7, 17.7, 5.4, 32.0, 17, 1, 3, 0, 0, 3, 0, 1.005, 100.5, 101.0, 0.00, 0, 0.0)),
        ],
    }

    # Opponent BBB open slots (AD 36.00, Herro 33.00, Poeltl 23.50 = 92.50 LOCKED)
    # Wemby plays Wed @POR [Cup] & Fri vsLAL [Cup], plus Sun
    bbb_wemby = [
        ("Wed @POR [Cup]", make_row(38.6, 38.6, 38.6, 11.2, 34.5, 16, 0, 2, 0, 0, 3, 0, 1.030, 101.0, 102.0, 0.0, 0, 1.0)),
        ("Fri vsLAL [Cup]",make_row(38.6, 38.6, 38.6, 11.2, 34.5, 17, 1, 2, 0, 0, 3, 0, 1.040, 101.0, 103.0, 0.0, 0, 1.0)),
        ("Sun @MIN",       make_row(38.6, 38.6, 38.6, 11.2, 34.5, 18, 0, 2, 0, 0, 3, 0, 0.970, 101.0, 101.5, 0.0, 0, 0.0)),
    ]

    rng = np.random.default_rng(2026)
    N = 60000
    def sim_gamma(mu, sd):
        cv = np.clip(sd / max(2.0, mu), 0.14, 0.80)
        return rng.gamma(1.0 / (cv ** 2), mu * (cv ** 2), size=N)

    def sim_dp_slot(preds_list, p_plays, bench_mu=None, sat_finish=False):
        n_g = len(preds_list)
        draws = [np.where(rng.random(N) < p_plays[i], sim_gamma(preds_list[i][0], preds_list[i][1]), 0.0) for i in range(n_g)]
        V = np.zeros(n_g)
        if sat_finish and bench_mu is not None:
            V[-1] = float(np.mean(np.maximum(draws[-1], bench_mu)))
        elif bench_mu is not None:
            bench_d = sim_gamma(bench_mu, 6.0)
            V[-1] = 0.5 * float(np.mean(draws[-1])) + 0.5 * float(np.mean(np.maximum(draws[-1], bench_d)))
        else:
            V[-1] = float(np.mean(draws[-1]))
        for i in range(n_g - 2, -1, -1):
            V[i] = float(np.mean(np.maximum(draws[i], V[i + 1])))

        out = np.full(N, -1.0)
        for i in range(n_g - 1):
            take = (out < 0) & (draws[i] >= V[i + 1])
            out[take] = draws[i][take]
        rem = out < 0
        if sat_finish and bench_mu is not None:
            bench_d = sim_gamma(bench_mu, 6.0)
            take_sat = rem & (draws[-1] >= bench_mu)
            out[take_sat] = draws[-1][take_sat]
            out[out < 0] = bench_d[out < 0]
        elif bench_mu is not None:
            bench_d = sim_gamma(bench_mu, 6.0)
            use_b = rem & (rng.random(N) < 0.5) & (draws[-1] < bench_mu)
            out[use_b] = bench_d[use_b]
            out[out < 0] = draws[-1][out < 0]
        else:
            out[rem] = draws[-1][rem]
        return out, V

    print("\n=== V4 NBA CUP-UPDATED PREDICTIONS & BENCH-ADJUSTED DP CUTOFFS ===")
    slot_preds = {}
    for p, gms in jiraka_slate.items():
        Xp = np.array([g[1] for g in gms], dtype=float)
        mu, q16, q84, sd = predict(Xp)
        slot_preds[p] = list(zip(mu, sd))
        b_mu = 15.7 if "Ball" in p else 17.1
        sat_f = "VanVleet" in p
        _, V = sim_dp_slot(slot_preds[p], [1.0]*len(gms), bench_mu=b_mu, sat_finish=sat_f)
        print(f"\n{p} | Bench-Adj EV = {V[0]:.2f}")
        for i, (lbl, _) in enumerate(gms):
            c_str = f"Lock >= {V[i+1]:.1f}" if i < len(gms) - 1 else ("Lock Sat >= 17.1 else Sun Bench" if sat_f else "Sun (or late Bench)")
            print(f"  {lbl:<16}: Pred = {mu[i]:5.1f} | 68% = [{q16[i]:4.1f}, {q84[i]:4.1f}] | {c_str}")

    Xp_w = np.array([g[1] for g in bbb_wemby], dtype=float)
    mu_w, _, _, sd_w = predict(Xp_w)
    wemby_preds = list(zip(mu_w, sd_w))
    print(f"\nBBB V. Wembanyama (Cup Wed/Fri): {[round(float(x), 1) for x in mu_w]}")

    # Simulate jiraka vs BBB
    for label, kp, wp in [
        ("Base Case (KAT 65% Wed / Wemby 88%)", 0.65, 0.88),
        ("KAT Plays Wed (100% / Wemby 88%)", 1.00, 0.88),
        ("KAT Sits Wed (0% / Wemby 88%)", 0.00, 0.88),
    ]:
        kat_s, _ = sim_dp_slot(slot_preds["K. Towns (F)"], [kp, 0.92, 0.95], bench_mu=17.1)
        ball_s, _ = sim_dp_slot(slot_preds["L. Ball (G)"], [0.96, 0.96, 0.96], bench_mu=15.7)
        qk_s, _ = sim_dp_slot(slot_preds["I. Quickley (U2)"], [0.96, 0.96], bench_mu=17.1)
        fvv_s, _ = sim_dp_slot(slot_preds["F. VanVleet (U1)"], [0.96, 0.96], bench_mu=17.1, sat_finish=True)
        j_tot = 155.0 + kat_s + ball_s + qk_s + fvv_s

        wemby_s, _ = sim_dp_slot(wemby_preds, [wp, 0.92, 0.92])
        wag_s, _ = sim_dp_slot([(28.6, 7.8), (28.4, 7.8)], [0.96, 0.96]) # Fri Cup + Sun
        mit_s, _ = sim_dp_slot([(24.4, 7.2), (24.4, 7.2), (24.2, 7.2)], [0.95, 0.95, 0.95])
        irv_s, _ = sim_dp_slot([(21.8, 6.8), (21.7, 6.8)], [0.94, 0.94])
        har_s, _ = sim_dp_slot([(21.3, 6.6), (21.2, 6.6)], [0.94, 0.94])
        flx_s, _ = sim_dp_slot([(12.5, 5.2), (12.5, 5.2)], [0.90, 0.90])
        b_tot = 92.50 + wemby_s + wag_s + mit_s + irv_s + har_s + flx_s

        print(f"{label:<40} | jiraka={j_tot.mean():.1f} (SD {j_tot.std():.1f}) vs BBB={b_tot.mean():.1f} (SD {b_tot.std():.1f}) | Margin={j_tot.mean()-b_tot.mean():+.1f} | Win%={np.mean(j_tot>b_tot)*100:.1f}%")
