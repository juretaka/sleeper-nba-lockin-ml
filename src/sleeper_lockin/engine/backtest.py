"""Walk-forward out-of-sample backtest & skew-aware Lock-In policy evaluation for v6."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sleeper_lockin.engine.lockin_dp import solve_ev_dp
from sleeper_lockin.features import MIN_FEAT_IDX, MIN_FEATURE_NAMES, V6_FEATURES, engineer_causal_features
from sleeper_lockin.model import LockInHybridModel


def run_walk_forward_backtest(
    raw_df: pd.DataFrame,
    scoring: dict | None = None,
    start_week: int = 5,
    step_weeks: int = 2,
    report_path: Path | None = None,
    n_dp_sims: int = 2_500,
    seed: int = 2026,
    player_bio_map: dict | None = None,
) -> dict:
    """Evaluate v6.2 walk-forward predictions, minutes MAE, tier calibration, and skew DP edge."""
    t0 = time.time()
    df = engineer_causal_features(raw_df, scoring=scoring, player_bio_map=player_bio_map)

    season_offsets: dict[int, int] = {}
    offset = 0
    for s in sorted(df["season"].unique()):
        season_offsets[int(s)] = offset
        max_w = int(df.loc[df["season"] == s, "nba_week"].max())
        offset += max_w + 1
    df["global_week"] = df["season"].map(season_offsets) + df["nba_week"]

    eval_season = int(df["season"].max())
    season_counts = df.groupby("season")["nba_week"].max()
    if season_counts.get(eval_season, 0) < 10 and len(season_counts) > 1:
        eval_season = int(season_counts.idxmax())

    X_all = df[V6_FEATURES].to_numpy(dtype=float)
    y_all = df["fpts"].to_numpy(dtype=float)
    y_min_all = df["minutes"].to_numpy(dtype=float)
    g_weeks = df["global_week"].to_numpy(dtype=int)
    s_weeks = df["nba_week"].to_numpy(dtype=int)
    seasons = df["season"].to_numpy(dtype=int)
    gp = df["games_played_prior"].to_numpy(dtype=float)

    eval_g_weeks = sorted(
        df.loc[(seasons == eval_season) & (s_weeks >= start_week), "global_week"].unique()
    )
    oof_mask = np.zeros(len(df), dtype=bool)
    oof_mu = np.zeros(len(df), dtype=float)
    oof_q16 = np.zeros(len(df), dtype=float)
    oof_q84 = np.zeros(len(df), dtype=float)
    oof_down = np.zeros(len(df), dtype=float)
    oof_up = np.zeros(len(df), dtype=float)
    oof_min = np.zeros(len(df), dtype=float)

    for idx_start in range(0, len(eval_g_weeks), step_weeks):
        gw_lo = eval_g_weeks[idx_start]
        gw_hi = eval_g_weeks[min(len(eval_g_weeks) - 1, idx_start + step_weeks - 1)]
        tr = (g_weeks < gw_lo) & (gp >= 2)
        te = (g_weeks >= gw_lo) & (g_weeks <= gw_hi) & (gp >= 3)
        if int(np.sum(tr)) < 200 or int(np.sum(te)) == 0:
            continue

        m = LockInHybridModel(seed=seed)
        m.fit_with_calibration_slice(X_all[tr], y_all[tr], y_min_train=y_min_all[tr], cal_frac=0.15)
        preds = m.predict(X_all[te])
        oof_mask[te] = True
        oof_mu[te] = preds["mu"]
        oof_q16[te] = preds["q16"]
        oof_q84[te] = preds["q84"]
        oof_down[te] = preds["down_sd"]
        oof_up[te] = preds["up_sd"]
        oof_min[te] = preds["pred_minutes"]

    eval_df = df[oof_mask].copy()
    eval_df["pred_v6"] = oof_mu[oof_mask]
    eval_df["pred_q16"] = oof_q16[oof_mask]
    eval_df["pred_q84"] = oof_q84[oof_mask]
    eval_df["pred_down_sd"] = oof_down[oof_mask]
    eval_df["pred_up_sd"] = oof_up[oof_mask]
    eval_df["pred_minutes"] = oof_min[oof_mask]

    y_ev = eval_df["fpts"].to_numpy(dtype=float)
    savg_ev = eval_df["season_avg_fpts"].to_numpy(dtype=float)
    pred_ev = eval_df["pred_v6"].to_numpy(dtype=float)

    tier_rows: list[dict] = []
    for lo, hi, lbl in [
        (0, 12, "Bench (<12)"),
        (12, 22, "Rotation (12-22)"),
        (22, 32, "Starter (22-32)"),
        (32, 999, "Star (32+)"),
    ]:
        sub = eval_df[(eval_df["season_avg_fpts"] >= lo) & (eval_df["season_avg_fpts"] < hi)]
        if len(sub) == 0:
            continue
        tier_rows.append(
            {
                "tier": lbl,
                "n": int(len(sub)),
                "season_avg_mae": round(float(np.mean(np.abs(sub["fpts"] - sub["season_avg_fpts"]))), 3),
                "v6_mae": round(float(np.mean(np.abs(sub["fpts"] - sub["pred_v6"]))), 3),
                "bias": round(float(np.mean(sub["pred_v6"] - sub["fpts"])), 3),
                "coverage_68_pct": round(
                    float(np.mean((sub["fpts"] >= sub["pred_q16"]) & (sub["fpts"] <= sub["pred_q84"])) * 100.0),
                    1,
                ),
            }
        )

    # Skew-Matched Lock-In Policy Backtest
    rng = np.random.default_rng(seed)
    passive_all, naive_all, dp_all, oracle_all = [], [], [], []
    tier_edge = {
        "Bench (<12)": [],
        "Rotation (12-22)": [],
        "Starter (22-32)": [],
        "Star (32+)": [],
    }
    for (_, _, _), wk_df in eval_df.groupby(["season", "player_key", "nba_week"], sort=False):
        if len(wk_df) < 2:
            continue
        wk_df = wk_df.sort_values("game_date")
        actuals = wk_df["fpts"].to_numpy(dtype=float)
        mus = wk_df["pred_v6"].to_numpy(dtype=float)
        downs = np.maximum(2.0, wk_df["pred_down_sd"].to_numpy(dtype=float))
        ups = np.maximum(2.0, wk_df["pred_up_sd"].to_numpy(dtype=float))
        savgs = wk_df["season_avg_fpts"].to_numpy(dtype=float)
        n_g = len(actuals)

        passive_all.append(float(actuals[-1]))
        oracle_all.append(float(np.max(actuals)))

        naive_val = float(actuals[-1])
        for i in range(n_g - 1):
            thresh = savgs[i] + (5.0 if i == 0 else (3.0 if i == 1 else 1.0))
            if actuals[i] >= thresh:
                naive_val = float(actuals[i])
                break
        naive_all.append(naive_val)

        triples = list(zip(mus, downs, ups))
        _, V = solve_ev_dp(triples, [1.0] * n_g, n_sims=n_dp_sims, rng=rng)
        dp_val = float(actuals[-1])
        for i in range(n_g - 1):
            if actuals[i] >= V[i + 1]:
                dp_val = float(actuals[i])
                break
        dp_all.append(dp_val)

        s0 = savgs[0]
        t_lbl = (
            "Bench (<12)"
            if s0 < 12
            else ("Rotation (12-22)" if s0 < 22 else ("Starter (22-32)" if s0 < 32 else "Star (32+)"))
        )
        tier_edge[t_lbl].append(dp_val - naive_val)

    p_arr, n_arr, d_arr, o_arr = map(np.array, (passive_all, naive_all, dp_all, oracle_all))
    diff_mask = d_arr != n_arr

    m_full = LockInHybridModel(seed=seed).fit_with_calibration_slice(
        X_all[gp >= 2], y_all[gp >= 2], y_min_train=y_min_all[gp >= 2]
    )
    assert m_full.beta_ is not None
    feat_imp = sorted(
        [
            {"feature": name, "ridge_abs_beta": round(float(abs(b)), 4), "ridge_beta": round(float(b), 4)}
            for name, b in zip(V6_FEATURES, m_full.beta_[1:])
        ],
        key=lambda x: x["ridge_abs_beta"],
        reverse=True,
    )

    Xm_f = X_all[gp >= 2][:, MIN_FEAT_IDX]
    ym_f = y_min_all[gp >= 2]
    mu_m = Xm_f.mean(axis=0)
    sd_m = np.maximum(1e-6, Xm_f.std(axis=0))
    Xms = np.hstack([np.ones((len(Xm_f), 1)), (Xm_f - mu_m) / sd_m])
    reg_m = np.eye(Xms.shape[1]) * 45.0
    reg_m[0, 0] = 0.0
    beta_m = np.linalg.solve(Xms.T @ Xms + reg_m, Xms.T @ ym_f)
    min_feat_imp = sorted(
        [
            {"feature": name, "ridge_abs_beta": round(float(abs(b)), 4), "ridge_beta": round(float(b), 4)}
            for name, b in zip(MIN_FEATURE_NAMES, beta_m[1:])
        ],
        key=lambda x: x["ridge_abs_beta"],
        reverse=True,
    )

    report = {
        "version": "v6.2",
        "n_features": int(len(V6_FEATURES)),
        "eval_season": eval_season,
        "n_eval_games": int(len(eval_df)),
        "n_player_weeks": int(len(d_arr)),
        "runtime_sec": round(time.time() - t0, 2),
        "metrics": {
            "season_avg_mae": round(float(np.mean(np.abs(y_ev - savg_ev))), 3),
            "v6_mae": round(float(np.mean(np.abs(y_ev - pred_ev))), 3),
            "season_avg_rmse": round(float(np.sqrt(np.mean((y_ev - savg_ev) ** 2))), 3),
            "v6_rmse": round(float(np.sqrt(np.mean((y_ev - pred_ev) ** 2))), 3),
            "minutes_mae": round(float(np.mean(np.abs(eval_df["minutes"] - eval_df["pred_minutes"]))), 3),
            "overall_68_coverage_pct": round(
                float(np.mean((y_ev >= eval_df["pred_q16"]) & (y_ev <= eval_df["pred_q84"])) * 100.0),
                1,
            ),
        },
        "tier_calibration": tier_rows,
        "lockin_policy": {
            "passive_fpts": round(float(p_arr.mean()), 2),
            "naive_fpts": round(float(n_arr.mean()), 2),
            "v6_dp_fpts": round(float(d_arr.mean()), 2),
            "oracle_fpts": round(float(o_arr.mean()), 2),
            "edge_vs_passive": round(float(d_arr.mean() - p_arr.mean()), 2),
            "edge_vs_naive": round(float(d_arr.mean() - n_arr.mean()), 2),
            "diff_rate_pct": round(float(diff_mask.mean() * 100.0), 1),
            "diff_win_rate_pct": round(float(np.mean(d_arr[diff_mask] > n_arr[diff_mask]) * 100.0), 1)
            if np.any(diff_mask)
            else 0.0,
            "tier_edge_vs_naive": {
                k: round(float(np.mean(v)), 2) if v else 0.0 for k, v in tier_edge.items()
            },
        },
        "feature_importance": feat_imp[:15],
        "minutes_feature_importance": min_feat_imp[:12],
    }

    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
