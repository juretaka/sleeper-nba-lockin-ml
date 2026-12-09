"""
Real-Data Walk-Forward Backtest v3: Star-Debiased Multiplicative Hybrid + Tier-Conformal Intervals
==================================================================================================
Fixes the -1.82 Star bias and 52.8% Star coverage from v2.1:
  1. Removes artificial Bayesian shrinkage toward 14.0 once gp >= 3; adds Star hinge (avg - 24)+
     and multiplicative interaction features (base * opp_def_mult, base * vacuum) so Ridge/GBDT
     scales contextual effects proportionally to star usage instead of flat additive shifts.
  2. Heteroscedastic Normalized Quantile Residuals: models (y - mu) / player_scale in q16/q84 GBDTs,
     then applies tier-stratified conformal calibration on the calibration slice.
"""

import time
import numpy as np
import pandas as pd


def calc_sleeper_fpts_vec(df: pd.DataFrame) -> np.ndarray:
    pts = df["pts"].to_numpy(dtype=float)
    reb = df["reb"].to_numpy(dtype=float)
    ast = df["ast"].to_numpy(dtype=float)
    stl = df["stl"].to_numpy(dtype=float)
    blk = df["blk"].to_numpy(dtype=float)
    fg3m = df["fg3m"].to_numpy(dtype=float)
    tov = df["tov"].to_numpy(dtype=float)

    dd_cats = (
        (pts >= 10).astype(int)
        + (reb >= 10).astype(int)
        + (ast >= 10).astype(int)
        + (stl >= 10).astype(int)
        + (blk >= 10).astype(int)
    )
    return (
        0.5 * pts + 1.0 * reb + 1.0 * ast + 2.0 * stl + 2.0 * blk
        + 0.5 * fg3m - 1.0 * tov
        + (dd_cats >= 2).astype(float) * 1.0
        + (dd_cats >= 3).astype(float) * 2.0
        + (pts >= 40).astype(float) * 2.0
        + (pts >= 50).astype(float) * 2.0
    )


FEATURE_NAMES = [
    "season_avg_fpts",
    "star_hinge_24",
    "ewma_5g_fpts",
    "ewma_10g_fpts",
    "rolling_std_10g",
    "ewma_minutes",
    "fpts_per_min",
    "games_played_prior",
    "is_home",
    "days_rest",
    "team_is_b2b",
    "opp_is_b2b",
    "games_last_7d",
    "is_altitude_b2b",
    "opp_def_mult",
    "opp_def_x_base",
    "team_pace_ewma",
    "opp_pace_ewma",
    "teammate_fpts_vacuum",
    "vacuum_x_base",
    "opp_rim_protector_out",
]


def engineer_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fpts"] = calc_sleeper_fpts_vec(df)
    df = df.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)

    season_start = pd.Timestamp("2025-10-20")
    df["nba_week"] = ((df["game_date"] - season_start).dt.days // 7) + 1

    g = df.groupby("player_id", sort=False)
    df["games_played_prior"] = g.cumcount().astype(float)
    df["prev_fpts"] = g["fpts"].shift(1)
    df["prev_min"] = g["minutes"].shift(1)
    df["prev_date"] = g["game_date"].shift(1)

    cum_fpts = g["fpts"].cumsum() - df["fpts"]
    # Pure expanding mean once gp >= 3 (no downward pull on Stars toward 14.0)
    raw_avg = cum_fpts / np.maximum(1.0, df["games_played_prior"])
    df["season_avg_fpts"] = np.where(df["games_played_prior"] >= 3, raw_avg, (cum_fpts + 14.0) / (df["games_played_prior"] + 1.0))
    df["star_hinge_24"] = np.maximum(0.0, df["season_avg_fpts"] - 24.0)

    df["ewma_5g_fpts"] = g["prev_fpts"].transform(lambda s: s.ewm(alpha=0.35, min_periods=1).mean()).fillna(14.0)
    df["ewma_10g_fpts"] = g["prev_fpts"].transform(lambda s: s.ewm(alpha=0.18, min_periods=1).mean()).fillna(14.0)
    df["ewma_minutes"] = g["prev_min"].transform(lambda s: s.ewm(alpha=0.30, min_periods=1).mean()).fillna(20.0)
    df["rolling_std_10g"] = g["prev_fpts"].transform(lambda s: s.rolling(10, min_periods=2).std()).fillna(6.5)

    cum_min = g["minutes"].cumsum() - df["minutes"]
    df["fpts_per_min"] = np.where(cum_min > 15.0, cum_fpts / np.maximum(1.0, cum_min), 0.75)
    df["days_rest"] = (df["game_date"] - df["prev_date"]).dt.days.fillna(4.0).clip(1.0, 7.0)
    df["is_home"] = df["home"].astype(float)

    df["poss_proxy"] = df["fga"] + 0.44 * df["fta"] + df["tov"]
    team_games = (
        df.groupby(["game_id", "game_date", "team", "opponent"], as_index=False)
        .agg(team_fpts=("fpts", "sum"), team_poss=("poss_proxy", "sum"))
        .sort_values(["team", "game_date", "game_id"])
    )
    tg = team_games.groupby("team", sort=False)
    team_games["prev_team_date"] = tg["game_date"].shift(1)
    team_games["team_days_rest"] = (team_games["game_date"] - team_games["prev_team_date"]).dt.days.fillna(4.0)
    team_games["team_is_b2b"] = (team_games["team_days_rest"] == 1).astype(float)

    games_7d = np.zeros(len(team_games), dtype=float)
    dates_arr = team_games["game_date"].to_numpy()
    for _, idxs in tg.groups.items():
        idx_list = np.sort(np.array(list(idxs)))
        d_sub = dates_arr[idx_list].astype("datetime64[D]").astype(int)
        for k, pos in enumerate(idx_list):
            cur = d_sub[k]
            games_7d[pos] = float(np.sum((d_sub[:k] >= cur - 7) & (d_sub[:k] < cur)))
    team_games["games_last_7d"] = games_7d

    team_games["prev_poss"] = tg["team_poss"].shift(1)
    team_games["team_pace_ewma"] = tg["prev_poss"].transform(lambda s: s.ewm(alpha=0.15, min_periods=1).mean()).fillna(102.0)

    opp_allowed = team_games[["game_id", "game_date", "opponent", "team_fpts"]].rename(
        columns={"opponent": "def_team", "team_fpts": "fpts_allowed"}
    ).sort_values(["def_team", "game_date", "game_id"])
    og = opp_allowed.groupby("def_team", sort=False)
    opp_allowed["prev_allowed"] = og["fpts_allowed"].shift(1)
    opp_allowed["opp_fpts_allowed_ewma"] = og["prev_allowed"].transform(lambda s: s.ewm(alpha=0.15, min_periods=1).mean()).fillna(145.0)
    league_mean_allowed = opp_allowed["opp_fpts_allowed_ewma"].mean()
    opp_allowed["opp_def_mult"] = (opp_allowed["opp_fpts_allowed_ewma"] / league_mean_allowed).clip(0.85, 1.18)

    df = df.merge(
        team_games[["game_id", "team", "team_is_b2b", "games_last_7d", "team_pace_ewma"]],
        on=["game_id", "team"],
        how="left",
    )
    opp_sched = team_games[["game_id", "team", "team_is_b2b", "team_pace_ewma"]].rename(
        columns={"team": "opponent", "team_is_b2b": "opp_is_b2b", "team_pace_ewma": "opp_pace_ewma"}
    )
    df = df.merge(opp_sched, on=["game_id", "opponent"], how="left")
    df = df.merge(
        opp_allowed[["game_id", "def_team", "opp_def_mult"]].rename(columns={"def_team": "opponent"}),
        on=["game_id", "opponent"],
        how="left",
    )
    df["is_altitude_b2b"] = (
        (df["is_home"] == 0.0) & (df["opponent"].isin(["DEN", "UTA"])) & (df["team_is_b2b"] == 1.0)
    ).astype(float)

    df = df.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
    g2 = df.groupby("player_id", sort=False)
    df["prev_blk_reb"] = g2["blk"].shift(1).fillna(0.0) + 0.20 * g2["reb"].shift(1).fillna(0.0)
    df["rim_score_prior"] = df.groupby("player_id", sort=False)["prev_blk_reb"].transform(lambda s: s.ewm(alpha=0.20, min_periods=1).mean()).fillna(0.5)

    teammate_vac = np.zeros(len(df), dtype=float)
    opp_rim_out = np.zeros(len(df), dtype=float)
    team_recent_rosters: dict = {}
    team_latest_fpts: dict = {}
    team_latest_rim: dict = {}
    team_player_gp: dict = {}

    for _, day_df in df.groupby("game_date", sort=True):
        game_active_by_team = {
            (gid, tm): set(sub["player_id"].tolist())
            for (gid, tm), sub in day_df.groupby(["game_id", "team"], sort=False)
        }
        for (gid, tm, opp), sub in day_df.groupby(["game_id", "team", "opponent"], sort=False):
            active_tm = game_active_by_team[(gid, tm)]
            recent_sets = team_recent_rosters.get(tm, [])[-5:]
            tm_dict = team_latest_fpts.get(tm, {})
            missing_fpts = []
            if len(recent_sets) >= 3:
                for pid, avg_f in tm_dict.items():
                    if pid not in active_tm and avg_f >= 18.0:
                        if sum(1 for s in recent_sets if pid in s) >= 2:
                            missing_fpts.append(avg_f)
            missing_fpts.sort(reverse=True)
            teammate_vac[sub.index] = np.clip(sum(missing_fpts[:2]) / 30.0, 0.0, 2.0)

            active_opp = game_active_by_team.get((gid, opp), set())
            opp_recent = team_recent_rosters.get(opp, [])[-5:]
            opp_rim_dict = team_latest_rim.get(opp, {})
            opp_gp_dict = team_player_gp.get(opp, {})
            if len(opp_recent) >= 3:
                elig = [
                    (pid, sc) for pid, sc in opp_rim_dict.items()
                    if opp_gp_dict.get(pid, 0) >= 5 and sum(1 for s in opp_recent if pid in s) >= 2
                ]
                if elig:
                    top_rim_pid, top_rim_sc = max(elig, key=lambda x: x[1])
                    if top_rim_sc >= 2.2 and top_rim_pid not in active_opp:
                        opp_rim_out[sub.index] = 1.0

        for (_, tm), active_set in game_active_by_team.items():
            team_recent_rosters.setdefault(tm, []).append(active_set)
        for row in day_df.itertuples(index=False):
            tm = row.team; pid = row.player_id
            team_latest_fpts.setdefault(tm, {})[pid] = row.season_avg_fpts
            team_latest_rim.setdefault(tm, {})[pid] = row.rim_score_prior
            team_player_gp.setdefault(tm, {})[pid] = int(row.games_played_prior) + 1

    df["teammate_fpts_vacuum"] = teammate_vac
    df["opp_rim_protector_out"] = opp_rim_out

    # Multiplicative interactions so Star-tier effects scale proportionally
    base_prior = 0.65 * df["season_avg_fpts"] + 0.35 * df["ewma_10g_fpts"]
    df["opp_def_x_base"] = (df["opp_def_mult"] - 1.0) * base_prior
    df["vacuum_x_base"] = df["teammate_fpts_vacuum"] * np.sqrt(np.maximum(4.0, base_prior))
    return df


class FastNode:
    __slots__ = ("feat", "thresh", "left", "right", "value")
    def __init__(self, feat=-1, thresh=0.0, left=None, right=None, value=0.0):
        self.feat = feat; self.thresh = thresh; self.left = left; self.right = right; self.value = value


def fit_fast_tree(X, grad, y_res, depth, max_depth, min_leaf, q_alpha):
    n = len(grad)
    if depth >= max_depth or n < 2 * min_leaf:
        val = float(np.quantile(y_res, q_alpha)) if q_alpha is not None else float(np.mean(grad))
        return FastNode(value=val)
    best_gain, best_feat, best_thresh = 0.0, -1, 0.0
    total_sum = float(np.sum(grad))
    parent_score = (total_sum ** 2) / n
    for j in range(X.shape[1]):
        col = X[:, j]
        for t in np.unique(np.quantile(col, [0.15, 0.30, 0.45, 0.60, 0.75, 0.90])):
            mask = col <= t
            n_l = int(np.sum(mask)); n_r = n - n_l
            if n_l < min_leaf or n_r < min_leaf:
                continue
            s_l = float(np.sum(grad[mask]))
            gain = (s_l ** 2) / n_l + ((total_sum - s_l) ** 2) / n_r - parent_score
            if gain > best_gain:
                best_gain, best_feat, best_thresh = gain, j, float(t)
    if best_feat == -1:
        val = float(np.quantile(y_res, q_alpha)) if q_alpha is not None else float(np.mean(grad))
        return FastNode(value=val)
    mask = X[:, best_feat] <= best_thresh
    return FastNode(
        feat=best_feat, thresh=best_thresh,
        left=fit_fast_tree(X[mask], grad[mask], y_res[mask], depth + 1, max_depth, min_leaf, q_alpha),
        right=fit_fast_tree(X[~mask], grad[~mask], y_res[~mask], depth + 1, max_depth, min_leaf, q_alpha),
    )


def pred_fast_tree(node: FastNode, X: np.ndarray) -> np.ndarray:
    if node.feat == -1:
        return np.full(X.shape[0], node.value, dtype=float)
    out = np.empty(X.shape[0], dtype=float)
    mask = X[:, node.feat] <= node.thresh
    if np.any(mask): out[mask] = pred_fast_tree(node.left, X[mask])
    if np.any(~mask): out[~mask] = pred_fast_tree(node.right, X[~mask])
    return out


class FastGBDT:
    def __init__(self, n_estimators=55, max_depth=3, lr=0.06, quantile_alpha=None, min_leaf=45):
        self.n_estimators = n_estimators; self.max_depth = max_depth; self.lr = lr
        self.quantile_alpha = quantile_alpha; self.min_leaf = min_leaf
        self.base_pred = 0.0; self.trees = []

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 42):
        self.base_pred = float(np.quantile(y, self.quantile_alpha)) if self.quantile_alpha is not None else float(np.mean(y))
        preds = np.full(len(y), self.base_pred, dtype=float)
        self.trees = []
        rng = np.random.default_rng(seed)
        sub_n = min(len(y), 4500)
        for _ in range(self.n_estimators):
            idx = rng.choice(len(y), size=sub_n, replace=False)
            res = y - preds
            grad = np.where(res >= 0, self.quantile_alpha, self.quantile_alpha - 1.0) if self.quantile_alpha is not None else res
            tree = fit_fast_tree(X[idx], grad[idx], res[idx], 0, self.max_depth, self.min_leaf, self.quantile_alpha)
            self.trees.append(tree)
            preds += self.lr * pred_fast_tree(tree, X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = np.full(X.shape[0], self.base_pred, dtype=float)
        for t in self.trees: preds += self.lr * pred_fast_tree(t, X)
        return preds


def tier_bucket(avg_arr: np.ndarray) -> np.ndarray:
    return np.where(avg_arr < 12.0, 0, np.where(avg_arr < 22.0, 1, np.where(avg_arr < 32.0, 2, 3)))


def run_backtest_v3():
    t0 = time.time()
    path = "/working_dir/c_d9520ba33615a140/user_uploaded_files/ttl=63d/user_uploaded/game_logs_2025-26.parquet"
    df = engineer_causal_features(pd.read_parquet(path))

    X_all = df[FEATURE_NAMES].to_numpy(dtype=float)
    y_all = df["fpts"].to_numpy(dtype=float)
    weeks = df["nba_week"].to_numpy(dtype=int)
    gp = df["games_played_prior"].to_numpy(dtype=float)
    savg_all = df["season_avg_fpts"].to_numpy(dtype=float)
    rstd_all = df["rolling_std_10g"].to_numpy(dtype=float)

    oof_mask = np.zeros(len(df), dtype=bool)
    oof_hybrid = np.zeros(len(df), dtype=float)
    oof_q16 = np.zeros(len(df), dtype=float)
    oof_q84 = np.zeros(len(df), dtype=float)

    for start_w in range(5, int(weeks.max()) + 1, 2):
        end_w = start_w + 1
        tr = (weeks < start_w) & (gp >= 2)
        te = (weeks >= start_w) & (weeks <= end_w) & (gp >= 3)
        if np.sum(te) == 0:
            continue

        X_tr, y_tr = X_all[tr], y_all[tr]
        savg_tr, rstd_tr = savg_all[tr], rstd_all[tr]
        X_te = X_all[te]
        savg_te, rstd_te = savg_all[te], rstd_all[te]

        split = int(0.85 * len(y_tr))
        X_fit, y_fit = X_tr[:split], y_tr[:split]
        X_cal, y_cal = X_tr[split:], y_tr[split:]
        savg_fit, rstd_fit = savg_tr[:split], rstd_tr[:split]
        savg_cal, rstd_cal = savg_tr[split:], rstd_tr[split:]

        # 1. Sample-weighted Ridge (lightly upweights 22+ Starters/Stars so Bench doesn't dominate slope)
        w_fit = 1.0 + 0.045 * np.maximum(0.0, savg_fit - 14.0)
        mu_x = X_fit.mean(axis=0)
        sd_x = np.maximum(1e-6, X_fit.std(axis=0))
        Xf_s = np.hstack([np.ones((len(X_fit), 1)), (X_fit - mu_x) / sd_x])
        Xc_s = np.hstack([np.ones((len(X_cal), 1)), (X_cal - mu_x) / sd_x])
        Xt_s = np.hstack([np.ones((len(X_te), 1)), (X_te - mu_x) / sd_x])

        W_Xf = Xf_s * w_fit[:, None]
        I = np.eye(Xf_s.shape[1]) * 12.0
        I[0, 0] = 0.0
        beta = np.linalg.solve(W_Xf.T @ Xf_s + I, W_Xf.T @ y_fit)

        r_fit = Xf_s @ beta
        r_cal = Xc_s @ beta
        r_te = np.maximum(1.0, Xt_s @ beta)

        # 2. GBDT on Residuals
        res_fit = y_fit - r_fit
        m_res = FastGBDT(n_estimators=50, max_depth=3, lr=0.05, min_leaf=45).fit(X_fit, res_fit)
        hyb_cal = r_cal + m_res.predict(X_cal)
        hyb_te = np.maximum(1.0, r_te + m_res.predict(X_te))

        # 3. Heteroscedastic Normalized Quantile Residuals (z = res / player_scale)
        # Normalizing by causal volatility lets trees learn universal relative asymmetry across all tiers
        scale_fit = np.maximum(3.5, 0.50 * rstd_fit + 0.14 * savg_fit)
        scale_cal = np.maximum(3.5, 0.50 * rstd_cal + 0.14 * savg_cal)
        scale_te = np.maximum(3.5, 0.50 * rstd_te + 0.14 * savg_te)

        z_fit = (y_fit - (r_fit + m_res.predict(X_fit))) / scale_fit
        q16_z = FastGBDT(n_estimators=45, max_depth=3, lr=0.07, quantile_alpha=0.16, min_leaf=45).fit(X_fit, z_fit)
        q84_z = FastGBDT(n_estimators=45, max_depth=3, lr=0.07, quantile_alpha=0.84, min_leaf=45).fit(X_fit, z_fit)

        # Tier-stratified conformal calibration on X_cal (merge 22-32 & 32+ if 32+ cal slice is tiny)
        raw_half_cal = np.maximum(0.4, 0.5 * (q84_z.predict(X_cal) - q16_z.predict(X_cal))) * scale_cal
        z_cal_scores = np.abs(y_cal - hyb_cal) / raw_half_cal
        cal_tiers = tier_bucket(savg_cal)
        tier_scales = {}
        global_scale = float(np.quantile(z_cal_scores, 0.683))
        for tb in (0, 1, 2, 3):
            mask_tb = cal_tiers == tb
            if tb == 3 and np.sum(mask_tb) < 25:
                mask_tb = cal_tiers >= 2  # pool Starter+Star if <25 Star cal rows
            tier_scales[tb] = float(np.quantile(z_cal_scores[mask_tb], 0.683)) if np.sum(mask_tb) >= 20 else global_scale

        te_tiers = tier_bucket(savg_te)
        mult_te = np.array([tier_scales[int(tb)] for tb in te_tiers])
        down_sd = np.maximum(0.35, -q16_z.predict(X_te)) * scale_te * mult_te
        up_sd = np.maximum(0.40, q84_z.predict(X_te)) * scale_te * mult_te

        oof_mask[te] = True
        oof_hybrid[te] = hyb_te
        oof_q16[te] = np.maximum(0.0, hyb_te - down_sd)
        oof_q84[te] = hyb_te + up_sd

    eval_df = df[oof_mask].copy()
    eval_df["pred_hybrid"] = oof_hybrid[oof_mask]
    eval_df["pred_q16"] = oof_q16[oof_mask]
    eval_df["pred_q84"] = oof_q84[oof_mask]
    eval_df["pred_sd"] = 0.5 * (eval_df["pred_q84"] - eval_df["pred_q16"])

    y_ev = eval_df["fpts"].to_numpy()
    print(f"=== 2025-26 V3 STAR-DEBIASED HYBRID RESULTS (n = {len(eval_df):,} real games, Weeks 5-25) ===")
    print(f"MAE  -> Season Avg: {np.mean(np.abs(y_ev - eval_df['season_avg_fpts'])):.3f} | Hybrid v3: {np.mean(np.abs(y_ev - eval_df['pred_hybrid'])):.3f}")
    print(f"RMSE -> Season Avg: {np.sqrt(np.mean((y_ev - eval_df['season_avg_fpts'])**2)):.3f} | Hybrid v3: {np.sqrt(np.mean((y_ev - eval_df['pred_hybrid'])**2)):.3f}")
    print(f"Overall Conformal 68% Coverage: {np.mean((y_ev >= eval_df['pred_q16']) & (y_ev <= eval_df['pred_q84']))*100:.1f}%")

    print("\n--- Tier Calibration Breakdown (v3) ---")
    for lo, hi, lbl in [(0, 12, "Bench (<12)"), (12, 22, "Rotation (12-22)"), (22, 32, "Starter (22-32)"), (32, 99, "Star (32+)")]:
        sub = eval_df[(eval_df["season_avg_fpts"] >= lo) & (eval_df["season_avg_fpts"] < hi)]
        m_s = np.mean(np.abs(sub["fpts"] - sub["season_avg_fpts"]))
        m_h = np.mean(np.abs(sub["fpts"] - sub["pred_hybrid"]))
        c68 = np.mean((sub["fpts"] >= sub["pred_q16"]) & (sub["fpts"] <= sub["pred_q84"]))
        bias = np.mean(sub["pred_hybrid"] - sub["fpts"])
        print(f"  {lbl:<18} n={len(sub):5d} | Avg MAE={m_s:.2f} vs v3 MAE={m_h:.2f} | Bias={bias:+.2f} | 68% Cov={c68*100:.1f}%")

    # Lock-In Policy Backtest
    rng = np.random.default_rng(2026)
    passive_all, naive_all, mldp_all, oracle_all = [], [], [], []
    tier_edge = {"Bench (<12)": [], "Rotation (12-22)": [], "Starter (22-32)": [], "Star (32+)": []}
    for (_, _), wk_df in eval_df.groupby(["player_id", "nba_week"], sort=False):
        if len(wk_df) < 2:
            continue
        wk_df = wk_df.sort_values("game_date")
        actuals = wk_df["fpts"].to_numpy()
        mus = wk_df["pred_hybrid"].to_numpy()
        sds = np.maximum(2.0, wk_df["pred_sd"].to_numpy())
        savgs = wk_df["season_avg_fpts"].to_numpy()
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

        V = np.zeros(n_g, dtype=float)
        sims = [rng.gamma(1.0 / (np.clip(sds[i]/max(2.0, mus[i]), 0.12, 0.85)**2), mus[i] * (np.clip(sds[i]/max(2.0, mus[i]), 0.12, 0.85)**2), size=2500) for i in range(n_g)]
        V[-1] = float(np.mean(sims[-1]))
        for i in range(n_g - 2, -1, -1):
            V[i] = float(np.mean(np.maximum(sims[i], V[i + 1])))

        mldp_val = float(actuals[-1])
        for i in range(n_g - 1):
            if actuals[i] >= V[i + 1]:
                mldp_val = float(actuals[i])
                break
        mldp_all.append(mldp_val)
        s0 = savgs[0]
        t_lbl = "Bench (<12)" if s0 < 12 else ("Rotation (12-22)" if s0 < 22 else ("Starter (22-32)" if s0 < 32 else "Star (32+)"))
        tier_edge[t_lbl].append(mldp_val - naive_val)

    p_arr, n_arr, m_arr, o_arr = map(np.array, (passive_all, naive_all, mldp_all, oracle_all))
    diff_mask = m_arr != n_arr
    print(f"\n--- Real-World Sleeper Lock-In Policy Backtest (n = {len(m_arr):,} player-weeks) ---")
    print(f"  Passive (Last Game) : {p_arr.mean():.2f} FPTS/slot")
    print(f"  Naive (+5/+3/+1)    : {n_arr.mean():.2f} FPTS/slot")
    print(f"  v3 Hybrid ML + DP   : {m_arr.mean():.2f} FPTS/slot (+{m_arr.mean()-p_arr.mean():.2f} vs Passive | +{m_arr.mean()-n_arr.mean():.2f} vs Naive)")
    print(f"  Oracle (Hindsight)  : {o_arr.mean():.2f} FPTS/slot")
    print(f"  When v3 differs from Naive ({diff_mask.mean()*100:.1f}%): v3 wins {np.mean(m_arr[diff_mask] > n_arr[diff_mask])*100:.1f}% | avg gain {np.mean(m_arr[diff_mask] - n_arr[diff_mask]):+.2f} pts/slot")
    for t_lbl, vals in tier_edge.items():
        print(f"    {t_lbl:<18}: {np.mean(vals):+.2f} pts/slot (n={len(vals):,})")
    print(f"Total runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    run_backtest_v3()
