"""v6.2 Causal feature engineering with 100% training / live inference parity."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from sleeper_lockin.utils import calc_fpts_vec, normalize_name, normalize_team

V6_FEATURES: list[str] = [
    "season_avg_fpts",          # 0
    "star_hinge_24",            # 1
    "ewma_5g_fpts",             # 2
    "ewma_10g_fpts",            # 3
    "rolling_std_10g",          # 4
    "minutes_season_avg",       # 5
    "minutes_ewma_3g",          # 6
    "minutes_ewma_10g",         # 7
    "minutes_trend",            # 8
    "starter_rate_5g",          # 9
    "regressed_fpm",            # 10
    "games_played_prior",       # 11
    "is_home",                  # 12
    "team_days_rest",           # 13
    "player_games_missed_prior",# 14
    "is_injury_return",         # 15
    "games_last_7d",            # 16
    "vegas_total",              # 17
    "team_spread",              # 18
    "abs_spread",               # 19
    "implied_team_total",       # 20
    "opp_def_mult",             # 21
    "opp_def_x_base",           # 22
    "opp_dvp_mult",             # 23
    "team_pace_ewma",           # 24
    "opp_pace_ewma",            # 25
    "teammate_fpts_vacuum",     # 26
    "opp_rim_protector_out",    # 27
    "same_pos_min_vacuum",      # 28
    "team_min_vacuum",          # 29
    "is_b2b",                   # 30
    "fpm_ewma_5g",              # 31
    "usage_rate_ewma_5g",       # 32
    "player_age",               # 33
    "years_exp",                # 34
    "age_x_b2b",                # 35
    "player_height_in",         # 36
    "player_bmi",               # 37
    "fpts_cv_10g",              # 38
    "three_pt_rate_10g",        # 39
    "stocks_pm_10g",            # 40
]

# Indices for fast slicing in Stage-A Minutes model
MIN_FEATURE_NAMES: list[str] = [
    "season_avg_fpts",
    "minutes_season_avg",
    "minutes_ewma_3g",
    "minutes_ewma_10g",
    "minutes_trend",
    "starter_rate_5g",
    "games_played_prior",
    "is_home",
    "team_days_rest",
    "is_b2b",
    "player_games_missed_prior",
    "is_injury_return",
    "games_last_7d",
    "vegas_total",
    "team_spread",
    "abs_spread",
    "implied_team_total",
    "teammate_fpts_vacuum",
    "same_pos_min_vacuum",
    "team_min_vacuum",
]
MIN_FEAT_IDX: list[int] = [V6_FEATURES.index(f) for f in MIN_FEATURE_NAMES]

# Backwards-compatible alias
V5_FEATURES = V6_FEATURES


def _ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    if "season" not in df.columns:
        df["season"] = np.where(
            df["game_date"].dt.month >= 9,
            df["game_date"].dt.year,
            df["game_date"].dt.year - 1,
        )
    if "player_key" not in df.columns:
        name_col = "player_name" if "player_name" in df.columns else "player_id"
        df["player_key"] = df[name_col].astype(str).map(normalize_name)
    df["team"] = df["team"].astype(str).map(normalize_team)
    df["opponent"] = df["opponent"].astype(str).map(normalize_team)
    if "starter" not in df.columns:
        df["starter"] = (pd.to_numeric(df["minutes"], errors="coerce").fillna(0.0) >= 24.0).astype(float)
    if "pos_bucket" not in df.columns:
        df["pos_bucket"] = "F"
    df["pos_bucket"] = df["pos_bucket"].fillna("F").astype(str)
    if "vegas_total" not in df.columns:
        df["vegas_total"] = 226.0
    df["vegas_total"] = pd.to_numeric(df["vegas_total"], errors="coerce").fillna(226.0)
    if "team_spread" not in df.columns:
        df["team_spread"] = 0.0
    df["team_spread"] = pd.to_numeric(df["team_spread"], errors="coerce").fillna(0.0)
    return df


DEFAULT_AGE = 25.5
DEFAULT_YEARS_EXP = 3.0
DEFAULT_HEIGHT_IN = 78.5
DEFAULT_BMI = 24.5
DEFAULT_AVAIL_RATE = 0.85
DEFAULT_EARLY_EXIT_RATE = 0.025


def _resolve_bio_values(
    bio: Mapping[str, Any] | None,
    game_date: pd.Timestamp,
    season: int,
    latest_season: int,
) -> tuple[float, float, float, float]:
    """Return (player_age, years_exp, player_height_in, player_bmi) causally for game_date."""
    if not bio:
        return DEFAULT_AGE, DEFAULT_YEARS_EXP, DEFAULT_HEIGHT_IN, DEFAULT_BMI

    age_val = DEFAULT_AGE
    bdate_raw = bio.get("birth_date")
    parsed_bd = None
    if bdate_raw:
        try:
            bd = pd.Timestamp(str(bdate_raw))
            if pd.notna(bd):
                parsed_bd = bd
        except (TypeError, ValueError):
            parsed_bd = None
    if parsed_bd is not None:
        age_val = float(np.clip((game_date - parsed_bd).days / 365.25, 18.0, 44.0))
    elif bio.get("age") is not None:
        age_val = float(np.clip(float(bio["age"]) - max(0, latest_season - season), 18.0, 44.0))

    yexp_raw = bio.get("years_exp")
    if yexp_raw is not None:
        yexp_val = float(np.clip(float(yexp_raw) - max(0, latest_season - season), 0.0, 23.0))
    else:
        yexp_val = DEFAULT_YEARS_EXP

    ht_raw = bio.get("height_in")
    wt_raw = bio.get("weight_lb")
    ht_val = float(ht_raw) if (ht_raw is not None and 60.0 <= float(ht_raw) <= 98.0) else DEFAULT_HEIGHT_IN
    if ht_raw is not None and wt_raw is not None and 60.0 <= float(ht_raw) <= 98.0 and 130.0 <= float(wt_raw) <= 360.0:
        bmi_val = float(np.clip(703.0 * float(wt_raw) / (ht_val * ht_val), 19.0, 32.0))
    else:
        bmi_val = DEFAULT_BMI

    return age_val, yexp_val, ht_val, bmi_val


def compute_player_durability_stats(history_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute Empirical-Bayes multi-season availability & early-exit rates per player_key."""
    if len(history_df) == 0:
        return {}
    from collections import Counter

    df = _ensure_schema(history_df)
    latest_season = int(df["season"].max())

    # Pre-index sorted team game dates per (season, team)
    team_dates_by_st: dict[tuple[int, str], np.ndarray] = {}
    for (s, tm), tg in (
        df[["season", "team", "game_id", "game_date"]]
        .drop_duplicates(subset=["season", "team", "game_id"])
        .groupby(["season", "team"], sort=False)
    ):
        team_dates_by_st[(int(s), str(tm))] = np.sort(tg["game_date"].to_numpy(dtype="datetime64[D]"))

    # Aggregate weighted played/possible games and rotation early exits across seasons
    played_w: dict[str, float] = {}
    possible_w: dict[str, float] = {}
    ee_hits_w: dict[str, float] = {}
    ee_opps_w: dict[str, float] = {}

    df_sorted = (
        df[["season", "player_key", "game_date", "game_id", "team", "minutes"]]
        .sort_values(["season", "player_key", "game_date", "game_id"])
        .drop_duplicates(subset=["season", "player_key", "game_id"], keep="first")
    )
    seasons_arr = df_sorted["season"].to_numpy(dtype=int)
    pks_arr = df_sorted["player_key"].to_numpy()
    gdates_arr = df_sorted["game_date"].to_numpy(dtype="datetime64[D]")
    teams_arr = df_sorted["team"].to_numpy()
    mins_arr = pd.to_numeric(df_sorted["minutes"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    n = len(df_sorted)
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = (seasons_arr[1:] != seasons_arr[:-1]) | (pks_arr[1:] != pks_arr[:-1])
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n)

    for lo, hi in zip(starts, ends):
        s_int = int(seasons_arr[lo])
        pk = str(pks_arr[lo])
        w = 1.0 if s_int == latest_season else 0.6
        p_gp = float(hi - lo)
        first_dt = gdates_arr[lo]

        primary_tm = str(Counter(teams_arr[lo:hi]).most_common(1)[0][0])
        t_dates = team_dates_by_st.get((s_int, primary_tm))
        if t_dates is not None and len(t_dates) > 0:
            team_gp_since_first = float(np.sum(t_dates >= first_dt))
            poss = max(p_gp, team_gp_since_first)
        else:
            poss = p_gp
        if p_gp >= 1.0:
            played_w[pk] = played_w.get(pk, 0.0) + w * p_gp
            possible_w[pk] = possible_w.get(pk, 0.0) + w * poss

        mins = mins_arr[lo:hi]
        if len(mins) >= 3:
            # Causal prior average minutes (only count games where player was already a rotation guy)
            cum_m = np.cumsum(mins) - mins
            cnt_prior = np.arange(len(mins), dtype=float)
            ref_m = np.where(cnt_prior >= 2.0, cum_m / np.maximum(1.0, cnt_prior), 0.0)
            rot_mask = (cnt_prior >= 2.0) & (ref_m >= 12.0) & (mins > 0.0)
            n_opps = float(np.sum(rot_mask))
            if n_opps > 0:
                n_hits = float(np.sum(mins[rot_mask] < 0.50 * ref_m[rot_mask]))
                ee_hits_w[pk] = ee_hits_w.get(pk, 0.0) + w * n_hits
                ee_opps_w[pk] = ee_opps_w.get(pk, 0.0) + w * n_opps

    all_pks = set(possible_w.keys()) | set(ee_opps_w.keys())
    out: dict[str, dict[str, float]] = {}
    for pk in all_pks:
        av = (played_w.get(pk, 0.0) + 25.0 * DEFAULT_AVAIL_RATE) / (possible_w.get(pk, 0.0) + 25.0)
        ee = (ee_hits_w.get(pk, 0.0) + 40.0 * DEFAULT_EARLY_EXIT_RATE) / (ee_opps_w.get(pk, 0.0) + 40.0)
        out[pk] = {
            "avail_rate": round(float(np.clip(av, 0.35, 0.99)), 4),
            "early_exit_rate": round(float(np.clip(ee, 0.008, 0.12)), 4),
        }
    return out


def engineer_causal_features(
    df: pd.DataFrame,
    scoring: Mapping[str, float] | None = None,
    player_bio_map: Mapping[str, Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    """Compute all 41 causal v6.2 features per season with zero future leakage."""
    df = _ensure_schema(df)
    df["fpts"] = calc_fpts_vec(df, scoring=scoring)
    df = df.sort_values(["season", "game_date", "game_id", "player_key"]).reset_index(drop=True)

    season_min = df.groupby("season")["game_date"].transform("min")
    df["nba_week"] = ((df["game_date"] - season_min).dt.days // 7) + 1

    # Team-level game table & sequential team game index
    df["poss_proxy"] = df["fga"] + 0.44 * df["fta"] + df["tov"]
    team_games = (
        df.groupby(["season", "game_id", "game_date", "team", "opponent"], as_index=False)
        .agg(team_fpts=("fpts", "sum"), team_poss=("poss_proxy", "sum"))
        .sort_values(["season", "team", "game_date", "game_id"])
        .reset_index(drop=True)
    )
    tg = team_games.groupby(["season", "team"], sort=False)
    team_games["team_game_seq"] = tg.cumcount().astype(float)
    team_games["prev_team_date"] = tg["game_date"].shift(1)
    team_games["team_days_rest"] = (
        (team_games["game_date"] - team_games["prev_team_date"]).dt.days.fillna(4.0).clip(1.0, 5.0)
    )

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
    team_games["team_pace_ewma"] = (
        tg["prev_poss"].transform(lambda s: s.ewm(alpha=0.15, min_periods=1).mean()).fillna(102.0)
    )

    # Causal opponent defense multiplier
    opp_allowed = (
        team_games[["season", "game_id", "game_date", "opponent", "team_fpts"]]
        .rename(columns={"opponent": "def_team", "team_fpts": "fpts_allowed"})
        .sort_values(["season", "game_date", "game_id", "def_team"])
        .reset_index(drop=True)
    )
    og = opp_allowed.groupby(["season", "def_team"], sort=False)
    opp_allowed["prev_allowed"] = og["fpts_allowed"].shift(1)
    opp_allowed["opp_fpts_allowed_ewma"] = (
        og["prev_allowed"].transform(lambda s: s.ewm(alpha=0.15, min_periods=1).mean()).fillna(145.0)
    )
    opp_allowed["league_mean_prior"] = (
        opp_allowed.groupby("season", sort=False)["opp_fpts_allowed_ewma"]
        .transform(lambda s: s.shift(1).expanding(min_periods=10).mean())
        .fillna(145.0)
    )
    opp_allowed["opp_def_mult"] = (
        opp_allowed["opp_fpts_allowed_ewma"] / np.maximum(80.0, opp_allowed["league_mean_prior"])
    ).clip(0.85, 1.18)

    # Causal Empirical-Bayes regressed Defense vs Position (G / F / C)
    dvp_games = (
        df.groupby(["season", "game_id", "game_date", "opponent", "pos_bucket"], as_index=False)
        .agg(dvp_fpts=("fpts", "sum"))
        .sort_values(["season", "game_date", "game_id", "opponent", "pos_bucket"])
        .reset_index(drop=True)
    )
    dg = dvp_games.groupby(["season", "opponent", "pos_bucket"], sort=False)
    dvp_games["n_prior"] = dg.cumcount().astype(float)
    dvp_games["prev_dvp"] = dg["dvp_fpts"].shift(1)
    dvp_games["dvp_ewma"] = (
        dg["prev_dvp"].transform(lambda s: s.ewm(alpha=0.15, min_periods=1).mean())
    )
    dvp_games["lg_pos_mean_prior"] = (
        dvp_games.groupby(["season", "pos_bucket"], sort=False)["prev_dvp"]
        .transform(lambda s: s.expanding(min_periods=15).mean())
    )
    raw_dvp_ratio = dvp_games["dvp_ewma"] / np.maximum(15.0, dvp_games["lg_pos_mean_prior"])
    raw_dvp_ratio = raw_dvp_ratio.fillna(1.0)
    shrink = dvp_games["n_prior"] / (dvp_games["n_prior"] + 10.0)
    dvp_games["opp_dvp_mult"] = (1.0 + shrink * (raw_dvp_ratio - 1.0)).clip(0.85, 1.18)

    # Merge team/opponent context back onto boxscores
    df = df.merge(
        team_games[["season", "game_id", "team", "team_game_seq", "team_days_rest", "games_last_7d", "team_pace_ewma"]],
        on=["season", "game_id", "team"],
        how="left",
    )
    opp_sched = team_games[["season", "game_id", "team", "team_pace_ewma"]].rename(
        columns={"team": "opponent", "team_pace_ewma": "opp_pace_ewma"}
    )
    df = df.merge(opp_sched, on=["season", "game_id", "opponent"], how="left")
    df = df.merge(
        opp_allowed[["season", "game_id", "def_team", "opp_def_mult"]].rename(columns={"def_team": "opponent"}),
        on=["season", "game_id", "opponent"],
        how="left",
    )
    df = df.merge(
        dvp_games[["season", "game_id", "opponent", "pos_bucket", "opp_dvp_mult"]],
        on=["season", "game_id", "opponent", "pos_bucket"],
        how="left",
    )
    df["opp_dvp_mult"] = df["opp_dvp_mult"].fillna(1.0)

    # Player-level causal features
    df = df.sort_values(["season", "game_date", "game_id", "player_key"]).reset_index(drop=True)
    g = df.groupby(["season", "player_key"], sort=False)
    df["games_played_prior"] = g.cumcount().astype(float)
    df["prev_fpts"] = g["fpts"].shift(1)
    df["prev_min"] = g["minutes"].shift(1)
    df["prev_starter"] = g["starter"].shift(1)
    df["prev_seq"] = g["team_game_seq"].shift(1)

    cum_fpts = g["fpts"].cumsum() - df["fpts"]
    raw_avg = cum_fpts / np.maximum(1.0, df["games_played_prior"])
    df["season_avg_fpts"] = np.where(
        df["games_played_prior"] >= 3,
        raw_avg,
        (cum_fpts + 14.0) / (df["games_played_prior"] + 1.0),
    )
    df["star_hinge_24"] = np.maximum(0.0, df["season_avg_fpts"] - 24.0)

    df["ewma_5g_fpts"] = g["prev_fpts"].transform(lambda s: s.ewm(alpha=0.35, min_periods=1).mean()).fillna(14.0)
    df["ewma_10g_fpts"] = g["prev_fpts"].transform(lambda s: s.ewm(alpha=0.18, min_periods=1).mean()).fillna(14.0)
    df["rolling_std_10g"] = g["prev_fpts"].transform(lambda s: s.rolling(10, min_periods=2).std()).fillna(6.5)

    cum_min = g["minutes"].cumsum() - df["minutes"]
    raw_min_avg = cum_min / np.maximum(1.0, df["games_played_prior"])
    df["minutes_season_avg"] = np.where(
        df["games_played_prior"] >= 3,
        raw_min_avg,
        (cum_min + 20.0) / (df["games_played_prior"] + 1.0),
    )
    df["minutes_ewma_3g"] = g["prev_min"].transform(lambda s: s.ewm(alpha=0.50, min_periods=1).mean()).fillna(20.0)
    df["minutes_ewma_10g"] = g["prev_min"].transform(lambda s: s.ewm(alpha=0.18, min_periods=1).mean()).fillna(20.0)
    df["minutes_trend"] = df["minutes_ewma_3g"] - df["minutes_ewma_10g"]
    df["starter_rate_5g"] = g["prev_starter"].transform(lambda s: s.rolling(5, min_periods=1).mean()).fillna(0.4)

    # Empirical-Bayes regressed FPTS/min (shrinks toward 0.85 over 120 prior minutes)
    df["regressed_fpm"] = (cum_fpts + 120.0 * 0.85) / (cum_min + 120.0)
    ewm_fpts_5g = g["prev_fpts"].transform(lambda s: s.ewm(alpha=0.35, min_periods=1).mean())
    ewm_min_5g = g["prev_min"].transform(lambda s: s.ewm(alpha=0.35, min_periods=1).mean())
    raw_fpm_5g = np.where(
        df["games_played_prior"] >= 1,
        ewm_fpts_5g / np.maximum(4.0, ewm_min_5g),
        df["regressed_fpm"],
    )
    w_fpm5 = np.minimum(1.0, df["games_played_prior"] / 6.0)
    df["fpm_ewma_5g"] = np.clip(w_fpm5 * raw_fpm_5g + (1.0 - w_fpm5) * df["regressed_fpm"], 0.25, 2.2)

    df["_raw_usg_rate"] = (df["fga"] + 0.44 * df["fta"] + df["tov"] + 0.50 * df["ast"]) / np.maximum(4.0, df["minutes"])
    g_u = df.groupby(["season", "player_key"], sort=False)
    df["_prev_usg"] = g_u["_raw_usg_rate"].shift(1)
    df["usage_rate_ewma_5g"] = np.clip(
        df.groupby(["season", "player_key"], sort=False)["_prev_usg"]
        .transform(lambda s: s.ewm(alpha=0.35, min_periods=1).mean())
        .fillna(0.55),
        0.15,
        1.8,
    )
    df["is_b2b"] = (df["team_days_rest"] <= 1.0).astype(float)

    # Separate team rest from player missed games (injury return indicator)
    df["player_games_missed_prior"] = np.where(
        df["prev_seq"].notna(),
        np.clip(df["team_game_seq"] - df["prev_seq"] - 1.0, 0.0, 10.0),
        0.0,
    )
    df["is_injury_return"] = (df["player_games_missed_prior"] >= 2.0).astype(float)
    df["is_home"] = df["home"].astype(float)

    # Vegas environment & blowout risk
    df["abs_spread"] = np.abs(df["team_spread"])
    df["implied_team_total"] = 0.5 * df["vegas_total"] - 0.5 * df["team_spread"]

    # Causal teammate vacuum & opponent rim protector out (per season)
    g2 = df.groupby(["season", "player_key"], sort=False)
    df["prev_blk_reb"] = g2["blk"].shift(1).fillna(0.0) + 0.20 * g2["reb"].shift(1).fillna(0.0)
    df["rim_score_prior"] = (
        df.groupby(["season", "player_key"], sort=False)["prev_blk_reb"]
        .transform(lambda s: s.ewm(alpha=0.20, min_periods=1).mean())
        .fillna(0.5)
    )

    teammate_vac = np.zeros(len(df), dtype=float)
    same_pos_vac = np.zeros(len(df), dtype=float)
    team_min_vac = np.zeros(len(df), dtype=float)
    opp_rim_out = np.zeros(len(df), dtype=float)
    for _, season_df in df.groupby("season", sort=True):
        team_recent_rosters: dict[str, list[set[str]]] = {}
        team_latest_fpts: dict[str, dict[str, float]] = {}
        team_latest_min: dict[str, dict[str, float]] = {}
        team_latest_pos: dict[str, dict[str, str]] = {}
        team_latest_rim: dict[str, dict[str, float]] = {}
        team_player_gp: dict[str, dict[str, int]] = {}

        for _, day_df in season_df.groupby("game_date", sort=True):
            game_active_by_team = {
                (gid, tm): set(sub["player_key"].tolist())
                for (gid, tm), sub in day_df.groupby(["game_id", "team"], sort=False)
            }
            for (gid, tm, opp), sub in day_df.groupby(["game_id", "team", "opponent"], sort=False):
                active_tm = game_active_by_team[(gid, tm)]
                recent_sets = team_recent_rosters.get(tm, [])[-5:]
                tm_dict = team_latest_fpts.get(tm, {})
                tm_min_dict = team_latest_min.get(tm, {})
                tm_pos_dict = team_latest_pos.get(tm, {})
                missing_fpts: list[float] = []
                missing_min_total = 0.0
                missing_min_by_pos: dict[str, float] = {"G": 0.0, "F": 0.0, "C": 0.0}
                if len(recent_sets) >= 3:
                    for pk, avg_f in tm_dict.items():
                        if pk not in active_tm and sum(1 for s in recent_sets if pk in s) >= 2:
                            if avg_f >= 18.0:
                                missing_fpts.append(avg_f)
                            avg_m = float(tm_min_dict.get(pk, 0.0))
                            if avg_m >= 12.0:
                                missing_min_total += avg_m
                                pb_m = str(tm_pos_dict.get(pk, "F"))
                                missing_min_by_pos[pb_m] = missing_min_by_pos.get(pb_m, 0.0) + avg_m
                missing_fpts.sort(reverse=True)
                teammate_vac[sub.index] = np.clip(sum(missing_fpts[:2]) / 30.0, 0.0, 2.0)
                team_min_vac[sub.index] = np.clip(missing_min_total / 48.0, 0.0, 3.0)
                for row_idx, row_pb in zip(sub.index, sub["pos_bucket"]):
                    same_pos_vac[row_idx] = np.clip(missing_min_by_pos.get(str(row_pb), 0.0) / 36.0, 0.0, 3.0)

                active_opp = game_active_by_team.get((gid, opp), set())
                opp_recent = team_recent_rosters.get(opp, [])[-5:]
                opp_rim_dict = team_latest_rim.get(opp, {})
                opp_gp_dict = team_player_gp.get(opp, {})
                if len(opp_recent) >= 3:
                    elig = [
                        (pk, sc)
                        for pk, sc in opp_rim_dict.items()
                        if opp_gp_dict.get(pk, 0) >= 5
                        and sum(1 for s in opp_recent if pk in s) >= 2
                    ]
                    if elig:
                        top_rim_pk, top_rim_sc = max(elig, key=lambda x: x[1])
                        if top_rim_sc >= 2.2 and top_rim_pk not in active_opp:
                            opp_rim_out[sub.index] = 1.0

            for (_, tm), active_set in game_active_by_team.items():
                team_recent_rosters.setdefault(tm, []).append(active_set)
            for row in day_df.itertuples(index=False):
                tm = row.team
                pk = row.player_key
                team_latest_fpts.setdefault(tm, {})[pk] = float(row.season_avg_fpts)
                team_latest_min.setdefault(tm, {})[pk] = float(row.minutes_season_avg)
                team_latest_pos.setdefault(tm, {})[pk] = str(row.pos_bucket)
                team_latest_rim.setdefault(tm, {})[pk] = float(row.rim_score_prior)
                team_player_gp.setdefault(tm, {})[pk] = int(row.games_played_prior) + 1

    df["teammate_fpts_vacuum"] = teammate_vac
    df["same_pos_min_vacuum"] = same_pos_vac
    df["team_min_vacuum"] = team_min_vac
    df["opp_rim_protector_out"] = opp_rim_out

    base_prior = 0.65 * df["season_avg_fpts"] + 0.35 * df["ewma_10g_fpts"]
    df["opp_def_x_base"] = (df["opp_def_mult"] - 1.0) * base_prior

    # v6.2 Player-specific volatility, playstyle, bio & age x B2B features
    df["fpts_cv_10g"] = np.clip(
        df["rolling_std_10g"] / np.maximum(5.0, df["ewma_10g_fpts"]), 0.10, 1.50
    )
    fg3m_s = pd.to_numeric(df["fg3m"], errors="coerce").fillna(0.0) if "fg3m" in df.columns else pd.Series(0.0, index=df.index)
    fga_s = pd.to_numeric(df["fga"], errors="coerce").fillna(0.0) if "fga" in df.columns else pd.Series(0.0, index=df.index)
    stl_s = pd.to_numeric(df["stl"], errors="coerce").fillna(0.0) if "stl" in df.columns else pd.Series(0.0, index=df.index)
    blk_s = pd.to_numeric(df["blk"], errors="coerce").fillna(0.0) if "blk" in df.columns else pd.Series(0.0, index=df.index)
    min_s = pd.to_numeric(df["minutes"], errors="coerce").fillna(0.0)

    df["_raw_3pr"] = np.clip(fg3m_s / np.maximum(1.0, fga_s), 0.0, 1.0)
    df["_raw_stocks_pm"] = (stl_s + blk_s) / np.maximum(4.0, min_s)
    g_ps = df.groupby(["season", "player_key"], sort=False)
    df["_prev_3pr"] = g_ps["_raw_3pr"].shift(1)
    df["_prev_stocks_pm"] = g_ps["_raw_stocks_pm"].shift(1)
    df["three_pt_rate_10g"] = np.clip(
        df.groupby(["season", "player_key"], sort=False)["_prev_3pr"]
        .transform(lambda s: s.ewm(alpha=0.18, min_periods=1).mean())
        .fillna(0.15),
        0.0,
        0.85,
    )
    df["stocks_pm_10g"] = np.clip(
        df.groupby(["season", "player_key"], sort=False)["_prev_stocks_pm"]
        .transform(lambda s: s.ewm(alpha=0.18, min_periods=1).mean())
        .fillna(0.06),
        0.0,
        0.35,
    )

    latest_season = int(df["season"].max())
    n_rows = len(df)
    ages = np.full(n_rows, DEFAULT_AGE, dtype=float)
    yexps = np.full(n_rows, DEFAULT_YEARS_EXP, dtype=float)
    hts = np.full(n_rows, DEFAULT_HEIGHT_IN, dtype=float)
    bmis = np.full(n_rows, DEFAULT_BMI, dtype=float)
    if player_bio_map:
        pks_arr = df["player_key"].to_numpy()
        gdates_arr = df["game_date"].tolist()
        seasons_arr = df["season"].to_numpy(dtype=int)
        for i in range(n_rows):
            bio = player_bio_map.get(pks_arr[i])
            if bio is not None:
                a_v, ye_v, h_v, b_v = _resolve_bio_values(bio, gdates_arr[i], int(seasons_arr[i]), latest_season)
                ages[i] = a_v
                yexps[i] = ye_v
                hts[i] = h_v
                bmis[i] = b_v
    df["player_age"] = ages
    df["years_exp"] = yexps
    df["player_height_in"] = hts
    df["player_bmi"] = bmis
    df["age_x_b2b"] = np.maximum(0.0, df["player_age"] - 25.0) * df["is_b2b"]
    return df


_EWM_POW_CACHE: dict[float, tuple[np.ndarray, np.ndarray]] = {}


def _ewm_weights_and_sums(alpha: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached reversed decay weights [(1-a)^(n-1), ..., 1.0] and cumulative sums."""
    cached = _EWM_POW_CACHE.get(alpha)
    if cached is None or len(cached[0]) < n:
        cap = max(256, n * 2)
        q = 1.0 - float(alpha)
        asc = q ** np.arange(cap, dtype=np.float64)
        q_cum = np.cumsum(asc)
        rev = asc[::-1].copy()
        cached = (rev, q_cum)
        _EWM_POW_CACHE[alpha] = cached
    rev, q_cum = cached
    return rev[len(rev) - n :], q_cum


def _ewm_last(arr: np.ndarray, alpha: float) -> float:
    """Exact match for pd.Series(arr).ewm(alpha=alpha, adjust=True, ignore_na=False, min_periods=1).mean().iloc[-1]."""
    n = arr.shape[0]
    if n == 0:
        return float("nan")
    if n == 1:
        return float(arr[0])
    w, q_cum = _ewm_weights_and_sums(alpha, n)
    res = float(np.dot(arr, w) / q_cum[n - 1])
    if not np.isnan(res):
        return res
    valid = ~np.isnan(arr)
    if not valid.any():
        return float("nan")
    last_valid = int(np.flatnonzero(valid)[-1])
    a_v = arr[: last_valid + 1]
    v_m = valid[: last_valid + 1]
    w_all, _ = _ewm_weights_and_sums(alpha, last_valid + 1)
    w_v = w_all[v_m]
    return float(np.dot(a_v[v_m], w_v) / w_v.sum())


def build_live_player_features(
    history_df: pd.DataFrame,
    upcoming_games_df: pd.DataFrame,
    player_team_map: Mapping[str, str],
    injured_out_keys_by_team: Mapping[str, set[str]],
    scoring: Mapping[str, float] | None = None,
    player_pos_map: Mapping[str, str] | None = None,
    player_bio_map: Mapping[str, Mapping[str, Any]] | None = None,
    durability_map: Mapping[str, Mapping[str, float]] | None = None,
) -> pd.DataFrame:
    """Build exact V6_FEATURES for upcoming games from live boxscore history + Vegas + injuries."""
    if len(upcoming_games_df) == 0 or len(history_df) == 0:
        return pd.DataFrame(
            columns=[
                "player_key",
                "game_id",
                "game_date",
                "team",
                "opponent",
                "home",
                *V6_FEATURES,
                "player_avail_rate",
                "player_early_exit_rate",
                "injury_body_part",
            ]
        )

    hist_all = _ensure_schema(history_df)
    durability_map = durability_map if durability_map is not None else compute_player_durability_stats(hist_all)
    latest_season = int(hist_all["season"].max())
    hist = hist_all[hist_all["season"] == latest_season].copy()
    del hist_all
    hist["fpts"] = calc_fpts_vec(hist, scoring=scoring)
    hist["poss_proxy"] = hist["fga"] + 0.44 * hist["fta"] + hist["tov"]
    hist = hist.sort_values(["game_date", "game_id", "player_key"]).reset_index(drop=True)

    # Team games and dates
    team_games = (
        hist.groupby(["game_id", "game_date", "team", "opponent"], as_index=False)
        .agg(team_fpts=("fpts", "sum"), team_poss=("poss_proxy", "sum"))
        .sort_values(["team", "game_date", "game_id"])
    )
    team_pace_map: dict[str, float] = {}
    team_dates_hist: dict[str, list[pd.Timestamp]] = {}
    tg_poss_col = team_games["team_poss"].to_numpy(dtype=np.float64, copy=False)
    tg_dates_list = team_games["game_date"].tolist()
    for tm, idx in team_games.groupby("team", sort=False).indices.items():
        team_pace_map[tm] = _ewm_last(tg_poss_col[idx], 0.15)
        team_dates_hist[tm] = [tg_dates_list[i] for i in idx]
    del tg_poss_col, tg_dates_list

    # Latest per-player state (columnar numpy extraction avoids per-player Series/EWMA overhead)
    n_hist = len(hist)
    fpts_col = hist["fpts"].to_numpy(dtype=np.float64, copy=False)
    min_raw = hist["minutes"].to_numpy(dtype=np.float64, copy=False)
    starter_col = hist["starter"].to_numpy(dtype=np.float64, copy=False)
    fga_raw = hist["fga"].to_numpy(dtype=np.float64, copy=False)
    fta_raw = hist["fta"].to_numpy(dtype=np.float64, copy=False)
    tov_raw = hist["tov"].to_numpy(dtype=np.float64, copy=False)
    ast_raw = hist["ast"].to_numpy(dtype=np.float64, copy=False)
    blk_raw = hist["blk"].to_numpy(dtype=np.float64, copy=False)
    reb_raw = hist["reb"].to_numpy(dtype=np.float64, copy=False)
    usg_col = (fga_raw + 0.44 * fta_raw + tov_raw + 0.50 * ast_raw) / np.maximum(4.0, min_raw)
    fg3m_clean = (
        pd.to_numeric(hist["fg3m"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=False)
        if "fg3m" in hist.columns
        else np.zeros(n_hist, dtype=np.float64)
    )
    fga_clean = (
        pd.to_numeric(hist["fga"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=False)
        if "fga" in hist.columns
        else np.zeros(n_hist, dtype=np.float64)
    )
    stl_clean = (
        pd.to_numeric(hist["stl"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=False)
        if "stl" in hist.columns
        else np.zeros(n_hist, dtype=np.float64)
    )
    blk_clean = (
        pd.to_numeric(hist["blk"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=False)
        if "blk" in hist.columns
        else np.zeros(n_hist, dtype=np.float64)
    )
    min_clean = pd.to_numeric(hist["minutes"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=False)
    tpr_col = np.clip(fg3m_clean / np.maximum(1.0, fga_clean), 0.0, 1.0)
    stk_col = (stl_clean + blk_clean) / np.maximum(4.0, min_clean)
    rim_col = blk_raw + 0.20 * reb_raw
    pos_col = hist["pos_bucket"].to_numpy()
    gdate_list = hist["game_date"].tolist()

    player_state: dict[str, dict] = {}
    for pk, idx in hist.groupby("player_key", sort=False).indices.items():
        n_p = len(idx)
        gp = float(n_p)
        f_s = fpts_col[idx]
        m_s = min_raw[idx]
        cum_fpts = float(np.nansum(f_s))
        cum_min = float(np.nansum(m_s))
        raw_avg = cum_fpts / max(1.0, gp)
        savg = raw_avg if gp >= 3.0 else (cum_fpts + 14.0) / (gp + 1.0)
        ew5 = _ewm_last(f_s, 0.35)
        ew10 = _ewm_last(f_s, 0.18)
        tail10 = f_s[-10:]
        valid10 = tail10[~np.isnan(tail10)]
        rstd = float(np.std(valid10, ddof=1)) if len(valid10) >= 2 else 6.5
        if np.isnan(rstd):
            rstd = 6.5

        raw_min_avg = cum_min / max(1.0, gp)
        min_avg = raw_min_avg if gp >= 3.0 else (cum_min + 20.0) / (gp + 1.0)
        min_ew3 = _ewm_last(m_s, 0.50)
        min_ew10 = _ewm_last(m_s, 0.18)
        st_tail = starter_col[idx[-5:]]
        valid_st = st_tail[~np.isnan(st_tail)]
        starter_5g = float(valid_st.mean()) if len(valid_st) > 0 else float("nan")
        reg_fpm = (cum_fpts + 120.0 * 0.85) / (cum_min + 120.0)
        ewm_min_5 = _ewm_last(m_s, 0.35)
        raw_fpm_5 = ew5 / max(4.0, ewm_min_5)
        w_fpm5 = min(1.0, gp / 6.0)
        fpm_ew5 = float(np.clip(w_fpm5 * raw_fpm_5 + (1.0 - w_fpm5) * reg_fpm, 0.25, 2.2))
        usg_ew5 = float(np.clip(_ewm_last(usg_col[idx], 0.35), 0.15, 1.8))
        tpr_10 = float(np.clip(_ewm_last(tpr_col[idx], 0.18), 0.0, 0.85))
        stk_10 = float(np.clip(_ewm_last(stk_col[idx], 0.18), 0.0, 0.35))
        rim_sc = _ewm_last(rim_col[idx], 0.20)
        last_idx = int(idx[-1])
        pos_b = str(pos_col[last_idx])

        player_state[pk] = {
            "gp": gp,
            "savg": savg,
            "ew5": ew5,
            "ew10": ew10,
            "rstd": rstd,
            "min_avg": min_avg,
            "min_ew3": min_ew3,
            "min_ew10": min_ew10,
            "starter_5g": starter_5g,
            "reg_fpm": reg_fpm,
            "fpm_ew5": fpm_ew5,
            "usg_ew5": usg_ew5,
            "tpr_10": tpr_10,
            "stk_10": stk_10,
            "rim_sc": rim_sc,
            "pos_bucket": pos_b,
            "last_date": gdate_list[last_idx],
        }
    del (
        fpts_col, min_raw, starter_col, fga_raw, fta_raw, tov_raw, ast_raw, blk_raw, reb_raw,
        usg_col, fg3m_clean, fga_clean, stl_clean, blk_clean, min_clean, tpr_col, stk_col,
        rim_col, pos_col, gdate_list,
    )

    # Opponent overall defense multiplier
    opp_allowed = (
        team_games[["game_id", "game_date", "opponent", "team_fpts"]]
        .rename(columns={"opponent": "def_team", "team_fpts": "fpts_allowed"})
        .sort_values(["def_team", "game_date", "game_id"])
    )
    opp_allowed_ewma: dict[str, float] = {}
    oa_col = opp_allowed["fpts_allowed"].to_numpy(dtype=np.float64, copy=False)
    for dt, idx in opp_allowed.groupby("def_team", sort=False).indices.items():
        opp_allowed_ewma[dt] = _ewm_last(oa_col[idx], 0.15)
    del oa_col
    lg_mean = float(np.mean(list(opp_allowed_ewma.values()))) if opp_allowed_ewma else 145.0
    opp_def_map = {
        dt: float(np.clip(val / max(80.0, lg_mean), 0.85, 1.18))
        for dt, val in opp_allowed_ewma.items()
    }

    # Opponent DvP multiplier (G / F / C)
    dvp_games = (
        hist.groupby(["game_id", "game_date", "opponent", "pos_bucket"], as_index=False)
        .agg(dvp_fpts=("fpts", "sum"))
        .sort_values(["game_date", "game_id", "opponent", "pos_bucket"])
    )
    lg_pos_means = dvp_games.groupby("pos_bucket")["dvp_fpts"].mean().to_dict()
    opp_dvp_map: dict[tuple[str, str], float] = {}
    dvp_col = dvp_games["dvp_fpts"].to_numpy(dtype=np.float64, copy=False)
    for (opp_tm, pb), idx in dvp_games.groupby(["opponent", "pos_bucket"], sort=False).indices.items():
        n_g = float(len(idx))
        ew = _ewm_last(dvp_col[idx], 0.15)
        lg_p = max(15.0, float(lg_pos_means.get(pb, 50.0)))
        ratio = ew / lg_p
        shr = n_g / (n_g + 10.0)
        opp_dvp_map[(opp_tm, pb)] = float(np.clip(1.0 + shr * (ratio - 1.0), 0.85, 1.18))
    del dvp_col

    # Teammate injury vacuum & rim protector out
    team_vac_map: dict[str, float] = {}
    team_min_vac_map: dict[str, float] = {}
    team_pos_min_vac_map: dict[tuple[str, str], float] = {}
    team_rim_out_map: dict[str, float] = {}
    for tm, tm_hist in hist.groupby("team", sort=False):
        recent_gids = list(tm_hist["game_id"].drop_duplicates().tail(5))
        recent_sets = [set(tm_hist[tm_hist["game_id"] == gid]["player_key"]) for gid in recent_gids]
        out_keys = injured_out_keys_by_team.get(tm, set())
        tm_pks = set(tm_hist["player_key"].unique())
        missing_fpts: list[float] = []
        missing_min_total = 0.0
        missing_min_by_pos: dict[str, float] = {"G": 0.0, "F": 0.0, "C": 0.0}
        elig_rim: list[tuple[str, float]] = []
        for pk in tm_pks:
            st = player_state.get(pk)
            if not st:
                continue
            recent_apps = sum(1 for s in recent_sets if pk in s)
            if pk in out_keys and recent_apps >= 2:
                if st["savg"] >= 18.0:
                    missing_fpts.append(st["savg"])
                if st["min_avg"] >= 12.0:
                    missing_min_total += st["min_avg"]
                    pb_m = str(st.get("pos_bucket", "F"))
                    missing_min_by_pos[pb_m] = missing_min_by_pos.get(pb_m, 0.0) + st["min_avg"]
            if st["gp"] >= 5 and recent_apps >= 2:
                elig_rim.append((pk, st["rim_sc"]))
        missing_fpts.sort(reverse=True)
        team_vac_map[tm] = float(np.clip(sum(missing_fpts[:2]) / 30.0, 0.0, 2.0))
        team_min_vac_map[tm] = float(np.clip(missing_min_total / 48.0, 0.0, 3.0))
        for pb_k, m_val in missing_min_by_pos.items():
            team_pos_min_vac_map[(tm, pb_k)] = float(np.clip(m_val / 36.0, 0.0, 3.0))

        rim_flag = 0.0
        if elig_rim:
            top_pk, top_sc = max(elig_rim, key=lambda x: x[1])
            if top_sc >= 2.2 and top_pk in out_keys:
                rim_flag = 1.0
        team_rim_out_map[tm] = rim_flag

    del hist, team_games, opp_allowed, dvp_games

    # Combined historical + upcoming dates for rest & schedule density
    up = upcoming_games_df.copy()
    up["game_date"] = pd.to_datetime(up["game_date"])
    up["team"] = up["team"].astype(str).map(normalize_team)
    up["opponent"] = up["opponent"].astype(str).map(normalize_team)
    if "vegas_total" not in up.columns:
        up["vegas_total"] = 226.0
    if "team_spread" not in up.columns:
        up["team_spread"] = 0.0

    all_team_dates: dict[str, list[pd.Timestamp]] = {
        tm: list(ds) for tm, ds in team_dates_hist.items()
    }
    for row in up.itertuples(index=False):
        all_team_dates.setdefault(row.team, []).append(row.game_date)
    all_team_dates = {tm: sorted(set(ds)) for tm, ds in all_team_dates.items()}

    up_by_team: dict[str, list] = {}
    for row in up.sort_values(["game_date", "game_id"]).itertuples(index=False):
        up_by_team.setdefault(row.team, []).append(row)

    out_cols: dict[str, list[Any]] = {
        "player_key": [],
        "game_id": [],
        "game_date": [],
        "team": [],
        "opponent": [],
        "home": [],
        "completed": [],
        "is_nba_cup": [],
        "season_avg_fpts": [],
        "star_hinge_24": [],
        "ewma_5g_fpts": [],
        "ewma_10g_fpts": [],
        "rolling_std_10g": [],
        "minutes_season_avg": [],
        "minutes_ewma_3g": [],
        "minutes_ewma_10g": [],
        "minutes_trend": [],
        "starter_rate_5g": [],
        "regressed_fpm": [],
        "games_played_prior": [],
        "is_home": [],
        "team_days_rest": [],
        "is_b2b": [],
        "player_games_missed_prior": [],
        "is_injury_return": [],
        "games_last_7d": [],
        "vegas_total": [],
        "team_spread": [],
        "abs_spread": [],
        "implied_team_total": [],
        "opp_def_mult": [],
        "opp_def_x_base": [],
        "opp_dvp_mult": [],
        "team_pace_ewma": [],
        "opp_pace_ewma": [],
        "teammate_fpts_vacuum": [],
        "same_pos_min_vacuum": [],
        "team_min_vacuum": [],
        "opp_rim_protector_out": [],
        "fpm_ewma_5g": [],
        "usage_rate_ewma_5g": [],
        "player_age": [],
        "years_exp": [],
        "age_x_b2b": [],
        "player_height_in": [],
        "player_bmi": [],
        "fpts_cv_10g": [],
        "three_pt_rate_10g": [],
        "stocks_pm_10g": [],
        "player_avail_rate": [],
        "player_early_exit_rate": [],
        "injury_body_part": [],
    }
    for pk, raw_team in player_team_map.items():
        tm = normalize_team(raw_team)
        if not tm or tm not in up_by_team:
            continue
        st = player_state.get(pk)
        if st is None:
            st = {
                "gp": 0.0,
                "savg": 14.0,
                "ew5": 14.0,
                "ew10": 14.0,
                "rstd": 6.5,
                "min_avg": 20.0,
                "min_ew3": 20.0,
                "min_ew10": 20.0,
                "starter_5g": 0.4,
                "reg_fpm": 0.85,
                "fpm_ew5": 0.85,
                "usg_ew5": 0.55,
                "tpr_10": 0.15,
                "stk_10": 0.06,
                "pos_bucket": (player_pos_map.get(pk, "F") if player_pos_map else "F"),
                "last_date": None,
            }

        bio = player_bio_map.get(pk) if player_bio_map else None
        dur = durability_map.get(pk) or {}
        avail_rate = float(dur.get("avail_rate", DEFAULT_AVAIL_RATE))
        ee_rate = float(dur.get("early_exit_rate", DEFAULT_EARLY_EXIT_RATE))
        inj_body = bio.get("injury_body_part") if bio else None

        tm_dates = all_team_dates.get(tm, [])
        hist_dates = team_dates_hist.get(tm, [])
        missed_before_next = (
            float(min(10, sum(1 for d in hist_dates if d > st["last_date"])))
            if st["last_date"] is not None
            else 0.0
        )

        for idx_g, g_row in enumerate(up_by_team[tm]):
            gd = g_row.game_date
            opp = g_row.opponent
            prev_tm = [d for d in tm_dates if d < gd]
            tm_rest = float(np.clip((gd - prev_tm[-1]).days, 1.0, 5.0)) if prev_tm else 4.0
            g7d = float(sum(1 for d in prev_tm if 1 <= (gd - d).days <= 7))
            is_b2b = 1.0 if tm_rest <= 1.0 else 0.0

            missed_prior = missed_before_next if idx_g == 0 else 0.0
            inj_ret = 1.0 if missed_prior >= 2.0 else 0.0

            home = float(g_row.home)
            vt = float(getattr(g_row, "vegas_total", 226.0) or 226.0)
            tsp = float(getattr(g_row, "team_spread", 0.0) or 0.0)
            abs_sp = abs(tsp)
            imp_tot = 0.5 * vt - 0.5 * tsp

            defm = opp_def_map.get(opp, 1.0)
            dvpm = opp_dvp_map.get((opp, st["pos_bucket"]), 1.0)
            tpace = team_pace_map.get(tm, 102.0)
            opace = team_pace_map.get(opp, 102.0)
            vac = team_vac_map.get(tm, 0.0)
            sp_vac = team_pos_min_vac_map.get((tm, st["pos_bucket"]), 0.0)
            tm_min_v = team_min_vac_map.get(tm, 0.0)
            rim_out = team_rim_out_map.get(opp, 0.0)

            savg = st["savg"]
            ew10 = st["ew10"]
            base_prior = 0.65 * savg + 0.35 * ew10
            p_age, p_yexp, p_ht, p_bmi = _resolve_bio_values(bio, gd, latest_season, latest_season)
            fpts_cv = float(np.clip(st["rstd"] / max(5.0, ew10), 0.10, 1.50))

            out_cols["player_key"].append(pk)
            out_cols["game_id"].append(str(g_row.game_id))
            out_cols["game_date"].append(gd)
            out_cols["team"].append(tm)
            out_cols["opponent"].append(opp)
            out_cols["home"].append(home)
            out_cols["completed"].append(bool(getattr(g_row, "completed", False)))
            out_cols["is_nba_cup"].append(float(getattr(g_row, "is_nba_cup", 0.0)))
            out_cols["season_avg_fpts"].append(savg)
            out_cols["star_hinge_24"].append(max(0.0, savg - 24.0))
            out_cols["ewma_5g_fpts"].append(st["ew5"])
            out_cols["ewma_10g_fpts"].append(ew10)
            out_cols["rolling_std_10g"].append(st["rstd"])
            out_cols["minutes_season_avg"].append(st["min_avg"])
            out_cols["minutes_ewma_3g"].append(st["min_ew3"])
            out_cols["minutes_ewma_10g"].append(st["min_ew10"])
            out_cols["minutes_trend"].append(st["min_ew3"] - st["min_ew10"])
            out_cols["starter_rate_5g"].append(st["starter_5g"])
            out_cols["regressed_fpm"].append(st["reg_fpm"])
            out_cols["games_played_prior"].append(st["gp"] + idx_g)
            out_cols["is_home"].append(home)
            out_cols["team_days_rest"].append(tm_rest)
            out_cols["is_b2b"].append(is_b2b)
            out_cols["player_games_missed_prior"].append(missed_prior)
            out_cols["is_injury_return"].append(inj_ret)
            out_cols["games_last_7d"].append(g7d)
            out_cols["vegas_total"].append(vt)
            out_cols["team_spread"].append(tsp)
            out_cols["abs_spread"].append(abs_sp)
            out_cols["implied_team_total"].append(imp_tot)
            out_cols["opp_def_mult"].append(defm)
            out_cols["opp_def_x_base"].append((defm - 1.0) * base_prior)
            out_cols["opp_dvp_mult"].append(dvpm)
            out_cols["team_pace_ewma"].append(tpace)
            out_cols["opp_pace_ewma"].append(opace)
            out_cols["teammate_fpts_vacuum"].append(vac)
            out_cols["same_pos_min_vacuum"].append(sp_vac)
            out_cols["team_min_vacuum"].append(tm_min_v)
            out_cols["opp_rim_protector_out"].append(rim_out)
            out_cols["fpm_ewma_5g"].append(st["fpm_ew5"])
            out_cols["usage_rate_ewma_5g"].append(st["usg_ew5"])
            out_cols["player_age"].append(p_age)
            out_cols["years_exp"].append(p_yexp)
            out_cols["age_x_b2b"].append(max(0.0, p_age - 25.0) * is_b2b)
            out_cols["player_height_in"].append(p_ht)
            out_cols["player_bmi"].append(p_bmi)
            out_cols["fpts_cv_10g"].append(fpts_cv)
            out_cols["three_pt_rate_10g"].append(st["tpr_10"])
            out_cols["stocks_pm_10g"].append(st["stk_10"])
            out_cols["player_avail_rate"].append(avail_rate)
            out_cols["player_early_exit_rate"].append(ee_rate)
            out_cols["injury_body_part"].append(inj_body)

    if not out_cols["player_key"]:
        return pd.DataFrame()
    return pd.DataFrame(out_cols)
