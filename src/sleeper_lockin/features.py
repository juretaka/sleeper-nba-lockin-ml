"""Causal feature engineering with 100% training / live inference parity."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from sleeper_lockin.utils import calc_fpts_vec, normalize_name, normalize_team

V5_FEATURES: list[str] = [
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
    "is_nba_cup",
    "cup_x_star",
]


def _ensure_season_and_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    if "season" not in df.columns:
        # Infer NBA season start year (Oct-Jun -> Oct year)
        df["season"] = np.where(df["game_date"].dt.month >= 9, df["game_date"].dt.year, df["game_date"].dt.year - 1)
    if "player_key" not in df.columns:
        name_col = "player_name" if "player_name" in df.columns else "player_id"
        df["player_key"] = df[name_col].astype(str).map(normalize_name)
    df["team"] = df["team"].astype(str).map(normalize_team)
    df["opponent"] = df["opponent"].astype(str).map(normalize_team)
    if "is_nba_cup" not in df.columns:
        df["is_nba_cup"] = 0.0
    return df


def engineer_causal_features(
    df: pd.DataFrame, scoring: Mapping[str, float] | None = None
) -> pd.DataFrame:
    """Compute all 23 causal features per season with zero future leakage."""
    df = _ensure_season_and_keys(df)
    df["fpts"] = calc_fpts_vec(df, scoring=scoring)
    df = df.sort_values(["season", "game_date", "game_id", "player_key"]).reset_index(drop=True)

    # Week index per season
    season_min = df.groupby("season")["game_date"].transform("min")
    df["nba_week"] = ((df["game_date"] - season_min).dt.days // 7) + 1

    # Player-level strictly causal rolling & expanding stats (reset each season)
    g = df.groupby(["season", "player_key"], sort=False)
    df["games_played_prior"] = g.cumcount().astype(float)
    df["prev_fpts"] = g["fpts"].shift(1)
    df["prev_min"] = g["minutes"].shift(1)
    df["prev_date"] = g["game_date"].shift(1)

    cum_fpts = g["fpts"].cumsum() - df["fpts"]
    raw_avg = cum_fpts / np.maximum(1.0, df["games_played_prior"])
    df["season_avg_fpts"] = np.where(
        df["games_played_prior"] >= 3,
        raw_avg,
        (cum_fpts + 14.0) / (df["games_played_prior"] + 1.0),
    )
    df["star_hinge_24"] = np.maximum(0.0, df["season_avg_fpts"] - 24.0)

    df["ewma_5g_fpts"] = (
        g["prev_fpts"].transform(lambda s: s.ewm(alpha=0.35, min_periods=1).mean()).fillna(14.0)
    )
    df["ewma_10g_fpts"] = (
        g["prev_fpts"].transform(lambda s: s.ewm(alpha=0.18, min_periods=1).mean()).fillna(14.0)
    )
    df["ewma_minutes"] = (
        g["prev_min"].transform(lambda s: s.ewm(alpha=0.30, min_periods=1).mean()).fillna(20.0)
    )
    df["rolling_std_10g"] = (
        g["prev_fpts"].transform(lambda s: s.rolling(10, min_periods=2).std()).fillna(6.5)
    )

    cum_min = g["minutes"].cumsum() - df["minutes"]
    df["fpts_per_min"] = np.where(
        cum_min > 15.0, cum_fpts / np.maximum(1.0, cum_min), 0.75
    )
    df["days_rest"] = (df["game_date"] - df["prev_date"]).dt.days.fillna(4.0).clip(1.0, 7.0)
    df["is_home"] = df["home"].astype(float)

    # Team-level pace, B2B, schedule density, and causal opponent defense multiplier
    df["poss_proxy"] = df["fga"] + 0.44 * df["fta"] + df["tov"]
    team_games = (
        df.groupby(["season", "game_id", "game_date", "team", "opponent"], as_index=False)
        .agg(team_fpts=("fpts", "sum"), team_poss=("poss_proxy", "sum"))
        .sort_values(["season", "team", "game_date", "game_id"])
        .reset_index(drop=True)
    )
    tg = team_games.groupby(["season", "team"], sort=False)
    team_games["prev_team_date"] = tg["game_date"].shift(1)
    team_games["team_days_rest"] = (
        (team_games["game_date"] - team_games["prev_team_date"]).dt.days.fillna(4.0)
    )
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
    team_games["team_pace_ewma"] = (
        tg["prev_poss"].transform(lambda s: s.ewm(alpha=0.15, min_periods=1).mean()).fillna(102.0)
    )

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
    # Strictly causal expanding league mean up to prior game
    opp_allowed["league_mean_prior"] = (
        opp_allowed.groupby("season", sort=False)["opp_fpts_allowed_ewma"]
        .transform(lambda s: s.shift(1).expanding(min_periods=10).mean())
        .fillna(145.0)
    )
    opp_allowed["opp_def_mult"] = (
        opp_allowed["opp_fpts_allowed_ewma"] / np.maximum(80.0, opp_allowed["league_mean_prior"])
    ).clip(0.85, 1.18)

    df = df.merge(
        team_games[["season", "game_id", "team", "team_is_b2b", "games_last_7d", "team_pace_ewma"]],
        on=["season", "game_id", "team"],
        how="left",
    )
    opp_sched = team_games[["season", "game_id", "team", "team_is_b2b", "team_pace_ewma"]].rename(
        columns={"team": "opponent", "team_is_b2b": "opp_is_b2b", "team_pace_ewma": "opp_pace_ewma"}
    )
    df = df.merge(opp_sched, on=["season", "game_id", "opponent"], how="left")
    df = df.merge(
        opp_allowed[["season", "game_id", "def_team", "opp_def_mult"]].rename(
            columns={"def_team": "opponent"}
        ),
        on=["season", "game_id", "opponent"],
        how="left",
    )
    df["is_altitude_b2b"] = (
        (df["is_home"] == 0.0)
        & (df["opponent"].isin(["DEN", "UTA"]))
        & (df["team_is_b2b"] == 1.0)
    ).astype(float)

    # Causal teammate vacuum & opponent rim protector out (computed per season)
    df = df.sort_values(["season", "game_date", "game_id", "player_key"]).reset_index(drop=True)
    g2 = df.groupby(["season", "player_key"], sort=False)
    df["prev_blk_reb"] = g2["blk"].shift(1).fillna(0.0) + 0.20 * g2["reb"].shift(1).fillna(0.0)
    df["rim_score_prior"] = (
        df.groupby(["season", "player_key"], sort=False)["prev_blk_reb"]
        .transform(lambda s: s.ewm(alpha=0.20, min_periods=1).mean())
        .fillna(0.5)
    )

    teammate_vac = np.zeros(len(df), dtype=float)
    opp_rim_out = np.zeros(len(df), dtype=float)

    for _, season_df in df.groupby("season", sort=True):
        team_recent_rosters: dict[str, list[set[str]]] = {}
        team_latest_fpts: dict[str, dict[str, float]] = {}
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
                missing_fpts: list[float] = []
                if len(recent_sets) >= 3:
                    for pk, avg_f in tm_dict.items():
                        if pk not in active_tm and avg_f >= 18.0:
                            if sum(1 for s in recent_sets if pk in s) >= 2:
                                missing_fpts.append(avg_f)
                missing_fpts.sort(reverse=True)
                teammate_vac[sub.index] = np.clip(sum(missing_fpts[:2]) / 30.0, 0.0, 2.0)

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
                team_latest_rim.setdefault(tm, {})[pk] = float(row.rim_score_prior)
                team_player_gp.setdefault(tm, {})[pk] = int(row.games_played_prior) + 1

    df["teammate_fpts_vacuum"] = teammate_vac
    df["opp_rim_protector_out"] = opp_rim_out

    base_prior = 0.65 * df["season_avg_fpts"] + 0.35 * df["ewma_10g_fpts"]
    df["opp_def_x_base"] = (df["opp_def_mult"] - 1.0) * base_prior
    df["vacuum_x_base"] = df["teammate_fpts_vacuum"] * np.sqrt(np.maximum(4.0, base_prior))
    df["is_nba_cup"] = df["is_nba_cup"].astype(float)
    df["cup_x_star"] = df["is_nba_cup"] * np.maximum(0.0, df["season_avg_fpts"] - 20.0)
    return df


def build_live_player_features(
    history_df: pd.DataFrame,
    upcoming_games_df: pd.DataFrame,
    player_team_map: Mapping[str, str],
    injured_out_keys_by_team: Mapping[str, set[str]],
    scoring: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Build exact V5_FEATURES for upcoming games from live boxscore history + injuries."""
    if len(upcoming_games_df) == 0 or len(history_df) == 0:
        return pd.DataFrame(columns=["player_key", "game_id", "game_date", "team", "opponent", "home", *V5_FEATURES])

    hist = _ensure_season_and_keys(history_df)
    latest_season = int(hist["season"].max())
    hist = hist[hist["season"] == latest_season].copy()
    hist["fpts"] = calc_fpts_vec(hist, scoring=scoring)
    hist["poss_proxy"] = hist["fga"] + 0.44 * hist["fta"] + hist["tov"]
    hist = hist.sort_values(["game_date", "game_id", "player_key"]).reset_index(drop=True)

    # Latest per-player state from current season boxscores
    player_state: dict[str, dict] = {}
    for pk, grp in hist.groupby("player_key", sort=False):
        gp = float(len(grp))
        cum_fpts = float(grp["fpts"].sum())
        cum_min = float(grp["minutes"].sum())
        raw_avg = cum_fpts / max(1.0, gp)
        savg = raw_avg if gp >= 3.0 else (cum_fpts + 14.0) / (gp + 1.0)
        ew5 = float(grp["fpts"].ewm(alpha=0.35, min_periods=1).mean().iloc[-1])
        ew10 = float(grp["fpts"].ewm(alpha=0.18, min_periods=1).mean().iloc[-1])
        emin = float(grp["minutes"].ewm(alpha=0.30, min_periods=1).mean().iloc[-1])
        rstd = float(grp["fpts"].tail(10).std()) if len(grp) >= 2 else 6.5
        if np.isnan(rstd):
            rstd = 6.5
        fpm = (cum_fpts / max(1.0, cum_min)) if cum_min > 15.0 else 0.75
        rim_sc = float(
            (grp["blk"] + 0.20 * grp["reb"]).ewm(alpha=0.20, min_periods=1).mean().iloc[-1]
        )
        player_state[pk] = {
            "gp": gp,
            "savg": savg,
            "ew5": ew5,
            "ew10": ew10,
            "rstd": rstd,
            "emin": emin,
            "fpm": fpm,
            "rim_sc": rim_sc,
            "last_date": grp["game_date"].iloc[-1],
            "last_team": str(grp["team"].iloc[-1]),
        }

    # Latest team-level pace, defense multiplier, and recent rosters
    team_games = (
        hist.groupby(["game_id", "game_date", "team", "opponent"], as_index=False)
        .agg(team_fpts=("fpts", "sum"), team_poss=("poss_proxy", "sum"))
        .sort_values(["team", "game_date", "game_id"])
    )
    team_pace_map: dict[str, float] = {}
    team_dates_hist: dict[str, list[pd.Timestamp]] = {}
    for tm, tg in team_games.groupby("team", sort=False):
        team_pace_map[tm] = float(tg["team_poss"].ewm(alpha=0.15, min_periods=1).mean().iloc[-1])
        team_dates_hist[tm] = list(tg["game_date"])

    opp_allowed = (
        team_games[["game_id", "game_date", "opponent", "team_fpts"]]
        .rename(columns={"opponent": "def_team", "team_fpts": "fpts_allowed"})
        .sort_values(["def_team", "game_date", "game_id"])
    )
    opp_allowed_ewma: dict[str, float] = {}
    for dt, og in opp_allowed.groupby("def_team", sort=False):
        opp_allowed_ewma[dt] = float(og["fpts_allowed"].ewm(alpha=0.15, min_periods=1).mean().iloc[-1])
    lg_mean = float(np.mean(list(opp_allowed_ewma.values()))) if opp_allowed_ewma else 145.0
    opp_def_map = {
        dt: float(np.clip(val / max(80.0, lg_mean), 0.85, 1.18))
        for dt, val in opp_allowed_ewma.items()
    }

    # Team recent rosters & team-level vacuum / rim protector status
    team_vac_map: dict[str, float] = {}
    team_rim_out_map: dict[str, float] = {}
    for tm, tm_hist in hist.groupby("team", sort=False):
        recent_gids = list(tm_hist["game_id"].drop_duplicates().tail(5))
        recent_sets = [
            set(tm_hist[tm_hist["game_id"] == gid]["player_key"]) for gid in recent_gids
        ]
        out_keys = injured_out_keys_by_team.get(tm, set())

        # Players recently active on this team
        tm_pks = set(tm_hist["player_key"].unique())
        missing_fpts: list[float] = []
        elig_rim: list[tuple[str, float]] = []
        for pk in tm_pks:
            st = player_state.get(pk)
            if not st:
                continue
            recent_apps = sum(1 for s in recent_sets if pk in s)
            if pk in out_keys and st["savg"] >= 18.0 and recent_apps >= 2:
                missing_fpts.append(st["savg"])
            if st["gp"] >= 5 and recent_apps >= 2:
                elig_rim.append((pk, st["rim_sc"]))
        missing_fpts.sort(reverse=True)
        team_vac_map[tm] = float(np.clip(sum(missing_fpts[:2]) / 30.0, 0.0, 2.0))

        rim_flag = 0.0
        if elig_rim:
            top_pk, top_sc = max(elig_rim, key=lambda x: x[1])
            if top_sc >= 2.2 and top_pk in out_keys:
                rim_flag = 1.0
        team_rim_out_map[tm] = rim_flag

    # Combine historical + upcoming team dates to compute rest / B2B / 7-day density accurately
    up = upcoming_games_df.copy()
    up["game_date"] = pd.to_datetime(up["game_date"])
    up["team"] = up["team"].astype(str).map(normalize_team)
    up["opponent"] = up["opponent"].astype(str).map(normalize_team)

    all_team_dates: dict[str, list[pd.Timestamp]] = {
        tm: list(ds) for tm, ds in team_dates_hist.items()
    }
    for row in up.itertuples(index=False):
        all_team_dates.setdefault(row.team, []).append(row.game_date)
    all_team_dates = {tm: sorted(set(ds)) for tm, ds in all_team_dates.items()}

    up_by_team: dict[str, list] = {}
    for row in up.sort_values(["game_date", "game_id"]).itertuples(index=False):
        up_by_team.setdefault(row.team, []).append(row)

    out_rows: list[dict] = []
    for pk, raw_team in player_team_map.items():
        tm = normalize_team(raw_team)
        if not tm or tm not in up_by_team:
            continue
        st = player_state.get(pk)
        if st is None:
            # Cold-start player with no current-season boxscores yet
            st = {
                "gp": 0.0,
                "savg": 14.0,
                "ew5": 14.0,
                "ew10": 14.0,
                "rstd": 6.5,
                "emin": 20.0,
                "fpm": 0.75,
                "last_date": None,
            }

        tm_dates = all_team_dates.get(tm, [])
        for idx_g, g in enumerate(up_by_team[tm]):
            gd = g.game_date
            opp = g.opponent
            prev_tm = [d for d in tm_dates if d < gd]
            tm_rest = float((gd - prev_tm[-1]).days) if prev_tm else 4.0
            tb2b = 1.0 if tm_rest == 1.0 else 0.0

            opp_dates = all_team_dates.get(opp, [])
            prev_opp = [d for d in opp_dates if d < gd]
            opp_rest = float((gd - prev_opp[-1]).days) if prev_opp else 4.0
            ob2b = 1.0 if opp_rest == 1.0 else 0.0

            g7d = float(sum(1 for d in prev_tm if 1 <= (gd - d).days <= 7))
            if st["last_date"] is not None and idx_g == 0:
                p_rest = float(np.clip((gd - st["last_date"]).days, 1.0, 7.0))
            else:
                p_rest = float(np.clip(tm_rest, 1.0, 7.0))

            home = float(g.home)
            alt = 1.0 if (home == 0.0 and opp in {"DEN", "UTA"} and tb2b == 1.0) else 0.0
            defm = opp_def_map.get(opp, 1.0)
            tpace = team_pace_map.get(tm, 102.0)
            opace = team_pace_map.get(opp, 102.0)
            vac = team_vac_map.get(tm, 0.0)
            rim_out = team_rim_out_map.get(opp, 0.0)
            is_cup = float(getattr(g, "is_nba_cup", 0.0))

            savg = st["savg"]
            ew10 = st["ew10"]
            base_prior = 0.65 * savg + 0.35 * ew10

            out_rows.append(
                {
                    "player_key": pk,
                    "game_id": str(g.game_id),
                    "game_date": gd,
                    "team": tm,
                    "opponent": opp,
                    "home": home,
                    "completed": bool(getattr(g, "completed", False)),
                    "season_avg_fpts": savg,
                    "star_hinge_24": max(0.0, savg - 24.0),
                    "ewma_5g_fpts": st["ew5"],
                    "ewma_10g_fpts": ew10,
                    "rolling_std_10g": st["rstd"],
                    "ewma_minutes": st["emin"],
                    "fpts_per_min": st["fpm"],
                    "games_played_prior": st["gp"] + idx_g,
                    "is_home": home,
                    "days_rest": p_rest,
                    "team_is_b2b": tb2b,
                    "opp_is_b2b": ob2b,
                    "games_last_7d": g7d,
                    "is_altitude_b2b": alt,
                    "opp_def_mult": defm,
                    "opp_def_x_base": (defm - 1.0) * base_prior,
                    "team_pace_ewma": tpace,
                    "opp_pace_ewma": opace,
                    "teammate_fpts_vacuum": vac,
                    "vacuum_x_base": vac * np.sqrt(max(4.0, base_prior)),
                    "opp_rim_protector_out": rim_out,
                    "is_nba_cup": is_cup,
                    "cup_x_star": is_cup * max(0.0, savg - 20.0),
                }
            )

    return pd.DataFrame(out_rows)
