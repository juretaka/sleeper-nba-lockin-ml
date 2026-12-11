"""Holistic Historical Manager Performance, Round-Robin All-Play, Variance & Lock-In Skill Analysis."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from sleeper_lockin.data.sleeper import PlayerInfo
from sleeper_lockin.engine.lockin_dp import optimize_lineup
from sleeper_lockin.utils import calc_fpts_vec, normalize_name


def _letter_grade(z: float) -> str:
    if z >= 1.5:
        return "A+"
    if z >= 1.0:
        return "A"
    if z >= 0.5:
        return "A-"
    if z >= 0.2:
        return "B+"
    if z >= -0.2:
        return "B"
    if z >= -0.5:
        return "B-"
    if z >= -0.85:
        return "C+"
    if z >= -1.2:
        return "C"
    if z >= -1.55:
        return "C-"
    if z >= -2.0:
        return "D"
    return "F"


def _build_boxscore_week_index(
    history_df: pd.DataFrame | None,
    scoring: Mapping[str, float] | None = None,
) -> tuple[dict[tuple[str, int, str], list[float]], set[tuple[str, int]]]:
    """Index actual NBA boxscore FPTS chronologically by (season, fantasy_week, player_key)."""
    if history_df is None or len(history_df) == 0:
        return {}, set()

    h = history_df.copy()
    h["game_date"] = pd.to_datetime(h["game_date"])
    if "season" not in h.columns:
        h["season"] = np.where(
            h["game_date"].dt.month >= 9, h["game_date"].dt.year, h["game_date"].dt.year - 1
        )
    if "player_key" not in h.columns:
        col = "player_name" if "player_name" in h.columns else "player_id"
        h["player_key"] = h[col].astype(str).map(normalize_name)
    h["fpts"] = calc_fpts_vec(h, scoring=scoring)

    # Align Mon-Sun fantasy week numbering per season
    s_min = h.groupby("season")["game_date"].transform("min")
    wk1_mon = s_min - pd.to_timedelta(s_min.dt.day_of_week, unit="D")
    h["nba_week"] = ((h["game_date"] - wk1_mon).dt.days // 7) + 1
    h["season_str"] = h["season"].astype(str)
    h = h.sort_values(["season_str", "nba_week", "game_date", "game_id"])

    idx: dict[tuple[str, int, str], list[float]] = {}
    avail_weeks: set[tuple[str, int]] = set()
    for (s_str, wk, pkey), grp in h.groupby(["season_str", "nba_week", "player_key"], sort=False):
        idx[(str(s_str), int(wk), str(pkey))] = [float(x) for x in grp["fpts"].tolist()]
        avail_weeks.add((str(s_str), int(wk)))

    return idx, avail_weeks


def analyze_manager_history(
    weekly_records: list[dict[str, Any]],
    season_filter: str = "current",
    include_playoffs: bool = False,
    history_df: pd.DataFrame | None = None,
    players_db: Mapping[str, PlayerInfo] | None = None,
    scoring: Mapping[str, float] | None = None,
    roster_positions: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Compute historical rankings, round-robin all-play, luck, variance & slot-constrained Lock-In skill."""
    if not weekly_records:
        return {
            "summary_df": pd.DataFrame(),
            "weekly_df": pd.DataFrame(),
            "matrix_df": pd.DataFrame(),
            "opt_matrix_df": pd.DataFrame(),
            "seasons_available": [],
            "meta": {},
        }

    df = pd.DataFrame(weekly_records).copy()
    df["season"] = df["season"].astype(str)
    df["week"] = df["week"].astype(int)
    df["points"] = pd.to_numeric(df["points"], errors="coerce").fillna(0.0)
    df["active_slots"] = pd.to_numeric(df["active_slots"], errors="coerce").fillna(0).astype(int)
    df["total_slots"] = pd.to_numeric(df["total_slots"], errors="coerce").fillna(9).astype(int)
    df["optimal_points"] = pd.to_numeric(df["optimal_points"], errors="coerce").fillna(df["points"])
    df["is_playoff"] = df["is_playoff"].astype(bool)

    seasons_available = sorted(df["season"].unique(), reverse=True)
    if not include_playoffs:
        df = df[~df["is_playoff"]].copy()

    if season_filter == "current" and seasons_available:
        df = df[df["season"] == seasons_available[0]].copy()
    elif season_filter != "all" and season_filter in seasons_available:
        df = df[df["season"] == season_filter].copy()

    if len(df) == 0:
        return {
            "summary_df": pd.DataFrame(),
            "weekly_df": pd.DataFrame(),
            "matrix_df": pd.DataFrame(),
            "opt_matrix_df": pd.DataFrame(),
            "seasons_available": seasons_available,
            "meta": {},
        }

    box_idx, avail_box_weeks = _build_boxscore_week_index(history_df, scoring=scoring)
    pdb = players_db or {}
    explicit_active_slots = (
        [s for s in roster_positions if s not in {"BN", "IR", "TAXI"}]
        if roster_positions
        else None
    )

    df["season_int"] = df["season"].astype(int)
    df = df.sort_values(["season_int", "week", "manager"]).reset_index(drop=True)

    # Evaluate per-starter Oracle (timing), Full-Roster Slot-Constrained Oracle (incl. Bench), Passive, and Skill
    oracle_col, passive_col, avg_game_col = [], [], []
    left_col, skill_vs_pass_col, capture_col, skill_pct_col = [], [], [], []
    nba_games_col, perf_locks_col, eval_starters_col, duds_col = [], [], [], []
    roster_oracle_col, bench_left_col, total_left_col, roster_cap_col = [], [], [], []

    for row in df.itertuples(index=False):
        s_str = str(row.season)
        wk = int(row.week)
        starters = [str(p) for p in (getattr(row, "starters", None) or [])]
        sp = getattr(row, "starters_points", None) or []
        roster_pids = [str(p) for p in (getattr(row, "players", None) or [])]
        all_pids = list(dict.fromkeys([*starters, *roster_pids]))

        if (s_str, wk) in avail_box_weeks and starters and len(starters) == len(sp) and pdb:
            wk_oracle = 0.0
            wk_passive = 0.0
            wk_avg_g = 0.0
            n_nba_g = 0
            n_perf = 0
            n_eval = 0
            n_duds = 0
            matched_any = False
            starter_pts_map: dict[str, float] = {}

            for pid, lpts_raw in zip(starters, sp):
                lpts = float(lpts_raw or 0.0)
                starter_pts_map[pid] = lpts
                info = pdb.get(pid)
                g_list = box_idx.get((s_str, wk, info.player_key), []) if info else []
                if g_list:
                    matched_any = True
                    s_oracle = max(max(g_list), lpts)
                    s_passive = g_list[-1]
                    s_min = min(g_list)
                    wk_oracle += s_oracle
                    wk_passive += s_passive
                    wk_avg_g += float(np.mean(g_list))
                    n_nba_g += len(g_list)
                    if len(g_list) >= 2:
                        n_eval += 1
                        if lpts >= s_oracle - 0.5:
                            n_perf += 1
                        if lpts <= s_min + 0.5 and (s_oracle - lpts) >= 5.0:
                            n_duds += 1
                else:
                    wk_oracle += lpts
                    wk_passive += lpts
                    wk_avg_g += lpts

            if matched_any:
                pts_act = float(row.points)
                wk_oracle = max(wk_oracle, pts_act)

                # Full-Roster Slot-Constrained Optimal Oracle (all starters + bench enforcing positional slots)
                player_peaks: dict[str, float] = {}
                player_pos: dict[str, tuple[str, ...]] = {}
                for pid in all_pids:
                    info = pdb.get(pid)
                    g_list = box_idx.get((s_str, wk, info.player_key), []) if info else []
                    base_pts = starter_pts_map.get(pid, 0.0)
                    pk_val = max(max(g_list) if g_list else 0.0, base_pts)
                    player_peaks[pid] = pk_val
                    player_pos[pid] = (
                        tuple(info.fantasy_positions)
                        if (info and info.fantasy_positions)
                        else ("UTIL",)
                    )

                if explicit_active_slots:
                    slots_to_fill = explicit_active_slots
                elif int(row.total_slots) == 9:
                    slots_to_fill = ["PG", "SG", "G", "SF", "PF", "F", "C", "UTIL", "UTIL"]
                else:
                    slots_to_fill = ["UTIL"] * max(1, int(row.total_slots))

                assignments, _ = optimize_lineup(player_peaks, slots_to_fill, player_pos)
                slot_sum = sum(player_peaks[p] for _, p in assignments) if assignments else wk_oracle
                wk_roster_oracle = max(round(slot_sum, 1), round(wk_oracle, 1), pts_act)

                denom_skill = wk_oracle - wk_passive
                sk_pct = (
                    float(np.clip(100.0 * (pts_act - wk_passive) / denom_skill, -50.0, 100.0))
                    if denom_skill >= 1.0
                    else np.nan
                )
                oracle_col.append(round(wk_oracle, 1))
                passive_col.append(round(wk_passive, 1))
                avg_game_col.append(round(wk_avg_g, 1))
                left_col.append(round(wk_oracle - pts_act, 1))
                skill_vs_pass_col.append(round(pts_act - wk_passive, 1))
                capture_col.append(round(min(100.0, 100.0 * pts_act / max(1.0, wk_oracle)), 1))
                skill_pct_col.append(round(sk_pct, 1) if pd.notna(sk_pct) else np.nan)
                nba_games_col.append(n_nba_g)
                perf_locks_col.append(n_perf)
                eval_starters_col.append(n_eval)
                duds_col.append(n_duds)
                roster_oracle_col.append(round(wk_roster_oracle, 1))
                bench_left_col.append(round(max(0.0, wk_roster_oracle - wk_oracle), 1))
                total_left_col.append(round(wk_roster_oracle - pts_act, 1))
                roster_cap_col.append(round(min(100.0, 100.0 * pts_act / max(1.0, wk_roster_oracle)), 1))
                continue

        oracle_col.append(np.nan)
        passive_col.append(np.nan)
        avg_game_col.append(np.nan)
        left_col.append(np.nan)
        skill_vs_pass_col.append(np.nan)
        capture_col.append(np.nan)
        skill_pct_col.append(np.nan)
        nba_games_col.append(np.nan)
        perf_locks_col.append(np.nan)
        eval_starters_col.append(np.nan)
        duds_col.append(np.nan)
        roster_oracle_col.append(np.nan)
        bench_left_col.append(np.nan)
        total_left_col.append(np.nan)
        roster_cap_col.append(np.nan)

    df["oracle_max_pts"] = oracle_col
    df["passive_pts"] = passive_col
    df["avg_game_pts"] = avg_game_col
    df["points_left_on_table"] = left_col
    df["skill_vs_passive"] = skill_vs_pass_col
    df["lockin_capture_pct"] = capture_col
    df["lockin_skill_pct"] = skill_pct_col
    df["starter_nba_games"] = nba_games_col
    df["perfect_locks"] = perf_locks_col
    df["eval_starters"] = eval_starters_col
    df["caught_duds"] = duds_col
    df["roster_oracle_max_pts"] = roster_oracle_col
    df["bench_swap_left"] = bench_left_col
    df["total_pts_left"] = total_left_col
    df["roster_capture_pct"] = roster_cap_col
    df["opt_pts_eff"] = df["roster_oracle_max_pts"].fillna(df["optimal_points"]).fillna(df["points"])
    df["st_opt_pts_eff"] = df["oracle_max_pts"].fillna(df["points"])

    # Compute per-week All-Play (Actual, Full-Roster Optimal, Starters-Only Optimal)
    enriched_chunks: list[pd.DataFrame] = []
    single_season = df["season"].nunique() == 1
    period_counter = 0

    def _week_allplay(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = len(vals)
        if m <= 1:
            return np.zeros(m, dtype=float), np.zeros(m, dtype=float), np.full(m, 0.5, dtype=float)
        diff_m = vals[:, None] - vals[None, :]
        wmat = (diff_m > 1e-9).astype(float) + 0.5 * ((np.abs(diff_m) <= 1e-9).astype(float))
        np.fill_diagonal(wmat, 0.0)
        ap_w = wmat.sum(axis=1)
        return ap_w, float(m - 1) - ap_w, ap_w / float(m - 1)

    for (season_str, wk), grp in df.groupby(["season", "week"], sort=False):
        g = grp.copy()
        pts = g["points"].to_numpy(dtype=float)
        opt_pts = g["opt_pts_eff"].to_numpy(dtype=float)
        st_opt_pts = g["st_opt_pts_eff"].to_numpy(dtype=float)

        g["allplay_wins"], g["allplay_losses"], g["allplay_pct"] = _week_allplay(pts)
        g["opt_allplay_wins"], g["opt_allplay_losses"], g["opt_allplay_pct"] = _week_allplay(opt_pts)
        g["st_opt_allplay_wins"], g["st_opt_allplay_losses"], g["st_opt_allplay_pct"] = _week_allplay(st_opt_pts)

        # Re-score actual H2H matchups under Optimal Locking
        opt_h2h = np.full(len(g), np.nan, dtype=float)
        st_opt_h2h = np.full(len(g), np.nan, dtype=float)
        if "matchup_id" in g.columns:
            mids = g["matchup_id"].to_numpy()
            mid_indices: dict[int, list[int]] = {}
            for idx_r, mv in enumerate(mids):
                if pd.notna(mv):
                    mid_indices.setdefault(int(mv), []).append(idx_r)
            for idxs in mid_indices.values():
                if len(idxs) == 2:
                    i0, i1 = idxs[0], idxs[1]
                    for arr_scores, arr_out in ((opt_pts, opt_h2h), (st_opt_pts, st_opt_h2h)):
                        d_h = arr_scores[i0] - arr_scores[i1]
                        if d_h > 1e-9:
                            arr_out[i0], arr_out[i1] = 1.0, 0.0
                        elif d_h < -1e-9:
                            arr_out[i0], arr_out[i1] = 0.0, 1.0
                        else:
                            arr_out[i0], arr_out[i1] = 0.5, 0.5
        g["opt_h2h_win"] = opt_h2h
        g["st_opt_h2h_win"] = st_opt_h2h

        period_counter += 1
        g["period_idx"] = period_counter
        g["period_label"] = f"Wk {wk}" if single_season else f"{season_str[2:]} W{wk}"
        g["weekly_rank"] = g["points"].rank(ascending=False, method="min").astype(int)
        g["opt_weekly_rank"] = g["opt_pts_eff"].rank(ascending=False, method="min").astype(int)

        w_mean = float(np.mean(pts))
        w_sd = max(1e-6, float(np.std(pts, ddof=0)))
        g["weekly_z"] = (pts - w_mean) / w_sd

        act_safe = np.maximum(1, g["active_slots"].to_numpy(dtype=int))
        tot_slots = g["total_slots"].to_numpy(dtype=float)
        g["fpts_per_slot"] = pts / act_safe
        g["full_slot_equiv"] = tot_slots * g["fpts_per_slot"]
        opt_safe = np.maximum(1.0, g["optimal_points"].to_numpy(dtype=float))
        g["lineup_eff_pct"] = np.clip(100.0 * pts / opt_safe, 0.0, 100.0)
        enriched_chunks.append(g)

    wdf = pd.concat(enriched_chunks, ignore_index=True).sort_values(
        ["period_idx", "manager"]
    ).reset_index(drop=True)

    # Cumulative trajectory & running historical power rank (Actual & Optimal Locking)
    wdf["cum_ap_wins"] = wdf.groupby("manager")["allplay_wins"].cumsum()
    wdf["cum_ap_games"] = (
        wdf.groupby("manager")["allplay_wins"].cumsum()
        + wdf.groupby("manager")["allplay_losses"].cumsum()
    )
    wdf["cum_allplay_pct"] = np.where(
        wdf["cum_ap_games"] > 0, 100.0 * wdf["cum_ap_wins"] / wdf["cum_ap_games"], 50.0
    )
    wdf["cum_opt_ap_wins"] = wdf.groupby("manager")["opt_allplay_wins"].cumsum()
    wdf["cum_opt_ap_games"] = (
        wdf.groupby("manager")["opt_allplay_wins"].cumsum()
        + wdf.groupby("manager")["opt_allplay_losses"].cumsum()
    )
    wdf["cum_opt_allplay_pct"] = np.where(
        wdf["cum_opt_ap_games"] > 0, 100.0 * wdf["cum_opt_ap_wins"] / wdf["cum_opt_ap_games"], 50.0
    )
    wdf["cum_avg_fpts"] = (
        wdf.groupby("manager")["points"].cumsum() / (wdf.groupby("manager").cumcount() + 1)
    )
    wdf["rolling_3wk_fpts"] = wdf.groupby("manager")["points"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    wdf["cum_power_rank"] = (
        wdf.groupby("period_idx")["cum_allplay_pct"]
        .rank(ascending=False, method="min")
        .astype(int)
    )
    wdf["cum_opt_power_rank"] = (
        wdf.groupby("period_idx")["cum_opt_allplay_pct"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    # Pairwise Round-Robin Matrices (Actual vs Optimal Locking)
    managers = sorted(wdf["manager"].unique())
    mat = pd.DataFrame(np.nan, index=managers, columns=managers, dtype=float)
    opt_mat = pd.DataFrame(np.nan, index=managers, columns=managers, dtype=float)
    wins_pair: dict[tuple[str, str], float] = {}
    opt_wins_pair: dict[tuple[str, str], float] = {}
    games_pair: dict[tuple[str, str], float] = {}

    for _, grp in wdf.groupby("period_idx", sort=False):
        m_list = grp["manager"].tolist()
        p_list = grp["points"].tolist()
        op_list = grp["opt_pts_eff"].tolist()
        for i in range(len(m_list)):
            for j in range(len(m_list)):
                if i == j:
                    continue
                key = (m_list[i], m_list[j])
                games_pair[key] = games_pair.get(key, 0.0) + 1.0
                if p_list[i] > p_list[j] + 1e-9:
                    wins_pair[key] = wins_pair.get(key, 0.0) + 1.0
                elif abs(p_list[i] - p_list[j]) <= 1e-9:
                    wins_pair[key] = wins_pair.get(key, 0.0) + 0.5
                if op_list[i] > op_list[j] + 1e-9:
                    opt_wins_pair[key] = opt_wins_pair.get(key, 0.0) + 1.0
                elif abs(op_list[i] - op_list[j]) <= 1e-9:
                    opt_wins_pair[key] = opt_wins_pair.get(key, 0.0) + 0.5

    for ma in managers:
        for mb in managers:
            if ma == mb:
                continue
            gp = games_pair.get((ma, mb), 0.0)
            if gp > 0:
                mat.loc[ma, mb] = round(100.0 * wins_pair.get((ma, mb), 0.0) / gp, 1)
                opt_mat.loc[ma, mb] = round(100.0 * opt_wins_pair.get((ma, mb), 0.0) / gp, 1)

    # Holistic Manager Summary Leaderboard
    summary_rows: list[dict[str, Any]] = []
    for mgr, grp in wdf.groupby("manager", sort=False):
        wks_n = int(len(grp))
        h2h_sub = grp[grp["h2h_win"].notna()]
        h2h_g = int(len(h2h_sub))
        h2h_w = float(h2h_sub["h2h_win"].sum()) if h2h_g > 0 else 0.0
        h2h_l = float(h2h_g) - h2h_w
        h2h_pct = (100.0 * h2h_w / h2h_g) if h2h_g > 0 else 0.0
        exp_h2h_w = float(h2h_sub["allplay_pct"].sum()) if h2h_g > 0 else 0.0
        luck_w = h2h_w - exp_h2h_w

        ap_w = float(grp["allplay_wins"].sum())
        ap_l = float(grp["allplay_losses"].sum())
        ap_tot = max(1.0, ap_w + ap_l)
        ap_pct = 100.0 * ap_w / ap_tot

        pts = grp["points"].to_numpy(dtype=float)
        avg_fpts = float(np.mean(pts))
        std_fpts = float(np.std(pts, ddof=1)) if wks_n >= 2 else 0.0
        cv_pct = (100.0 * std_fpts / avg_fpts) if avg_fpts > 0 else 0.0

        tot_pts = float(np.sum(pts))
        tot_act_slots = max(1, int(grp["active_slots"].sum()))
        avg_act_slots = float(grp["active_slots"].mean())
        mean_tot_slots = float(grp["total_slots"].mean())
        fpts_per_slot = tot_pts / float(tot_act_slots)
        norm_wk_fpts = mean_tot_slots * fpts_per_slot

        tot_opt = max(1.0, float(grp["optimal_points"].sum()))
        lineup_eff = min(100.0, 100.0 * tot_pts / tot_opt)

        # Lock-In Skill metrics across weeks where boxscores are available
        li_sub = grp.dropna(subset=["oracle_max_pts"])
        if len(li_sub) > 0:
            sum_act_li = float(li_sub["points"].sum())
            sum_ora = float(li_sub["oracle_max_pts"].sum())
            sum_pas = float(li_sub["passive_pts"].sum())
            avg_ora = float(li_sub["oracle_max_pts"].mean())
            avg_pas = float(li_sub["passive_pts"].mean())
            pts_left_wk = float((li_sub["oracle_max_pts"] - li_sub["points"]).mean())
            ora_cap_pct = min(100.0, 100.0 * sum_act_li / max(1.0, sum_ora))
            sk_vs_pas_wk = float((li_sub["points"] - li_sub["passive_pts"]).mean())
            denom_sk = sum_ora - sum_pas
            li_skill_pct = (
                float(np.clip(100.0 * (sum_act_li - sum_pas) / denom_sk, -50.0, 100.0))
                if denom_sk >= 1.0
                else np.nan
            )
            tot_eval_s = float(li_sub["eval_starters"].sum())
            perf_pct = (
                100.0 * float(li_sub["perfect_locks"].sum()) / tot_eval_s
                if tot_eval_s > 0
                else np.nan
            )
            dud_pct = (
                100.0 * float(li_sub["caught_duds"].sum()) / tot_eval_s
                if tot_eval_s > 0
                else np.nan
            )
            tot_nba_g = float(li_sub["starter_nba_games"].sum())
            avg_nba_g = float(li_sub["starter_nba_games"].mean())
            fpts_per_nba_g = sum_act_li / tot_nba_g if tot_nba_g > 0 else np.nan
            sum_rost_ora = float(li_sub["roster_oracle_max_pts"].sum())
            avg_rost_ora = float(li_sub["roster_oracle_max_pts"].mean())
            bench_left_wk = float(li_sub["bench_swap_left"].mean())
            total_left_wk = float(li_sub["total_pts_left"].mean())
            rost_cap_pct = min(100.0, 100.0 * sum_act_li / max(1.0, sum_rost_ora))
        else:
            avg_ora = avg_pas = pts_left_wk = ora_cap_pct = sk_vs_pas_wk = np.nan
            li_skill_pct = perf_pct = dud_pct = avg_nba_g = fpts_per_nba_g = np.nan
            avg_rost_ora = bench_left_wk = total_left_wk = rost_cap_pct = np.nan

        def _rec_str(w_val: float, l_val: float) -> str:
            return f"{int(w_val)}-{int(l_val)}" if w_val.is_integer() and l_val.is_integer() else f"{w_val:.1f}-{l_val:.1f}"

        opt_h2h_sub = grp[grp["opt_h2h_win"].notna()]
        opt_h2h_g = int(len(opt_h2h_sub))
        opt_h2h_w = float(opt_h2h_sub["opt_h2h_win"].sum()) if opt_h2h_g > 0 else 0.0
        opt_h2h_l = float(opt_h2h_g) - opt_h2h_w
        opt_h2h_pct = (100.0 * opt_h2h_w / opt_h2h_g) if opt_h2h_g > 0 else 0.0

        opt_ap_w = float(grp["opt_allplay_wins"].sum())
        opt_ap_l = float(grp["opt_allplay_losses"].sum())
        opt_ap_pct = 100.0 * opt_ap_w / max(1.0, opt_ap_w + opt_ap_l)

        st_opt_h2h_sub = grp[grp["st_opt_h2h_win"].notna()]
        st_opt_h2h_g = int(len(st_opt_h2h_sub))
        st_opt_h2h_w = float(st_opt_h2h_sub["st_opt_h2h_win"].sum()) if st_opt_h2h_g > 0 else 0.0
        st_opt_h2h_l = float(st_opt_h2h_g) - st_opt_h2h_w
        st_opt_h2h_pct = (100.0 * st_opt_h2h_w / st_opt_h2h_g) if st_opt_h2h_g > 0 else 0.0

        st_opt_ap_w = float(grp["st_opt_allplay_wins"].sum())
        st_opt_ap_l = float(grp["st_opt_allplay_losses"].sum())
        st_opt_ap_pct = 100.0 * st_opt_ap_w / max(1.0, st_opt_ap_w + st_opt_ap_l)

        summary_rows.append(
            {
                "manager": mgr,
                "seasons": int(grp["season"].nunique()),
                "weeks_played": wks_n,
                "h2h_wins": round(h2h_w, 1),
                "h2h_losses": round(h2h_l, 1),
                "h2h_record": _rec_str(h2h_w, h2h_l),
                "h2h_win_pct": round(h2h_pct, 1),
                "allplay_wins": round(ap_w, 1),
                "allplay_losses": round(ap_l, 1),
                "allplay_record": _rec_str(ap_w, ap_l),
                "allplay_win_pct": round(ap_pct, 1),
                "expected_h2h_wins": round(exp_h2h_w, 2),
                "schedule_luck_wins": round(luck_w, 2),
                "avg_fpts": round(avg_fpts, 1),
                "std_fpts": round(std_fpts, 1),
                "cv_pct": round(cv_pct, 1),
                "avg_active_slots": round(avg_act_slots, 2),
                "fpts_per_slot": round(fpts_per_slot, 2),
                "norm_weekly_fpts": round(norm_wk_fpts, 1),
                "lineup_eff_pct": round(lineup_eff, 1),
                "avg_weekly_z": round(float(grp["weekly_z"].mean()), 2),
                "high_week": round(float(np.max(pts)), 1),
                "low_week": round(float(np.min(pts)), 1),
                "top3_weeks": int((grp["weekly_rank"] <= 3).sum()),
                "weekly_highs": int((grp["weekly_rank"] == 1).sum()),
                "avg_oracle_max": round(avg_ora, 1) if pd.notna(avg_ora) else np.nan,
                "avg_passive_pts": round(avg_pas, 1) if pd.notna(avg_pas) else np.nan,
                "pts_left_per_wk": round(pts_left_wk, 1) if pd.notna(pts_left_wk) else np.nan,
                "oracle_capture_pct": round(ora_cap_pct, 1) if pd.notna(ora_cap_pct) else np.nan,
                "skill_vs_passive_wk": round(sk_vs_pas_wk, 1) if pd.notna(sk_vs_pas_wk) else np.nan,
                "lockin_skill_pct": round(li_skill_pct, 1) if pd.notna(li_skill_pct) else np.nan,
                "perfect_lock_pct": round(perf_pct, 1) if pd.notna(perf_pct) else np.nan,
                "dud_trap_pct": round(dud_pct, 1) if pd.notna(dud_pct) else np.nan,
                "avg_nba_games_wk": round(avg_nba_g, 1) if pd.notna(avg_nba_g) else np.nan,
                "fpts_per_nba_game": round(fpts_per_nba_g, 2) if pd.notna(fpts_per_nba_g) else np.nan,
                "avg_roster_oracle_max": round(avg_rost_ora, 1) if pd.notna(avg_rost_ora) else np.nan,
                "bench_swap_left_wk": round(bench_left_wk, 1) if pd.notna(bench_left_wk) else np.nan,
                "total_pts_left_wk": round(total_left_wk, 1) if pd.notna(total_left_wk) else np.nan,
                "roster_capture_pct": round(rost_cap_pct, 1) if pd.notna(rost_cap_pct) else np.nan,
                "opt_allplay_wins": round(opt_ap_w, 1),
                "opt_allplay_losses": round(opt_ap_l, 1),
                "opt_allplay_record": _rec_str(opt_ap_w, opt_ap_l),
                "opt_allplay_win_pct": round(opt_ap_pct, 1),
                "opt_h2h_wins": round(opt_h2h_w, 1),
                "opt_h2h_losses": round(opt_h2h_l, 1),
                "opt_h2h_record": _rec_str(opt_h2h_w, opt_h2h_l),
                "opt_h2h_win_pct": round(opt_h2h_pct, 1),
                "st_opt_allplay_record": _rec_str(st_opt_ap_w, st_opt_ap_l),
                "st_opt_allplay_win_pct": round(st_opt_ap_pct, 1),
                "st_opt_h2h_record": _rec_str(st_opt_h2h_w, st_opt_h2h_l),
                "st_opt_h2h_win_pct": round(st_opt_h2h_pct, 1),
                "_opt_sort_avg": float(grp["opt_pts_eff"].mean()),
                "_st_opt_sort_avg": float(grp["st_opt_pts_eff"].mean()),
            }
        )

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(["allplay_win_pct", "avg_fpts"], ascending=[False, False])
        .reset_index(drop=True)
    )
    summary_df.insert(0, "allplay_rank", range(1, len(summary_df) + 1))

    # Optimal-Locking Ranks & Rank Deltas vs Actual All-Play Rank
    opt_sorted_idx = (
        summary_df.sort_values(["opt_allplay_win_pct", "_opt_sort_avg"], ascending=[False, False]).index.tolist()
    )
    opt_rank_map = {idx: r for r, idx in enumerate(opt_sorted_idx, start=1)}
    summary_df["opt_allplay_rank"] = [opt_rank_map[i] for i in summary_df.index]
    summary_df["opt_rank_delta"] = summary_df["allplay_rank"] - summary_df["opt_allplay_rank"]

    st_opt_sorted_idx = (
        summary_df.sort_values(["st_opt_allplay_win_pct", "_st_opt_sort_avg"], ascending=[False, False]).index.tolist()
    )
    st_opt_rank_map = {idx: r for r, idx in enumerate(st_opt_sorted_idx, start=1)}
    summary_df["st_opt_allplay_rank"] = [st_opt_rank_map[i] for i in summary_df.index]
    summary_df["st_opt_rank_delta"] = summary_df["allplay_rank"] - summary_df["st_opt_allplay_rank"]
    summary_df = summary_df.drop(columns=["_opt_sort_avg", "_st_opt_sort_avg"])

    # Assign Lock-In Skill Grade
    valid_sk = summary_df["lockin_skill_pct"].dropna()
    if len(valid_sk) > 1:
        mu_sk = float(valid_sk.mean())
        sd_sk = max(1e-6, float(valid_sk.std(ddof=0)))
        summary_df["lockin_grade"] = [
            _letter_grade((float(v) - mu_sk) / sd_sk) if pd.notna(v) else "-"
            for v in summary_df["lockin_skill_pct"]
        ]
    else:
        summary_df["lockin_grade"] = "B" if len(valid_sk) == 1 else "-"

    ordered_mgrs = summary_df["manager"].tolist()
    mat = mat.reindex(index=ordered_mgrs, columns=ordered_mgrs)
    opt_mat = opt_mat.reindex(index=ordered_mgrs, columns=ordered_mgrs)

    return {
        "summary_df": summary_df,
        "weekly_df": wdf,
        "matrix_df": mat,
        "opt_matrix_df": opt_mat,
        "seasons_available": seasons_available,
        "meta": {
            "season_filter": season_filter,
            "include_playoffs": include_playoffs,
            "n_weeks": int(wdf["period_idx"].nunique()),
            "n_records": int(len(wdf)),
            "n_lockin_eval_weeks": int(wdf["oracle_max_pts"].notna().groupby(wdf["period_idx"]).any().sum()),
            "roster_slots_enforced": True,
        },
    }
