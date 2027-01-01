"""Headless Weekly Recap, Top Players Scoreboard & Season Highs Engine."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Mapping

import numpy as np
import pandas as pd

from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo
from sleeper_lockin.engine.lockin_dp import optimize_lineup
from sleeper_lockin.utils import calc_fpts_vec, normalize_name, normalize_team


def _week_bounds(season_start_date: str, week: int) -> tuple[str, str]:
    start_dt = datetime.strptime(str(season_start_date)[:10], "%Y-%m-%d").date()
    week1_mon = start_dt - timedelta(days=start_dt.weekday())
    mon = week1_mon + timedelta(days=7 * (int(week) - 1))
    sun = mon + timedelta(days=6)
    return mon.strftime("%Y-%m-%d"), sun.strftime("%Y-%m-%d")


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


def _format_box_line(row: Mapping[str, Any]) -> str:
    def _iv(key: str) -> int:
        val = row.get(key, 0)
        try:
            f = float(val)
            return int(round(f)) if np.isfinite(f) else 0
        except Exception:
            return 0

    pts = _iv("pts")
    reb = _iv("reb")
    ast = _iv("ast")
    stl = _iv("stl")
    blk = _iv("blk")
    fg3m = _iv("fg3m") if "fg3m" in row else _iv("tpm")
    parts = [f"{pts}p", f"{reb}r", f"{ast}a"]
    if stl >= 2:
        parts.append(f"{stl}s")
    if blk >= 2:
        parts.append(f"{blk}b")
    if fg3m >= 2:
        parts.append(f"{fg3m} 3pm")
    return " ".join(parts)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def _build_pkey_to_pid(snapshot: LeagueSnapshot) -> dict[str, str]:
    """Map normalized player_key -> canonical Sleeper player_id (rostered > active > any)."""
    rank_map: dict[str, tuple[int, str]] = {}
    rostered = set(snapshot.rostered_ids or ())
    for pid, info in (snapshot.players_db or {}).items():
        if not info or not info.player_key:
            continue
        if pid in rostered:
            prio = 3
        elif info.status == "ACT" and info.team:
            prio = 2
        elif info.team:
            prio = 1
        else:
            prio = 0
        prev = rank_map.get(info.player_key)
        if prev is None or prio > prev[0]:
            rank_map[info.player_key] = (prio, str(pid))
    return {k: v[1] for k, v in rank_map.items()}


def _build_award(
    award_id: str,
    emoji: str,
    title: str,
    subtitle: str,
    winner: str,
    metric: str,
    metric_sub: str = "",
    tone: str = "cyan",
    player_id: str | None = None,
    team: str | None = None,
    owner: str | None = None,
    manager: str | None = None,
) -> dict[str, Any]:
    return {
        "id": award_id,
        "emoji": emoji,
        "title": title,
        "subtitle": subtitle,
        "winner": winner,
        "metric": metric,
        "metric_sub": metric_sub,
        "tone": tone,
        "player_id": player_id,
        "team": team,
        "owner": owner,
        "manager": manager,
    }


def _prep_season_boxscores(
    history_df: pd.DataFrame | None,
    season_str: str,
    season_start_date: str,
    scoring: Mapping[str, float] | None,
) -> pd.DataFrame:
    if history_df is None or len(history_df) == 0:
        return pd.DataFrame()
    df = history_df.copy()
    if "game_date" not in df.columns:
        return pd.DataFrame()
    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce")
    df = df.dropna(subset=["game_date"]).copy()
    if len(df) == 0:
        return pd.DataFrame()

    if "season" in df.columns:
        season_vals = pd.to_numeric(df["season"], errors="coerce")
        target_int = int(season_str) if str(season_str).isdigit() else None
        if target_int is not None and (season_vals == target_int).any():
            df = df[season_vals == target_int].copy()
        else:
            inferred = np.where(df["game_date"].dt.month >= 9, df["game_date"].dt.year, df["game_date"].dt.year - 1)
            max_s = int(np.max(inferred)) if len(inferred) else None
            if max_s is not None:
                df = df[inferred == max_s].copy()
    else:
        inferred = np.where(df["game_date"].dt.month >= 9, df["game_date"].dt.year, df["game_date"].dt.year - 1)
        target_int = int(season_str) if str(season_str).isdigit() else (int(np.max(inferred)) if len(inferred) else 0)
        if (inferred == target_int).any():
            df = df[inferred == target_int].copy()

    if len(df) == 0:
        return pd.DataFrame()

    if "player_key" not in df.columns:
        name_col = "player_name" if "player_name" in df.columns else "player_id"
        df["player_key"] = df[name_col].astype(str).map(normalize_name)
    else:
        df["player_key"] = df["player_key"].astype(str)

    if "player_name" not in df.columns:
        df["player_name"] = df["player_key"].astype(str).str.title()

    if "team" in df.columns:
        df["team_norm"] = df["team"].astype(str).map(normalize_team)
    else:
        df["team_norm"] = ""

    if "opponent" in df.columns:
        df["opp_norm"] = df["opponent"].astype(str).map(normalize_team)
    else:
        df["opp_norm"] = "OPP"

    if "minutes" in df.columns:
        df["min_num"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0.0)
    else:
        df["min_num"] = 0.0

    df["fpts"] = calc_fpts_vec(df, scoring=scoring)
    df["date_str"] = df["game_date"].dt.strftime("%Y-%m-%d")

    start_dt = pd.Timestamp(str(season_start_date)[:10]).normalize()
    wk1_mon = start_dt - pd.Timedelta(days=int(start_dt.day_of_week))
    df["nba_week"] = ((df["game_date"].dt.normalize() - wk1_mon).dt.days // 7) + 1
    df = df.sort_values(["game_date", "player_key"]).reset_index(drop=True)
    return df


def build_weekly_recap(
    snapshot: LeagueSnapshot,
    history_df: pd.DataFrame | None,
    weekly_records: list[dict[str, Any]] | None = None,
    locks_by_roster: Mapping[str, Mapping[str, bool]] | None = None,
    locked_scores_by_roster: Mapping[str, Mapping[str, float]] | None = None,
    target_week: int | None = None,
    week_start: str | None = None,
    week_end: str | None = None,
) -> dict[str, Any]:
    """Compute Weekly Recap, Top Players Scoreboards, Team Grades, Awards & Season Highs."""
    wk = int(target_week or snapshot.week)
    live_wk = int(snapshot.live_week or snapshot.week or wk)
    is_final_week = bool(wk < live_wk)
    season_str = str(snapshot.season)

    if week_start and week_end:
        w_start, w_end = str(week_start)[:10], str(week_end)[:10]
    else:
        w_start, w_end = _week_bounds(snapshot.season_start_date, wk)

    active_slots = [s for s in (snapshot.roster_positions or []) if s not in {"BN", "IR", "TAXI"}]
    if not active_slots:
        active_slots = ["PG", "SG", "G", "SF", "PF", "F", "C", "UTIL", "UTIL"]

    pdb: Mapping[str, PlayerInfo] = snapshot.players_db or {}
    pkey_to_pid = _build_pkey_to_pid(snapshot)
    season_df = _prep_season_boxscores(history_df, season_str, snapshot.season_start_date, snapshot.scoring_settings)

    # Filter weekly_records to current season
    season_recs: list[dict[str, Any]] = [
        r for r in (weekly_records or []) if str(r.get("season") or "") == season_str
    ]
    wk_hist_rows = [r for r in season_recs if int(r.get("week") or 0) == wk]
    use_hist_rows = bool(wk_hist_rows and is_final_week)

    # Prior week and season team avg strictly before week wk
    prev_wk_pts: dict[int, float] = {}
    prior_team_pts: dict[int, list[float]] = {}
    for r in season_recs:
        rw = int(r.get("week") or 0)
        rid = int(r.get("roster_id") or 0)
        if rw == wk - 1:
            prev_wk_pts[rid] = _safe_float(r.get("points"), 0.0)
        if 1 <= rw < wk:
            prior_team_pts.setdefault(rid, []).append(_safe_float(r.get("points"), 0.0))

    # Build authoritative week rosters
    week_teams: dict[int, dict[str, Any]] = {}
    if use_hist_rows:
        for r in wk_hist_rows:
            rid = int(r.get("roster_id") or 0)
            t_live = snapshot.teams.get(rid)
            mgr_name = str(r.get("manager") or (t_live.display_name if t_live else f"Team {rid}"))
            starters = [str(p) for p in (r.get("starters") or [])]
            sp = [_safe_float(x, 0.0) for x in (r.get("starters_points") or [])]
            while len(sp) < len(starters):
                sp.append(0.0)
            sp_map = {pid: sp[i] for i, pid in enumerate(starters) if pid and pid != "0"}
            players = list(dict.fromkeys([str(p) for p in (r.get("players") or [])] + [p for p in starters if p and p != "0"]))
            pts = round(_safe_float(r.get("points"), sum(sp_map.values())), 1)
            week_teams[rid] = {
                "roster_id": rid,
                "manager": mgr_name,
                "matchup_id": int(r["matchup_id"]) if r.get("matchup_id") is not None else None,
                "points": pts,
                "opp_points": _safe_float(r.get("opp_points"), None) if r.get("opp_points") is not None else None,
                "h2h_win": r.get("h2h_win"),
                "starters": starters,
                "starters_points": sp_map,
                "players": players,
                "record": f"{t_live.wins}-{t_live.losses}" + (f"-{t_live.ties}" if t_live.ties else "") if t_live else "",
            }
    else:
        locks_map = locks_by_roster or {}
        scores_map = locked_scores_by_roster or {}
        for rid, t in sorted(snapshot.teams.items()):
            starters = [str(p) for p in (t.starters or [])]
            r_scores = scores_map.get(str(rid), {})
            r_locks = locks_map.get(str(rid), {})
            sp_map: dict[str, float] = {}
            for pid in starters:
                if not pid or pid == "0":
                    continue
                if r_locks.get(pid) is True and pid in r_scores:
                    sp_map[pid] = round(_safe_float(r_scores[pid], 0.0), 1)
                else:
                    sp_map[pid] = round(_safe_float(t.players_points.get(pid, 0.0), 0.0), 1)
            players = list(dict.fromkeys([str(p) for p in (t.players or [])] + [p for p in starters if p and p != "0"]))
            sum_sp = round(sum(sp_map.values()), 1)
            pts = round(max(_safe_float(t.points, 0.0), sum_sp), 1) if (t.points or sum_sp) else 0.0
            week_teams[rid] = {
                "roster_id": rid,
                "manager": t.display_name,
                "matchup_id": t.matchup_id,
                "points": pts,
                "opp_points": None,
                "h2h_win": None,
                "starters": starters,
                "starters_points": sp_map,
                "players": players,
                "record": f"{t.wins}-{t.losses}" + (f"-{t.ties}" if t.ties else ""),
            }

    # Build ownership map for week wk
    ownership_by_pid: dict[str, dict[str, Any]] = {}
    ownership_by_pkey: dict[str, dict[str, Any]] = {}
    for rid, wt in week_teams.items():
        starter_slot_map: dict[str, str] = {}
        for idx, pid in enumerate(wt["starters"]):
            if pid and pid != "0" and idx < len(active_slots):
                starter_slot_map[pid] = active_slots[idx]
        for pid in wt["players"]:
            if not pid or pid == "0":
                continue
            is_st = pid in starter_slot_map
            info = pdb.get(pid)
            saved_lk = bool((locks_by_roster or {}).get(str(rid), {}).get(pid) is True) if not is_final_week else False
            entry = {
                "player_id": pid,
                "owner": wt["manager"],
                "owner_roster_id": rid,
                "roster_status": "STARTER" if is_st else "BENCH",
                "slot": starter_slot_map.get(pid, "BN"),
                "locked_fpts": wt["starters_points"].get(pid) if is_st else None,
                "saved_locked": saved_lk,
            }
            ownership_by_pid[pid] = entry
            if info and info.player_key:
                prev = ownership_by_pkey.get(info.player_key)
                if prev is None or (entry["roster_status"] == "STARTER" and prev["roster_status"] != "STARTER"):
                    ownership_by_pkey[info.player_key] = entry

    # Causal prior baseline + target week boxscores
    prior_stats_by_key: dict[str, dict[str, float]] = {}
    games_by_key: dict[str, list[dict[str, Any]]] = {}
    if len(season_df) > 0:
        w_start_ts = pd.Timestamp(w_start)
        w_end_ts = pd.Timestamp(w_end)
        in_week_mask = (season_df["game_date"] >= w_start_ts) & (season_df["game_date"] <= w_end_ts)
        prior_df = season_df[season_df["game_date"] < w_start_ts]
        if len(prior_df) == 0:
            # Week 1 fallback: compare against other dates outside the target week
            prior_df = season_df[~in_week_mask]
        if len(prior_df) > 0:
            grp = prior_df.groupby("player_key")["fpts"].agg(["mean", "std", "count"])
            for pk, row in grp.iterrows():
                prior_stats_by_key[str(pk)] = {
                    "avg": round(float(row["mean"]), 1),
                    "sd": round(float(row["std"]), 1) if pd.notna(row["std"]) else 0.0,
                    "games": int(row["count"]),
                }

        wk_df = season_df[in_week_mask]
        for row in wk_df.itertuples(index=False):
            row_dict = row._asdict()
            pk = str(row_dict.get("player_key") or "")
            if not pk:
                continue
            home_flag = bool(_safe_float(row_dict.get("home"), 0.0) >= 0.5) if "home" in row_dict else True
            games_by_key.setdefault(pk, []).append(
                {
                    "date": str(row_dict.get("date_str") or ""),
                    "opp": str(row_dict.get("opp_norm") or "OPP"),
                    "home": home_flag,
                    "fpts": round(_safe_float(row_dict.get("fpts"), 0.0), 1),
                    "minutes": round(_safe_float(row_dict.get("min_num"), 0.0), 1),
                    "line": _format_box_line(row_dict),
                    "team": str(row_dict.get("team_norm") or ""),
                    "player_name": str(row_dict.get("player_name") or pk.title()),
                }
            )

    # Merge official Sleeper per-game FPTS on live week (preserving ESPN boxscore line & minutes)
    if wk == int(snapshot.week) and snapshot.week_player_games:
        for pid, sl_games in snapshot.week_player_games.items():
            info = pdb.get(str(pid))
            if not info or not sl_games:
                continue
            pk = info.player_key
            existing = {g["date"]: g for g in games_by_key.get(pk, [])}
            for sg in sl_games:
                d_str = str(sg.get("date") or "")[:10]
                if not d_str or d_str < w_start or d_str > w_end:
                    continue
                sl_fpts = round(_safe_float(sg.get("fpts"), 0.0), 1)
                if d_str in existing:
                    existing[d_str]["fpts"] = sl_fpts
                else:
                    existing[d_str] = {
                        "date": d_str,
                        "opp": normalize_team(sg.get("opponent")) or "OPP",
                        "home": True,
                        "fpts": sl_fpts,
                        "minutes": 0.0,
                        "line": f"{sl_fpts:.1f} FPTS (Sleeper)",
                        "team": normalize_team(sg.get("team")) or info.team,
                        "player_name": info.full_name,
                    }
            if existing:
                games_by_key[pk] = sorted(existing.values(), key=lambda g: g["date"])

    # Build unified per-player scoreboard rows (all NBA players who played in wk + started players)
    all_keys = set(games_by_key.keys())
    for pid, own in ownership_by_pid.items():
        if own["roster_status"] == "STARTER":
            info = pdb.get(pid)
            if info and info.player_key:
                all_keys.add(info.player_key)

    player_rows: list[dict[str, Any]] = []
    player_row_by_pid: dict[str, dict[str, Any]] = {}
    player_row_by_key: dict[str, dict[str, Any]] = {}

    for pk in all_keys:
        g_list = games_by_key.get(pk, [])
        own = ownership_by_pkey.get(pk)
        pid = own["player_id"] if own else pkey_to_pid.get(pk)
        info = pdb.get(pid) if pid else None

        player_name = info.full_name if info else (g_list[0]["player_name"] if g_list else pk.title())
        team = (info.team if (info and info.team) else (g_list[-1]["team"] if g_list else ""))
        positions = list(info.fantasy_positions) if (info and info.fantasy_positions) else ["UTIL"]
        owner = own["owner"] if own else "Free Agent"
        owner_rid = own["owner_roster_id"] if own else None
        roster_status = own["roster_status"] if own else "FA"
        slot = own["slot"] if own else "FA"
        locked_fpts = round(float(own["locked_fpts"]), 1) if (own and own["locked_fpts"] is not None) else None
        saved_lk = bool(own["saved_locked"]) if own else False

        if g_list:
            peak_g = max(g_list, key=lambda g: g["fpts"])
            peak_fpts = round(float(peak_g["fpts"]), 1)
            peak_date = peak_g["date"]
            peak_opp = f"{'vs' if peak_g['home'] else '@'} {peak_g['opp']}"
            peak_line = peak_g["line"]
            avg_wk = round(float(np.mean([g["fpts"] for g in g_list])), 1)
            last_fpts = float(g_list[-1]["fpts"])
        else:
            peak_fpts = locked_fpts if (locked_fpts is not None and locked_fpts > 0) else 0.0
            peak_date = ""
            peak_opp = "—"
            peak_line = ""
            avg_wk = peak_fpts
            last_fpts = peak_fpts

        if roster_status == "STARTER" and locked_fpts is not None and locked_fpts > 0:
            is_confirmed_lock = bool(
                is_final_week
                or saved_lk
                or (g_list and abs(locked_fpts - last_fpts) > 0.5)
            )
            if is_confirmed_lock:
                lock_state = "PERFECT" if (peak_fpts > 0 and locked_fpts >= peak_fpts - 0.5) else "LOCKED"
            else:
                lock_state = "OPEN"
        elif roster_status == "BENCH":
            is_confirmed_lock = False
            lock_state = "BENCH"
        elif roster_status == "FA":
            is_confirmed_lock = False
            lock_state = "FA"
        else:
            is_confirmed_lock = False
            lock_state = "IDLE"

        pstat = prior_stats_by_key.get(pk)
        season_avg = pstat["avg"] if pstat else None
        prior_games = pstat["games"] if pstat else 0
        delta_vs_avg = round(peak_fpts - season_avg, 1) if (season_avg is not None and (g_list or peak_fpts > 0)) else None
        locked_delta = (
            round(locked_fpts - season_avg, 1)
            if (roster_status == "STARTER" and locked_fpts is not None and season_avg is not None)
            else None
        )
        pct_vs_avg = (
            round(100.0 * delta_vs_avg / season_avg, 0)
            if (delta_vs_avg is not None and season_avg and season_avg >= 1.0)
            else None
        )
        pts_left = (
            round(max(0.0, peak_fpts - (locked_fpts or 0.0)), 1)
            if (roster_status == "STARTER" and g_list)
            else 0.0
        )

        rec = {
            "player_id": str(pid) if pid else "",
            "player_name": player_name,
            "player_key": pk,
            "team": team,
            "positions": positions,
            "owner": owner,
            "owner_roster_id": owner_rid,
            "roster_status": roster_status,
            "slot": slot,
            "lock_state": lock_state,
            "is_confirmed_lock": is_confirmed_lock,
            "peak_fpts": peak_fpts,
            "peak_date": peak_date,
            "peak_opp": peak_opp,
            "peak_line": peak_line,
            "games_played": len(g_list),
            "avg_week_fpts": avg_wk,
            "locked_fpts": locked_fpts,
            "pts_left": pts_left,
            "season_avg": season_avg,
            "prior_games": prior_games,
            "delta_vs_avg": delta_vs_avg,
            "locked_delta_vs_avg": locked_delta,
            "pct_vs_avg": pct_vs_avg,
        }
        player_rows.append(rec)
        player_row_by_key[pk] = rec
        if pid:
            player_row_by_pid[str(pid)] = rec

    # Rank player scoreboards
    top_fpts = [
        {**r, "rank": i + 1}
        for i, r in enumerate(sorted([x for x in player_rows if x["peak_fpts"] > 0], key=lambda x: (-x["peak_fpts"], x["player_name"]))[:60])
    ]
    top_locked = [
        {**r, "rank": i + 1}
        for i, r in enumerate(
            sorted(
                [x for x in player_rows if x["roster_status"] == "STARTER" and (x["locked_fpts"] or 0.0) > 0],
                key=lambda x: (-(x["locked_fpts"] or 0.0), x["player_name"]),
            )
        )
    ]
    most_improved_pool = [
        x for x in player_rows
        if x["prior_games"] >= 4 and x["peak_fpts"] >= 18.0 and (x["delta_vs_avg"] or 0.0) > 0
    ]
    if not most_improved_pool:
        most_improved_pool = [x for x in player_rows if x["peak_fpts"] >= 12.0 and (x["delta_vs_avg"] or 0.0) > 0]
    most_improved = [
        {**r, "rank": i + 1}
        for i, r in enumerate(sorted(most_improved_pool, key=lambda x: (-(x["delta_vs_avg"] or 0.0), -x["peak_fpts"]))[:30])
    ]

    worst_pool = [
        x for x in player_rows
        if x["roster_status"] == "STARTER"
        and x["games_played"] >= 1
        and x["locked_fpts"] is not None
        and (x["season_avg"] or 0.0) >= 14.0
        and x["locked_delta_vs_avg"] is not None
    ]
    if worst_pool:
        worst_sorted = sorted(worst_pool, key=lambda x: (x["locked_delta_vs_avg"] or 0.0, -(x["pts_left"] or 0.0)))
    else:
        worst_sorted = sorted(
            [x for x in player_rows if x["roster_status"] == "STARTER" and x["games_played"] >= 1 and x["locked_fpts"] is not None],
            key=lambda x: (x["locked_fpts"] or 0.0),
        )
    worst_starters = [
        {
            **r,
            "rank": i + 1,
            "bust_type": "MISSED_SPIKE" if (r["pts_left"] or 0.0) >= 8.0 else "COLD_WEEK",
        }
        for i, r in enumerate(worst_sorted[:30])
    ]

    bench_and_fa = [
        {**r, "rank": i + 1}
        for i, r in enumerate(
            sorted(
                [x for x in player_rows if x["roster_status"] in {"BENCH", "FA"} and x["peak_fpts"] > 0],
                key=lambda x: (-x["peak_fpts"], x["player_name"]),
            )[:30]
        )
    ]

    # Team recap & dual oracles (Starter Timing vs Slot-Constrained Full Roster)
    all_scores = [wt["points"] for wt in week_teams.values()]
    league_avg = round(float(np.mean(all_scores)), 1) if all_scores else 0.0
    league_sd = float(np.std(all_scores)) if len(all_scores) > 1 else 0.0

    # Pair matchups
    by_mid: dict[int, list[int]] = {}
    for rid, wt in week_teams.items():
        if wt["matchup_id"] is not None:
            by_mid.setdefault(int(wt["matchup_id"]), []).append(rid)

    team_recap: list[dict[str, Any]] = []
    team_recap_by_rid: dict[int, dict[str, Any]] = {}

    for rid, wt in week_teams.items():
        pts = float(wt["points"])
        opp_rid = None
        if wt["matchup_id"] is not None:
            peers = [x for x in by_mid.get(int(wt["matchup_id"]), []) if x != rid]
            if peers:
                opp_rid = peers[0]
        opp_pts = wt["opp_points"] if wt["opp_points"] is not None else (week_teams[opp_rid]["points"] if opp_rid is not None else None)
        opp_name = week_teams[opp_rid]["manager"] if opp_rid is not None else "Bye"

        if wt["h2h_win"] is not None:
            hw = _safe_float(wt["h2h_win"], 0.5)
            result = "W" if hw >= 0.99 else ("T" if hw >= 0.4 else "L")
        elif opp_pts is not None:
            result = "W" if pts > opp_pts + 1e-6 else ("T" if abs(pts - opp_pts) <= 1e-6 else "L")
        else:
            result = "—"

        # Round-robin All-Play
        ap_wins = 0.0
        ap_n = 0
        for orid, owt in week_teams.items():
            if orid == rid:
                continue
            ap_n += 1
            if pts > owt["points"] + 1e-6:
                ap_wins += 1.0
            elif abs(pts - owt["points"]) <= 1e-6:
                ap_wins += 0.5
        ap_losses = max(0.0, ap_n - ap_wins)
        ap_pct = round(100.0 * ap_wins / ap_n, 1) if ap_n > 0 else 50.0

        # Dual oracles
        starter_oracle = 0.0
        player_peaks: dict[str, float] = {}
        player_pos: dict[str, tuple[str, ...]] = {}
        starter_rows: list[dict[str, Any]] = []
        for pid in wt["starters"]:
            if not pid or pid == "0":
                continue
            lpts = _safe_float(wt["starters_points"].get(pid, 0.0), 0.0)
            pr = player_row_by_pid.get(pid)
            pk_val = max(pr["peak_fpts"] if pr else 0.0, lpts)
            starter_oracle += pk_val
            if pr:
                starter_rows.append(pr)

        for pid in wt["players"]:
            if not pid or pid == "0":
                continue
            info = pdb.get(pid)
            pr = player_row_by_pid.get(pid)
            base_lpts = _safe_float(wt["starters_points"].get(pid, 0.0), 0.0)
            player_peaks[pid] = max(pr["peak_fpts"] if pr else 0.0, base_lpts)
            player_pos[pid] = tuple(info.fantasy_positions) if (info and info.fantasy_positions) else ("UTIL",)

        assignments, _ = optimize_lineup(player_peaks, active_slots, player_pos)
        roster_sum = sum(player_peaks[p] for _, p in assignments) if assignments else starter_oracle
        starter_oracle = round(max(starter_oracle, pts), 1)
        roster_oracle = round(max(roster_sum, starter_oracle, pts), 1)
        pts_left = round(max(0.0, starter_oracle - pts), 1)
        bench_swap_left = round(max(0.0, roster_oracle - starter_oracle), 1)
        capture_pct = round(100.0 * pts / starter_oracle, 1) if starter_oracle > 0 else 100.0

        prev_p = prev_wk_pts.get(rid)
        delta_prev = round(pts - prev_p, 1) if prev_p is not None else None
        prior_list = prior_team_pts.get(rid) or []
        s_avg = round(float(np.mean(prior_list)), 1) if prior_list else None
        delta_s_avg = round(pts - s_avg, 1) if s_avg is not None else None
        z_score = (pts - league_avg) / league_sd if league_sd >= 1.0 else 0.0

        top_pl = max(starter_rows, key=lambda r: (r["locked_fpts"] or 0.0), default=None)
        active_st_rows = [r for r in starter_rows if r["games_played"] >= 1 and r["locked_fpts"] is not None]
        worst_pl = min(
            active_st_rows,
            key=lambda r: (r["locked_delta_vs_avg"] if r["locked_delta_vs_avg"] is not None else (r["locked_fpts"] or 0.0)),
            default=None,
        )
        miss_pl = max(starter_rows, key=lambda r: (r["pts_left"] or 0.0), default=None)

        tr = {
            "roster_id": rid,
            "manager": wt["manager"],
            "record": wt["record"],
            "matchup_id": wt["matchup_id"],
            "opp_name": opp_name,
            "opp_points": round(opp_pts, 1) if opp_pts is not None else None,
            "margin": round(pts - opp_pts, 1) if opp_pts is not None else None,
            "result": result,
            "points": round(pts, 1),
            "vs_league_avg": round(pts - league_avg, 1),
            "prev_week_pts": round(prev_p, 1) if prev_p is not None else None,
            "delta_vs_prev_week": delta_prev,
            "season_avg_pts": s_avg,
            "delta_vs_season_avg": delta_s_avg,
            "allplay_wins": round(ap_wins, 1),
            "allplay_losses": round(ap_losses, 1),
            "allplay_pct": ap_pct,
            "starter_oracle": starter_oracle,
            "roster_oracle": roster_oracle,
            "pts_left": pts_left,
            "bench_swap_left": bench_swap_left,
            "capture_pct": capture_pct,
            "grade": _letter_grade(z_score),
            "top_player_name": top_pl["player_name"] if top_pl else "—",
            "top_player_fpts": top_pl["locked_fpts"] if top_pl else None,
            "worst_player_name": worst_pl["player_name"] if worst_pl else "—",
            "worst_player_fpts": worst_pl["locked_fpts"] if worst_pl else None,
            "biggest_miss_name": miss_pl["player_name"] if (miss_pl and (miss_pl["pts_left"] or 0) > 0) else "—",
            "biggest_miss_pts": miss_pl["pts_left"] if (miss_pl and (miss_pl["pts_left"] or 0) > 0) else 0.0,
        }
        team_recap.append(tr)
        team_recap_by_rid[rid] = tr

    team_recap.sort(key=lambda t: (-t["points"], -t["allplay_pct"], t["manager"]))
    for idx, tr in enumerate(team_recap):
        tr["rank"] = idx + 1

    # Matchup recap cards
    matchups_out: list[dict[str, Any]] = []
    for mid in sorted(by_mid.keys()):
        rids = sorted(by_mid[mid])
        if len(rids) != 2:
            continue
        ta = team_recap_by_rid[rids[0]]
        tb = team_recap_by_rid[rids[1]]
        margin = round(abs(ta["points"] - tb["points"]), 1)
        tags: list[str] = []
        if margin <= 10.0:
            tags.append("Nail-Biter")
        if margin >= 45.0:
            tags.append("Blowout")
        if ta["points"] >= league_avg and tb["points"] >= league_avg:
            tags.append("Shootout")
        leader = ta["manager"] if ta["points"] > tb["points"] else (tb["manager"] if tb["points"] > ta["points"] else "Tied")
        matchups_out.append(
            {
                "matchup_id": mid,
                "team_a": ta,
                "team_b": tb,
                "margin": margin,
                "leader": leader,
                "tags": tags,
                "is_final": is_final_week,
            }
        )

    # Fun Editorial Awards
    team_awards: list[dict[str, Any]] = []
    if team_recap:
        top_t = team_recap[0]
        team_awards.append(
            _build_award(
                "team_of_week", "👑", "Team of the Week",
                "Highest Lock-In total across the league",
                top_t["manager"], f"{top_t['points']:.1f}",
                f"+{top_t['vs_league_avg']:.1f} vs avg · {top_t['result']} vs {top_t['opp_name']}",
                tone="emerald", manager=top_t["manager"],
            )
        )
        imp_teams = [t for t in team_recap if t["delta_vs_prev_week"] is not None]
        if imp_teams:
            mi_t = max(imp_teams, key=lambda t: t["delta_vs_prev_week"])
            sign = "+" if mi_t["delta_vs_prev_week"] >= 0 else ""
            team_awards.append(
                _build_award(
                    "most_improved_team", "🚀", "Most Improved Team",
                    f"Biggest jump from Week {wk - 1}",
                    mi_t["manager"], f"{sign}{mi_t['delta_vs_prev_week']:.1f}",
                    f"{mi_t['prev_week_pts']:.1f} → {mi_t['points']:.1f} FPTS",
                    tone="cyan", manager=mi_t["manager"],
                )
            )
        sharp_t = max(team_recap, key=lambda t: (t["capture_pct"], -t["pts_left"]))
        team_awards.append(
            _build_award(
                "sharpest_locker", "🎯", "Sharpest Locker",
                "Highest % of starter peak score captured",
                sharp_t["manager"], f"{sharp_t['capture_pct']:.1f}%",
                f"Only {sharp_t['pts_left']:.1f} pts left on table",
                tone="emerald", manager=sharp_t["manager"],
            )
        )
        ouch_t = max(team_recap, key=lambda t: t["pts_left"])
        if ouch_t["pts_left"] > 0:
            team_awards.append(
                _build_award(
                    "ouch_award", "😬", "Left on the Table",
                    "Most starter timing points missed",
                    ouch_t["manager"], f"-{ouch_t['pts_left']:.1f}",
                    f"Max was {ouch_t['starter_oracle']:.1f} · {ouch_t['capture_pct']:.1f}% cap",
                    tone="amber", manager=ouch_t["manager"],
                )
            )
        cold_t = team_recap[-1]
        team_awards.append(
            _build_award(
                "coldest_team", "🥶", "Coldest Week",
                "Lowest scoring lineup of the week",
                cold_t["manager"], f"{cold_t['points']:.1f}",
                f"{cold_t['vs_league_avg']:+.1f} vs league avg",
                tone="rose", manager=cold_t["manager"],
            )
        )
        winners = [t for t in team_recap if t["result"] == "W"]
        if winners:
            lucky_w = min(winners, key=lambda t: (t["allplay_pct"], t["points"]))
            team_awards.append(
                _build_award(
                    "luckiest_win", "🍀", "Luckiest Win",
                    "Won H2H despite lowest All-Play%",
                    lucky_w["manager"], f"{lucky_w['allplay_pct']:.0f}%",
                    f"All-Play · beat {lucky_w['opp_name']} ({lucky_w['points']:.1f})",
                    tone="amber", manager=lucky_w["manager"],
                )
            )
        losers = [t for t in team_recap if t["result"] == "L"]
        if losers:
            unlucky_l = max(losers, key=lambda t: (t["allplay_pct"], t["points"]))
            team_awards.append(
                _build_award(
                    "heartbreak_loss", "💔", "Heartbreak Loss",
                    "Lost H2H despite highest All-Play%",
                    unlucky_l["manager"], f"{unlucky_l['points']:.1f}",
                    f"{unlucky_l['allplay_pct']:.0f}% All-Play · lost to {unlucky_l['opp_name']}",
                    tone="rose", manager=unlucky_l["manager"],
                )
            )
    if matchups_out:
        closest = min(matchups_out, key=lambda m: m["margin"])
        team_awards.append(
            _build_award(
                "closest_matchup", "⚔️", "Nail-Biter Matchup",
                "Tightest margin on the slate",
                f"{closest['team_a']['manager']} vs {closest['team_b']['manager']}",
                f"±{closest['margin']:.1f}",
                f"{closest['team_a']['points']:.1f} – {closest['team_b']['points']:.1f}",
                tone="cyan", manager=closest["team_a"]["manager"],
            )
        )
        blowout = max(matchups_out, key=lambda m: m["margin"])
        if blowout["margin"] >= 15.0:
            w_name = blowout["leader"]
            team_awards.append(
                _build_award(
                    "biggest_blowout", "💥", "Biggest Blowout",
                    "Most lopsided H2H margin",
                    f"{blowout['team_a']['manager']} vs {blowout['team_b']['manager']}",
                    f"+{blowout['margin']:.1f}",
                    f"{w_name} by {blowout['margin']:.1f}",
                    tone="amber", manager=w_name,
                )
            )

    player_spotlights: list[dict[str, Any]] = []
    if top_fpts:
        p = top_fpts[0]
        player_spotlights.append(
            _build_award(
                "mvp_player", "👑", "Week MVP",
                "Highest single-game NBA FPTS",
                p["player_name"], f"{p['peak_fpts']:.1f}",
                p["peak_line"] or p["peak_opp"],
                tone="emerald", player_id=p["player_id"], team=p["team"], owner=p["owner"],
            )
        )
    if top_locked:
        p = top_locked[0]
        player_spotlights.append(
            _build_award(
                "top_locked_player", "🔒", "Top Locked Score",
                "Highest started Lock-In score",
                p["player_name"], f"{(p['locked_fpts'] or 0.0):.1f}",
                f"{p['owner']} · {p['slot']}",
                tone="emerald", player_id=p["player_id"], team=p["team"], owner=p["owner"],
            )
        )
    if most_improved:
        p = most_improved[0]
        d_val = p["delta_vs_avg"] or 0.0
        player_spotlights.append(
            _build_award(
                "most_improved_player", "📈", "Most Improved",
                "Biggest spike vs prior season avg",
                p["player_name"], f"+{d_val:.1f}",
                f"{p['peak_fpts']:.1f} vs {(p['season_avg'] or 0.0):.1f} avg",
                tone="cyan", player_id=p["player_id"], team=p["team"], owner=p["owner"],
            )
        )
    if worst_starters:
        p = worst_starters[0]
        ld = p["locked_delta_vs_avg"]
        metric = f"{ld:+.1f}" if ld is not None else f"{(p['locked_fpts'] or 0.0):.1f}"
        sub = (
            f"Left {p['pts_left']:.1f} on table ({p['owner']})"
            if (p.get("bust_type") == "MISSED_SPIKE" and (p["pts_left"] or 0) > 0)
            else f"{(p['locked_fpts'] or 0.0):.1f} vs {(p['season_avg'] or 0.0):.1f} avg ({p['owner']})"
        )
        player_spotlights.append(
            _build_award(
                "bust_of_week", "📉", "Biggest Bust",
                "Started player furthest below norm",
                p["player_name"], metric, sub,
                tone="rose", player_id=p["player_id"], team=p["team"], owner=p["owner"],
            )
        )
    bench_only = [r for r in bench_and_fa if r["roster_status"] == "BENCH"]
    if bench_only:
        p = bench_only[0]
        player_spotlights.append(
            _build_award(
                "bench_heartbreaker", "🪑", "Bench Monster",
                "Top score stuck on someone's bench",
                p["player_name"], f"{p['peak_fpts']:.1f}",
                f"On {p['owner']}'s bench",
                tone="amber", player_id=p["player_id"], team=p["team"], owner=p["owner"],
            )
        )
    fa_only = [r for r in bench_and_fa if r["roster_status"] == "FA"]
    if fa_only:
        p = fa_only[0]
        player_spotlights.append(
            _build_award(
                "waiver_monster", "💎", "Unowned Gem",
                "Highest scoring free agent of the week",
                p["player_name"], f"{p['peak_fpts']:.1f}",
                p["peak_line"] or p["peak_opp"],
                tone="cyan", player_id=p["player_id"], team=p["team"], owner="Free Agent",
            )
        )

    # Season Highs (all weeks up to live_wk in current season)
    season_top_games: list[dict[str, Any]] = []
    if len(season_df) > 0:
        sh_df = season_df[season_df["nba_week"] >= 1].sort_values("fpts", ascending=False).head(20)
        for idx, row in enumerate(sh_df.itertuples(index=False)):
            rd = row._asdict()
            pk = str(rd.get("player_key") or "")
            pid = pkey_to_pid.get(pk, "")
            own = ownership_by_pkey.get(pk)
            season_top_games.append(
                {
                    "rank": idx + 1,
                    "week": int(rd.get("nba_week") or 1),
                    "date": str(rd.get("date_str") or ""),
                    "player_id": pid,
                    "player_name": str(rd.get("player_name") or pk.title()),
                    "team": str(rd.get("team_norm") or ""),
                    "opp": f"{'vs' if _safe_float(rd.get('home'), 0.0) >= 0.5 else '@'} {rd.get('opp_norm') or 'OPP'}",
                    "fpts": round(_safe_float(rd.get("fpts"), 0.0), 1),
                    "line": _format_box_line(rd),
                    "owner": own["owner"] if own else "Free Agent",
                }
            )

    season_locked_entries: list[dict[str, Any]] = []
    season_team_entries: list[dict[str, Any]] = []
    seen_hist_weeks: set[int] = set()
    for r in season_recs:
        rw = int(r.get("week") or 0)
        seen_hist_weeks.add(rw)
        mgr = str(r.get("manager") or f"Team {r.get('roster_id')}")
        pts = round(_safe_float(r.get("points"), 0.0), 1)
        opp_p = round(_safe_float(r.get("opp_points"), 0.0), 1) if r.get("opp_points") is not None else None
        hw = r.get("h2h_win")
        res_lbl = "W" if (hw is not None and _safe_float(hw) >= 0.99) else ("T" if (hw is not None and _safe_float(hw) >= 0.4) else ("L" if hw is not None else "—"))
        season_team_entries.append(
            {
                "week": rw,
                "manager": mgr,
                "points": pts,
                "opp_points": opp_p,
                "result": res_lbl,
            }
        )
        starters = [str(p) for p in (r.get("starters") or [])]
        sp = [_safe_float(x, 0.0) for x in (r.get("starters_points") or [])]
        for s_idx, (pid, lpts) in enumerate(zip(starters, sp)):
            if not pid or pid == "0" or lpts <= 0:
                continue
            info = pdb.get(pid)
            slot_lbl = active_slots[s_idx] if s_idx < len(active_slots) else "UTIL"
            season_locked_entries.append(
                {
                    "week": rw,
                    "player_id": pid,
                    "player_name": info.full_name if info else f"Player {pid}",
                    "team": info.team if info else "",
                    "owner": mgr,
                    "slot": slot_lbl,
                    "locked_fpts": round(lpts, 1),
                    "is_final": True,
                }
            )

    # Include live week entries in season highs if not yet in weekly_records
    if not use_hist_rows and wk not in seen_hist_weeks:
        for tr in team_recap:
            if tr["points"] > 0:
                season_team_entries.append(
                    {
                        "week": wk,
                        "manager": tr["manager"],
                        "points": tr["points"],
                        "opp_points": tr["opp_points"],
                        "result": tr["result"],
                    }
                )
        for p in top_locked:
            season_locked_entries.append(
                {
                    "week": wk,
                    "player_id": p["player_id"],
                    "player_name": p["player_name"],
                    "team": p["team"],
                    "owner": p["owner"],
                    "slot": p["slot"],
                    "locked_fpts": round(float(p["locked_fpts"] or 0.0), 1),
                    "is_final": is_final_week,
                }
            )

    season_top_locked = [
        {**r, "rank": i + 1}
        for i, r in enumerate(sorted(season_locked_entries, key=lambda x: (-x["locked_fpts"], x["week"]))[:20])
    ]
    season_top_teams = [
        {**r, "rank": i + 1}
        for i, r in enumerate(sorted(season_team_entries, key=lambda x: (-x["points"], x["week"]))[:10])
    ]

    # Available weeks list
    available_weeks = list(range(1, max(live_wk, wk) + 1))

    # Shareable plain-text recap snippet
    status_tag = "FINAL" if is_final_week else "LIVE SO FAR"
    share_lines = [f"🏀 {snapshot.league_name} — Week {wk} Recap ({status_tag})"]
    if team_recap:
        share_lines.append(f"👑 Team of the Week: {team_recap[0]['manager']} ({team_recap[0]['points']:.1f} pts | Avg {league_avg:.1f})")
    if top_fpts:
        share_lines.append(f"🔥 Top NBA Game: {top_fpts[0]['player_name']} ({top_fpts[0]['peak_fpts']:.1f} pts · {top_fpts[0]['peak_line']})")
    if top_locked:
        share_lines.append(f"🔒 Top Locked Score: {top_locked[0]['player_name']} ({(top_locked[0]['locked_fpts'] or 0):.1f} pts · {top_locked[0]['owner']})")
    if most_improved:
        share_lines.append(f"📈 Most Improved: {most_improved[0]['player_name']} (+{(most_improved[0]['delta_vs_avg'] or 0):.1f} vs avg)")
    if worst_starters:
        ld = worst_starters[0]["locked_delta_vs_avg"]
        d_txt = f"{ld:+.1f} vs avg" if ld is not None else f"{(worst_starters[0]['locked_fpts'] or 0):.1f} pts"
        share_lines.append(f"📉 Biggest Bust: {worst_starters[0]['player_name']} ({d_txt} · {worst_starters[0]['owner']})")
    if team_recap:
        sh = max(team_recap, key=lambda t: (t["capture_pct"], -t["pts_left"]))
        share_lines.append(f"🎯 Sharpest Locker: {sh['manager']} ({sh['capture_pct']:.1f}% capture)")
    share_text = "\n".join(share_lines)

    return {
        "league_id": snapshot.league_id,
        "league_name": snapshot.league_name,
        "season": season_str,
        "week": wk,
        "live_week": live_wk,
        "is_final": is_final_week,
        "week_start": w_start,
        "week_end": w_end,
        "available_weeks": available_weeks,
        "summary": {
            "league_avg": league_avg,
            "high_team_name": team_recap[0]["manager"] if team_recap else "—",
            "high_team_pts": team_recap[0]["points"] if team_recap else 0.0,
            "low_team_name": team_recap[-1]["manager"] if team_recap else "—",
            "low_team_pts": team_recap[-1]["points"] if team_recap else 0.0,
            "top_fpts_name": top_fpts[0]["player_name"] if top_fpts else "—",
            "top_fpts_val": top_fpts[0]["peak_fpts"] if top_fpts else 0.0,
            "top_locked_name": top_locked[0]["player_name"] if top_locked else "—",
            "top_locked_val": (top_locked[0]["locked_fpts"] or 0.0) if top_locked else 0.0,
            "total_players_scored": len([r for r in player_rows if r["peak_fpts"] > 0]),
        },
        "awards": {
            "team_awards": team_awards,
            "player_spotlights": player_spotlights,
        },
        "player_scoreboard": {
            "top_fpts": top_fpts,
            "top_locked": top_locked,
            "most_improved": most_improved,
            "worst_starters": worst_starters,
            "bench_and_fa": bench_and_fa,
        },
        "team_recap": team_recap,
        "matchups": matchups_out,
        "season_highs": {
            "top_games": season_top_games,
            "top_locked": season_top_locked,
            "top_teams": season_top_teams,
        },
        "share_text": share_text,
    }
