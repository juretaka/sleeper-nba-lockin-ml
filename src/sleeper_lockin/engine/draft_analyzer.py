"""Draft & ADP Analyzer comparing real Lock-In performance to draft pick, ADP, and preseason projections."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from sleeper_lockin.data.sleeper import LeagueSnapshot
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


def _verdict(surplus_total: float, rank_vs_pick: float) -> str:
    if surplus_total >= 45.0 or (rank_vs_pick >= 45.0 and surplus_total >= 25.0):
        return "League-Winner"
    if surplus_total >= 15.0:
        return "Steal"
    if surplus_total <= -45.0:
        return "Bust / Injured"
    if surplus_total <= -15.0:
        return "Underperforming"
    return "Fair Value"


def analyze_draft(
    snapshot: LeagueSnapshot,
    history_df: pd.DataFrame,
    draft_picks: list[dict[str, Any]],
    adp_map: Mapping[str, dict[str, Any]],
    scoring: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate all drafted players, manager grades, round curves, and undrafted breakouts."""
    sc = scoring or snapshot.scoring_settings
    hist = history_df.copy()
    hist["game_date"] = pd.to_datetime(hist["game_date"])
    if "season" in hist.columns and len(hist) > 0:
        latest_season = int(hist["season"].max())
        hist = hist[hist["season"] == latest_season].copy()

    if len(hist) > 0:
        if "player_key" not in hist.columns:
            hist["player_key"] = hist["player_name"].astype(str).map(normalize_name)
        hist["fpts"] = calc_fpts_vec(hist, scoring=sc)
        hist["week_id"] = hist["game_date"].dt.to_period("W-SUN")

        # Per-week best single game (real Lock-In production)
        weekly_bests = (
            hist.groupby(["player_key", "week_id"], as_index=False)["fpts"]
            .max()
            .rename(columns={"fpts": "wk_best"})
        )
        wk_agg = (
            weekly_bests.groupby("player_key", as_index=False)
            .agg(
                weeks_played=("week_id", "count"),
                weekly_lockin_avg=("wk_best", "mean"),
                total_lockin_fpts=("wk_best", "sum"),
            )
        )
        pg_agg = (
            hist.groupby("player_key", as_index=False)
            .agg(
                player_name_hist=("player_name", "last"),
                team_hist=("team", "last"),
                games_played=("fpts", "count"),
                avg_fpts=("fpts", "mean"),
                std_fpts=("fpts", "std"),
            )
        )
        perf_df = pg_agg.merge(wk_agg, on="player_key", how="left")
        perf_df["std_fpts"] = perf_df["std_fpts"].fillna(0.0)
    else:
        perf_df = pd.DataFrame(
            columns=[
                "player_key",
                "player_name_hist",
                "team_hist",
                "games_played",
                "avg_fpts",
                "std_fpts",
                "weeks_played",
                "weekly_lockin_avg",
                "total_lockin_fpts",
            ]
        )

    # Rank active players (>= 3 GP for Lock-In total; >= 5 GP for per-game avg)
    perf_df["actual_rank_lockin"] = np.nan
    elig_li = perf_df["games_played"] >= 3
    if elig_li.any():
        perf_df.loc[elig_li, "actual_rank_lockin"] = (
            perf_df.loc[elig_li, "total_lockin_fpts"]
            .rank(ascending=False, method="min")
        )

    perf_df["actual_rank_pg"] = np.nan
    elig_pg = perf_df["games_played"] >= 5
    if elig_pg.any():
        perf_df.loc[elig_pg, "actual_rank_pg"] = (
            perf_df.loc[elig_pg, "avg_fpts"]
            .rank(ascending=False, method="min")
        )

    perf_by_key = perf_df.set_index("player_key").to_dict(orient="index")

    # Map current owner roster_id -> display_name
    owner_of_pid: dict[str, str] = {}
    for t in snapshot.teams.values():
        for pid in t.players:
            owner_of_pid[pid] = t.display_name

    # Build drafted table
    draft_rows: list[dict[str, Any]] = []
    drafted_pids: set[str] = set()
    drafted_keys: set[str] = set()

    for pk_item in sorted(draft_picks, key=lambda x: int(x.get("pick_no", 9999))):
        pid = str(pk_item.get("player_id") or "")
        if not pid:
            continue
        drafted_pids.add(pid)
        meta = pk_item.get("metadata") or {}
        info = snapshot.players_db.get(pid)
        full_name = (
            info.full_name
            if info
            else f"{meta.get('first_name', '')} {meta.get('last_name', '')}".strip() or pid
        )
        pkey = info.player_key if info else normalize_name(full_name)
        drafted_keys.add(pkey)

        team_abbr = (info.team if info and info.team else str(meta.get("team") or ""))
        positions = "/".join(info.fantasy_positions) if info else str(meta.get("position") or "UTIL")
        inj = info.injury_status if info else (meta.get("injury_status") or None)

        rid = int(pk_item.get("roster_id") or 0)
        drafted_by = snapshot.teams[rid].display_name if rid in snapshot.teams else f"Team {rid}"
        pick_no = int(pk_item.get("pick_no") or 0)
        rnd = int(pk_item.get("round") or 0)

        adp_info = adp_map.get(pid, {})
        adp_std = adp_info.get("adp_std")
        pre_proj = adp_info.get("preseason_proj_fpts")

        perf = perf_by_key.get(pkey, {})
        gp = int(perf.get("games_played", 0) or 0)
        wks = int(perf.get("weeks_played", 0) or 0)
        avg_fpts = float(perf.get("avg_fpts", 0.0) or 0.0)
        wk_avg = float(perf.get("weekly_lockin_avg", 0.0) or 0.0)
        tot_li = float(perf.get("total_lockin_fpts", 0.0) or 0.0)
        act_rank_li = perf.get("actual_rank_lockin")
        act_rank_pg = perf.get("actual_rank_pg")

        draft_rows.append(
            {
                "pick_no": pick_no,
                "round": rnd,
                "drafted_by_id": rid,
                "drafted_by": drafted_by,
                "current_owner": owner_of_pid.get(pid, "Waivers"),
                "player_id": pid,
                "player_name": full_name,
                "player_key": pkey,
                "team": team_abbr,
                "positions": positions,
                "injury_status": inj or "Healthy",
                "adp_std": float(adp_std) if adp_std is not None else np.nan,
                "preseason_proj_fpts": float(pre_proj) if pre_proj is not None else np.nan,
                "games_played": gp,
                "weeks_played": wks,
                "avg_fpts": round(avg_fpts, 2),
                "weekly_lockin_avg": round(wk_avg, 2),
                "total_lockin_fpts": round(tot_li, 1),
                "actual_rank_lockin": float(act_rank_li) if pd.notna(act_rank_li) else np.nan,
                "actual_rank_pg": float(act_rank_pg) if pd.notna(act_rank_pg) else np.nan,
            }
        )

    picks_df = pd.DataFrame(draft_rows)
    if len(picks_df) == 0:
        return {
            "picks_df": picks_df,
            "team_grades_df": pd.DataFrame(),
            "undrafted_df": pd.DataFrame(),
            "round_summary_df": pd.DataFrame(),
            "summary": {},
        }

    # Fit smooth non-increasing expected value curves over Pick #
    x_picks = picks_df["pick_no"].to_numpy(dtype=float)
    y_tot = picks_df["total_lockin_fpts"].to_numpy(dtype=float)
    y_wk = picks_df["weekly_lockin_avg"].to_numpy(dtype=float)

    iso_tot = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(x_picks, y_tot)
    iso_wk = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(x_picks, y_wk)

    picks_df["expected_total_lockin"] = np.round(iso_tot.predict(x_picks), 1)
    picks_df["expected_weekly_lockin"] = np.round(iso_wk.predict(x_picks), 2)

    picks_df["draft_vs_adp"] = np.round(picks_df["adp_std"] - picks_df["pick_no"], 1)
    picks_df["fpts_vs_proj"] = np.round(picks_df["avg_fpts"] - picks_df["preseason_proj_fpts"], 2)
    # Fill unranked/0-GP players with max pick + 20 for rank_vs_pick comparison
    fallback_rank = float(len(picks_df) + 25)
    eff_rank = picks_df["actual_rank_lockin"].fillna(fallback_rank)
    picks_df["rank_vs_pick"] = np.round(picks_df["pick_no"] - eff_rank, 1)
    picks_df["rank_vs_adp"] = np.round(picks_df["adp_std"] - eff_rank, 1)

    picks_df["surplus_weekly_fpts"] = np.where(
        picks_df["games_played"] > 0,
        np.round(picks_df["weekly_lockin_avg"] - picks_df["expected_weekly_lockin"], 2),
        0.0,
    )
    picks_df["surplus_total_fpts"] = np.round(
        picks_df["total_lockin_fpts"] - picks_df["expected_total_lockin"], 1
    )
    picks_df["verdict"] = [
        _verdict(float(s), float(r))
        for s, r in zip(picks_df["surplus_total_fpts"], picks_df["rank_vs_pick"])
    ]

    # Team Draft Grades
    raw_team_rows: list[dict[str, Any]] = []
    for manager, grp in picks_df.groupby("drafted_by", sort=False):
        best_row = grp.loc[grp["surplus_total_fpts"].idxmax()]
        worst_row = grp.loc[grp["surplus_total_fpts"].idxmin()]
        tot_surp = float(grp["surplus_total_fpts"].sum())
        avg_wk_surp = float(grp["surplus_weekly_fpts"].mean())
        hit_rate = float((grp["surplus_total_fpts"] >= 0.0).mean() * 100.0)
        still_rostered = float((grp["current_owner"] != "Waivers").mean() * 100.0)
        kept_self = float((grp["current_owner"] == manager).mean() * 100.0)
        raw_team_rows.append(
            {
                "manager": manager,
                "picks": int(len(grp)),
                "total_lockin_fpts": round(float(grp["total_lockin_fpts"].sum()), 1),
                "expected_total_fpts": round(float(grp["expected_total_lockin"].sum()), 1),
                "total_surplus_fpts": round(tot_surp, 1),
                "avg_weekly_surplus": round(avg_wk_surp, 2),
                "avg_rank_vs_pick": round(float(grp["rank_vs_pick"].mean()), 1),
                "hit_rate_pct": round(hit_rate, 1),
                "still_rostered_pct": round(still_rostered, 1),
                "kept_by_drafter_pct": round(kept_self, 1),
                "best_steal": f"{best_row['player_name']} (#{int(best_row['pick_no'])}, {best_row['surplus_total_fpts']:+.1f})",
                "biggest_bust": f"{worst_row['player_name']} (#{int(worst_row['pick_no'])}, {worst_row['surplus_total_fpts']:+.1f})",
            }
        )

    team_grades_df = pd.DataFrame(raw_team_rows)
    if len(team_grades_df) > 1:
        mu_s = float(team_grades_df["total_surplus_fpts"].mean())
        sd_s = max(1e-6, float(team_grades_df["total_surplus_fpts"].std(ddof=0)))
        team_grades_df["grade"] = [
            _letter_grade((v - mu_s) / sd_s) for v in team_grades_df["total_surplus_fpts"]
        ]
    else:
        team_grades_df["grade"] = "B"

    team_grades_df = team_grades_df.sort_values("total_surplus_fpts", ascending=False).reset_index(drop=True)
    team_grades_df.insert(0, "draft_rank", range(1, len(team_grades_df) + 1))

    # Undrafted Breakouts
    pid_by_key = {
        info.player_key: info.player_id
        for info in snapshot.players_db.values()
        if info.status == "ACT"
    }
    undrafted_rows: list[dict[str, Any]] = []
    if len(perf_df) > 0:
        un_df = perf_df[~perf_df["player_key"].isin(drafted_keys)].sort_values(
            "total_lockin_fpts", ascending=False
        )
        for r in un_df.head(30).itertuples(index=False):
            pid = pid_by_key.get(r.player_key, "")
            adp_val = adp_map.get(pid, {}).get("adp_std") if pid else None
            undrafted_rows.append(
                {
                    "player_name": r.player_name_hist,
                    "team": r.team_hist,
                    "current_owner": owner_of_pid.get(pid, "Waivers") if pid else "Waivers",
                    "games_played": int(r.games_played),
                    "avg_fpts": round(float(r.avg_fpts), 2),
                    "weekly_lockin_avg": round(float(r.weekly_lockin_avg), 2),
                    "total_lockin_fpts": round(float(r.total_lockin_fpts), 1),
                    "actual_rank_lockin": int(r.actual_rank_lockin) if pd.notna(r.actual_rank_lockin) else None,
                    "adp_std": float(adp_val) if adp_val is not None else np.nan,
                }
            )
    undrafted_df = pd.DataFrame(undrafted_rows)

    # Round-by-Round Summary
    round_summary_df = (
        picks_df.groupby("round", as_index=False)
        .agg(
            picks=("pick_no", "count"),
            avg_weekly_lockin=("weekly_lockin_avg", "mean"),
            avg_total_lockin=("total_lockin_fpts", "mean"),
            expected_total=("expected_total_lockin", "mean"),
            hit_rate_pct=("surplus_total_fpts", lambda s: float((s >= 0.0).mean() * 100.0)),
        )
    )
    round_summary_df["avg_weekly_lockin"] = round_summary_df["avg_weekly_lockin"].round(2)
    round_summary_df["avg_total_lockin"] = round_summary_df["avg_total_lockin"].round(1)
    round_summary_df["expected_total"] = round_summary_df["expected_total"].round(1)
    round_summary_df["hit_rate_pct"] = round_summary_df["hit_rate_pct"].round(1)

    steals = picks_df.sort_values("surplus_total_fpts", ascending=False).head(5)
    busts = picks_df.sort_values("surplus_total_fpts", ascending=True).head(5)

    summary = {
        "total_picks": int(len(picks_df)),
        "top_steals": steals[
            ["pick_no", "player_name", "team", "drafted_by", "adp_std", "total_lockin_fpts", "surplus_total_fpts", "actual_rank_lockin"]
        ].to_dict(orient="records"),
        "biggest_busts": busts[
            ["pick_no", "player_name", "team", "drafted_by", "adp_std", "total_lockin_fpts", "surplus_total_fpts", "actual_rank_lockin"]
        ].to_dict(orient="records"),
    }

    return {
        "picks_df": picks_df,
        "team_grades_df": team_grades_df,
        "undrafted_df": undrafted_df,
        "round_summary_df": round_summary_df,
        "summary": summary,
    }
