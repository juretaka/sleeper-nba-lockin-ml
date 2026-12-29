"""3-Lens Draft & ADP Analyzer: Healthy Talent, Injury Drag, and Replacement-Adjusted WAR."""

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


def _cause_verdict(
    combined_surplus: float,
    healthy_surplus_wk: float | None,
    availability_pct: float,
    weeks_played: int,
) -> str:
    if weeks_played == 0 or availability_pct < 60.0:
        if healthy_surplus_wk is not None and np.isfinite(healthy_surplus_wk) and healthy_surplus_wk >= 2.0:
            return "Injured (Elite When Healthy)"
        return "Injured / Missed Time"
    if combined_surplus >= 35.0:
        return "League-Winner"
    if combined_surplus >= 12.0:
        return "Steal"
    if combined_surplus <= -35.0:
        return "Performance Bust"
    if combined_surplus <= -12.0:
        return "Healthy Slumper"
    return "Fair Value"


def analyze_draft(
    snapshot: LeagueSnapshot,
    history_df: pd.DataFrame,
    draft_picks: list[dict[str, Any]],
    adp_map: Mapping[str, dict[str, Any]],
    scoring: Mapping[str, float] | None = None,
    replacement_weekly_ev: float | None = None,
) -> dict[str, Any]:
    """Evaluate draft picks under 3 lenses: Healthy Talent, Injury Drag, and Combined WAR."""
    sc = scoring or snapshot.scoring_settings
    hist = history_df.copy()
    hist["game_date"] = pd.to_datetime(hist["game_date"])
    if "season" in hist.columns and len(hist) > 0:
        latest_season = int(hist["season"].max())
        hist = hist[hist["season"] == latest_season].copy()

    rostered_keys = {
        snapshot.players_db[pid].player_key
        for pid in snapshot.rostered_ids
        if pid in snapshot.players_db
    }

    if len(hist) > 0:
        if "player_key" not in hist.columns:
            hist["player_key"] = hist["player_name"].astype(str).map(normalize_name)
        hist["fpts"] = calc_fpts_vec(hist, scoring=sc)
        hist["week_id"] = hist["game_date"].dt.to_period("W-SUN")

        weekly_bests = (
            hist.groupby(["player_key", "week_id"], as_index=False)["fpts"]
            .max()
            .rename(columns={"fpts": "wk_best"})
        )
        league_weeks = max(1, int(weekly_bests["week_id"].nunique()))

        wk_agg = weekly_bests.groupby("player_key", as_index=False).agg(
            weeks_played=("week_id", "count"),
            weekly_lockin_avg=("wk_best", "mean"),
            total_lockin_fpts=("wk_best", "sum"),
        )
        pg_agg = hist.groupby("player_key", as_index=False).agg(
            player_name_hist=("player_name", "last"),
            team_hist=("team", "last"),
            games_played=("fpts", "count"),
            avg_fpts=("fpts", "mean"),
            std_fpts=("fpts", "std"),
        )
        perf_df = pg_agg.merge(wk_agg, on="player_key", how="left")
        perf_df["std_fpts"] = perf_df["std_fpts"].fillna(0.0)
    else:
        league_weeks = 1
        weekly_bests = pd.DataFrame(columns=["player_key", "week_id", "wk_best"])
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

    # Replacement-level Lock-In weekly score (top-15 unrostered active players)
    if replacement_weekly_ev is not None:
        rep_ev = float(replacement_weekly_ev)
    elif len(perf_df) > 0:
        fa_perf = perf_df[
            (~perf_df["player_key"].isin(rostered_keys))
            & (perf_df["weeks_played"] >= max(2, league_weeks // 2))
        ].sort_values("weekly_lockin_avg", ascending=False)
        rep_ev = float(fa_perf["weekly_lockin_avg"].head(15).mean()) if len(fa_perf) > 0 else 18.5
    else:
        rep_ev = 18.5
    rep_ev = round(rep_ev, 2)

    # Compute per-player Lock-In WAR (sum of max(0, wk_best - R))
    if len(weekly_bests) > 0:
        weekly_bests["war_wk"] = np.maximum(0.0, weekly_bests["wk_best"] - rep_ev)
        war_map = weekly_bests.groupby("player_key")["war_wk"].sum().to_dict()
    else:
        war_map = {}

    perf_df["lockin_war"] = perf_df["player_key"].map(lambda k: float(war_map.get(k, 0.0)))
    if len(perf_df) > 0:
        perf_missed = np.maximum(0, league_weeks - perf_df["weeks_played"].fillna(0).to_numpy(dtype=float))
        perf_df["effective_total_fpts"] = perf_df["total_lockin_fpts"].fillna(0.0).to_numpy(dtype=float) + perf_missed * rep_ev
    else:
        perf_df["effective_total_fpts"] = pd.Series(dtype=float)

    perf_df["actual_rank_lockin"] = np.nan
    perf_df["actual_rank_healthy"] = np.nan
    perf_df["actual_rank_combined"] = np.nan
    elig_li = perf_df["games_played"] >= 3
    if elig_li.any():
        perf_df.loc[elig_li, "actual_rank_lockin"] = perf_df.loc[elig_li, "total_lockin_fpts"].rank(
            ascending=False, method="min"
        )
        perf_df.loc[elig_li, "actual_rank_healthy"] = perf_df.loc[elig_li, "weekly_lockin_avg"].rank(
            ascending=False, method="min"
        )
        perf_df.loc[elig_li, "actual_rank_combined"] = perf_df.loc[elig_li, "effective_total_fpts"].rank(
            ascending=False, method="min"
        )

    perf_df["actual_rank_pg"] = np.nan
    elig_pg = perf_df["games_played"] >= 5
    if elig_pg.any():
        perf_df.loc[elig_pg, "actual_rank_pg"] = perf_df.loc[elig_pg, "avg_fpts"].rank(
            ascending=False, method="min"
        )

    perf_by_key = perf_df.set_index("player_key").to_dict(orient="index")

    owner_of_pid: dict[str, str] = {}
    for t in snapshot.teams.values():
        for pid in t.players:
            owner_of_pid[pid] = t.display_name

    draft_rows: list[dict[str, Any]] = []
    drafted_keys: set[str] = set()

    for pk_item in sorted(draft_picks, key=lambda x: int(x.get("pick_no", 9999))):
        pid = str(pk_item.get("player_id") or "")
        if not pid:
            continue
        meta = pk_item.get("metadata") or {}
        info = snapshot.players_db.get(pid)
        full_name = (
            info.full_name
            if info
            else f"{meta.get('first_name', '')} {meta.get('last_name', '')}".strip() or pid
        )
        pkey = info.player_key if info else normalize_name(full_name)
        drafted_keys.add(pkey)

        team_abbr = info.team if info and info.team else str(meta.get("team") or "")
        positions = "/".join(info.fantasy_positions) if info else str(meta.get("position") or "UTIL")
        inj = info.injury_status if info else (meta.get("injury_status") or None)

        rid = int(pk_item.get("roster_id") or 0)
        drafted_by = snapshot.teams[rid].display_name if rid in snapshot.teams else f"Team {rid}"
        pick_no = int(pk_item.get("pick_no") or 0)
        rnd = int(pk_item.get("round") or 0)
        n_teams = max(1, int(snapshot.num_teams or 10))
        pick_in_round = ((pick_no - 1) % n_teams) + 1 if pick_no > 0 else 0
        round_pick = f"{rnd}.{pick_in_round}" if rnd > 0 and pick_in_round > 0 else ""

        adp_info = adp_map.get(pid, {})
        adp_std = adp_info.get("adp_std")
        pre_proj = adp_info.get("preseason_proj_fpts")

        perf = perf_by_key.get(pkey, {})
        gp = int(perf.get("games_played", 0) or 0)
        wks = int(perf.get("weeks_played", 0) or 0)
        avg_fpts = float(perf.get("avg_fpts", 0.0) or 0.0)
        wk_avg = float(perf.get("weekly_lockin_avg", 0.0) or 0.0)
        tot_li = float(perf.get("total_lockin_fpts", 0.0) or 0.0)
        war_val = float(perf.get("lockin_war", 0.0) or 0.0)
        act_rank_li = perf.get("actual_rank_lockin")
        act_rank_hlth = perf.get("actual_rank_healthy")
        act_rank_comb = perf.get("actual_rank_combined")
        act_rank_pg = perf.get("actual_rank_pg")

        missed_wks = max(0, league_weeks - wks)
        avail_pct = round(100.0 * wks / league_weeks, 1)
        eff_total = round(tot_li + missed_wks * rep_ev, 1)

        draft_rows.append(
            {
                "pick_no": pick_no,
                "round": rnd,
                "pick_in_round": pick_in_round,
                "round_pick": round_pick,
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
                "missed_weeks": missed_wks,
                "availability_pct": avail_pct,
                "avg_fpts": round(avg_fpts, 2),
                "healthy_weekly_avg": round(wk_avg, 2) if gp > 0 else np.nan,
                "weekly_lockin_avg": round(wk_avg, 2),
                "total_lockin_fpts": round(tot_li, 1),
                "effective_total_fpts": eff_total,
                "lockin_war": round(war_val, 1),
                "actual_rank_combined": float(act_rank_comb) if pd.notna(act_rank_comb) else np.nan,
                "actual_rank_lockin": float(act_rank_li) if pd.notna(act_rank_li) else np.nan,
                "actual_rank_healthy": float(act_rank_hlth) if pd.notna(act_rank_hlth) else np.nan,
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

    x_picks = picks_df["pick_no"].to_numpy(dtype=float)

    # Lens 1: Healthy Expected Curve (fit on picks with >= 3 weeks played, or fallback all)
    active_mask = picks_df["weeks_played"].to_numpy() >= min(3, league_weeks)
    if int(np.sum(active_mask)) >= 10:
        iso_healthy = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(
            x_picks[active_mask],
            picks_df.loc[active_mask, "weekly_lockin_avg"].to_numpy(dtype=float),
        )
    else:
        iso_healthy = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(
            x_picks, picks_df["weekly_lockin_avg"].to_numpy(dtype=float)
        )
    picks_df["expected_healthy_weekly"] = np.round(iso_healthy.predict(x_picks), 2)
    picks_df["expected_weekly_lockin"] = picks_df["expected_healthy_weekly"]
    picks_df["healthy_surplus_wk"] = np.where(
        picks_df["games_played"] > 0,
        np.round(picks_df["weekly_lockin_avg"] - picks_df["expected_healthy_weekly"], 2),
        np.nan,
    )

    # Lens 2: Injury Drag (missed weeks x opportunity cost above replacement R)
    picks_df["injury_drag_fpts"] = np.round(
        -picks_df["missed_weeks"] * np.maximum(0.0, picks_df["expected_healthy_weekly"] - rep_ev),
        1,
    )

    # Lens 3: Combined Replacement-Adjusted Value Curve & Raw Total Curve
    iso_eff = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(
        x_picks, picks_df["effective_total_fpts"].to_numpy(dtype=float)
    )
    iso_raw = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(
        x_picks, picks_df["total_lockin_fpts"].to_numpy(dtype=float)
    )
    picks_df["expected_effective_total"] = np.round(iso_eff.predict(x_picks), 1)
    picks_df["expected_total_lockin"] = np.round(iso_raw.predict(x_picks), 1)

    picks_df["combined_surplus_fpts"] = np.round(
        picks_df["effective_total_fpts"] - picks_df["expected_effective_total"], 1
    )
    picks_df["raw_total_surplus_fpts"] = np.round(
        picks_df["total_lockin_fpts"] - picks_df["expected_total_lockin"], 1
    )
    # Primary surplus_total_fpts uses Combined Replacement-Adjusted WAR surplus
    picks_df["surplus_total_fpts"] = picks_df["combined_surplus_fpts"]
    picks_df["surplus_weekly_fpts"] = picks_df["healthy_surplus_wk"].fillna(0.0)

    picks_df["draft_vs_adp"] = np.round(picks_df["adp_std"] - picks_df["pick_no"], 1)
    picks_df["fpts_vs_proj"] = np.round(picks_df["avg_fpts"] - picks_df["preseason_proj_fpts"], 2)

    fallback_rank = float(len(picks_df) + 25)
    eff_rank_comb = picks_df["actual_rank_combined"].fillna(fallback_rank)
    eff_rank_hlth = picks_df["actual_rank_healthy"].fillna(fallback_rank)
    eff_rank_raw = picks_df["actual_rank_lockin"].fillna(fallback_rank)

    picks_df["rank_vs_pick_combined"] = np.round(picks_df["pick_no"] - eff_rank_comb, 1)
    picks_df["rank_vs_pick_healthy"] = np.round(picks_df["pick_no"] - eff_rank_hlth, 1)
    picks_df["rank_vs_pick_raw"] = np.round(picks_df["pick_no"] - eff_rank_raw, 1)

    picks_df["rank_vs_adp_combined"] = np.round(picks_df["adp_std"] - eff_rank_comb, 1)
    picks_df["rank_vs_adp_healthy"] = np.round(picks_df["adp_std"] - eff_rank_hlth, 1)
    picks_df["rank_vs_adp_raw"] = np.round(picks_df["adp_std"] - eff_rank_raw, 1)

    picks_df["rank_vs_pick"] = picks_df["rank_vs_pick_combined"]
    picks_df["rank_vs_adp"] = picks_df["rank_vs_adp_combined"]

    picks_df["verdict"] = [
        _cause_verdict(float(c), float(h) if pd.notna(h) else None, float(a), int(w))
        for c, h, a, w in zip(
            picks_df["combined_surplus_fpts"],
            picks_df["healthy_surplus_wk"],
            picks_df["availability_pct"],
            picks_df["weeks_played"],
        )
    ]

    # Team Draft Report Cards (both Combined Grade & Healthy Talent Grade)
    raw_team_rows: list[dict[str, Any]] = []
    for manager, grp in picks_df.groupby("drafted_by", sort=False):
        best_row = grp.loc[grp["combined_surplus_fpts"].idxmax()]
        worst_row = grp.loc[grp["combined_surplus_fpts"].idxmin()]
        hlth_grp = grp.dropna(subset=["healthy_surplus_wk"])
        best_hlth_row = hlth_grp.loc[hlth_grp["healthy_surplus_wk"].idxmax()] if len(hlth_grp) > 0 else best_row

        comb_surp = float(grp["combined_surplus_fpts"].sum())
        raw_surp = float(grp["raw_total_surplus_fpts"].sum())
        hlth_wk_avg = float(hlth_grp["healthy_surplus_wk"].mean()) if len(hlth_grp) > 0 else 0.0
        inj_drag = float(grp["injury_drag_fpts"].sum())
        avg_avail = float(grp["availability_pct"].mean())
        tot_war = float(grp["lockin_war"].sum())
        hit_rate = float((grp["combined_surplus_fpts"] >= 0.0).mean() * 100.0)
        still_rostered = float((grp["current_owner"] != "Waivers").mean() * 100.0)

        raw_team_rows.append(
            {
                "manager": manager,
                "picks": int(len(grp)),
                "combined_surplus_fpts": round(comb_surp, 1),
                "total_surplus_fpts": round(comb_surp, 1),
                "raw_surplus_fpts": round(raw_surp, 1),
                "healthy_surplus_wk_avg": round(hlth_wk_avg, 2),
                "avg_availability_pct": round(avg_avail, 1),
                "total_injury_drag_fpts": round(inj_drag, 1),
                "total_lockin_war": round(tot_war, 1),
                "avg_rank_vs_pick": round(float(grp["rank_vs_pick"].mean()), 1),
                "hit_rate_pct": round(hit_rate, 1),
                "still_rostered_pct": round(still_rostered, 1),
                "best_steal": f"{best_row['player_name']} (#{int(best_row['pick_no'])}, {best_row['combined_surplus_fpts']:+.1f})",
                "biggest_bust": f"{worst_row['player_name']} (#{int(worst_row['pick_no'])}, {worst_row['combined_surplus_fpts']:+.1f})",
                "healthiest_hit": f"{best_hlth_row['player_name']} (#{int(best_hlth_row['pick_no'])}, {best_hlth_row['healthy_surplus_wk']:+.1f}/wk)"
                if pd.notna(best_hlth_row["healthy_surplus_wk"])
                else "-",
            }
        )

    team_grades_df = pd.DataFrame(raw_team_rows)
    if len(team_grades_df) > 1:
        mu_c = float(team_grades_df["combined_surplus_fpts"].mean())
        sd_c = max(1e-6, float(team_grades_df["combined_surplus_fpts"].std(ddof=0)))
        team_grades_df["grade"] = [
            _letter_grade((v - mu_c) / sd_c) for v in team_grades_df["combined_surplus_fpts"]
        ]
        mu_h = float(team_grades_df["healthy_surplus_wk_avg"].mean())
        sd_h = max(1e-6, float(team_grades_df["healthy_surplus_wk_avg"].std(ddof=0)))
        team_grades_df["healthy_grade"] = [
            _letter_grade((v - mu_h) / sd_h) for v in team_grades_df["healthy_surplus_wk_avg"]
        ]
    else:
        team_grades_df["grade"] = "B"
        team_grades_df["healthy_grade"] = "B"

    team_grades_df = team_grades_df.sort_values("combined_surplus_fpts", ascending=False).reset_index(drop=True)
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
                    "player_id": pid,
                    "player_name": r.player_name_hist,
                    "team": r.team_hist,
                    "current_owner": owner_of_pid.get(pid, "Waivers") if pid else "Waivers",
                    "games_played": int(r.games_played),
                    "weeks_played": int(r.weeks_played),
                    "avg_fpts": round(float(r.avg_fpts), 2),
                    "weekly_lockin_avg": round(float(r.weekly_lockin_avg), 2),
                    "total_lockin_fpts": round(float(r.total_lockin_fpts), 1),
                    "lockin_war": round(float(r.lockin_war), 1),
                    "actual_rank_lockin": int(r.actual_rank_lockin) if pd.notna(r.actual_rank_lockin) else None,
                    "adp_std": float(adp_val) if adp_val is not None else np.nan,
                }
            )
    undrafted_df = pd.DataFrame(undrafted_rows)

    round_summary_df = (
        picks_df.groupby("round", as_index=False)
        .agg(
            picks=("pick_no", "count"),
            avg_availability_pct=("availability_pct", "mean"),
            avg_healthy_weekly=("healthy_weekly_avg", "mean"),
            avg_effective_total=("effective_total_fpts", "mean"),
            expected_effective_total=("expected_effective_total", "mean"),
            hit_rate_pct=("combined_surplus_fpts", lambda s: float((s >= 0.0).mean() * 100.0)),
        )
    )
    for c in ("avg_availability_pct", "avg_effective_total", "expected_effective_total", "hit_rate_pct"):
        round_summary_df[c] = round_summary_df[c].round(1)
    round_summary_df["avg_healthy_weekly"] = round_summary_df["avg_healthy_weekly"].round(2)

    steals = picks_df.sort_values("combined_surplus_fpts", ascending=False).head(5)
    busts = picks_df.sort_values("combined_surplus_fpts", ascending=True).head(5)
    hlth_steals = picks_df.dropna(subset=["healthy_surplus_wk"]).sort_values("healthy_surplus_wk", ascending=False).head(5)

    cols_out = [
        "pick_no", "player_name", "team", "drafted_by", "adp_std",
        "availability_pct", "healthy_weekly_avg", "healthy_surplus_wk",
        "total_lockin_fpts", "combined_surplus_fpts", "surplus_total_fpts", "verdict",
    ]
    summary = {
        "total_picks": int(len(picks_df)),
        "league_weeks": league_weeks,
        "replacement_weekly_ev": rep_ev,
        "top_steals": steals[cols_out].to_dict(orient="records"),
        "biggest_busts": busts[cols_out].to_dict(orient="records"),
        "top_healthy_steals": hlth_steals[cols_out].to_dict(orient="records"),
    }

    return {
        "picks_df": picks_df,
        "team_grades_df": team_grades_df,
        "undrafted_df": undrafted_df,
        "round_summary_df": round_summary_df,
        "summary": summary,
    }
