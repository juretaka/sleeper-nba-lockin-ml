"""Team Analysis & Per-Game Weekly Expectation Guide engine."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from sleeper_lockin.data.sleeper import LeagueSnapshot, TeamState
from sleeper_lockin.engine.lockin_dp import (
    PlayerWeekPlan,
    _p_play_from_injury,
    _pos_bucket_from_sleeper,
    solve_ev_dp,
)


def _classify_posture(win_prob: float | None, margin: float | None) -> dict[str, str]:
    if win_prob is None:
        return {
            "label": "Bye / Solo Week — Maximize Pure EV",
            "tone": "neutral",
            "advice": "No head-to-head opponent paired. Follow pure EV-optimal Lock-In cutoffs.",
        }
    if win_prob >= 0.70:
        return {
            "label": "Protect the Floor (Heavy Favorite)",
            "tone": "favorable",
            "advice": (
                f"You lead by {margin:+.1f} projected pts ({win_prob*100:.1f}% win odds). "
                "Your Win%-optimal cutoffs drop below pure EV—lock solid above-average scores early to remove variance and deny your opponent a miracle comeback."
            ),
        }
    if win_prob >= 0.55:
        return {
            "label": "Slight Favorite — Balanced Lock Discipline",
            "tone": "favorable",
            "advice": (
                f"Projected edge of {margin:+.1f} pts ({win_prob*100:.1f}% win odds). "
                "Lock clear beats against Win%-optimal cutoffs and avoid unnecessary Sunday coin flips."
            ),
        }
    if win_prob >= 0.45:
        return {
            "label": "Coin Flip — Pure EV + Matchup Leverage",
            "tone": "even",
            "advice": (
                f"Tight matchup ({win_prob*100:.1f}% win odds, margin {margin:+.1f}). "
                "Stick closely to EV-optimal cutoffs early and watch high-leverage Saturday/Sunday slates."
            ),
        }
    return {
        "label": "Chase Ceiling (Underdog Mode)",
        "tone": "underdog",
        "advice": (
            f"Trailing by {margin:+.1f} projected pts ({win_prob*100:.1f}% win odds). "
            "Raise your bar: pass mediocre scores when games remain and hunt 84th-percentile ceiling spikes."
        ),
    }


def _game_tags(g: dict[str, Any]) -> list[str]:
    tags: list[str] = []
    if "[Cup]" in str(g.get("label", "")):
        tags.append("NBA Cup")
    if float(g.get("dvpm", 1.0)) >= 1.05:
        tags.append("Smash DvP")
    elif float(g.get("dvpm", 1.0)) <= 0.94:
        tags.append("Tough DvP")
    if float(g.get("vegas_total", 226.0)) >= 230.0:
        tags.append("High O/U")
    elif float(g.get("vegas_total", 226.0)) <= 216.0:
        tags.append("Low O/U")
    if float(g.get("abs_spread", 0.0)) >= 9.5:
        tags.append("Blowout Risk")
    if float(g.get("vac", 0.0)) >= 0.35:
        tags.append("Usage Vacuum")
    return tags


def _team_bucket_metrics(
    team: TeamState,
    snapshot: LeagueSnapshot,
    ros_map: dict[str, dict[str, Any]],
) -> dict[str, float]:
    buckets: dict[str, list[float]] = {"G": [], "F": [], "C": []}
    all_evs: list[float] = []
    for pid in team.players:
        if pid in team.reserve:
            continue
        info = snapshot.players_db.get(pid)
        if not info:
            continue
        row = ros_map.get(pid)
        ev = float(row["weekly_lockin_ev"]) if row else 16.0
        all_evs.append(ev)
        pb = _pos_bucket_from_sleeper(info.fantasy_positions)
        buckets[pb].append(ev)

    all_evs.sort(reverse=True)
    for k in buckets:
        buckets[k].sort(reverse=True)

    top3_g = float(np.mean(buckets["G"][:3])) if buckets["G"] else 0.0
    top3_f = float(np.mean(buckets["F"][:3])) if buckets["F"] else 0.0
    top3_c = float(np.mean(buckets["C"][:2])) if buckets["C"] else 0.0
    star_top3 = float(sum(all_evs[:3]))
    total_top9 = max(1.0, float(sum(all_evs[:9])))
    bench_top3 = float(np.mean(all_evs[9:12])) if len(all_evs) > 9 else 0.0
    return {
        "G": top3_g,
        "F": top3_f,
        "C": top3_c,
        "star_share_pct": 100.0 * star_top3 / total_top9,
        "bench_avg_ev": bench_top3,
        "top9_ev": total_top9,
    }


def _player_gameplan_text(
    p: PlayerWeekPlan,
    dec: dict[str, Any] | None,
    game_rows: list[dict[str, Any]],
) -> str:
    if p.status in {"LOCKED_EARLIER", "LOCKED_USER", "FINAL"}:
        return f"Locked in at {p.sleeper_score:.1f} FPTS. Slot is banked for the week."
    if p.status == "OUT":
        return f"Currently marked {p.injury_status or 'Out'} with 0.0 banked; keep on bench/IR unless cleared."
    if not game_rows:
        return "No remaining scheduled games this week."

    g0 = game_rows[0]
    if p.status == "PLAYED_OPEN" and dec is not None:
        ev_cut = float(dec["ev_cutoff"])
        win_cut = float(dec["win_opt_cutoff"]) if dec["win_opt_cutoff"] is not None else ev_cut
        delta = dec["win_prob_delta"]
        d_txt = f"{delta*100:+.1f}% Win%" if delta is not None else ""
        if dec["recommendation"] == "LOCK":
            return (
                f"LOCK {p.sleeper_score:.1f} ({d_txt}). Next up: {g0['label']} projects {g0['pred']:.1f} "
                f"(range {g0['q16']:.1f}–{g0['q84']:.1f}); locking beats your Win%-optimal bar of {win_cut:.1f}."
            )
        return (
            f"PASS {p.sleeper_score:.1f} ({d_txt}). Target {win_cut:.1f}+ (EV bar {ev_cut:.1f}) in "
            f"{g0['label']} (proj {g0['pred']:.1f}, ceiling {g0['q84']:.1f})."
        )

    if len(game_rows) == 1:
        return (
            f"1 game remaining: {g0['label']} projects {g0['pred']:.1f} "
            f"(floor {g0['q16']:.1f}, ceiling {g0['q84']:.1f}, {g0['pred_min']:.0f} min)."
        )
    best_g = max(game_rows, key=lambda x: x["q84"])
    return (
        f"{len(game_rows)} games left starting {g0['label']} (proj {g0['pred']:.1f}, cut >= {g0['cutoff']}). "
        f"Top ceiling spot: {best_g['label']} (84th pct {best_g['q84']:.1f})."
    )


def build_weekly_team_guide(
    snapshot: LeagueSnapshot,
    matchup: dict[str, Any],
    ros_df: pd.DataFrame | None = None,
    rankings_df: pd.DataFrame | None = None,
    week_schedule_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Build full team profile, per-game DP expectations, daily slate, and opponent watch."""
    my_res = matchup["my"]
    opp_res = matchup.get("opp")
    my_team: TeamState = my_res["team"]
    opp_team: TeamState | None = opp_res["team"] if opp_res else None
    win_prob: float | None = matchup.get("win_prob")
    margin: float | None = matchup.get("margin_mean")
    decisions_by_pid = {d["player_id"]: d for d in matchup.get("decisions", [])}

    posture = _classify_posture(win_prob, margin)

    # Team positional profile vs league average
    ros_map = ros_df.set_index("player_id").to_dict(orient="index") if ros_df is not None and len(ros_df) > 0 else {}
    all_metrics = [_team_bucket_metrics(t, snapshot, ros_map) for t in snapshot.teams.values()]
    my_metrics = _team_bucket_metrics(my_team, snapshot, ros_map)

    lg_g = float(np.mean([m["G"] for m in all_metrics])) if all_metrics else 0.0
    lg_f = float(np.mean([m["F"] for m in all_metrics])) if all_metrics else 0.0
    lg_c = float(np.mean([m["C"] for m in all_metrics])) if all_metrics else 0.0
    lg_bench = float(np.mean([m["bench_avg_ev"] for m in all_metrics])) if all_metrics else 0.0
    lg_star_share = float(np.mean([m["star_share_pct"] for m in all_metrics])) if all_metrics else 0.0

    pos_comparison = [
        {"group": "Guards (PG/SG)", "team_ev": round(my_metrics["G"], 1), "league_avg_ev": round(lg_g, 1), "diff": round(my_metrics["G"] - lg_g, 1)},
        {"group": "Forwards (SF/PF)", "team_ev": round(my_metrics["F"], 1), "league_avg_ev": round(lg_f, 1), "diff": round(my_metrics["F"] - lg_f, 1)},
        {"group": "Centers (C)", "team_ev": round(my_metrics["C"], 1), "league_avg_ev": round(lg_c, 1), "diff": round(my_metrics["C"] - lg_c, 1)},
        {"group": "Bench Depth", "team_ev": round(my_metrics["bench_avg_ev"], 1), "league_avg_ev": round(lg_bench, 1), "diff": round(my_metrics["bench_avg_ev"] - lg_bench, 1)},
    ]

    injured_names = [
        f"{my_res['plans'][pid].player_name} ({my_res['plans'][pid].injury_status})"
        for pid in my_team.players
        if pid in my_res["plans"] and my_res["plans"][pid].injury_status in {"Out", "IR", "OFS", "SUS", "DTD", "Doubtful", "Questionable"}
    ]

    strengths = [r["group"] + f" ({r['diff']:+.1f} vs lg)" for r in pos_comparison if r["diff"] >= 0.8]
    focus_areas = [r["group"] + f" ({r['diff']:+.1f} vs lg)" for r in pos_comparison if r["diff"] <= -0.8]

    my_rank_row = None
    if rankings_df is not None and len(rankings_df) > 0:
        sub_r = rankings_df[rankings_df["team"] == my_team.display_name]
        if len(sub_r) > 0:
            my_rank_row = sub_r.iloc[0].to_dict()

    # Player-by-player cards & per-game DP cutoffs
    starter_set = set(my_res["starter_ids"])
    status_priority = {"PLAYED_OPEN": 0, "UPCOMING": 1, "LOCKED_EARLIER": 2, "LOCKED_USER": 2, "FINAL": 3, "OUT": 4}
    ordered_pids = sorted(
        [pid for pid in my_res["plans"]],
        key=lambda pid: (
            0 if pid in starter_set else (2 if my_res["plans"][pid].slot == "IR" else 1),
            status_priority.get(my_res["plans"][pid].status, 5),
            -my_res["plans"][pid].ev_total,
        ),
    )

    rng = np.random.default_rng(2026)
    player_cards: list[dict[str, Any]] = []
    daily_map: dict[str, dict[str, list[dict[str, Any]]]] = {}

    my_open_starter_games = 0
    for pid in ordered_pids:
        p: PlayerWeekPlan = my_res["plans"][pid]
        dec = decisions_by_pid.get(pid)
        rem_g = p.remaining_games
        if pid in starter_set and p.status in {"PLAYED_OPEN", "UPCOMING"}:
            my_open_starter_games += len(rem_g)

        game_rows: list[dict[str, Any]] = []
        if rem_g:
            triples = [(g["mu"], g["down_sd"], g["up_sd"]) for g in rem_g]
            p_list = [float(g.get("p_play", _p_play_from_injury(p.injury_status))) for g in rem_g]
            b2b_list = [float(g.get("is_b2b", 0.0)) for g in rem_g]
            _, V_seq = solve_ev_dp(
                triples,
                p_list,
                n_sims=12_000,
                rng=rng,
                is_b2b_flags=b2b_list,
                early_exit_prob=float(getattr(p, "early_exit_rate", 0.025) or 0.025),
                injury_status=p.injury_status,
            )
            for idx_g, g in enumerate(rem_g):
                cutoff_val = round(float(V_seq[idx_g + 1]), 1) if idx_g < len(rem_g) - 1 else None
                cutoff_str = f">= {cutoff_val:.1f}" if cutoff_val is not None else "Final Game"
                tags = _game_tags(g)
                g_entry = {
                    "date": g["date"],
                    "label": g["label"],
                    "pred": round(float(g["mu"]), 1),
                    "q16": round(float(g["q16"]), 1),
                    "q84": round(float(g["q84"]), 1),
                    "pred_min": round(float(g["pred_minutes"]), 1),
                    "vegas_total": round(float(g["vegas_total"]), 1),
                    "implied_total": round(float(g["implied_team_total"]), 1),
                    "dvpm": round(float(g["dvpm"]), 2),
                    "cutoff": cutoff_str,
                    "cutoff_num": cutoff_val,
                    "tags": ", ".join(tags) if tags else "-",
                }
                game_rows.append(g_entry)
                daily_map.setdefault(g["date"], {"my": [], "opp": []})["my"].append(
                    {
                        "slot": p.slot,
                        "is_starter": pid in starter_set,
                        "player_name": p.player_name,
                        "team": p.team,
                        "status": p.status,
                        "current_score": round(p.sleeper_score, 1) if p.status == "PLAYED_OPEN" else None,
                        "matchup": g["label"],
                        "pred": g_entry["pred"],
                        "floor_ceil": f"{g_entry['q16']:.0f}–{g_entry['q84']:.0f}",
                        "q16": g_entry["q16"],
                        "q84": g_entry["q84"],
                        "pred_min": g_entry["pred_min"],
                        "vegas_total": g_entry["vegas_total"],
                        "dvpm": g_entry["dvpm"],
                        "cutoff": cutoff_str,
                        "tags": g_entry["tags"],
                    }
                )

        player_cards.append(
            {
                "player_id": pid,
                "player_name": p.player_name,
                "team": p.team,
                "slot": p.slot,
                "is_starter": pid in starter_set,
                "positions": "/".join(p.positions),
                "injury_status": p.injury_status or "Healthy",
                "status": p.status,
                "current_score": round(p.sleeper_score, 1),
                "ev_total": round(p.ev_total, 1),
                "recommendation": p.recommendation,
                "win_opt_cutoff": round(float(dec["win_opt_cutoff"]), 1) if (dec and dec.get("win_opt_cutoff") is not None) else None,
                "ev_cutoff": round(float(dec["ev_cutoff"]), 1) if dec else None,
                "win_prob_delta": dec.get("win_prob_delta") if dec else None,
                "gameplan": _player_gameplan_text(p, dec, game_rows),
                "games": game_rows,
            }
        )

    # Opponent remaining games & threat watch
    opp_threats: list[dict[str, Any]] = []
    opp_open_starter_games = 0
    if opp_res:
        for pid in opp_res["starter_ids"]:
            op: PlayerWeekPlan = opp_res["plans"][pid]
            if op.status in {"PLAYED_OPEN", "UPCOMING"} and op.remaining_games:
                opp_open_starter_games += len(op.remaining_games)
                max_ceil = max(float(g["q84"]) for g in op.remaining_games)
                opp_threats.append(
                    {
                        "slot": op.slot,
                        "player_name": op.player_name,
                        "team": op.team,
                        "status": op.status,
                        "current_score": round(op.sleeper_score, 1),
                        "ev_total": round(op.ev_total, 1),
                        "rem_games": len(op.remaining_games),
                        "max_ceiling": round(max_ceil, 1),
                        "next_game": op.remaining_games[0]["label"],
                        "next_pred": round(float(op.remaining_games[0]["mu"]), 1),
                    }
                )
                for g in op.remaining_games:
                    daily_map.setdefault(g["date"], {"my": [], "opp": []})["opp"].append(
                        {
                            "slot": op.slot,
                            "player_name": op.player_name,
                            "team": op.team,
                            "current_score": round(op.sleeper_score, 1) if op.status == "PLAYED_OPEN" else None,
                            "matchup": g["label"],
                            "pred": round(float(g["mu"]), 1),
                            "floor_ceil": f"{g['q16']:.0f}–{g['q84']:.0f}",
                            "q84": round(float(g["q84"]), 1),
                        }
                    )
        opp_threats.sort(key=lambda x: x["max_ceiling"], reverse=True)

    # Build ordered daily slate
    daily_slate: list[dict[str, Any]] = []
    for d_str in sorted(daily_map.keys()):
        day_obj = daily_map[d_str]
        my_g = sorted(day_obj["my"], key=lambda x: (0 if x["is_starter"] else 1, -x["pred"]))
        opp_g = sorted(day_obj["opp"], key=lambda x: -x["pred"])
        my_active_n = sum(1 for x in my_g if x["is_starter"] and x["status"] in {"PLAYED_OPEN", "UPCOMING"})
        swing = sum(x["pred"] for x in my_g if x["is_starter"]) + sum(x["pred"] for x in opp_g)
        lev = "High" if my_active_n >= 3 or swing >= 120.0 else ("Medium" if my_active_n >= 1 else "Low")
        dt_label = datetime.strptime(d_str, "%Y-%m-%d").strftime("%a %m/%d")
        daily_slate.append(
            {
                "date": d_str,
                "day_label": dt_label,
                "leverage": lev,
                "my_starter_count": sum(1 for x in my_g if x["is_starter"]),
                "opp_starter_count": len(opp_g),
                "my_games": my_g,
                "opp_games": opp_g,
            }
        )

    team_profile = {
        "team_name": my_team.display_name,
        "record": f"{my_team.wins}-{my_team.losses}" + (f"-{my_team.ties}" if my_team.ties else ""),
        "power_rank": int(my_rank_row["power_rank"]) if my_rank_row else None,
        "playoff_pct": float(my_rank_row["playoff_pct"]) if my_rank_row else None,
        "champ_pct": float(my_rank_row["champ_pct"]) if my_rank_row else None,
        "true_weekly_ev": round(my_metrics["top9_ev"], 1),
        "star_share_pct": round(my_metrics["star_share_pct"], 1),
        "league_star_share_pct": round(lg_star_share, 1),
        "bench_avg_ev": round(my_metrics["bench_avg_ev"], 1),
        "my_open_games": my_open_starter_games,
        "opp_open_games": opp_open_starter_games,
        "injured_players": injured_names,
        "strengths": strengths,
        "focus_areas": focus_areas,
        "pos_comparison": pos_comparison,
    }

    return {
        "week": snapshot.week,
        "league_name": snapshot.league_name,
        "my_team_name": my_team.display_name,
        "opp_team_name": opp_team.display_name if opp_team else None,
        "win_prob": win_prob,
        "margin_mean": margin,
        "my_proj": round(my_res["mean"], 1),
        "my_range": f"{my_res['p10']:.0f}–{my_res['p90']:.0f}",
        "opp_proj": round(opp_res["mean"], 1) if opp_res else None,
        "posture": posture,
        "team_profile": team_profile,
        "daily_slate": daily_slate,
        "player_cards": player_cards,
        "opp_threats": opp_threats,
    }


def render_weekly_gameplan_md(guide: dict[str, Any]) -> str:
    """Render a clean Markdown weekly team analysis & per-game expectation guide."""
    tp = guide["team_profile"]
    pos = guide["posture"]
    lines: list[str] = [
        f"# Week {guide['week']} Team Analysis & Per-Game Guide — {guide['my_team_name']}",
        f"*{guide['league_name']} | Record: {tp['record']}*",
        "",
        "## 1. Weekly Posture & Matchup Outlook",
        f"- **Strategy Mode:** **{pos['label']}**",
        f"- **Guidance:** {pos['advice']}",
        f"- **Matchup Projection:** **{guide['my_team_name']}** `{guide['my_proj']:.1f}` (10th–90th: `{guide['my_range']}`)"
        + (f" vs **{guide['opp_team_name']}** `{guide['opp_proj']:.1f}`" if guide["opp_team_name"] else ""),
        f"- **Remaining Open Starter Games:** `{tp['my_open_games']}` yours vs `{tp['opp_open_games']}` opponent",
        "",
        "## 2. Team Profile vs. League Average",
        f"- **Power Rank:** #{tp['power_rank'] or '-'} | **Playoff Odds:** {tp['playoff_pct'] or 0:.1f}% | **Title Odds:** {tp['champ_pct'] or 0:.1f}%",
        f"- **Star Concentration (Top-3 Share):** {tp['star_share_pct']:.1f}% (League Avg {tp['league_star_share_pct']:.1f}%)",
        f"- **Strengths:** {', '.join(tp['strengths']) if tp['strengths'] else 'Balanced across groups'}",
        f"- **Watch / Upgrade Areas:** {', '.join(tp['focus_areas']) if tp['focus_areas'] else 'None'}",
        f"- **Injury List:** {', '.join(tp['injured_players']) if tp['injured_players'] else 'Healthy'}",
        "",
        "| Unit | Your Avg EV | League Avg | Diff |",
        "|---|---:|---:|---:|",
    ]
    for r in tp["pos_comparison"]:
        lines.append(f"| {r['group']} | {r['team_ev']:.1f} | {r['league_avg_ev']:.1f} | {r['diff']:+.1f} |")

    lines.extend(["", "## 3. Day-by-Day Weekly Slate"])
    for day in guide["daily_slate"]:
        lines.append(f"### {day['day_label']} (Leverage: {day['leverage']} | Your Starters: {day['my_starter_count']} | Opp Starters: {day['opp_starter_count']})")
        if day["my_games"]:
            lines.append("| Slot | Player | Matchup | Pred | Floor–Ceil | Min | O/U | DvP | Target / Cutoff | Context |")
            lines.append("|---|---|---|---:|---:|---:|---:|---:|---|---|")
            for g in day["my_games"]:
                lines.append(
                    f"| {g['slot']} | {g['player_name']} ({g['team']}) | {g['matchup']} | {g['pred']:.1f} | {g['floor_ceil']} | {g['pred_min']:.0f} | {g['vegas_total']:.1f} | {g['dvpm']:.2f} | {g['cutoff']} | {g['tags']} |"
                )
        lines.append("")

    lines.extend(["## 4. Player-by-Player Per-Game Deep Dive"])
    for c in guide["player_cards"]:
        tag = f" [{c['injury_status']}]" if c["injury_status"] != "Healthy" else ""
        lines.append(f"### [{c['slot']}] {c['player_name']} ({c['team']}{tag}) — {c['status']} | Cur: {c['current_score']:.1f} | Slot EV: {c['ev_total']:.1f}")
        lines.append(f"> {c['gameplan']}")
        if c["games"]:
            lines.append("| Game | Pred | 16% Floor | 84% Ceiling | Min | Vegas O/U | Imp Team | DvP | Lock Cutoff | Tags |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
            for g in c["games"]:
                lines.append(
                    f"| {g['label']} | {g['pred']:.1f} | {g['q16']:.1f} | {g['q84']:.1f} | {g['pred_min']:.0f} | {g['vegas_total']:.1f} | {g['implied_total']:.1f} | {g['dvpm']:.2f} | {g['cutoff']} | {g['tags']} |"
                )
        lines.append("")

    if guide["opp_threats"]:
        lines.extend(["## 5. Opponent Ceiling Threats to Watch", "| Slot | Player | Status | Cur | Next Game | Next Pred | Max 84% Ceil | Rem G |", "|---|---|---|---:|---|---:|---:|---:|"])
        for t in guide["opp_threats"]:
            lines.append(
                f"| {t['slot']} | {t['player_name']} ({t['team']}) | {t['status']} | {t['current_score']:.1f} | {t['next_game']} | {t['next_pred']:.1f} | {t['max_ceiling']:.1f} | {t['rem_games']} |"
            )

    return "\n".join(lines)
