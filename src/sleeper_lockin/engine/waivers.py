"""Dual-lens waiver wire & streaming optimizer (Short-Term Streaming vs ROS & Breakouts)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, build_player_bio_map_from_db
from sleeper_lockin.engine.breakout import compute_role_stickiness_and_breakout_profiles
from sleeper_lockin.engine.lockin_dp import (
    PlayerWeekPlan,
    _pos_bucket_from_sleeper,
    compute_game_play_prob,
    optimize_lineup,
    solve_ev_dp,
)
from sleeper_lockin.engine.trades import default_ros_health_prob
from sleeper_lockin.features import V6_FEATURES, build_live_player_features, compute_player_durability_stats
from sleeper_lockin.model import LockInHybridModel
from sleeper_lockin.utils import calc_fpts_vec


def _fa_info_map(snapshot: LeagueSnapshot, include_out_ir: bool) -> dict[str, PlayerInfo]:
    out: dict[str, PlayerInfo] = {}
    for pid in snapshot.free_agent_ids:
        info = snapshot.players_db.get(pid)
        if not info or not info.team:
            continue
        if info.injury_status in {"SUS"}:
            continue
        is_out = info.injury_status in {"Out", "IR", "OFS"}
        if include_out_ir != is_out:
            continue
        out[info.player_key] = info
    return out


def rank_waiver_targets(
    snapshot: LeagueSnapshot,
    history_df: pd.DataFrame,
    week_schedule_df: pd.DataFrame,
    next_week_schedule_df: pd.DataFrame,
    model: LockInHybridModel,
    my_analysis: dict,
    opp_draws: np.ndarray | None,
    top_n_candidates: int = 150,
    top_k_output: int = 25,
    n_sims: int = 40_000,
    seed: int = 2026,
    ros_df: pd.DataFrame | None = None,
    include_ir_stashes: bool = True,
) -> pd.DataFrame:
    """Rank free agents across Short-Term Streaming (Win%/EV+) and ROS & Breakout upside (incl. IR stashes)."""
    hist = history_df.copy()
    hist["fpts"] = calc_fpts_vec(hist, scoring=snapshot.scoring_settings)
    latest_season = int(hist["season"].max())
    hist_cur = hist[hist["season"] == latest_season].sort_values(["game_date", "game_id"])
    hist_prev = hist[hist["season"] < latest_season]

    avg_by_key = hist_cur.groupby("player_key")["fpts"].mean().to_dict()
    gp_by_key = hist_cur.groupby("player_key")["fpts"].count().to_dict()
    last5_avg_by_key = hist_cur.groupby("player_key")["fpts"].apply(lambda s: float(s.tail(5).mean())).to_dict()
    prev_avg_by_key: dict[str, float] = {}
    if len(hist_prev) > 0:
        pmax = int(hist_prev["season"].max())
        prev_avg_by_key = hist_prev[hist_prev["season"] == pmax].groupby("player_key")["fpts"].mean().to_dict()
    del hist, hist_cur, hist_prev

    active_fa_by_key = _fa_info_map(snapshot, include_out_ir=False)
    ranked_keys = [pk for pk in active_fa_by_key if gp_by_key.get(pk, 0) >= 2]
    ranked_keys.sort(
        key=lambda pk: max(float(avg_by_key.get(pk, 0.0)), 0.85 * float(last5_avg_by_key.get(pk, 0.0))),
        reverse=True,
    )
    cand_keys = ranked_keys[:top_n_candidates]

    ir_stash_by_key: dict[str, PlayerInfo] = {}
    if include_ir_stashes:
        raw_ir_fa = _fa_info_map(snapshot, include_out_ir=True)
        ir_cands = [
            pk
            for pk in raw_ir_fa
            if (gp_by_key.get(pk, 0) >= 3 and float(avg_by_key.get(pk, 0.0)) >= 13.0)
            or float(prev_avg_by_key.get(pk, 0.0)) >= 18.0
        ]
        ir_cands.sort(
            key=lambda pk: max(float(avg_by_key.get(pk, 0.0)), float(prev_avg_by_key.get(pk, 0.0))),
            reverse=True,
        )
        for pk in ir_cands[:20]:
            ir_stash_by_key[pk] = raw_ir_fa[pk]

    if not cand_keys and not ir_stash_by_key:
        return pd.DataFrame()

    dur_map = compute_player_durability_stats(history_df)
    profiles, _ = compute_role_stickiness_and_breakout_profiles(
        history_df, snapshot, durability_map=dur_map
    )

    ros_by_pid: dict[str, dict[str, Any]] = {}
    if ros_df is not None and len(ros_df) > 0 and "player_id" in ros_df.columns:
        ros_by_pid = ros_df.set_index("player_id").to_dict(orient="index")

    # Roster baselines for both Short-Term and ROS legal positional swaps
    plans: dict[str, PlayerWeekPlan] = my_analysis["plans"]
    base_starter_set = set(my_analysis["starter_ids"])
    base_evs = {pid: p.ev_total for pid, p in plans.items() if p.slot != "IR"}
    base_pos = {pid: p.positions for pid, p in plans.items() if p.slot != "IR"}
    locked_status = {"FINAL", "LOCKED_EARLIER", "LOCKED_USER"}
    base_lock_evs = {
        pid: (1e4 + ev if plans[pid].status in locked_status and pid in base_starter_set else ev)
        for pid, ev in base_evs.items()
    }
    base_win_prob = (
        float(np.mean(my_analysis["total_draws"] > opp_draws))
        if opp_draws is not None
        else None
    )

    base_ros_evs = {
        pid: float(ros_by_pid[pid]["weekly_lockin_ev"]) if pid in ros_by_pid else float(p.ev_total)
        for pid, p in plans.items()
        if p.slot != "IR"
    }
    base_ros_assign, _ = optimize_lineup(base_ros_evs, snapshot.roster_positions, base_pos)
    base_ros_starter_set = {p for _, p in base_ros_assign}
    base_ros_total = sum(float(base_ros_evs.get(p, 0.0)) for _, p in base_ros_assign)
    if base_ros_evs:
        weakest_ros_pid = min(base_ros_evs, key=lambda pid: base_ros_evs[pid])
        weakest_ros_ev = float(base_ros_evs[weakest_ros_pid])
        weakest_ros_name = plans[weakest_ros_pid].player_name
    else:
        weakest_ros_pid = ""
        weakest_ros_ev = 0.0
        weakest_ros_name = "Open Slot"

    def _eval_ros_swap(cand_pid: str, cand_ros_ev: float, cand_pos: tuple[str, ...], is_ir: bool) -> tuple[float, str]:
        test_evs = dict(base_ros_evs)
        test_evs[cand_pid] = cand_ros_ev
        test_pos = dict(base_pos)
        test_pos[cand_pid] = cand_pos
        new_assign, _ = optimize_lineup(test_evs, snapshot.roster_positions, test_pos)
        new_starters = {p for _, p in new_assign}
        new_total = sum(float(test_evs.get(p, 0.0)) for _, p in new_assign)
        if cand_pid in new_starters:
            displaced = base_ros_starter_set - new_starters
            if displaced:
                disp_txt = ", ".join(
                    f"{plans[dp].player_name} ({base_ros_evs[dp]:.1f})"
                    for dp in sorted(displaced, key=lambda d: base_ros_evs[d])
                )
            else:
                disp_txt = "Open Slot"
            gain = round(float(new_total - base_ros_total), 1)
            return gain, (f"IR → {disp_txt}" if is_ir else disp_txt)
        if cand_ros_ev > weakest_ros_ev and weakest_ros_pid:
            return round(cand_ros_ev - weakest_ros_ev, 1), (
                f"IR Stash (vs {weakest_ros_name} {weakest_ros_ev:.1f})"
                if is_ir
                else f"Bench (vs {weakest_ros_name} {weakest_ros_ev:.1f})"
            )
        return 0.0, ("IR Stash Only" if is_ir else "Bench Stash Only")

    def _row_p_list(df_g: pd.DataFrame, inj_status: str | None) -> tuple[list[float], list[float], float]:
        ps: list[float] = []
        b2bs: list[float] = []
        ee = float(df_g["player_early_exit_rate"].iloc[0]) if "player_early_exit_rate" in df_g.columns else 0.025
        for r in df_g.itertuples(index=False):
            b2b_v = float(getattr(r, "is_b2b", 0.0))
            ps.append(
                compute_game_play_prob(
                    inj_status,
                    age=getattr(r, "player_age", None),
                    is_b2b=b2b_v,
                    games_last_7d=float(getattr(r, "games_last_7d", 3.0)),
                    avail_rate=getattr(r, "player_avail_rate", None),
                    height_in=getattr(r, "player_height_in", None),
                    bmi=getattr(r, "player_bmi", None),
                    injury_body_part=getattr(r, "injury_body_part", None),
                )
            )
            b2bs.append(b2b_v)
        return ps, b2bs, ee

    rows: list[dict[str, Any]] = []
    if cand_keys:
        player_team_map = {pk: active_fa_by_key[pk].team for pk in cand_keys}
        player_pos_map = {pk: _pos_bucket_from_sleeper(active_fa_by_key[pk].fantasy_positions) for pk in cand_keys}
        bio_map = build_player_bio_map_from_db(snapshot.players_db)

        rem_sched = week_schedule_df[~week_schedule_df["completed"]].copy() if len(week_schedule_df) > 0 else week_schedule_df.copy()
        feat_cur = build_live_player_features(
            history_df=history_df,
            upcoming_games_df=rem_sched,
            player_team_map=player_team_map,
            injured_out_keys_by_team=snapshot.injured_out_keys_by_team,
            scoring=snapshot.scoring_settings,
            player_pos_map=player_pos_map,
            player_bio_map=bio_map,
            durability_map=dur_map,
        )
        feat_next = build_live_player_features(
            history_df=history_df,
            upcoming_games_df=next_week_schedule_df,
            player_team_map=player_team_map,
            injured_out_keys_by_team=snapshot.injured_out_keys_by_team,
            scoring=snapshot.scoring_settings,
            player_pos_map=player_pos_map,
            player_bio_map=bio_map,
            durability_map=dur_map,
        )

        next_ev_map: dict[str, tuple[float, int]] = {}
        if len(feat_next) > 0:
            p_next = model.predict(feat_next[V6_FEATURES].to_numpy(dtype=float))
            feat_next = feat_next.copy()
            feat_next["pred_mu"] = p_next["mu"]
            feat_next["pred_down_sd"] = p_next["down_sd"]
            feat_next["pred_up_sd"] = p_next["up_sd"]
            rng_n = np.random.default_rng(seed + 11)
            for pk, grp in feat_next.sort_values("game_date").groupby("player_key"):
                info_n = active_fa_by_key.get(pk)
                grp = grp.sort_values("game_date")
                g_triples = [
                    (float(r.pred_mu), float(r.pred_down_sd), float(r.pred_up_sd))
                    for r in grp.itertuples(index=False)
                ]
                ps_n, b2b_n, ee_n = _row_p_list(grp, getattr(info_n, "injury_status", None))
                _, Vn = solve_ev_dp(
                    g_triples,
                    ps_n,
                    n_sims=min(15_000, n_sims),
                    rng=rng_n,
                    is_b2b_flags=b2b_n,
                    early_exit_prob=ee_n,
                    injury_status=getattr(info_n, "injury_status", None),
                )
                next_ev_map[pk] = (float(Vn[0]), len(g_triples))

        if len(feat_cur) > 0:
            p_cur = model.predict(feat_cur[V6_FEATURES].to_numpy(dtype=float))
            feat_cur = feat_cur.copy()
            feat_cur["pred_mu"] = p_cur["mu"]
            feat_cur["pred_down_sd"] = p_cur["down_sd"]
            feat_cur["pred_up_sd"] = p_cur["up_sd"]

            sim_count = len(my_analysis["total_draws"])
            rng = np.random.default_rng(seed + 55)

            for pk, grp in feat_cur.sort_values("game_date").groupby("player_key"):
                info = active_fa_by_key[pk]
                grp = grp.sort_values("game_date")
                g_triples = [
                    (float(r.pred_mu), float(r.pred_down_sd), float(r.pred_up_sd))
                    for r in grp.itertuples(index=False)
                ]
                p_list, b2b_list, ee_val = _row_p_list(grp, info.injury_status)
                cand_draws, V = solve_ev_dp(
                    g_triples,
                    p_list,
                    n_sims=sim_count,
                    rng=rng,
                    is_b2b_flags=b2b_list,
                    early_exit_prob=ee_val,
                    injury_status=info.injury_status,
                )
                rem_ev = float(V[0])
                next_ev, next_g = next_ev_map.get(pk, (0.0, 0))
                vac = float(grp["teammate_fpts_vacuum"].max())
                max_vt = float(grp["vegas_total"].max())
                max_mu = float(grp["pred_mu"].max())

                # Short-Term legal positional swap check
                cand_pid = info.player_id
                test_evs = dict(base_lock_evs)
                test_evs[cand_pid] = rem_ev
                test_pos = dict(base_pos)
                test_pos[cand_pid] = info.fantasy_positions
                new_assign, _ = optimize_lineup(test_evs, snapshot.roster_positions, test_pos)
                new_starter_set = {p for _, p in new_assign}

                if cand_pid in new_starter_set:
                    displaced = base_starter_set - new_starter_set
                    if displaced:
                        disp_names = ", ".join(
                            f"{plans[dp].player_name} ({plans[dp].ev_total:.1f})"
                            for dp in sorted(displaced, key=lambda d: plans[d].ev_total)
                        )
                    else:
                        disp_names = "Open Slot"
                    new_team_draws = cand_draws + sum(
                        (plans[p].draws for p in new_starter_set if p != cand_pid),
                        np.zeros(sim_count, dtype=float),
                    )
                    win_gain = (
                        float(np.mean(new_team_draws > opp_draws)) - base_win_prob
                        if (opp_draws is not None and base_win_prob is not None)
                        else None
                    )
                    ev_gain = float(np.mean(new_team_draws)) - float(my_analysis["mean"])
                else:
                    disp_names = "Bench Stash Only"
                    win_gain = 0.0 if base_win_prob is not None else None
                    ev_gain = 0.0

                prof = profiles.get(pk) or {}
                avail_rate = float(prof.get("avail_rate", grp["player_avail_rate"].iloc[0] if "player_avail_rate" in grp.columns else 0.85))
                p_age = float(prof.get("player_age", grp["player_age"].iloc[0] if "player_age" in grp.columns else 25.5))
                role_mult = float(prof.get("ros_role_mult", 1.0))
                stick_pct = int(prof.get("stickiness_pct", 90))
                bo_score = int(prof.get("breakout_score", 50))
                role_tag = str(prof.get("role_tag", "Rotation"))
                role_reason = str(prof.get("role_reason", f"Dur {avail_rate*100:.0f}% · Age {p_age:.0f}"))

                rv = ros_by_pid.get(cand_pid)
                if rv is not None:
                    ros_wk_ev = float(rv.get("weekly_lockin_ev", 0.0))
                    ros_hlth_ev = float(rv.get("healthy_weekly_ev", ros_wk_ev))
                    po_wk_ev = float(rv.get("playoff_weekly_ev", ros_wk_ev))
                    ros_hlth_pct = int(round(float(rv.get("ros_health_pct", 95.0))))
                else:
                    ros_hp = default_ros_health_prob(
                        info.injury_status,
                        age=p_age,
                        avail_rate=avail_rate,
                        height_in=info.height_in,
                        injury_body_part=info.injury_body_part,
                    )
                    base_wk = next_ev if next_ev > 0 else rem_ev
                    ros_hlth_ev = base_wk * role_mult
                    ros_wk_ev = ros_hlth_ev * (ros_hp / 0.96)
                    po_wk_ev = ros_wk_ev
                    ros_hlth_pct = int(round(ros_hp * 100.0))

                ros_ev_gain, ros_replaces = _eval_ros_swap(cand_pid, ros_wk_ev, info.fantasy_positions, is_ir=False)
                blended = round(
                    0.40 * max(rem_ev, next_ev)
                    + 0.45 * ros_wk_ev
                    + 0.15 * (bo_score / 4.0)
                    + 1.5 * max(0.0, ev_gain),
                    2,
                )

                tags: list[str] = []
                if vac >= 0.35:
                    tags.append(f"Vacuum +{vac:.2f}")
                if max_vt >= 232.0:
                    tags.append(f"High O/U {max_vt:.0f}")
                if info.injury_status:
                    tags.append(str(info.injury_status))

                rows.append(
                    {
                        "player_id": cand_pid,
                        "player_name": info.full_name,
                        "team": info.team,
                        "positions": "/".join(info.fantasy_positions),
                        "injury_status": info.injury_status or "Healthy",
                        "is_ir_stash": False,
                        "rem_games": len(g_triples),
                        "rem_week_ev": round(rem_ev, 1),
                        "ev_gain": round(ev_gain, 1),
                        "best_game_mu": round(max_mu, 1),
                        "next_week_games": next_g,
                        "next_week_ev": round(next_ev, 1),
                        "vacuum": vac,
                        "vegas_total": round(max_vt, 1),
                        "win_pct_gain": win_gain,
                        "replaces": disp_names,
                        "tags": ", ".join(tags) if tags else "-",
                        "schedule": " | ".join(
                            f"{r.game_date.strftime('%m/%d')} {'vs' if r.home else '@'} {r.opponent} ({r.pred_mu:.1f})"
                            for r in grp.itertuples(index=False)
                        ),
                        "ros_weekly_ev": round(ros_wk_ev, 1),
                        "ros_healthy_ev": round(ros_hlth_ev, 1),
                        "ros_ev_gain": ros_ev_gain,
                        "ros_replaces": ros_replaces,
                        "playoff_weekly_ev": round(po_wk_ev, 1),
                        "ros_health_pct": ros_hlth_pct,
                        "avail_rate_pct": int(round(avail_rate * 100.0)),
                        "player_age": round(p_age, 1),
                        "stickiness_pct": stick_pct,
                        "breakout_score": bo_score,
                        "ros_role_mult": round(role_mult, 3),
                        "role_tag": role_tag,
                        "role_reason": role_reason,
                        "blended_score": blended,
                    }
                )

    # IR Stash candidates (Out / IR free agents with proven talent)
    if include_ir_stashes and ir_stash_by_key:
        for pk, info in ir_stash_by_key.items():
            cand_pid = info.player_id
            prof = profiles.get(pk) or {}
            avail_rate = float(prof.get("avail_rate", (dur_map.get(pk) or {}).get("avail_rate", 0.80)))
            p_age = float(prof.get("player_age", info.age or 25.5))
            role_mult = float(prof.get("ros_role_mult", 1.0))
            stick_pct = int(prof.get("stickiness_pct", 90))
            bo_score = int(prof.get("breakout_score", 50))
            role_reason = str(prof.get("role_reason", f"{info.injury_status or 'Out'} · Dur {avail_rate*100:.0f}% · Age {p_age:.0f}"))

            rv = ros_by_pid.get(cand_pid)
            if rv is not None:
                ros_wk_ev = float(rv.get("weekly_lockin_ev", 0.0))
                ros_hlth_ev = float(rv.get("healthy_weekly_ev", ros_wk_ev))
                po_wk_ev = float(rv.get("playoff_weekly_ev", ros_wk_ev))
                ros_hlth_pct = int(round(float(rv.get("ros_health_pct", 55.0))))
            else:
                pg_est = max(float(avg_by_key.get(pk, 0.0)), float(prev_avg_by_key.get(pk, 0.0)))
                ros_hp = default_ros_health_prob(
                    info.injury_status,
                    age=p_age,
                    avail_rate=avail_rate,
                    height_in=info.height_in,
                    injury_body_part=info.injury_body_part,
                )
                ros_hlth_ev = pg_est * 1.18
                ros_wk_ev = ros_hlth_ev * (ros_hp / 0.96)
                po_wk_ev = ros_wk_ev
                ros_hlth_pct = int(round(ros_hp * 100.0))

            ros_ev_gain, ros_replaces = _eval_ros_swap(cand_pid, ros_wk_ev, info.fantasy_positions, is_ir=True)
            blended = round(0.45 * ros_wk_ev + 0.15 * (bo_score / 4.0), 2)
            bp = info.injury_body_part or "Injury"

            rows.append(
                {
                    "player_id": cand_pid,
                    "player_name": info.full_name,
                    "team": info.team,
                    "positions": "/".join(info.fantasy_positions),
                    "injury_status": info.injury_status or "Out",
                    "is_ir_stash": True,
                    "rem_games": 0,
                    "rem_week_ev": 0.0,
                    "ev_gain": 0.0,
                    "best_game_mu": 0.0,
                    "next_week_games": 0,
                    "next_week_ev": 0.0,
                    "vacuum": 0.0,
                    "vegas_total": 0.0,
                    "win_pct_gain": 0.0 if base_win_prob is not None else None,
                    "replaces": "IR Stash",
                    "tags": f"{info.injury_status or 'Out'} ({bp})",
                    "schedule": "IR / Return Stash",
                    "ros_weekly_ev": round(ros_wk_ev, 1),
                    "ros_healthy_ev": round(ros_hlth_ev, 1),
                    "ros_ev_gain": ros_ev_gain,
                    "ros_replaces": ros_replaces,
                    "playoff_weekly_ev": round(po_wk_ev, 1),
                    "ros_health_pct": ros_hlth_pct,
                    "avail_rate_pct": int(round(avail_rate * 100.0)),
                    "player_age": round(p_age, 1),
                    "stickiness_pct": stick_pct,
                    "breakout_score": bo_score,
                    "ros_role_mult": round(role_mult, 3),
                    "role_tag": "IR Stash",
                    "role_reason": role_reason,
                    "blended_score": blended,
                }
            )

    out_df = pd.DataFrame(rows)
    if len(out_df) == 0:
        return out_df

    # Short-Term top K union ROS/Breakout top K, deduplicated with Short-Term order first
    short_df = out_df[~out_df["is_ir_stash"]]
    if "win_pct_gain" in short_df.columns and short_df["win_pct_gain"].notna().any():
        short_ranked = short_df.sort_values(
            ["win_pct_gain", "ev_gain", "rem_week_ev", "next_week_ev"],
            ascending=[False, False, False, False],
        )
    else:
        short_ranked = short_df.sort_values(
            ["ev_gain", "rem_week_ev", "next_week_ev"],
            ascending=[False, False, False],
        )
    top_short = short_ranked.head(top_k_output)

    ros_ranked = out_df.sort_values(
        ["ros_weekly_ev", "breakout_score", "playoff_weekly_ev"],
        ascending=[False, False, False],
    )
    top_ros = ros_ranked.head(top_k_output)

    blended_ranked = out_df.sort_values(
        ["blended_score", "ros_weekly_ev", "rem_week_ev"],
        ascending=[False, False, False],
    )
    top_blend = blended_ranked.head(max(10, top_k_output // 2))

    combined = pd.concat([top_short, top_ros, top_blend], ignore_index=True)
    combined = combined.drop_duplicates(subset=["player_id"], keep="first").reset_index(drop=True)
    return combined
