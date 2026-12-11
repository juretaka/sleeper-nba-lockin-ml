"""Waiver wire & streaming optimizer with legal positional lineup validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sleeper_lockin.data.sleeper import LeagueSnapshot
from sleeper_lockin.engine.lockin_dp import (
    PlayerWeekPlan,
    _pos_bucket_from_sleeper,
    optimize_lineup,
    solve_ev_dp,
)
from sleeper_lockin.features import V6_FEATURES, build_live_player_features
from sleeper_lockin.model import LockInHybridModel
from sleeper_lockin.utils import calc_fpts_vec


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
) -> pd.DataFrame:
    """Rank top free agents by legal lineup Win% Gain, Remaining EV, and Next Week EV."""
    hist = history_df.copy()
    hist["fpts"] = calc_fpts_vec(hist, scoring=snapshot.scoring_settings)
    latest_season = int(hist["season"].max())
    hist_cur = hist[hist["season"] == latest_season]

    fa_by_key: dict[str, object] = {}
    for pid in snapshot.free_agent_ids:
        info = snapshot.players_db.get(pid)
        if not info or info.injury_status in {"Out", "IR", "OFS", "SUS"}:
            continue
        fa_by_key[info.player_key] = info

    avg_by_key = hist_cur.groupby("player_key")["fpts"].mean().to_dict()
    gp_by_key = hist_cur.groupby("player_key")["fpts"].count().to_dict()

    ranked_keys = [pk for pk in fa_by_key if gp_by_key.get(pk, 0) >= 2]
    ranked_keys.sort(key=lambda pk: avg_by_key.get(pk, 0.0), reverse=True)
    cand_keys = ranked_keys[:top_n_candidates]
    if not cand_keys:
        return pd.DataFrame()

    player_team_map = {pk: fa_by_key[pk].team for pk in cand_keys}
    player_pos_map = {pk: _pos_bucket_from_sleeper(fa_by_key[pk].fantasy_positions) for pk in cand_keys}

    rem_sched = week_schedule_df[~week_schedule_df["completed"]].copy()
    feat_cur = build_live_player_features(
        history_df=hist_cur,
        upcoming_games_df=rem_sched,
        player_team_map=player_team_map,
        injured_out_keys_by_team=snapshot.injured_out_keys_by_team,
        scoring=snapshot.scoring_settings,
        player_pos_map=player_pos_map,
    )
    feat_next = build_live_player_features(
        history_df=hist_cur,
        upcoming_games_df=next_week_schedule_df,
        player_team_map=player_team_map,
        injured_out_keys_by_team=snapshot.injured_out_keys_by_team,
        scoring=snapshot.scoring_settings,
        player_pos_map=player_pos_map,
    )

    if len(feat_cur) == 0:
        return pd.DataFrame()

    p_cur = model.predict(feat_cur[V6_FEATURES].to_numpy(dtype=float))
    feat_cur = feat_cur.copy()
    feat_cur["pred_mu"] = p_cur["mu"]
    feat_cur["pred_down_sd"] = p_cur["down_sd"]
    feat_cur["pred_up_sd"] = p_cur["up_sd"]

    next_ev_map: dict[str, tuple[float, int]] = {}
    if len(feat_next) > 0:
        p_next = model.predict(feat_next[V6_FEATURES].to_numpy(dtype=float))
        feat_next = feat_next.copy()
        feat_next["pred_mu"] = p_next["mu"]
        feat_next["pred_down_sd"] = p_next["down_sd"]
        feat_next["pred_up_sd"] = p_next["up_sd"]
        rng_n = np.random.default_rng(seed + 11)
        for pk, grp in feat_next.sort_values("game_date").groupby("player_key"):
            g_triples = [
                (float(r.pred_mu), float(r.pred_down_sd), float(r.pred_up_sd))
                for r in grp.itertuples(index=False)
            ]
            _, Vn = solve_ev_dp(g_triples, n_sims=min(15_000, n_sims), rng=rng_n)
            next_ev_map[pk] = (float(Vn[0]), len(g_triples))

    # Build baseline legal lineup structures (already-locked starters must remain in their slots)
    plans: dict[str, PlayerWeekPlan] = my_analysis["plans"]
    base_starter_set = set(my_analysis["starter_ids"])
    base_evs = {
        pid: p.ev_total
        for pid, p in plans.items()
        if p.slot != "IR"
    }
    base_pos = {
        pid: p.positions
        for pid, p in plans.items()
        if p.slot != "IR"
    }
    # Force locked starters to stay in lineup by boosting their assignment EV strictly for slot locking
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

    sim_count = len(my_analysis["total_draws"])
    rng = np.random.default_rng(seed + 55)
    rows: list[dict] = []

    for pk, grp in feat_cur.sort_values("game_date").groupby("player_key"):
        info = fa_by_key[pk]
        grp = grp.sort_values("game_date")
        g_triples = [
            (float(r.pred_mu), float(r.pred_down_sd), float(r.pred_up_sd))
            for r in grp.itertuples(index=False)
        ]
        p_val = 0.65 if info.injury_status in {"DTD", "Questionable", "GTD"} else 0.96
        cand_draws, V = solve_ev_dp(g_triples, [p_val] * len(g_triples), n_sims=sim_count, rng=rng)
        rem_ev = float(V[0])
        next_ev, next_g = next_ev_map.get(pk, (0.0, 0))
        vac = float(grp["teammate_fpts_vacuum"].max())
        max_vt = float(grp["vegas_total"].max())
        max_mu = float(grp["pred_mu"].max())

        # Legal positional swap check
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
            }
        )

    out_df = pd.DataFrame(rows)
    if len(out_df) == 0:
        return out_df

    if "win_pct_gain" in out_df.columns and out_df["win_pct_gain"].notna().any():
        out_df = out_df.sort_values(
            ["win_pct_gain", "ev_gain", "rem_week_ev"], ascending=[False, False, False]
        )
    else:
        out_df = out_df.sort_values(["ev_gain", "rem_week_ev"], ascending=[False, False])
    return out_df.head(top_k_output).reset_index(drop=True)
