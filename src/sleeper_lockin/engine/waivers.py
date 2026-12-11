"""Waiver wire & streaming optimizer ranked by remaining EV and Marginal Win% Gain."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sleeper_lockin.data.sleeper import LeagueSnapshot
from sleeper_lockin.engine.lockin_dp import PlayerWeekPlan, solve_ev_dp
from sleeper_lockin.features import V5_FEATURES, build_live_player_features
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
    """Rank top free agents by Remaining Week EV, Next Week EV, and Win% Gain."""
    hist = history_df.copy()
    hist["fpts"] = calc_fpts_vec(hist, scoring=snapshot.scoring_settings)
    latest_season = int(hist["season"].max())
    hist_cur = hist[hist["season"] == latest_season]

    # Pre-filter active free agents using historical season avg
    fa_by_key: dict[str, object] = {}
    for pid in snapshot.free_agent_ids:
        info = snapshot.players_db.get(pid)
        if not info or info.injury_status in {"Out", "IR", "OFS", "SUS"}:
            continue
        fa_by_key[info.player_key] = info

    avg_by_key = hist_cur.groupby("player_key")["fpts"].mean().to_dict()
    gp_by_key = hist_cur.groupby("player_key")["fpts"].count().to_dict()

    ranked_keys = [
        pk
        for pk in fa_by_key
        if gp_by_key.get(pk, 0) >= 2
    ]
    ranked_keys.sort(key=lambda pk: avg_by_key.get(pk, 0.0), reverse=True)
    cand_keys = ranked_keys[:top_n_candidates]
    if not cand_keys:
        return pd.DataFrame()

    player_team_map = {pk: fa_by_key[pk].team for pk in cand_keys}

    rem_sched = week_schedule_df[~week_schedule_df["completed"]].copy()
    feat_cur = build_live_player_features(
        history_df=hist_cur,
        upcoming_games_df=rem_sched,
        player_team_map=player_team_map,
        injured_out_keys_by_team=snapshot.injured_out_keys_by_team,
        scoring=snapshot.scoring_settings,
    )
    feat_next = build_live_player_features(
        history_df=hist_cur,
        upcoming_games_df=next_week_schedule_df,
        player_team_map=player_team_map,
        injured_out_keys_by_team=snapshot.injured_out_keys_by_team,
        scoring=snapshot.scoring_settings,
    )

    if len(feat_cur) == 0:
        return pd.DataFrame()

    p_cur = model.predict(feat_cur[V5_FEATURES].to_numpy(dtype=float))
    feat_cur = feat_cur.copy()
    feat_cur["pred_mu"] = p_cur["mu"]
    feat_cur["pred_sd"] = p_cur["sd"]

    next_ev_map: dict[str, tuple[float, int]] = {}
    if len(feat_next) > 0:
        p_next = model.predict(feat_next[V5_FEATURES].to_numpy(dtype=float))
        feat_next = feat_next.copy()
        feat_next["pred_mu"] = p_next["mu"]
        feat_next["pred_sd"] = p_next["sd"]
        rng_n = np.random.default_rng(seed + 11)
        for pk, grp in feat_next.sort_values("game_date").groupby("player_key"):
            g_pairs = [(float(r.pred_mu), float(r.pred_sd)) for r in grp.itertuples(index=False)]
            _, Vn = solve_ev_dp(g_pairs, n_sims=min(15_000, n_sims), rng=rng_n)
            next_ev_map[pk] = (float(Vn[0]), len(g_pairs))

    # Identify weakest open starter slot on my team to measure marginal Win% gain
    plans: dict[str, PlayerWeekPlan] = my_analysis["plans"]
    open_starters = [
        plans[pid]
        for pid in my_analysis["starter_ids"]
        if plans[pid].status in {"UPCOMING", "PLAYED_OPEN", "OUT"}
    ]
    if open_starters:
        weakest_plan = min(open_starters, key=lambda p: p.ev_total)
        base_other_draws = my_analysis["total_draws"] - weakest_plan.draws
        base_win_prob = (
            float(np.mean(my_analysis["total_draws"] > opp_draws))
            if opp_draws is not None
            else None
        )
        replaced_label = f"{weakest_plan.player_name} ({weakest_plan.ev_total:.1f})"
    else:
        weakest_plan = None
        base_other_draws = my_analysis["total_draws"]
        base_win_prob = (
            float(np.mean(my_analysis["total_draws"] > opp_draws))
            if opp_draws is not None
            else None
        )
        replaced_label = "N/A"

    sim_count = len(my_analysis["total_draws"])
    rng = np.random.default_rng(seed + 55)
    rows: list[dict] = []
    for pk, grp in feat_cur.sort_values("game_date").groupby("player_key"):
        info = fa_by_key[pk]
        grp = grp.sort_values("game_date")
        g_pairs = [(float(r.pred_mu), float(r.pred_sd)) for r in grp.itertuples(index=False)]
        p_val = 0.65 if info.injury_status in {"DTD", "Questionable", "GTD"} else 0.96
        cand_draws, V = solve_ev_dp(g_pairs, [p_val] * len(g_pairs), n_sims=sim_count, rng=rng)
        rem_ev = float(V[0])
        next_ev, next_g = next_ev_map.get(pk, (0.0, 0))
        vac = float(grp["teammate_fpts_vacuum"].max())
        b2bs = int(grp["team_is_b2b"].sum())
        max_mu = float(grp["pred_mu"].max())

        win_gain = None
        if opp_draws is not None and base_win_prob is not None and weakest_plan is not None:
            new_win = float(np.mean((base_other_draws + cand_draws) > opp_draws))
            win_gain = new_win - base_win_prob

        tags: list[str] = []
        if vac >= 0.35:
            tags.append(f"Vacuum +{vac:.2f}")
        if b2bs >= 1:
            tags.append(f"B2B x{b2bs}")
        if info.injury_status:
            tags.append(str(info.injury_status))

        rows.append(
            {
                "player_id": info.player_id,
                "player_name": info.full_name,
                "team": info.team,
                "positions": "/".join(info.fantasy_positions),
                "rem_games": len(g_pairs),
                "rem_week_ev": rem_ev,
                "best_game_mu": max_mu,
                "next_week_games": next_g,
                "next_week_ev": next_ev,
                "vacuum": vac,
                "win_pct_gain": win_gain,
                "replaces": replaced_label,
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
        out_df = out_df.sort_values(["win_pct_gain", "rem_week_ev"], ascending=[False, False])
    else:
        out_df = out_df.sort_values("rem_week_ev", ascending=False)
    return out_df.head(top_k_output).reset_index(drop=True)
