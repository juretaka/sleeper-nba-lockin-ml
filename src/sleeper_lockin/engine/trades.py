"""Rest-of-season (ROS), Playoff Schedule, and N-for-M Trade Evaluator."""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
from sleeper_lockin.engine.lockin_dp import optimize_lineup, solve_ev_dp
from sleeper_lockin.features import V5_FEATURES, build_live_player_features
from sleeper_lockin.model import LockInHybridModel
from sleeper_lockin.utils import calc_fpts_vec


def compute_ros_valuations(
    history_df: pd.DataFrame,
    future_schedule_df: pd.DataFrame,
    playoff_start_date: str,
    playoff_end_date: str,
    snapshot: LeagueSnapshot,
    model: LockInHybridModel,
    n_sims: int = 8_000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Compute per-player ROS per-game EV, weekly Lock-In EV, and Playoff Weeks 22-24 EV."""
    hist = history_df.copy()
    hist["fpts"] = calc_fpts_vec(hist, scoring=snapshot.scoring_settings)
    latest_season = int(hist["season"].max())
    hist_cur = hist[hist["season"] == latest_season].copy()

    # Include all rostered players + top 120 active NBA players by season avg
    player_team_map: dict[str, str] = {}
    info_by_key: dict[str, PlayerInfo] = {}
    for pid in snapshot.rostered_ids:
        info = snapshot.players_db.get(pid)
        if info and info.team:
            player_team_map[info.player_key] = info.team
            info_by_key[info.player_key] = info

    avg_by_key = hist_cur.groupby("player_key")["fpts"].mean().sort_values(ascending=False)
    for pk in avg_by_key.index[:180]:
        if pk not in player_team_map:
            # Find matching Sleeper player
            for pid, info in snapshot.players_db.items():
                if info.player_key == pk and info.team and info.status == "ACT":
                    player_team_map[pk] = info.team
                    info_by_key[pk] = info
                    break

    if len(future_schedule_df) == 0 or not player_team_map:
        return pd.DataFrame()

    feat = build_live_player_features(
        history_df=hist_cur,
        upcoming_games_df=future_schedule_df,
        player_team_map=player_team_map,
        injured_out_keys_by_team=snapshot.injured_out_keys_by_team,
        scoring=snapshot.scoring_settings,
    )
    if len(feat) == 0:
        return pd.DataFrame()

    preds = model.predict(feat[V5_FEATURES].to_numpy(dtype=float))
    feat = feat.copy()
    feat["pred_mu"] = preds["mu"]
    feat["pred_sd"] = preds["sd"]

    # Group future games into NBA fantasy weeks (Mon-Sun)
    feat["week_id"] = feat["game_date"].dt.to_period("W-SUN")
    po_start = pd.Timestamp(playoff_start_date)
    po_end = pd.Timestamp(playoff_end_date)

    rng = np.random.default_rng(seed + 77)
    rows: list[dict] = []
    for pk, grp in feat.groupby("player_key"):
        info = info_by_key.get(pk)
        if not info:
            continue
        p_play = 0.65 if info.injury_status in {"DTD", "Questionable", "GTD"} else (
            0.25 if info.injury_status in {"Out", "IR"} else 0.96
        )
        reg_grp = grp[grp["game_date"] < po_start]
        po_grp = grp[(grp["game_date"] >= po_start) & (grp["game_date"] <= po_end)]

        reg_weekly_evs: list[float] = []
        reg_weekly_sds: list[float] = []
        for _, wdf in reg_grp.groupby("week_id"):
            pairs = [(float(r.pred_mu), float(r.pred_sd)) for r in wdf.itertuples(index=False)]
            d, V = solve_ev_dp(pairs, [p_play] * len(pairs), n_sims=n_sims, rng=rng)
            reg_weekly_evs.append(float(V[0]))
            reg_weekly_sds.append(float(np.std(d)))

        po_weekly_evs: list[float] = []
        for _, wdf in po_grp.groupby("week_id"):
            pairs = [(float(r.pred_mu), float(r.pred_sd)) for r in wdf.itertuples(index=False)]
            _, V = solve_ev_dp(pairs, [p_play] * len(pairs), n_sims=n_sims, rng=rng)
            po_weekly_evs.append(float(V[0]))

        ros_pg_mu = float(grp["pred_mu"].mean())
        ros_pg_sd = float(grp["pred_sd"].mean())
        weekly_ev = float(np.mean(reg_weekly_evs)) if reg_weekly_evs else ros_pg_mu * 1.15
        weekly_sd = float(np.mean(reg_weekly_sds)) if reg_weekly_sds else ros_pg_sd
        playoff_ev = float(np.mean(po_weekly_evs)) if po_weekly_evs else weekly_ev

        rows.append(
            {
                "player_id": info.player_id,
                "player_name": info.full_name,
                "player_key": pk,
                "team": info.team,
                "positions": info.fantasy_positions,
                "injury_status": info.injury_status or "Healthy",
                "ros_pg_mu": ros_pg_mu,
                "ros_pg_sd": ros_pg_sd,
                "weekly_lockin_ev": weekly_ev,
                "weekly_lockin_sd": weekly_sd,
                "playoff_weekly_ev": playoff_ev,
                "rem_reg_games": int(len(reg_grp)),
                "playoff_games": int(len(po_grp)),
                "rostered": info.player_id in snapshot.rostered_ids,
            }
        )

    return pd.DataFrame(rows).sort_values("weekly_lockin_ev", ascending=False).reset_index(drop=True)


def evaluate_trade(
    team_a: TeamState,
    team_b: TeamState,
    give_a_ids: Iterable[str],
    give_b_ids: Iterable[str],
    ros_df: pd.DataFrame,
    snapshot: LeagueSnapshot,
) -> dict:
    """Evaluate an N-for-M trade on optimal lineup Weekly EV & Playoff EV with replacement."""
    give_a = list(give_a_ids)
    give_b = list(give_b_ids)
    val_map = ros_df.set_index("player_id").to_dict(orient="index")

    # Replacement level: average weekly EV of top-15 unrostered healthy FAs
    fa_df = ros_df[~ros_df["rostered"]]
    replacement_ev = float(fa_df["weekly_lockin_ev"].head(15).mean()) if len(fa_df) > 0 else 20.0
    replacement_po_ev = float(fa_df["playoff_weekly_ev"].head(15).mean()) if len(fa_df) > 0 else replacement_ev

    def team_lineup_value(pids: list[str], extra_spots: int = 0) -> tuple[float, float]:
        evs: dict[str, float] = {}
        po_evs: dict[str, float] = {}
        pos: dict[str, tuple[str, ...]] = {}
        for pid in pids:
            row = val_map.get(pid)
            info = snapshot.players_db.get(pid)
            if not info:
                continue
            evs[pid] = float(row["weekly_lockin_ev"]) if row else 15.0
            po_evs[pid] = float(row["playoff_weekly_ev"]) if row else 15.0
            pos[pid] = info.fantasy_positions
        for k in range(max(0, extra_spots)):
            rep_id = f"__WAIVER_{k}__"
            evs[rep_id] = replacement_ev
            po_evs[rep_id] = replacement_po_ev
            pos[rep_id] = ("PG", "SG", "SF", "PF", "C")

        assign, _ = optimize_lineup(evs, snapshot.roster_positions, pos)
        start_ev = sum(evs[p] for _, p in assign)
        start_po = sum(po_evs[p] for _, p in assign)
        return float(start_ev), float(start_po)

    a_before_ev, a_before_po = team_lineup_value(team_a.players)
    b_before_ev, b_before_po = team_lineup_value(team_b.players)

    a_after_pids = [p for p in team_a.players if p not in give_a] + give_b
    b_after_pids = [p for p in team_b.players if p not in give_b] + give_a
    a_extra = max(0, len(give_a) - len(give_b))
    b_extra = max(0, len(give_b) - len(give_a))

    a_after_ev, a_after_po = team_lineup_value(a_after_pids, extra_spots=a_extra)
    b_after_ev, b_after_po = team_lineup_value(b_after_pids, extra_spots=b_extra)

    return {
        "team_a": team_a.display_name,
        "team_b": team_b.display_name,
        "a_before_weekly_ev": a_before_ev,
        "a_after_weekly_ev": a_after_ev,
        "a_delta_weekly_ev": a_after_ev - a_before_ev,
        "a_delta_playoff_ev": a_after_po - a_before_po,
        "b_before_weekly_ev": b_before_ev,
        "b_after_weekly_ev": b_after_ev,
        "b_delta_weekly_ev": b_after_ev - b_before_ev,
        "b_delta_playoff_ev": b_after_po - b_before_po,
        "replacement_weekly_ev": replacement_ev,
    }
