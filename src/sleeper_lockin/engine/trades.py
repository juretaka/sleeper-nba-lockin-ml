"""Rest-of-season (ROS) Healthy vs Injury-Adjusted Valuations & N-for-M Trade Evaluator."""

from __future__ import annotations

from math import exp, log
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState, build_player_bio_map_from_db
from sleeper_lockin.engine.breakout import compute_role_stickiness_and_breakout_profiles
from sleeper_lockin.engine.lockin_dp import _pos_bucket_from_sleeper, optimize_lineup, solve_ev_dp
from sleeper_lockin.features import V6_FEATURES, build_live_player_features, compute_player_durability_stats
from sleeper_lockin.model import LockInHybridModel
from sleeper_lockin.utils import calc_fpts_vec

_ROS_SOFT_TISSUE_PARTS = (
    "hamstring", "groin", "calf", "quad", "achilles", "knee", "acl", "mcl",
    "meniscus", "ankle", "foot", "hip", "back", "lower back", "concussion",
    "head", "neck", "shoulder", "oblique",
)


def default_ros_health_prob(
    injury_status: str | None,
    *,
    age: float | None = None,
    avail_rate: float | None = None,
    height_in: float | None = None,
    injury_body_part: str | None = None,
) -> float:
    """Realistic ROS per-game availability weight incorporating age, durability, height, and body part."""
    if injury_status in {"IR", "OFS", "SUS"}:
        base_p, lo, hi = 0.35, 0.15, 0.55
    elif injury_status == "Out":
        base_p, lo, hi = 0.70, 0.40, 0.84
    elif injury_status in {"DTD", "Questionable", "GTD"}:
        base_p, lo, hi = 0.85, 0.48, 0.92
    elif injury_status == "Doubtful":
        base_p, lo, hi = 0.65, 0.35, 0.80
    elif injury_status == "Probable":
        base_p, lo, hi = 0.93, 0.65, 0.97
    else:
        base_p, lo, hi = 0.96, 0.68, 0.985

    delta = 0.0
    if avail_rate is not None:
        delta += 1.65 * (float(avail_rate) - 0.85)
    if age is not None:
        delta -= 0.028 * max(0.0, float(age) - 28.0)
    if height_in is not None:
        delta -= 0.022 * max(0.0, float(height_in) - 80.0)
    if injury_body_part and injury_status in {"IR", "OFS", "Out", "Doubtful", "DTD", "Questionable", "GTD", "Probable"}:
        bp = str(injury_body_part).lower()
        if any(kw in bp for kw in _ROS_SOFT_TISSUE_PARTS):
            delta -= 0.12

    if abs(delta) < 1e-9:
        return base_p
    logit_p = log(base_p / (1.0 - base_p)) + delta
    p_out = 1.0 / (1.0 + exp(-max(-10.0, min(10.0, logit_p))))
    return float(np.clip(p_out, lo, hi))


def compute_ros_valuations(
    history_df: pd.DataFrame,
    future_schedule_df: pd.DataFrame,
    playoff_start_date: str,
    playoff_end_date: str,
    snapshot: LeagueSnapshot,
    model: LockInHybridModel,
    health_overrides: Mapping[str, float] | None = None,
    n_sims: int = 3_000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Compute Healthy-Only and Injury-Adjusted ROS & Playoff Weeks 22-24 Lock-In EVs."""
    hist = history_df.copy()
    hist["fpts"] = calc_fpts_vec(hist, scoring=snapshot.scoring_settings)
    latest_season = int(hist["season"].max())
    hist_cur = hist[hist["season"] == latest_season].sort_values(["game_date", "game_id"]).copy()
    hist_prev = hist[hist["season"] < latest_season]

    dur_map = compute_player_durability_stats(history_df)
    profiles, ir_vac_keep = compute_role_stickiness_and_breakout_profiles(
        history_df, snapshot, durability_map=dur_map
    )

    player_team_map: dict[str, str] = {}
    player_pos_map: dict[str, str] = {}
    info_by_key: dict[str, PlayerInfo] = {}
    for pid in snapshot.rostered_ids:
        info = snapshot.players_db.get(pid)
        if info and info.team:
            player_team_map[info.player_key] = info.team
            player_pos_map[info.player_key] = _pos_bucket_from_sleeper(info.fantasy_positions)
            info_by_key[info.player_key] = info

    # Prefer ACT / rostered entry per player_key for FA lookup
    best_fa_info: dict[str, PlayerInfo] = {}
    fa_ranks: dict[str, tuple[int, int]] = {}
    for pid, info in snapshot.players_db.items():
        if not info.team or info.player_key in player_team_map:
            continue
        rk = (1 if info.status == "ACT" else 0, 1 if info.birth_date else 0)
        if info.player_key not in best_fa_info or rk > fa_ranks[info.player_key]:
            fa_ranks[info.player_key] = rk
            best_fa_info[info.player_key] = info

    avg_by_key = hist_cur.groupby("player_key")["fpts"].mean().to_dict()
    gp_by_key = hist_cur.groupby("player_key")["fpts"].count().to_dict()
    last5_by_key = hist_cur.groupby("player_key")["fpts"].apply(lambda s: float(s.tail(5).mean())).to_dict()
    prev_avg_by_key: dict[str, float] = {}
    if len(hist_prev) > 0:
        pmax = int(hist_prev["season"].max())
        prev_avg_by_key = hist_prev[hist_prev["season"] == pmax].groupby("player_key")["fpts"].mean().to_dict()
    del hist, hist_cur, hist_prev

    active_fas = [
        pk
        for pk, info in best_fa_info.items()
        if info.injury_status not in {"Out", "IR", "OFS", "SUS"} and gp_by_key.get(pk, 0) >= 2
    ]
    active_fas.sort(
        key=lambda pk: max(float(avg_by_key.get(pk, 0.0)), 0.85 * float(last5_by_key.get(pk, 0.0))),
        reverse=True,
    )
    for pk in active_fas[:150]:
        info = best_fa_info[pk]
        player_team_map[pk] = info.team
        player_pos_map[pk] = _pos_bucket_from_sleeper(info.fantasy_positions)
        info_by_key[pk] = info

    ir_fas = [
        pk
        for pk, info in best_fa_info.items()
        if info.injury_status in {"Out", "IR", "OFS"}
        and (
            (gp_by_key.get(pk, 0) >= 3 and float(avg_by_key.get(pk, 0.0)) >= 13.0)
            or float(prev_avg_by_key.get(pk, 0.0)) >= 18.0
        )
    ]
    ir_fas.sort(
        key=lambda pk: max(float(avg_by_key.get(pk, 0.0)), float(prev_avg_by_key.get(pk, 0.0))),
        reverse=True,
    )
    for pk in ir_fas[:25]:
        info = best_fa_info[pk]
        player_team_map[pk] = info.team
        player_pos_map[pk] = _pos_bucket_from_sleeper(info.fantasy_positions)
        info_by_key[pk] = info

    if len(future_schedule_df) == 0 or not player_team_map:
        return pd.DataFrame()

    feat = build_live_player_features(
        history_df=history_df,
        upcoming_games_df=future_schedule_df,
        player_team_map=player_team_map,
        injured_out_keys_by_team=snapshot.injured_out_keys_by_team,
        scoring=snapshot.scoring_settings,
        player_pos_map=player_pos_map,
        player_bio_map=build_player_bio_map_from_db(snapshot.players_db),
        durability_map=dur_map,
    )
    if len(feat) == 0:
        return pd.DataFrame()

    # Decay short-term injury vacuum beyond 14 days so temporary fill-ins don't keep full vacuum all season
    X = feat[V6_FEATURES].to_numpy(dtype=float, copy=True)
    decay_cutoff = feat["game_date"].min() + pd.Timedelta(days=14)
    late_mask = (feat["game_date"] >= decay_cutoff).to_numpy(dtype=bool)
    if bool(late_mask.any()):
        keep_mult = feat.loc[late_mask, "team"].map(ir_vac_keep).fillna(0.15).to_numpy(dtype=float)
        for vcol in ("teammate_fpts_vacuum", "same_pos_min_vacuum", "team_min_vacuum"):
            if vcol in V6_FEATURES:
                X[late_mask, V6_FEATURES.index(vcol)] *= keep_mult

    preds = model.predict(X)
    del X
    feat["pred_mu"] = preds["mu"]
    feat["pred_down_sd"] = preds["down_sd"]
    feat["pred_up_sd"] = preds["up_sd"]
    if bool(late_mask.any()):
        role_mult_arr = np.array(
            [float((profiles.get(pk) or {}).get("ros_role_mult", 1.0)) for pk in feat.loc[late_mask, "player_key"]],
            dtype=float,
        )
        feat.loc[late_mask, "pred_mu"] = feat.loc[late_mask, "pred_mu"].to_numpy(dtype=float) * role_mult_arr
        feat.loc[late_mask, "pred_down_sd"] = feat.loc[late_mask, "pred_down_sd"].to_numpy(dtype=float) * np.maximum(0.85, role_mult_arr)
        feat.loc[late_mask, "pred_up_sd"] = feat.loc[late_mask, "pred_up_sd"].to_numpy(dtype=float) * np.maximum(0.85, role_mult_arr)

    feat = feat.sort_values(["player_key", "game_date"]).reset_index(drop=True)
    po_start = pd.Timestamp(playoff_start_date)
    po_end = pd.Timestamp(playoff_end_date)
    week_ids = feat["game_date"].dt.to_period("W-SUN").astype(str).to_numpy()
    pks_arr = feat["player_key"].to_numpy()
    gdates_arr = feat["game_date"].to_numpy()
    mus_arr = feat["pred_mu"].to_numpy(dtype=float)
    downs_arr = feat["pred_down_sd"].to_numpy(dtype=float)
    ups_arr = feat["pred_up_sd"].to_numpy(dtype=float)
    b2bs_arr = feat["is_b2b"].to_numpy(dtype=float) if "is_b2b" in feat.columns else np.zeros(len(feat), dtype=float)
    av_arr = feat["player_avail_rate"].to_numpy(dtype=float) if "player_avail_rate" in feat.columns else None
    ee_arr = feat["player_early_exit_rate"].to_numpy(dtype=float) if "player_early_exit_rate" in feat.columns else None
    n_feat = len(pks_arr)
    del feat, preds

    reg_by_pk: dict[str, dict[str, list[tuple[float, float, float, float]]]] = {}
    po_by_pk: dict[str, dict[str, list[tuple[float, float, float, float]]]] = {}
    pk_meta: dict[str, tuple[list[float], list[float], float | None, float]] = {}
    po_start_np = np.datetime64(po_start)
    po_end_np = np.datetime64(po_end)

    for i in range(n_feat):
        pk = str(pks_arr[i])
        gd = gdates_arr[i]
        mu_i = float(mus_arr[i])
        dn_i = float(downs_arr[i])
        up_i = float(ups_arr[i])
        b2b_i = float(b2bs_arr[i])
        wid = str(week_ids[i])
        if pk not in pk_meta:
            pk_meta[pk] = (
                [],
                [],
                float(av_arr[i]) if av_arr is not None else None,
                float(ee_arr[i]) if ee_arr is not None else 0.025,
            )
        m_list, s_list, _, _ = pk_meta[pk]
        m_list.append(mu_i)
        s_list.append(0.5 * (dn_i + up_i))
        if gd < po_start_np:
            reg_by_pk.setdefault(pk, {}).setdefault(wid, []).append((mu_i, dn_i, up_i, b2b_i))
        elif gd <= po_end_np:
            po_by_pk.setdefault(pk, {}).setdefault(wid, []).append((mu_i, dn_i, up_i, b2b_i))

    overrides = health_overrides or {}
    rng = np.random.default_rng(seed + 77)
    rows: list[dict] = []

    for pk, (m_list, s_list, av_col, ee_rate) in pk_meta.items():
        info = info_by_key.get(pk)
        if not info:
            continue
        prof = profiles.get(pk) or {}
        avail_rate = av_col if av_col is not None else prof.get("avail_rate")
        p_inj = float(
            overrides.get(
                info.player_id,
                default_ros_health_prob(
                    info.injury_status,
                    age=info.age,
                    avail_rate=avail_rate,
                    height_in=info.height_in,
                    injury_body_part=info.injury_body_part,
                ),
            )
        )
        p_healthy = 0.96
        same_p = abs(p_inj - p_healthy) < 1e-4

        reg_weeks = reg_by_pk.get(pk, {})
        po_weeks = po_by_pk.get(pk, {})
        reg_games_n = sum(len(v) for v in reg_weeks.values())
        po_games_n = sum(len(v) for v in po_weeks.values())

        reg_inj_evs, reg_inj_sds, reg_hlth_evs = [], [], []
        for g_tuples in reg_weeks.values():
            triples = [(t[0], t[1], t[2]) for t in g_tuples]
            b2b_w = [t[3] for t in g_tuples]
            d_inj, V_inj = solve_ev_dp(
                triples,
                [p_inj] * len(triples),
                n_sims=n_sims,
                rng=rng,
                is_b2b_flags=b2b_w,
                early_exit_prob=ee_rate,
                injury_status=info.injury_status,
            )
            ev_i = float(V_inj[0])
            reg_inj_evs.append(ev_i)
            reg_inj_sds.append(float(np.std(d_inj)))
            if same_p:
                reg_hlth_evs.append(ev_i)
            else:
                _, V_hlth = solve_ev_dp(
                    triples,
                    [p_healthy] * len(triples),
                    n_sims=n_sims,
                    rng=rng,
                    is_b2b_flags=b2b_w,
                    early_exit_prob=ee_rate,
                )
                reg_hlth_evs.append(float(V_hlth[0]))

        po_inj_evs, po_hlth_evs = [], []
        for g_tuples in po_weeks.values():
            triples = [(t[0], t[1], t[2]) for t in g_tuples]
            b2b_w = [t[3] for t in g_tuples]
            _, V_inj = solve_ev_dp(
                triples,
                [p_inj] * len(triples),
                n_sims=n_sims,
                rng=rng,
                is_b2b_flags=b2b_w,
                early_exit_prob=ee_rate,
                injury_status=info.injury_status,
            )
            ev_p = float(V_inj[0])
            po_inj_evs.append(ev_p)
            if same_p:
                po_hlth_evs.append(ev_p)
            else:
                _, V_hlth = solve_ev_dp(
                    triples,
                    [p_healthy] * len(triples),
                    n_sims=n_sims,
                    rng=rng,
                    is_b2b_flags=b2b_w,
                    early_exit_prob=ee_rate,
                )
                po_hlth_evs.append(float(V_hlth[0]))

        ros_pg_mu = float(np.mean(m_list))
        ros_pg_sd = float(np.mean(s_list))
        inj_ev = float(np.mean(reg_inj_evs)) if reg_inj_evs else ros_pg_mu * 1.15 * p_inj
        hlth_ev = float(np.mean(reg_hlth_evs)) if reg_hlth_evs else ros_pg_mu * 1.15
        wk_sd = float(np.mean(reg_inj_sds)) if reg_inj_sds else ros_pg_sd
        po_inj_ev = float(np.mean(po_inj_evs)) if po_inj_evs else inj_ev
        po_hlth_ev = float(np.mean(po_hlth_evs)) if po_hlth_evs else hlth_ev

        rows.append(
            {
                "player_id": info.player_id,
                "player_name": info.full_name,
                "player_key": pk,
                "team": info.team,
                "positions": info.fantasy_positions,
                "injury_status": info.injury_status or "Healthy",
                "ros_health_pct": round(p_inj * 100.0, 0),
                "ros_pg_mu": round(ros_pg_mu, 2),
                "ros_pg_sd": round(ros_pg_sd, 2),
                "weekly_lockin_ev": round(inj_ev, 2),
                "healthy_weekly_ev": round(hlth_ev, 2),
                "injury_discount_ev": round(inj_ev - hlth_ev, 2),
                "weekly_lockin_sd": round(wk_sd, 2),
                "playoff_weekly_ev": round(po_inj_ev, 2),
                "playoff_healthy_ev": round(po_hlth_ev, 2),
                "rem_reg_games": int(reg_games_n),
                "playoff_games": int(po_games_n),
                "rostered": info.player_id in snapshot.rostered_ids,
                "player_age": round(float(prof.get("player_age", info.age or 25.5)), 1),
                "avail_rate_pct": int(round(float(avail_rate if avail_rate is not None else prof.get("avail_rate", 0.85)) * 100.0)),
                "stickiness_pct": int(prof.get("stickiness_pct", 90)),
                "breakout_score": int(prof.get("breakout_score", 50)),
                "ros_role_mult": round(float(prof.get("ros_role_mult", 1.0)), 3),
                "role_tag": str(prof.get("role_tag", "Rotation")),
                "role_reason": str(prof.get("role_reason", "")),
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
    use_healthy_only: bool = False,
) -> dict:
    """Evaluate an N-for-M trade under Injury-Adjusted or Healthy-Only valuations."""
    give_a = list(give_a_ids)
    give_b = list(give_b_ids)
    val_map = ros_df.set_index("player_id").to_dict(orient="index")

    ev_col = "healthy_weekly_ev" if (use_healthy_only and "healthy_weekly_ev" in ros_df.columns) else "weekly_lockin_ev"
    po_col = "playoff_healthy_ev" if (use_healthy_only and "playoff_healthy_ev" in ros_df.columns) else "playoff_weekly_ev"

    fa_df = ros_df[~ros_df["rostered"]]
    replacement_ev = float(fa_df[ev_col].head(15).mean()) if len(fa_df) > 0 else 20.0
    replacement_po_ev = float(fa_df[po_col].head(15).mean()) if len(fa_df) > 0 else replacement_ev

    def team_lineup_value(pids: list[str], extra_spots: int = 0) -> tuple[float, float]:
        evs: dict[str, float] = {}
        po_evs: dict[str, float] = {}
        pos: dict[str, tuple[str, ...]] = {}
        for pid in pids:
            row = val_map.get(pid)
            info = snapshot.players_db.get(pid)
            if not info:
                continue
            evs[pid] = float(row[ev_col]) if row else 15.0
            po_evs[pid] = float(row[po_col]) if row else 15.0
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
        "mode": "Healthy Only (No Injury)" if use_healthy_only else "Injury-Adjusted ROS",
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
