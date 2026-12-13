"""Skew-Matched Correlated Lock-In DP, Matchup-Aware Cutoffs, and Bipartite Lineup Optimizer."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
from sleeper_lockin.features import V6_FEATURES, build_live_player_features
from sleeper_lockin.model import LockInHybridModel
from sleeper_lockin.utils import calc_fpts_vec

SLOT_ELIGIBILITY: dict[str, set[str]] = {
    "PG": {"PG"},
    "SG": {"SG"},
    "G": {"PG", "SG"},
    "SF": {"SF"},
    "PF": {"PF"},
    "F": {"SF", "PF"},
    "C": {"C"},
    "UTIL": {"PG", "SG", "SF", "PF", "C", "G", "F", "UTIL"},
}


def simulate_skewed_draws(
    mu: float,
    down_sd: float,
    up_sd: float,
    n_sims: int,
    rng: np.random.Generator,
    game_shock: np.ndarray | None = None,
    rho: float = 0.20,
) -> np.ndarray:
    """Sample positive skewed outcomes preserving learned q16/q84 asymmetry and game correlation."""
    mu_safe = max(1.0, float(mu))
    d_sd = max(1.5, float(down_sd))
    u_sd = max(1.5, float(up_sd))
    eps = rng.standard_normal(n_sims)
    if game_shock is not None and len(game_shock) == n_sims:
        z = np.sqrt(rho) * game_shock + np.sqrt(1.0 - rho) * eps
    else:
        z = eps

    raw = np.maximum(0.0, np.where(z >= 0.0, mu_safe + u_sd * z, mu_safe + d_sd * z))
    raw_mean = float(np.mean(raw))
    if raw_mean > 0.5:
        raw = raw * (mu_safe / raw_mean)
    return raw


def simulate_gamma_draws(
    mu: float, sd: float, n_sims: int, rng: np.random.Generator
) -> np.ndarray:
    """Symmetric-SD Gamma draw helper (kept for compatibility)."""
    mu_safe = max(1.0, float(mu))
    cv = float(np.clip(float(sd) / max(2.0, mu_safe), 0.14, 0.80))
    return rng.gamma(1.0 / (cv**2), mu_safe * (cv**2), size=n_sims)


def solve_ev_dp(
    game_preds: list[tuple[float, ...]],
    p_plays: list[float] | None = None,
    bench_mu: float | None = None,
    sat_finish: bool = False,
    n_sims: int = 40_000,
    rng: np.random.Generator | None = None,
    game_shocks: list[np.ndarray | None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve EV-optimal Lock-In backward induction DP over remaining games."""
    n_g = len(game_preds)
    if n_g == 0:
        return np.zeros(n_sims, dtype=float), np.array([0.0], dtype=float)

    gen = rng or np.random.default_rng(2026)
    probs = p_plays if p_plays is not None else [0.96] * n_g
    draws: list[np.ndarray] = []
    for i, gp in enumerate(game_preds):
        mu = float(gp[0])
        if len(gp) >= 3:
            down_sd, up_sd = float(gp[1]), float(gp[2])
        else:
            down_sd = up_sd = float(gp[1])
        shock = game_shocks[i] if game_shocks and i < len(game_shocks) else None
        sim = simulate_skewed_draws(mu, down_sd, up_sd, n_sims, gen, game_shock=shock)
        draws.append(np.where(gen.random(n_sims) < probs[i], sim, 0.0))

    V = np.zeros(n_g, dtype=float)
    if sat_finish and bench_mu is not None and bench_mu > 0:
        V[-1] = float(np.mean(np.maximum(draws[-1], bench_mu)))
    elif bench_mu is not None and bench_mu > 0:
        bench_d = simulate_skewed_draws(bench_mu, 5.5, 6.5, n_sims, gen)
        V[-1] = 0.5 * float(np.mean(draws[-1])) + 0.5 * float(
            np.mean(np.maximum(draws[-1], bench_d))
        )
    else:
        V[-1] = float(np.mean(draws[-1]))

    for i in range(n_g - 2, -1, -1):
        V[i] = float(np.mean(np.maximum(draws[i], V[i + 1])))

    out = np.full(n_sims, -1.0, dtype=float)
    for i in range(n_g - 1):
        take = (out < 0) & (draws[i] >= V[i + 1])
        out[take] = draws[i][take]

    rem = out < 0
    if sat_finish and bench_mu is not None and bench_mu > 0:
        bench_d = simulate_skewed_draws(bench_mu, 5.5, 6.5, n_sims, gen)
        take_sat = rem & (draws[-1] >= bench_mu)
        out[take_sat] = draws[-1][take_sat]
        out[out < 0] = bench_d[out < 0]
    elif bench_mu is not None and bench_mu > 0:
        bench_d = simulate_skewed_draws(bench_mu, 5.5, 6.5, n_sims, gen)
        use_b = rem & (gen.random(n_sims) < 0.5) & (draws[-1] < bench_mu)
        out[use_b] = bench_d[use_b]
        out[out < 0] = draws[-1][out < 0]
    else:
        out[rem] = draws[-1][rem]

    return out, V


def solve_matchup_aware_cutoff(
    current_score: float | None,
    remaining_draws: np.ndarray,
    other_team_draws: np.ndarray,
    opp_team_draws: np.ndarray,
) -> dict[str, float | str | None]:
    """Compute exact Win%-optimal Lock cutoff and Lock vs Pass Win% delta."""
    diff = other_team_draws - opp_team_draws
    p_win_pass = float(np.mean((remaining_draws + diff) > 0.0))
    win_opt_cutoff = float(max(0.0, np.quantile(-diff, np.clip(p_win_pass, 0.001, 0.999))))

    if current_score is None:
        return {
            "p_win_pass": p_win_pass,
            "p_win_lock": None,
            "win_prob_delta": None,
            "win_opt_cutoff": win_opt_cutoff,
            "recommendation": "UPCOMING",
        }

    p_win_lock = float(np.mean((float(current_score) + diff) > 0.0))
    delta = p_win_lock - p_win_pass
    rec = "LOCK" if delta >= 0.0 else "PASS"
    return {
        "p_win_pass": p_win_pass,
        "p_win_lock": p_win_lock,
        "win_prob_delta": delta,
        "win_opt_cutoff": win_opt_cutoff,
        "recommendation": rec,
    }


def eligible_slots_for_player(
    fantasy_positions: Iterable[str],
    roster_positions: Iterable[str],
) -> list[str]:
    """Return ordered unique legal starting slots for a player in a league."""
    fpos = {str(p).upper() for p in (fantasy_positions or ())}
    out: list[str] = []
    seen: set[str] = set()
    for slot in roster_positions:
        s = str(slot).upper()
        if s in {"BN", "IR", "TAXI"} or s in seen:
            continue
        allowed = SLOT_ELIGIBILITY.get(s, SLOT_ELIGIBILITY["UTIL"])
        if s == "UTIL" or (fpos & allowed):
            out.append(s)
            seen.add(s)
    return out


def optimize_lineup(
    player_evs: Mapping[str, float],
    roster_positions: Iterable[str],
    player_positions: Mapping[str, tuple[str, ...]],
    pinned_slots: Mapping[str, str] | None = None,
    must_start_pids: Iterable[str] | None = None,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Assign players to legal starting slots maximizing total EV, honoring pinned slots."""
    active_slots = [s for s in roster_positions if s not in {"BN", "IR", "TAXI"}]
    pids = list(player_evs.keys())
    if not active_slots or not pids:
        return [], pids

    avail_indices = list(range(len(active_slots)))
    remaining_pids = list(pids)
    used_pids: set[str] = set()
    indexed_assignments: list[tuple[int, str, str]] = []

    if pinned_slots:
        for pid, desired_raw in pinned_slots.items():
            if pid not in player_evs or pid in used_pids:
                continue
            desired = str(desired_raw).strip().upper()
            fpos = {str(p).upper() for p in player_positions.get(pid, ("UTIL",))}
            allowed = SLOT_ELIGIBILITY.get(desired, SLOT_ELIGIBILITY["UTIL"])
            if desired != "UTIL" and not (fpos & allowed):
                continue
            match_idx = next((idx for idx in avail_indices if active_slots[idx] == desired), None)
            if match_idx is not None:
                avail_indices.remove(match_idx)
                remaining_pids.remove(pid)
                used_pids.add(pid)
                indexed_assignments.append((match_idx, active_slots[match_idx], pid))

    if avail_indices and remaining_pids:
        n_slots = len(avail_indices)
        n_players = len(remaining_pids)
        inelig_penalty = 1e6
        must_start = set(must_start_pids or ())
        cost = np.full((n_slots, n_players), inelig_penalty, dtype=float)
        for i, slot_idx in enumerate(avail_indices):
            slot = active_slots[slot_idx]
            allowed = SLOT_ELIGIBILITY.get(slot, SLOT_ELIGIBILITY["UTIL"])
            for j, pid in enumerate(remaining_pids):
                fpos = {str(p).upper() for p in player_positions.get(pid, ("UTIL",))}
                if slot == "UTIL" or (fpos & allowed):
                    priority_bonus = 1e4 if pid in must_start else 0.0
                    cost[i, j] = -float(player_evs[pid]) - priority_bonus

        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < inelig_penalty / 2:
                slot_idx = avail_indices[r]
                pid = remaining_pids[c]
                indexed_assignments.append((slot_idx, active_slots[slot_idx], pid))
                used_pids.add(pid)

    indexed_assignments.sort(key=lambda item: item[0])
    assignments = [(slot_name, pid) for _, slot_name, pid in indexed_assignments]
    bench = [pid for pid in pids if pid not in used_pids]
    bench.sort(key=lambda p: player_evs[p], reverse=True)
    return assignments, bench


@dataclass
class PlayerWeekPlan:
    player_id: str
    player_name: str
    player_key: str
    team: str
    positions: tuple[str, ...]
    injury_status: str | None
    slot: str
    status: str  # FINAL, LOCKED_EARLIER, LOCKED_USER, PLAYED_OPEN, UPCOMING, OUT
    sleeper_score: float
    remaining_games: list[dict]
    ev_total: float
    ev_cutoff_next: float | None
    win_opt_cutoff: float | None
    p_win_lock: float | None
    p_win_pass: float | None
    win_prob_delta: float | None
    recommendation: str
    draws: np.ndarray
    sleeper_slot: str = "BN"
    can_lock_prior: bool = True
    lock_ineligible_reason: str | None = None


def _p_play_from_injury(inj: str | None) -> float:
    if inj in {"Out", "IR", "OFS", "SUS"}:
        return 0.0
    if inj == "Doubtful":
        return 0.20
    if inj in {"DTD", "Questionable", "GTD"}:
        return 0.65
    if inj == "Probable":
        return 0.90
    return 0.96


def _pos_bucket_from_sleeper(fpos: tuple[str, ...]) -> str:
    s = set(fpos)
    if "C" in s:
        return "C"
    if s & {"PG", "SG", "G"}:
        return "G"
    return "F"


def _predict_player_games(
    player_ids: Iterable[str],
    snapshot: LeagueSnapshot,
    history_df: pd.DataFrame,
    rem_sched: pd.DataFrame,
    model: LockInHybridModel,
) -> dict[str, list[dict]]:
    """Build v6 live features and predict remaining games once for a player set."""
    player_team_map: dict[str, str] = {}
    player_pos_map: dict[str, str] = {}
    for pid in player_ids:
        info = snapshot.players_db.get(pid)
        if info:
            player_team_map[info.player_key] = info.team
            player_pos_map[info.player_key] = _pos_bucket_from_sleeper(info.fantasy_positions)

    feat_df = build_live_player_features(
        history_df=history_df,
        upcoming_games_df=rem_sched,
        player_team_map=player_team_map,
        injured_out_keys_by_team=snapshot.injured_out_keys_by_team,
        scoring=snapshot.scoring_settings,
        player_pos_map=player_pos_map,
    )

    preds_by_key: dict[str, list[dict]] = {}
    if len(feat_df) > 0:
        preds = model.predict(feat_df[V6_FEATURES].to_numpy(dtype=float))
        feat_df = feat_df.copy()
        feat_df["pred_mu"] = preds["mu"]
        feat_df["pred_q16"] = preds["q16"]
        feat_df["pred_q84"] = preds["q84"]
        feat_df["pred_sd"] = preds["sd"]
        feat_df["pred_down_sd"] = preds["down_sd"]
        feat_df["pred_up_sd"] = preds["up_sd"]
        feat_df["pred_minutes"] = preds["pred_minutes"]
        for pk, grp in feat_df.sort_values("game_date").groupby("player_key"):
            preds_by_key[pk] = [
                {
                    "game_id": str(r.game_id),
                    "date": str(r.game_date.date()),
                    "label": f"{r.game_date.strftime('%m/%d')} {'vs' if r.home else '@'} {r.opponent}"
                    + (" [Cup]" if r.is_nba_cup else ""),
                    "mu": float(r.pred_mu),
                    "q16": float(r.pred_q16),
                    "q84": float(r.pred_q84),
                    "sd": float(r.pred_sd),
                    "down_sd": float(r.pred_down_sd),
                    "up_sd": float(r.pred_up_sd),
                    "pred_minutes": float(r.pred_minutes),
                    "vegas_total": float(r.vegas_total),
                    "implied_team_total": float(r.implied_team_total),
                    "abs_spread": float(r.abs_spread),
                    "vac": float(r.teammate_fpts_vacuum),
                    "defm": float(r.opp_def_mult),
                    "dvpm": float(r.opp_dvp_mult),
                }
                for r in grp.itertuples(index=False)
            ]
    return preds_by_key


def analyze_team_week(
    team: TeamState,
    snapshot: LeagueSnapshot,
    history_df: pd.DataFrame,
    week_schedule_df: pd.DataFrame,
    model: LockInHybridModel,
    locked_overrides: Mapping[str, bool] | None = None,
    locked_slots: Mapping[str, str] | None = None,
    n_sims: int = 40_000,
    seed: int = 2026,
    game_shock_map: Mapping[str, np.ndarray] | None = None,
    precomputed_preds_by_key: Mapping[str, list[dict]] | None = None,
) -> dict:
    """Project all rostered players using v6 skew-matched correlated DP & optimal lineup."""
    rng = np.random.default_rng(seed + team.roster_id)
    overrides = locked_overrides or {}
    slot_overrides = locked_slots or {}

    active_slots = [s for s in snapshot.roster_positions if s not in {"BN", "IR", "TAXI"}]
    sleeper_slot_by_pid: dict[str, str] = {}
    for idx, raw_pid in enumerate(team.starters):
        if idx >= len(active_slots):
            break
        s_pid = str(raw_pid or "").strip()
        if s_pid and s_pid != "0":
            sleeper_slot_by_pid[s_pid] = active_slots[idx]
    has_sleeper_starters = len(sleeper_slot_by_pid) > 0
    roster_added_map = (getattr(snapshot, "added_at_by_roster", None) or {}).get(team.roster_id, {})

    week_start = (
        pd.to_datetime(week_schedule_df["game_date"]).min()
        if len(week_schedule_df)
        else pd.Timestamp.today()
    )
    week_end = (
        pd.to_datetime(week_schedule_df["game_date"]).max()
        if len(week_schedule_df)
        else pd.Timestamp.today()
    )
    hist_wk = history_df[pd.to_datetime(history_df["game_date"]) >= week_start].copy()
    played_by_key: dict[str, list[float]] = {}
    played_dates_by_key: dict[str, list[pd.Timestamp]] = {}
    played_game_ids: set[str] = set()
    if len(hist_wk) > 0:
        hist_wk["fpts"] = calc_fpts_vec(hist_wk, scoring=snapshot.scoring_settings)
        hist_wk["_game_dt"] = pd.to_datetime(hist_wk["game_date"]).dt.normalize()
        if "game_id" in hist_wk.columns:
            played_game_ids = set(hist_wk["game_id"].astype(str))
        for pk, grp in hist_wk.sort_values("game_date").groupby("player_key"):
            played_by_key[pk] = [float(x) for x in grp["fpts"].tolist()]
            played_dates_by_key[pk] = [pd.Timestamp(x) for x in grp["_game_dt"].tolist()]

    if "game_id" in week_schedule_df.columns and played_game_ids:
        rem_sched = week_schedule_df[
            (~week_schedule_df["completed"])
            & (~week_schedule_df["game_id"].astype(str).isin(played_game_ids))
        ].copy()
    else:
        rem_sched = week_schedule_df[~week_schedule_df["completed"]].copy()
    week_has_rem_games = len(rem_sched) > 0
    today_et = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=5)).tz_localize(None).normalize()

    preds_by_key = (
        precomputed_preds_by_key
        if precomputed_preds_by_key is not None
        else _predict_player_games(team.players, snapshot, history_df, rem_sched, model)
    )

    # Pre-estimate Sunday bench backup EV (used if a starter's week ends Saturday)
    sunday_str = week_end.strftime("%Y-%m-%d")
    bench_sunday_mus: list[float] = []
    for pid in team.players:
        if pid in team.reserve:
            continue
        info = snapshot.players_db.get(pid)
        if not info or _p_play_from_injury(info.injury_status) < 0.8:
            continue
        for g in preds_by_key.get(info.player_key, []):
            if g["date"] == sunday_str:
                bench_sunday_mus.append(g["mu"])
    bench_sunday_mus.sort()
    # Conservative mid-bench backup estimate if available
    default_sunday_bench_mu = float(bench_sunday_mus[0]) if bench_sunday_mus else None

    plans: dict[str, PlayerWeekPlan] = {}
    player_evs: dict[str, float] = {}
    player_pos: dict[str, tuple[str, ...]] = {}
    open_pass_draws: dict[str, np.ndarray] = {}
    open_pass_ev: dict[str, float] = {}
    reserve_set = set(team.reserve)

    for pid in team.players:
        info = snapshot.players_db.get(pid)
        if not info:
            continue
        pk = info.player_key
        sleeper_pts = float(team.players_points.get(pid, 0.0))
        rem_games = [dict(g) for g in preds_by_key.get(pk, [])]
        p_play_val = _p_play_from_injury(info.injury_status)
        played_scores = played_by_key.get(pk, [])
        played_dates = played_dates_by_key.get(pk, [])

        sleeper_slot = "IR" if pid in reserve_set else sleeper_slot_by_pid.get(pid, "BN")
        on_bench_in_sleeper = has_sleeper_starters and (pid not in sleeper_slot_by_pid)
        added_ms = roster_added_map.get(pid)
        added_after_games = False
        if added_ms and played_dates:
            added_et_date = (
                pd.Timestamp(int(added_ms), unit="ms", tz="UTC") - pd.Timedelta(hours=5)
            ).tz_localize(None).normalize()
            if added_et_date > max(played_dates):
                added_after_games = True
        elif added_ms and sleeper_pts > 0 and not played_dates:
            # New pickup still showing prior-week/other-team points without a game since add
            added_after_games = on_bench_in_sleeper

        if added_after_games and on_bench_in_sleeper:
            can_lock_prior = False
            inelig_reason: str | None = "New Pickup (Bench)"
        elif added_after_games:
            can_lock_prior = False
            inelig_reason = "New Pickup"
        elif on_bench_in_sleeper:
            can_lock_prior = False
            inelig_reason = "Bench"
        else:
            can_lock_prior = True
            inelig_reason = None

        user_locked = overrides.get(pid)
        if user_locked is True:
            status = "LOCKED_USER"
        elif not can_lock_prior:
            # Bench players and post-game waiver pickups cannot retroactively lock prior scores.
            if len(rem_games) > 0:
                status = "OUT" if p_play_val == 0.0 else "UPCOMING"
            else:
                status = "OUT"
        elif user_locked is False and len(rem_games) > 0:
            status = "PLAYED_OPEN" if (sleeper_pts > 0 or played_scores) else "UPCOMING"
        elif len(rem_games) == 0:
            status = "WEEK_DONE" if week_has_rem_games else "FINAL"
        elif len(played_scores) >= 2 and sleeper_pts > 0:
            matches_last = abs(sleeper_pts - played_scores[-1]) <= 0.25
            matches_earlier = any(abs(sleeper_pts - s) <= 0.25 for s in played_scores[:-1])
            last_game_is_prior_day = bool(played_dates and played_dates[-1] < today_et)
            status = (
                "LOCKED_EARLIER"
                if (matches_earlier and not matches_last and last_game_is_prior_day)
                else "PLAYED_OPEN"
            )
        elif sleeper_pts > 0:
            status = "PLAYED_OPEN"
        elif p_play_val == 0.0 and sleeper_pts == 0.0:
            status = "OUT"
        else:
            status = "UPCOMING"

        if status in {"FINAL", "WEEK_DONE", "LOCKED_EARLIER", "LOCKED_USER"}:
            draws = np.full(n_sims, sleeper_pts, dtype=float)
            ev_total = sleeper_pts
            ev_cutoff_next = None
            rec = "KEEP" if status == "WEEK_DONE" else "LOCKED"
        elif status == "OUT" or not rem_games:
            eff_pts = sleeper_pts if (can_lock_prior or user_locked is True) else 0.0
            draws = np.full(n_sims, eff_pts, dtype=float)
            ev_total = eff_pts
            ev_cutoff_next = None
            rec = "INELIGIBLE" if (not can_lock_prior and user_locked is not True) else "OUT"
        else:
            g_triples = [(g["mu"], g["down_sd"], g["up_sd"]) for g in rem_games]
            shocks = [game_shock_map.get(g["game_id"]) for g in rem_games] if game_shock_map else None
            p_list = [p_play_val] * len(g_triples)
            finishes_before_sun = rem_games[-1]["date"] < sunday_str
            b_mu = default_sunday_bench_mu if finishes_before_sun else None
            rem_draws, V = solve_ev_dp(
                g_triples,
                p_list,
                bench_mu=b_mu,
                sat_finish=finishes_before_sun,
                n_sims=n_sims,
                rng=rng,
                game_shocks=shocks,
            )
            for idx_g, g_dict in enumerate(rem_games):
                g_dict["ev_cutoff"] = (
                    round(float(V[idx_g + 1]), 1) if (idx_g + 1) < len(V) else None
                )
            ev_rem = float(V[0])
            if status == "PLAYED_OPEN":
                open_pass_draws[pid] = rem_draws
                open_pass_ev[pid] = ev_rem
                if sleeper_pts >= ev_rem:
                    draws = np.full(n_sims, sleeper_pts, dtype=float)
                    ev_total = sleeper_pts
                    rec = "LOCK (EV)"
                else:
                    draws = rem_draws
                    ev_total = ev_rem
                    rec = "PASS (EV)"
                ev_cutoff_next = ev_rem
            else:
                draws = rem_draws
                ev_total = ev_rem
                ev_cutoff_next = float(V[1]) if len(V) > 1 else None
                rec = "UPCOMING"

        if pid not in reserve_set:
            player_evs[pid] = ev_total
            player_pos[pid] = info.fantasy_positions

        plans[pid] = PlayerWeekPlan(
            player_id=pid,
            player_name=info.full_name,
            player_key=pk,
            team=info.team,
            positions=info.fantasy_positions,
            injury_status=info.injury_status,
            slot="IR" if pid in reserve_set else "BN",
            status=status,
            sleeper_score=sleeper_pts,
            remaining_games=rem_games,
            ev_total=ev_total,
            ev_cutoff_next=ev_cutoff_next,
            win_opt_cutoff=None,
            p_win_lock=None,
            p_win_pass=None,
            win_prob_delta=None,
            recommendation=rec,
            draws=draws,
            sleeper_slot=sleeper_slot,
            can_lock_prior=can_lock_prior,
            lock_ineligible_reason=inelig_reason,
        )

    effective_pinned_slots: dict[str, str] = {}
    must_start_pids: set[str] = set()
    for pid, plan in plans.items():
        if pid in reserve_set:
            continue
        explicit_slot = slot_overrides.get(pid)
        is_locked_plan = plan.status in {"LOCKED_USER", "LOCKED_EARLIER", "FINAL"}
        if explicit_slot and (is_locked_plan or overrides.get(pid) is True):
            effective_pinned_slots[pid] = str(explicit_slot).strip().upper()
            must_start_pids.add(pid)
        elif plan.status in {"LOCKED_EARLIER", "FINAL"} and pid in sleeper_slot_by_pid:
            effective_pinned_slots[pid] = sleeper_slot_by_pid[pid]
            must_start_pids.add(pid)
        elif plan.status == "LOCKED_USER":
            must_start_pids.add(pid)

    assignments, bench_ids = optimize_lineup(
        player_evs,
        snapshot.roster_positions,
        player_pos,
        pinned_slots=effective_pinned_slots,
        must_start_pids=must_start_pids,
    )
    starter_ids = [pid for _, pid in assignments]
    for slot_name, pid in assignments:
        plans[pid].slot = slot_name
    for plan in plans.values():
        if plan.status == "WEEK_DONE":
            plan.recommendation = "SWAP OUT" if plan.slot in {"BN", "IR"} else "KEEP"

    if starter_ids:
        total_draws = np.sum([plans[pid].draws for pid in starter_ids], axis=0)
    else:
        total_draws = np.zeros(n_sims, dtype=float)

    return {
        "team": team,
        "plans": plans,
        "assignments": assignments,
        "starter_ids": starter_ids,
        "bench_ids": bench_ids,
        "effective_pinned_slots": effective_pinned_slots,
        "must_start_pids": sorted(must_start_pids),
        "open_pass_draws": open_pass_draws,
        "open_pass_ev": open_pass_ev,
        "total_draws": total_draws,
        "mean": float(np.mean(total_draws)),
        "sd": float(np.std(total_draws)),
        "p10": float(np.percentile(total_draws, 10)),
        "p90": float(np.percentile(total_draws, 90)),
    }


def _build_slot_reason(
    best_opt: dict,
    runner_up: dict | None,
    posture_label: str,
    n_avail: int,
) -> str:
    b_slot = str(best_opt["slot"])
    if runner_up is None or n_avail <= 1:
        return f"Only open legal slot ({b_slot}) under {posture_label}."

    r_slot = str(runner_up["slot"])
    st_win_diff = (
        (best_opt["static_win_prob"] - runner_up["static_win_prob"]) * 100.0
        if (best_opt.get("static_win_prob") is not None and runner_up.get("static_win_prob") is not None)
        else 0.0
    )
    st_ev_diff = float(best_opt["static_ev"]) - float(runner_up["static_ev"])
    fl_win_diff = (
        (best_opt["flex_win_prob"] - runner_up["flex_win_prob"]) * 100.0
        if (best_opt.get("flex_win_prob") is not None and runner_up.get("flex_win_prob") is not None)
        else 0.0
    )
    fl_ev_diff = float(best_opt["flex_ev"]) - float(runner_up["flex_ev"])
    p10_diff = float(best_opt["flex_p10"]) - float(runner_up["flex_p10"])
    p90_diff = float(best_opt["flex_p90"]) - float(runner_up["flex_p90"])

    if abs(st_win_diff) >= 0.25 or abs(st_ev_diff) >= 0.5:
        parts = []
        if abs(st_win_diff) >= 0.25:
            parts.append(f"{st_win_diff:+.1f}% Win%")
        if abs(st_ev_diff) >= 0.5:
            parts.append(f"{st_ev_diff:+.1f} EV")
        return f"Best slot: {b_slot} — avoids blocking optimal starters ({', '.join(parts)} vs {r_slot})."

    if abs(fl_ev_diff) >= 0.15 or abs(fl_win_diff) >= 0.15:
        detail = [f"{fl_ev_diff:+.1f} Flex EV"]
        if abs(fl_win_diff) >= 0.15:
            detail.append(f"{fl_win_diff:+.1f}% Recourse Win%")
        if abs(p10_diff) >= 0.4 and "Floor" in posture_label:
            detail.append(f"P10 {p10_diff:+.1f}")
        elif abs(p90_diff) >= 0.4:
            detail.append(f"P90 {p90_diff:+.1f}")
        return (
            f"Best slot: {b_slot} — keeps {r_slot} flex open for bench/upside "
            f"({', '.join(detail)} vs {r_slot}; {posture_label})."
        )

    return f"Best slot: {b_slot} — consumes tighter position first to keep {r_slot} open ({posture_label})."


def evaluate_lock_slot_options(
    target_pid: str,
    my_res: dict,
    roster_positions: Iterable[str],
    opp_tot: np.ndarray | None = None,
    baseline_win_prob: float | None = None,
    n_eval_sims: int = 1200,
) -> dict:
    """Simulate every legal lock slot for `target_pid` across open-roster & bench recourse scenarios."""
    plans: dict[str, PlayerWeekPlan] = my_res["plans"]
    target_plan = plans[target_pid]
    team: TeamState = my_res["team"]
    reserve_set = set(team.reserve)

    if baseline_win_prob is not None and baseline_win_prob >= 0.62:
        posture, posture_label = "safe", "Protect Floor"
    elif baseline_win_prob is not None and baseline_win_prob <= 0.40:
        posture, posture_label = "risky", "Hunt Ceiling"
    else:
        posture, posture_label = "balanced", "Balanced EV"

    total_draws = my_res["total_draws"]
    n_tot = len(total_draws)
    m_sims = min(max(1, int(n_eval_sims)), max(1, n_tot))
    idx_sub = (
        np.linspace(0, n_tot - 1, num=m_sims, dtype=int)
        if n_tot > m_sims
        else np.arange(n_tot, dtype=int)
    )
    opp_sub = (
        np.asarray(opp_tot, dtype=float)[idx_sub]
        if opp_tot is not None and len(opp_tot) >= n_tot
        else None
    )

    active_slots = [s for s in roster_positions if s not in {"BN", "IR", "TAXI"}]
    non_ir_pids = [pid for pid in team.players if pid in plans and pid not in reserve_set]

    base_pinned = {
        pid: slot
        for pid, slot in (my_res.get("effective_pinned_slots") or {}).items()
        if pid != target_pid and pid in plans and pid not in reserve_set
    }
    other_must_start_all = {
        pid
        for pid in (my_res.get("must_start_pids") or [])
        if pid != target_pid and pid not in base_pinned and pid in plans and pid not in reserve_set
    }

    elig_slots = eligible_slots_for_player(target_plan.positions, roster_positions)
    options: list[dict] = []

    for slot_cand in elig_slots:
        avail = list(active_slots)
        pinned_sum = np.zeros(len(idx_sub), dtype=float)
        pinned_pids: set[str] = set()
        pin_valid = True
        test_pins = {**base_pinned, target_pid: slot_cand}
        for ppid, pslot in test_pins.items():
            if pslot not in avail:
                pin_valid = False
                break
            avail.remove(pslot)
            pinned_pids.add(ppid)
            p_val = target_plan.sleeper_score if ppid == target_pid else plans[ppid].sleeper_score
            pinned_sum += float(p_val)

        if not pin_valid:
            options.append(
                {
                    "slot": slot_cand,
                    "available": False,
                    "reason": "Occupied by another locked player",
                }
            )
            continue

        rem_pids = [q for q in non_ir_pids if q not in pinned_pids]
        rem_evs = {q: plans[q].ev_total for q in rem_pids}
        rem_pos = {q: plans[q].positions for q in rem_pids}
        must_rem = other_must_start_all & set(rem_pids)

        # 1. Static optimal lineup (apples-to-apples with baseline win odds)
        static_assign, _ = optimize_lineup(rem_evs, avail, rem_pos, must_start_pids=must_rem)
        static_starter_set = {q for _, q in static_assign}
        static_draws = pinned_sum.copy()
        for _, q in static_assign:
            static_draws += plans[q].draws[idx_sub]

        static_ev = float(np.mean(static_draws))
        static_p10 = float(np.percentile(static_draws, 10))
        static_p90 = float(np.percentile(static_draws, 90))
        static_sd = float(np.std(static_draws))
        static_wp = float(np.mean(static_draws > opp_sub)) if opp_sub is not None else None

        # 2. Full stochastic slot-constrained recourse (re-optimizes open slots & bench per scenario)
        n_s = len(avail)
        n_p = len(rem_pids)
        if n_s > 0 and n_p > 0:
            inelig = np.ones((n_s, n_p), dtype=bool)
            for i, sl in enumerate(avail):
                alw = SLOT_ELIGIBILITY.get(sl, SLOT_ELIGIBILITY["UTIL"])
                for j, q in enumerate(rem_pids):
                    fpos = {str(x).upper() for x in rem_pos[q]}
                    if sl == "UTIL" or (fpos & alw):
                        inelig[i, j] = False

            mat_draws = np.vstack([plans[q].draws[idx_sub] for q in rem_pids])
            must_vec = np.array([1e4 if q in must_rem else 0.0 for q in rem_pids], dtype=float)
            non_static_mask = np.array([q not in static_starter_set for q in rem_pids], dtype=bool)
            dyn_tot = pinned_sum.copy()
            cost = np.full((n_s, n_p), 1e6, dtype=float)
            bench_rescue_hits = 0

            for s_idx in range(len(idx_sub)):
                cost[:] = 1e6
                vals = -(mat_draws[:, s_idx] + must_vec)
                for i in range(n_s):
                    row_ok = ~inelig[i]
                    cost[i, row_ok] = vals[row_ok]
                ri, ci = linear_sum_assignment(cost)
                valid_mask = cost[ri, ci] < 5e5
                if np.any(valid_mask):
                    chosen_cols = ci[valid_mask]
                    dyn_tot[s_idx] += float(np.sum(mat_draws[chosen_cols, s_idx]))
                    if np.any(non_static_mask[chosen_cols]):
                        bench_rescue_hits += 1
            bench_rescue_pct = 100.0 * bench_rescue_hits / max(1, len(idx_sub))
        else:
            dyn_tot = pinned_sum.copy()
            bench_rescue_pct = 0.0

        flex_ev = float(np.mean(dyn_tot))
        flex_p10 = float(np.percentile(dyn_tot, 10))
        flex_p90 = float(np.percentile(dyn_tot, 90))
        flex_sd = float(np.std(dyn_tot))
        flex_wp = float(np.mean(dyn_tot > opp_sub)) if opp_sub is not None else None

        scarcity = len(SLOT_ELIGIBILITY.get(slot_cand, SLOT_ELIGIBILITY["UTIL"]))
        if opp_sub is not None and static_wp is not None and flex_wp is not None:
            if posture == "safe":
                rank_score = 100.0 * static_wp + 100.0 * flex_wp + 0.15 * flex_p10 + 0.10 * flex_ev - 0.02 * scarcity
            elif posture == "risky":
                rank_score = 100.0 * static_wp + 100.0 * flex_wp + 0.15 * flex_p90 + 0.10 * flex_ev - 0.02 * scarcity
            else:
                rank_score = 100.0 * static_wp + 100.0 * flex_wp + 0.25 * flex_ev - 0.02 * scarcity
        else:
            rank_score = 1.0 * static_ev + 1.0 * flex_ev - 0.02 * scarcity

        options.append(
            {
                "slot": slot_cand,
                "available": True,
                "scarcity": scarcity,
                "static_ev": round(static_ev, 2),
                "static_win_prob": round(static_wp, 4) if static_wp is not None else None,
                "static_p10": round(static_p10, 1),
                "static_p90": round(static_p90, 1),
                "static_sd": round(static_sd, 1),
                "flex_ev": round(flex_ev, 2),
                "flex_win_prob": round(flex_wp, 4) if flex_wp is not None else None,
                "flex_p10": round(flex_p10, 1),
                "flex_p90": round(flex_p90, 1),
                "flex_sd": round(flex_sd, 1),
                "bench_rescue_pct": round(bench_rescue_pct, 1),
                "rank_score": rank_score,
            }
        )

    avail_opts = [o for o in options if o["available"]]
    avail_opts.sort(key=lambda o: o["rank_score"], reverse=True)
    unavail_opts = [o for o in options if not o["available"]]

    best_opt = avail_opts[0] if avail_opts else None
    runner_up = avail_opts[1] if len(avail_opts) > 1 else None
    for idx_o, o in enumerate(avail_opts):
        o["is_best"] = idx_o == 0
        o["ev_vs_best"] = round(float(o["static_ev"]) - float(best_opt["static_ev"]), 2) if best_opt else 0.0
        o["flex_ev_vs_best"] = round(float(o["flex_ev"]) - float(best_opt["flex_ev"]), 2) if best_opt else 0.0
        o["win_vs_best_pct"] = (
            round((float(o["flex_win_prob"]) - float(best_opt["flex_win_prob"])) * 100.0, 2)
            if (best_opt and o.get("flex_win_prob") is not None and best_opt.get("flex_win_prob") is not None)
            else None
        )
        o["p10_vs_best"] = round(float(o["flex_p10"]) - float(best_opt["flex_p10"]), 1) if best_opt else 0.0
        o["p90_vs_best"] = round(float(o["flex_p90"]) - float(best_opt["flex_p90"]), 1) if best_opt else 0.0
        o.pop("rank_score", None)

    best_slot = str(best_opt["slot"]) if best_opt else None
    slot_reason = (
        _build_slot_reason(best_opt, runner_up, posture_label, len(avail_opts))
        if best_opt
        else "All eligible slots occupied by other locked players."
    )

    return {
        "best_slot": best_slot,
        "posture": posture,
        "posture_label": posture_label,
        "reason": slot_reason,
        "options": avail_opts + unavail_opts,
    }


def _assign_tightest_collision_free_slots(
    subset_pids: list[str],
    avail_slots: list[str],
    plans: Mapping[str, PlayerWeekPlan],
) -> tuple[list[tuple[str, str]], list[str]] | tuple[None, None]:
    """Assign `subset_pids` to distinct legal slots preferring tightest positions first."""
    if not subset_pids:
        return [], list(avail_slots)
    n_s = len(avail_slots)
    n_p = len(subset_pids)
    if n_p > n_s:
        return None, None
    cost = np.full((n_s, n_p), 1e6, dtype=float)
    for i, sl in enumerate(avail_slots):
        alw = SLOT_ELIGIBILITY.get(sl, SLOT_ELIGIBILITY["UTIL"])
        scarcity = len(alw)
        for j, pid in enumerate(subset_pids):
            p = plans[pid]
            fpos = {str(x).upper() for x in p.positions}
            if sl == "UTIL" or (fpos & alw):
                cost[i, j] = scarcity * 10.0 + len(fpos) * 0.1 - float(p.sleeper_score) * 0.001
    ri, ci = linear_sum_assignment(cost)
    if len(ri) < n_p or np.any(cost[ri, ci] >= 5e5):
        return None, None
    pairs_idx = sorted(zip(ri.tolist(), ci.tolist()), key=lambda t: t[0])
    chosen = [(avail_slots[r], subset_pids[c]) for r, c in pairs_idx]
    used_idx = {r for r, _ in pairs_idx}
    rem_slots = [sl for idx, sl in enumerate(avail_slots) if idx not in used_idx]
    return chosen, rem_slots


def _eval_joint_plan_draws(
    chosen_pairs: list[tuple[str, str]],
    rem_slots: list[str],
    base_pinned: Mapping[str, str],
    other_must_start: set[str],
    non_ir_pids: list[str],
    plans: Mapping[str, PlayerWeekPlan],
    open_pass_ev: Mapping[str, float],
    open_pass_draws: Mapping[str, np.ndarray],
    idx_sub: np.ndarray | None,
) -> tuple[np.ndarray, list[tuple[str, str]]]:
    lock_set = {pid for _, pid in chosen_pairs}
    base_sum = sum(float(plans[ppid].sleeper_score) for ppid in base_pinned)
    lock_sum = base_sum + sum(float(plans[pid].sleeper_score) for pid in lock_set)
    rem_pids = [q for q in non_ir_pids if q not in base_pinned and q not in lock_set]
    rem_evs = {q: float(open_pass_ev[q] if q in open_pass_ev else plans[q].ev_total) for q in rem_pids}
    rem_pos = {q: plans[q].positions for q in rem_pids}
    assign, _ = optimize_lineup(rem_evs, rem_slots, rem_pos, must_start_pids=other_must_start & set(rem_pids))
    n_len = len(idx_sub) if idx_sub is not None else len(next(iter(plans.values())).draws)
    tot = np.full(n_len, lock_sum, dtype=float)
    for _, q in assign:
        arr = open_pass_draws[q] if q in open_pass_draws else plans[q].draws
        tot += arr[idx_sub] if idx_sub is not None else arr
    return tot, assign


def evaluate_holistic_lock_plans(
    my_res: dict,
    roster_positions: Iterable[str],
    opp_tot: np.ndarray | None = None,
    n_screen_sims: int = 2500,
    max_open_search: int = 8,
) -> dict:
    """Jointly evaluate collision-free multi-player lock plans and curate distinct approaches."""
    plans: dict[str, PlayerWeekPlan] = my_res["plans"]
    team: TeamState = my_res["team"]
    reserve_set = set(team.reserve)
    active_slots = [s for s in roster_positions if s not in {"BN", "IR", "TAXI"}]
    non_ir_pids = [pid for pid in team.players if pid in plans and pid not in reserve_set]

    base_pinned = {
        pid: slot
        for pid, slot in (my_res.get("effective_pinned_slots") or {}).items()
        if pid in plans and pid not in reserve_set
    }
    other_must_start = {
        pid
        for pid in (my_res.get("must_start_pids") or [])
        if pid not in base_pinned and pid in plans and pid not in reserve_set
    }
    open_pass_draws: dict[str, np.ndarray] = my_res.get("open_pass_draws") or {}
    open_pass_ev: dict[str, float] = my_res.get("open_pass_ev") or {}

    all_open = [
        pid
        for pid in non_ir_pids
        if plans[pid].status == "PLAYED_OPEN"
        and plans[pid].can_lock_prior
        and plans[pid].remaining_games
        and pid not in base_pinned
    ]
    if not all_open:
        return {
            "plans": [],
            "recommended_slot_by_pid": {},
            "recommended_lock_pids": set(),
            "total_feasible_combos": 0,
            "n_open_considered": 0,
        }

    if len(all_open) > max_open_search:
        all_open.sort(
            key=lambda p: abs(float(plans[p].sleeper_score) - float(open_pass_ev.get(p, plans[p].ev_total))),
            reverse=True,
        )
        search_open = all_open[:max_open_search]
    else:
        search_open = list(all_open)

    avail_after_base = list(active_slots)
    for ppid, pslot in base_pinned.items():
        if pslot in avail_after_base:
            avail_after_base.remove(pslot)

    n_tot = len(my_res["total_draws"])
    m_sims = min(max(1, int(n_screen_sims)), max(1, n_tot))
    idx_sub = np.linspace(0, n_tot - 1, num=m_sims, dtype=int) if n_tot > m_sims else np.arange(n_tot, dtype=int)
    opp_sub = np.asarray(opp_tot, dtype=float)[idx_sub] if (opp_tot is not None and len(opp_tot) >= n_tot) else None
    opp_full = np.asarray(opp_tot, dtype=float) if (opp_tot is not None and len(opp_tot) >= n_tot) else None

    screened: list[dict] = []
    for r in range(len(search_open) + 1):
        for sub in itertools.combinations(search_open, r):
            chosen, rem_slots = _assign_tightest_collision_free_slots(list(sub), avail_after_base, plans)
            if chosen is None or rem_slots is None:
                continue
            tot_sub, _ = _eval_joint_plan_draws(
                chosen,
                rem_slots,
                base_pinned,
                other_must_start,
                non_ir_pids,
                plans,
                open_pass_ev,
                open_pass_draws,
                idx_sub=idx_sub,
            )
            wp = float(np.mean(tot_sub > opp_sub)) if opp_sub is not None else None
            scarcity_sum = sum(len(SLOT_ELIGIBILITY.get(sl, SLOT_ELIGIBILITY["UTIL"])) for sl, _ in chosen)
            screened.append(
                {
                    "key": frozenset(sub),
                    "n_locks": len(sub),
                    "chosen": chosen,
                    "rem_slots": rem_slots,
                    "wp": wp,
                    "ev": float(np.mean(tot_sub)),
                    "p10": float(np.percentile(tot_sub, 10)),
                    "p90": float(np.percentile(tot_sub, 90)),
                    "sd": float(np.std(tot_sub)),
                    "scarcity_sum": scarcity_sum,
                }
            )

    if not screened:
        return {
            "plans": [],
            "recommended_slot_by_pid": {},
            "recommended_lock_pids": set(),
            "total_feasible_combos": 0,
            "n_open_considered": len(search_open),
        }

    def _win_rank_key(c: dict):
        return (round(c["wp"], 4) if c["wp"] is not None else 0.0, c["ev"], -c["scarcity_sum"])

    best_c = max(screened, key=_win_rank_key)
    pass_all_c = next((c for c in screened if c["n_locks"] == 0), screened[0])
    picked: list[tuple[str, str, str, dict]] = []  # (id, label, tone, candidate)
    used_keys: set[frozenset] = set()

    def _add_pick(plan_id: str, label: str, tone: str, cand: dict | None) -> None:
        if cand is None or cand["key"] in used_keys:
            return
        used_keys.add(cand["key"])
        picked.append((plan_id, label, tone, cand))

    _add_pick("recommended", "🏆 Recommended · Max Win%", "lock", best_c)

    # Next best option with a different number of locks (shows lock N vs N-1 / N+1 tradeoff)
    diff_count_cands = [c for c in screened if c["n_locks"] != best_c["n_locks"] and c["n_locks"] > 0]
    if diff_count_cands:
        next_best_c = max(diff_count_cands, key=_win_rank_key)
        _add_pick("next_best", f"⚖️ Next Best · Lock {next_best_c['n_locks']}", "cyan", next_best_c)

    # Safest floor option within 8% Win% of best (or highest P10 overall)
    best_wp = best_c["wp"] if best_c["wp"] is not None else 0.0
    safe_pool = [
        c for c in screened
        if c["key"] not in used_keys and (c["wp"] is None or c["wp"] >= best_wp - 0.08)
    ] or [c for c in screened if c["key"] not in used_keys]
    if safe_pool:
        safest_c = max(safe_pool, key=lambda c: (round(c["p10"], 1), -round(c["sd"], 1), c["wp"] or 0.0))
        _add_pick("safest", f"🛡️ Safest · Max Floor ({safest_c['n_locks']})", "safe", safest_c)

    # Pure Max Expected Points if distinct
    rem_pool = [c for c in screened if c["key"] not in used_keys]
    if rem_pool:
        ev_c = max(rem_pool, key=lambda c: (round(c["ev"], 2), c["wp"] or 0.0, -c["scarcity_sum"]))
        if ev_c["ev"] >= best_c["ev"] - 0.25:
            _add_pick("max_ev", f"📈 Max EV ({ev_c['n_locks']})", "cyan", ev_c)

    # High-ceiling option within 12% Win% of best
    ceil_pool = [
        c for c in screened
        if c["key"] not in used_keys and (c["wp"] is None or c["wp"] >= best_wp - 0.12)
    ] or [c for c in screened if c["key"] not in used_keys]
    if ceil_pool:
        ceil_c = max(ceil_pool, key=lambda c: (round(c["p90"], 1), c["wp"] or 0.0))
        _add_pick("high_ceiling", f"🚀 High Ceiling ({ceil_c['n_locks']})", "pass", ceil_c)

    # Include Pass All reference baseline if distinct and space remains
    if len(picked) < 5 and pass_all_c["key"] not in used_keys:
        _add_pick("pass_all", "⏭️ Pass All · Wait", "neutral", pass_all_c)

    # Stage 2: Re-evaluate Pass All + all curated plans on FULL n_sims draws for exact precision
    pass_full_draws, _ = _eval_joint_plan_draws(
        pass_all_c["chosen"],
        pass_all_c["rem_slots"],
        base_pinned,
        other_must_start,
        non_ir_pids,
        plans,
        open_pass_ev,
        open_pass_draws,
        idx_sub=None,
    )
    pass_full_wp = float(np.mean(pass_full_draws > opp_full)) if opp_full is not None else None
    pass_full_ev = float(np.mean(pass_full_draws))

    out_plans: list[dict] = []
    rec_slot_by_pid: dict[str, str] = {pid: sl for sl, pid in best_c["chosen"]}
    rec_lock_pids = set(rec_slot_by_pid.keys())

    for plan_id, label, tone, cand in picked:
        full_draws, _ = _eval_joint_plan_draws(
            cand["chosen"],
            cand["rem_slots"],
            base_pinned,
            other_must_start,
            non_ir_pids,
            plans,
            open_pass_ev,
            open_pass_draws,
            idx_sub=None,
        )
        wp_full = float(np.mean(full_draws > opp_full)) if opp_full is not None else None
        ev_full = float(np.mean(full_draws))
        p10_full = float(np.percentile(full_draws, 10))
        p90_full = float(np.percentile(full_draws, 90))
        sd_full = float(np.std(full_draws))
        wp_delta_pct = (
            round((wp_full - pass_full_wp) * 100.0, 1)
            if (wp_full is not None and pass_full_wp is not None)
            else None
        )
        ev_delta = round(ev_full - pass_full_ev, 1)

        locks_list = [
            {
                "player_id": pid,
                "player_name": plans[pid].player_name,
                "slot": sl,
                "score": round(float(plans[pid].sleeper_score), 1),
            }
            for sl, pid in cand["chosen"]
        ]
        passed_names = [plans[p].player_name for p in search_open if p not in cand["key"]]

        if plan_id == "recommended":
            summary = f"Highest joint Win% across {len(screened)} collision-free plans ({ev_delta:+.1f} EV vs Pass All)."
        elif plan_id == "safest":
            summary = f"Tightest risk profile (P10 floor {p10_full:.1f}, SD {sd_full:.1f}) protecting against dud games."
        elif plan_id == "high_ceiling":
            summary = f"Leaves highest-upside slots open for P90 ceiling ({p90_full:.1f}) while locking key value."
        elif plan_id == "next_best":
            summary = f"Alternative {cand['n_locks']}-lock build comparing {best_c['n_locks']} vs {cand['n_locks']} locked starters."
        elif plan_id == "pass_all":
            summary = "Baseline waiting on all open decisions for upcoming games."
        else:
            summary = f"Maximizes projected points ({ev_full:.1f} EV) across remaining open lineup slots."

        out_plans.append(
            {
                "plan_id": plan_id,
                "label": label,
                "tone": tone,
                "is_recommended": plan_id == "recommended",
                "n_locks": cand["n_locks"],
                "locks": locks_list,
                "passed_players": passed_names,
                "open_slots": cand["rem_slots"],
                "win_prob": round(wp_full, 4) if wp_full is not None else None,
                "win_prob_delta_pct": wp_delta_pct,
                "ev": round(ev_full, 1),
                "ev_delta": ev_delta,
                "p10": round(p10_full, 1),
                "p90": round(p90_full, 1),
                "sd": round(sd_full, 1),
                "summary": summary,
            }
        )

    return {
        "plans": out_plans,
        "recommended_slot_by_pid": rec_slot_by_pid,
        "recommended_lock_pids": rec_lock_pids,
        "total_feasible_combos": len(screened),
        "n_open_considered": len(search_open),
    }


def analyze_matchup(
    my_team: TeamState,
    opp_team: TeamState | None,
    snapshot: LeagueSnapshot,
    history_df: pd.DataFrame,
    week_schedule_df: pd.DataFrame,
    model: LockInHybridModel,
    locked_overrides: Mapping[str, bool] | None = None,
    opp_locked_overrides: Mapping[str, bool] | None = None,
    locked_slots: Mapping[str, str] | None = None,
    opp_locked_slots: Mapping[str, str] | None = None,
    n_sims: int = 40_000,
    seed: int = 2026,
) -> dict:
    """Run correlated matchup simulation + Win%-aware Lock-In decision analysis."""
    # Generate shared game-environment shocks for all games in the week
    shock_rng = np.random.default_rng(seed + 4242)
    game_shock_map: dict[str, np.ndarray] = {}
    if len(week_schedule_df) > 0:
        for gid in week_schedule_df["game_id"].astype(str).unique():
            game_shock_map[gid] = shock_rng.standard_normal(n_sims)

    my_res = analyze_team_week(
        my_team,
        snapshot,
        history_df,
        week_schedule_df,
        model,
        locked_overrides=locked_overrides,
        locked_slots=locked_slots,
        n_sims=n_sims,
        seed=seed,
        game_shock_map=game_shock_map,
    )

    if opp_team is None:
        return {
            "my": my_res,
            "opp": None,
            "win_prob": None,
            "margin_mean": None,
            "decisions": [],
        }

    opp_res = analyze_team_week(
        opp_team,
        snapshot,
        history_df,
        week_schedule_df,
        model,
        locked_overrides=opp_locked_overrides,
        locked_slots=opp_locked_slots,
        n_sims=n_sims,
        seed=seed + 100,
        game_shock_map=game_shock_map,
    )

    my_tot = my_res["total_draws"]
    opp_tot = opp_res["total_draws"]
    win_prob = float(np.mean(my_tot > opp_tot))

    holistic = evaluate_holistic_lock_plans(
        my_res,
        snapshot.roster_positions,
        opp_tot=opp_tot,
    )
    rec_slot_by_pid = holistic["recommended_slot_by_pid"]
    rec_lock_pids = holistic["recommended_lock_pids"]

    decisions: list[dict] = []
    rng = np.random.default_rng(seed + 999)
    for slot_name, pid in my_res["assignments"]:
        plan: PlayerWeekPlan = my_res["plans"][pid]
        if plan.status not in {"PLAYED_OPEN", "UPCOMING"} or not plan.remaining_games:
            continue

        other_draws = my_tot - plan.draws
        g_triples = [(g["mu"], g["down_sd"], g["up_sd"]) for g in plan.remaining_games]
        shocks = [game_shock_map.get(g["game_id"]) for g in plan.remaining_games]
        p_list = [_p_play_from_injury(plan.injury_status)] * len(g_triples)
        rem_draws, V_ev = solve_ev_dp(
            g_triples, p_list, n_sims=n_sims, rng=rng, game_shocks=shocks
        )

        cur_score = plan.sleeper_score if plan.status == "PLAYED_OPEN" else None
        ma = solve_matchup_aware_cutoff(cur_score, rem_draws, other_draws, opp_tot)

        plan.win_opt_cutoff = ma["win_opt_cutoff"]
        plan.p_win_lock = ma["p_win_lock"]
        plan.p_win_pass = ma["p_win_pass"]
        plan.win_prob_delta = ma["win_prob_delta"]
        holistic_action: str | None = None
        holistic_slot: str | None = None
        if plan.status == "PLAYED_OPEN":
            slot_eval = evaluate_lock_slot_options(
                pid,
                my_res,
                snapshot.roster_positions,
                opp_tot=opp_tot,
                baseline_win_prob=win_prob,
            )
            best_lock_slot = slot_eval["best_slot"]
            slot_reason = slot_eval["reason"]
            if rec_slot_by_pid or holistic["total_feasible_combos"] > 0:
                if pid in rec_lock_pids:
                    holistic_action = "LOCK"
                    holistic_slot = rec_slot_by_pid[pid]
                    prev_single = best_lock_slot
                    best_lock_slot = holistic_slot
                    plan.recommendation = "LOCK"
                    if prev_single and prev_single != holistic_slot:
                        claimer_name = next(
                            (
                                my_res["plans"][opid].player_name
                                for opid, oslot in rec_slot_by_pid.items()
                                if opid != pid and oslot == prev_single
                            ),
                            "another starter",
                        )
                        slot_reason = (
                            f"Holistic plan assigns {holistic_slot} "
                            f"({prev_single} allocated to {claimer_name}) to avoid slot collision."
                        )
                else:
                    holistic_action = "PASS"
                    plan.recommendation = "PASS"
            else:
                plan.recommendation = str(ma["recommendation"])
        else:
            slot_eval = None
            best_lock_slot = None
            slot_reason = None

        g0 = plan.remaining_games[0]
        decisions.append(
            {
                "player_id": pid,
                "player_name": plan.player_name,
                "team": plan.team,
                "slot": slot_name,
                "status": plan.status,
                "current_score": cur_score,
                "next_game": g0["label"],
                "next_pred": g0["mu"],
                "next_q16": g0["q16"],
                "next_q84": g0["q84"],
                "next_min": g0["pred_minutes"],
                "vegas_total": g0["vegas_total"],
                "implied_team_total": g0["implied_team_total"],
                "rem_games": len(plan.remaining_games),
                "ev_cutoff": (
                    float(V_ev[0])
                    if plan.status == "PLAYED_OPEN"
                    else (float(V_ev[1]) if len(V_ev) > 1 else float(V_ev[0]))
                ),
                "win_opt_cutoff": ma["win_opt_cutoff"],
                "p_win_lock": ma["p_win_lock"],
                "p_win_pass": ma["p_win_pass"],
                "win_prob_delta": ma["win_prob_delta"],
                "recommendation": plan.recommendation,
                "best_lock_slot": best_lock_slot,
                "holistic_action": holistic_action,
                "holistic_slot": holistic_slot,
                "slot_posture": slot_eval["posture"] if slot_eval else None,
                "slot_posture_label": slot_eval["posture_label"] if slot_eval else None,
                "slot_reason": slot_reason,
                "slot_options": slot_eval["options"] if slot_eval else [],
            }
        )

    return {
        "my": my_res,
        "opp": opp_res,
        "win_prob": win_prob,
        "margin_mean": float(my_res["mean"] - opp_res["mean"]),
        "decisions": decisions,
        "holistic_plans": holistic["plans"],
        "holistic_meta": {
            "total_combos": holistic["total_feasible_combos"],
            "n_open": holistic["n_open_considered"],
        },
    }


def analyze_league_week(
    snapshot: LeagueSnapshot,
    history_df: pd.DataFrame,
    week_schedule_df: pd.DataFrame,
    model: LockInHybridModel,
    locks_by_roster: Mapping[str | int, Mapping[str, bool]] | None = None,
    slots_by_roster: Mapping[str | int, Mapping[str, str]] | None = None,
    n_sims: int = 10_000,
    seed: int = 2026,
) -> dict:
    """Simulate every team in the league with shared game shocks and compute all H2H / pairwise odds."""
    shock_rng = np.random.default_rng(seed + 4242)
    game_shock_map: dict[str, np.ndarray] = {}
    if len(week_schedule_df) > 0:
        for gid in week_schedule_df["game_id"].astype(str).unique():
            game_shock_map[gid] = shock_rng.standard_normal(n_sims)

    week_start = (
        pd.to_datetime(week_schedule_df["game_date"]).min()
        if len(week_schedule_df)
        else pd.Timestamp.today()
    )
    hist_wk = history_df[pd.to_datetime(history_df["game_date"]) >= week_start]
    played_game_ids = (
        set(hist_wk["game_id"].astype(str))
        if (len(hist_wk) > 0 and "game_id" in hist_wk.columns)
        else set()
    )
    if "game_id" in week_schedule_df.columns and played_game_ids:
        rem_sched = week_schedule_df[
            (~week_schedule_df["completed"])
            & (~week_schedule_df["game_id"].astype(str).isin(played_game_ids))
        ].copy()
    else:
        rem_sched = week_schedule_df[~week_schedule_df["completed"]].copy()

    all_pids = list(dict.fromkeys(pid for t in snapshot.teams.values() for pid in t.players))
    preds_by_key = _predict_player_games(all_pids, snapshot, history_df, rem_sched, model)

    locks_map = {str(k): dict(v) for k, v in (locks_by_roster or {}).items()}
    slots_map = {str(k): dict(v) for k, v in (slots_by_roster or {}).items()}

    team_results: dict[int, dict] = {}
    for rid, team in snapshot.teams.items():
        team_results[rid] = analyze_team_week(
            team=team,
            snapshot=snapshot,
            history_df=history_df,
            week_schedule_df=week_schedule_df,
            model=model,
            locked_overrides=locks_map.get(str(rid)),
            locked_slots=slots_map.get(str(rid)),
            n_sims=n_sims,
            seed=seed,
            game_shock_map=game_shock_map,
            precomputed_preds_by_key=preds_by_key,
        )

    rids = sorted(team_results.keys())
    pairwise_win_prob: dict[str, dict[str, float]] = {}
    allplay_win_pct: dict[int, float] = {}
    for rid_a in rids:
        da = np.asarray(team_results[rid_a]["total_draws"], dtype=float)
        row_probs: dict[str, float] = {}
        wins_sum = 0.0
        opp_cnt = 0
        for rid_b in rids:
            if rid_a == rid_b:
                row_probs[str(rid_b)] = 0.5
            else:
                db = np.asarray(team_results[rid_b]["total_draws"], dtype=float)
                wp = float(np.mean(da > db))
                row_probs[str(rid_b)] = round(wp, 4)
                wins_sum += wp
                opp_cnt += 1
        pairwise_win_prob[str(rid_a)] = row_probs
        allplay_win_pct[rid_a] = round((wins_sum / opp_cnt) * 100.0, 1) if opp_cnt > 0 else 50.0

    # Group paired H2H matchups by Sleeper matchup_id
    by_mid: dict[int, list[int]] = {}
    for rid in rids:
        mid = snapshot.teams[rid].matchup_id
        if mid is not None:
            by_mid.setdefault(int(mid), []).append(rid)

    matchups_out: list[dict] = []
    for mid in sorted(by_mid.keys()):
        pair = by_mid[mid]
        if len(pair) != 2:
            continue
        rid_a, rid_b = pair[0], pair[1]
        da = np.asarray(team_results[rid_a]["total_draws"], dtype=float)
        db = np.asarray(team_results[rid_b]["total_draws"], dtype=float)
        diff = da - db
        margin_sd = float(np.std(diff))
        shift = 0.35 * margin_sd
        wp_a = float(np.mean(diff > 0.0))
        wp_lo_a = float(np.mean((diff - shift) > 0.0))
        wp_hi_a = float(np.mean((diff + shift) > 0.0))
        matchups_out.append(
            {
                "matchup_id": mid,
                "team_a_id": rid_a,
                "team_b_id": rid_b,
                "win_prob_a": round(wp_a, 4),
                "win_prob_low_a": round(wp_lo_a, 4),
                "win_prob_high_a": round(wp_hi_a, 4),
                "margin_mean": round(float(team_results[rid_a]["mean"] - team_results[rid_b]["mean"]), 1),
                "margin_sd": round(margin_sd, 1),
            }
        )

    return {
        "teams": team_results,
        "matchups": matchups_out,
        "pairwise_win_prob": pairwise_win_prob,
        "allplay_win_pct": allplay_win_pct,
    }
