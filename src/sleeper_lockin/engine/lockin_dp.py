"""Skew-Matched Correlated Lock-In DP, Matchup-Aware Cutoffs, and Bipartite Lineup Optimizer."""

from __future__ import annotations

from dataclasses import dataclass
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
    today_et = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=5)).tz_localize(None).normalize()

    player_team_map: dict[str, str] = {}
    player_pos_map: dict[str, str] = {}
    for pid in team.players:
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
    reserve_set = set(team.reserve)

    for pid in team.players:
        info = snapshot.players_db.get(pid)
        if not info:
            continue
        pk = info.player_key
        sleeper_pts = float(team.players_points.get(pid, 0.0))
        rem_games = preds_by_key.get(pk, [])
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
            status = "FINAL"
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

        if status in {"FINAL", "LOCKED_EARLIER", "LOCKED_USER"}:
            draws = np.full(n_sims, sleeper_pts, dtype=float)
            ev_total = sleeper_pts
            ev_cutoff_next = None
            rec = "LOCKED"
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
            ev_rem = float(V[0])
            if status == "PLAYED_OPEN":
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
        "total_draws": total_draws,
        "mean": float(np.mean(total_draws)),
        "sd": float(np.std(total_draws)),
        "p10": float(np.percentile(total_draws, 10)),
        "p90": float(np.percentile(total_draws, 90)),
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
        if plan.status == "PLAYED_OPEN":
            plan.recommendation = str(ma["recommendation"])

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
            }
        )

    return {
        "my": my_res,
        "opp": opp_res,
        "win_prob": win_prob,
        "margin_mean": float(my_res["mean"] - opp_res["mean"]),
        "decisions": decisions,
    }
